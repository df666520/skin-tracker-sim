"""Persist source-CAD path definitions and transform them into world TCP targets.

Position paths constrain XYZ only. Normal paths additionally constrain TCP +Z,
leaving roll free. Pose paths constrain the entire stored right-handed frame.
This module performs no inverse kinematics and changes no robot state.
"""
from __future__ import annotations

from collections.abc import Mapping

import numpy as np


def _rotation(value, name):
    result = np.asarray(value, dtype=float)
    if (result.shape != (3, 3) or not np.isfinite(result).all()
            or not np.allclose(result.T @ result, np.eye(3), atol=1e-7, rtol=0)
            or not np.isclose(np.linalg.det(result), 1, atol=1e-7, rtol=0)):
        raise ValueError(f"{name} 必须是有限的右手正交 3×3 旋转矩阵")
    return result.copy()


def _unit(value, name):
    result = np.asarray(value, dtype=float)
    if result.shape != (3,) or not np.isfinite(result).all():
        raise ValueError(f"{name} 必须是有限三维向量")
    length = np.linalg.norm(result)
    if not np.isfinite(length) or length <= 1e-12:
        raise ValueError(f"{name} 不能为零向量")
    return result / length


def _face(path, topology):
    if not isinstance(topology, Mapping) or not isinstance(topology.get("faces"), list):
        raise ValueError("曲面法向模式需要蒙皮 CAD 拓扑")
    boundary = path.get("source_boundary")
    if not isinstance(boundary, str) or not boundary:
        raise ValueError("轨迹缺少来源边界，请重新选择面的外轮廓生成轨迹")
    faces = topology["faces"]
    matches = [face for face in faces if face.get("id") == boundary]
    if len(matches) == 1:
        return matches[0]
    edges = topology.get("edges", [])
    if not any(edge.get("id") == boundary for edge in edges):
        raise ValueError("轨迹来源边界不在当前 CAD 拓扑中，请重新提取轨迹")
    adjacent = [face for face in faces if any(
        boundary in wire.get("edge_ids", [])
        for wire in [face.get("outer_wire") or {}, *face.get("inner_wires", [])])]
    if len(adjacent) != 1:
        raise ValueError("单条 CAD 边的所属面不唯一，无法确定法向；请选择面的外轮廓生成轨迹")
    return adjacent[0]


def _source_normals(face, points):
    surface = face.get("surface", {})
    kind = surface.get("kind")
    if kind == "plane":
        # The topology exporter already orients plane normals. Applying the
        # face orientation again would incorrectly flip reversed planes twice.
        normal = face.get("normal")
        if normal is None:
            normal = surface.get("normal")
        normal = _unit(normal, "平面的定向法向")
        return np.broadcast_to(normal, points.shape).copy()
    if kind == "cylinder":
        axis = _unit(surface.get("axis"), "圆柱轴")
        origin = np.asarray(surface.get("point_m"), dtype=float)
        if origin.shape != (3,) or not np.isfinite(origin).all():
            raise ValueError("圆柱轴原点无效")
        orientation = face.get("orientation")
        if orientation not in ("forward", "reversed"):
            raise ValueError("圆柱面缺少明确的 CAD 朝向，请重新导出蒙皮拓扑后重载场景")
        radial = points - origin
        radial -= np.outer(radial @ axis, axis)
        lengths = np.linalg.norm(radial, axis=1)
        if not np.isfinite(lengths).all() or np.any(lengths <= 1e-12):
            raise ValueError("路径点位于圆柱轴线上，无法确定曲面法向")
        normals = radial / lengths[:, None]
        return normals * (-1 if orientation == "reversed" else 1)
    raise ValueError(f"暂不支持 {kind!r} 曲面的解析法向；请选择平面/圆柱面，或使用仅位置定义")


def _transport(reference, previous, normal):
    """Rotate a tangent by the shortest rotation between adjacent normals."""
    cross = np.cross(previous, normal)
    sine = np.linalg.norm(cross)
    cosine = float(np.clip(previous @ normal, -1, 1))
    if sine > 1e-12:
        axis = cross / sine
        result = (reference * cosine + np.cross(axis, reference) * sine
                  + axis * (axis @ reference) * (1 - cosine))
    elif cosine >= 0:
        result = reference.copy()
    else:
        # A 180-degree change has no unique shortest rotation. Rotate about
        # the preceding tangent itself, retaining its direction deterministically.
        result = reference.copy()
    result -= normal * (normal @ result)
    return _unit(result, "连续横向参考轴")


def _points(value):
    points = np.asarray(value, dtype=float)
    if (points.ndim != 2 or points.shape[1:] != (3,) or len(points) < 2
            or not np.isfinite(points).all()):
        raise ValueError("轨迹必须包含至少两个有限三维点")
    return points


def _vectors(value, count):
    vectors = np.asarray(value, dtype=float)
    if vectors.shape != (count, 3) or not np.isfinite(vectors).all():
        raise ValueError("轨迹法向 normals_m 必须与路径点一一对应，且为有限三维向量")
    lengths = np.linalg.norm(vectors, axis=1)
    if not np.isfinite(lengths).all() or np.any(lengths <= 1e-12):
        raise ValueError("轨迹法向不能为零向量")
    return vectors / lengths[:, None]


def _to_rpy(rotations):
    """Fixed XYZ Euler angles in degrees; choose rz=0 at gimbal lock."""
    sy = np.clip(-rotations[:, 2, 0], -1, 1)
    ry = np.arcsin(sy)
    rx = np.arctan2(rotations[:, 2, 1], rotations[:, 2, 2])
    rz = np.arctan2(rotations[:, 1, 0], rotations[:, 0, 0])
    locked = np.hypot(rotations[:, 0, 0], rotations[:, 1, 0]) <= 1e-10
    rx[locked] = np.arctan2(-rotations[locked, 1, 2], rotations[locked, 1, 1])
    rz[locked] = 0
    return np.rad2deg(np.column_stack((rx, ry, rz)))


def _from_rpy(value, count):
    angles = np.asarray(value, dtype=float)
    if angles.shape != (count, 3) or not np.isfinite(angles).all():
        raise ValueError("完整位姿需要与路径点一一对应的有限 rpy_deg[N,3]")
    rx, ry, rz = np.deg2rad(np.remainder(angles, 360)).T
    cx, cy, cz, sx, sy, sz = np.cos(rx), np.cos(ry), np.cos(rz), np.sin(rx), np.sin(ry), np.sin(rz)
    result = np.empty((count, 3, 3))
    result[:, 0, 0], result[:, 1, 0], result[:, 2, 0] = cz*cy, sz*cy, -sy
    result[:, 0, 1], result[:, 1, 1], result[:, 2, 1] = cz*sy*sx-sz*cx, sz*sy*sx+cz*cx, cy*sx
    result[:, 0, 2], result[:, 1, 2], result[:, 2, 2] = cz*sy*cx+sz*sx, sz*sy*cx-cz*sx, cy*cx
    return result


def _stored_rotations(path, count):
    if "rotations" not in path:
        if "rpy_deg" not in path:
            raise ValueError("完整位姿轨迹缺少已保存的 rpy_deg 或 rotations，请重新生成完整位姿轨迹")
        return _from_rpy(path["rpy_deg"], count)
    rotations = np.asarray(path["rotations"], dtype=float)
    if (rotations.shape != (count, 3, 3) or not np.isfinite(rotations).all()
            or not np.allclose(np.swapaxes(rotations, 1, 2) @ rotations, np.eye(3), atol=1e-7, rtol=0)
            or not np.allclose(np.linalg.det(rotations), 1, atol=1e-7, rtol=0)):
        raise ValueError("完整位姿 rotations 必须是与路径点一一对应的右手正交旋转矩阵")
    return rotations.copy()


def build_path_definition(points_source, path_boundary_id, topology, definition):
    """Build JSON-safe fields to merge into a saved source-CAD path.

    position: ``definition`` only; normal: also unit ``normals_m[N,3]``;
    pose: also ``rpy_deg[N,3]`` with R=Rz(rz)@Ry(ry)@Rx(rx). The normals_m
    name is a persistence convention; normals are dimensionless unit vectors.
    Pose Z follows the oriented CAD surface normal, X the projected central
    difference path tangent, and Y=Z cross X. Open endpoints use one-sided
    differences; a repeated closing endpoint receives exactly the first frame.
    """
    if definition not in ("position", "normal", "pose"):
        raise ValueError("轨迹定义仅支持 position / normal / pose")
    points = _points(points_source)
    result = {"definition": definition}
    if definition == "position":
        return result
    face = _face({"source_boundary": path_boundary_id}, topology)
    normals = _source_normals(face, points)
    result["normals_m"] = normals.tolist()
    if definition == "normal":
        return result
    closed = np.linalg.norm(points[0] - points[-1]) <= 1e-10
    if closed:
        unique = points[:-1]
        if len(unique) < 3:
            raise ValueError("完整位姿闭合轨迹至少需要三个不同的点")
        tangent = np.roll(unique, -1, axis=0) - np.roll(unique, 1, axis=0)
        tangent = np.vstack((tangent, tangent[0]))
    else:
        tangent = np.empty_like(points)
        tangent[0], tangent[-1] = points[1] - points[0], points[-1] - points[-2]
        tangent[1:-1] = points[2:] - points[:-2]
    lengths = np.linalg.norm(tangent, axis=1)
    if np.any(lengths <= 1e-12):
        raise ValueError("轨迹包含退化或折返点，无法定义完整位姿的切线 X 轴")
    tangent /= lengths[:, None]
    tangent -= np.sum(tangent * normals, axis=1)[:, None] * normals
    lengths = np.linalg.norm(tangent, axis=1)
    if np.any(lengths <= 1e-8):
        raise ValueError("轨迹切线与曲面法向平行，无法定义完整位姿的 X 轴")
    tangent /= lengths[:, None]
    rotations = np.stack((tangent, np.cross(normals, tangent), normals), axis=2)
    if closed:
        rotations[-1] = rotations[0]
        normals[-1] = normals[0]
        result["normals_m"] = normals.tolist()
    result["rpy_deg"] = _to_rpy(rotations).tolist()
    return result


def path_poses(path, world_from_source, *, mode=None, fixed_rotation=None):
    """Read saved fields and return world points[N,3] and rotations[N,3,3].

    mode defaults to path.definition, or position for legacy XYZ-only paths.
    Position output rotations are placeholders (fixed_rotation or identity),
    which position-only IK must ignore. Normal output aligns TCP +Z to saved
    normals and transports a stable transverse reference; normal-only IK must
    leave roll free. When normals_m is absent, a saved full frame's Z column is
    used, so pose paths can be executed with only a normal constraint.
    Pose output uses the saved full rotation, without deriving
    it again from CAD. Missing normals/pose data always raise ValueError.

    world_from_source = skin.world_transform @ skin.source_to_local, including
    registration exactly once. fixed_rotation is a current TCP world rotation,
    used only as a placeholder/initial transverse reference, never re-registered.
    """
    if not isinstance(path, Mapping):
        raise ValueError("path 必须是轨迹对象")
    if path.get("coordinate_frame", "source_cad") != "source_cad":
        raise ValueError("轨迹必须使用 source_cad 坐标")
    points = _points(path.get("points_m"))
    transform = np.asarray(world_from_source, dtype=float)
    if (transform.shape != (4, 4) or not np.isfinite(transform).all()
            or not np.allclose(transform[3], [0, 0, 0, 1], atol=1e-10, rtol=0)):
        raise ValueError("world_from_source 必须是有限的 4×4 仿射变换")
    linear = transform[:3, :3]
    if not np.isfinite(np.linalg.det(linear)) or np.linalg.det(linear) <= 0:
        raise ValueError("source 到 world 的变换必须可逆且保持右手系")
    mode = path.get("definition", "position") if mode is None else mode
    if mode not in ("position", "normal", "pose"):
        raise ValueError("姿态模式仅支持 position / normal / pose")
    initial_rotation = np.eye(3) if fixed_rotation is None else _rotation(fixed_rotation, "TCP 当前世界旋转")
    world_points = points @ linear.T + transform[:3, 3]
    if mode == "position":
        return world_points, np.broadcast_to(initial_rotation, (len(points), 3, 3)).copy()
    if mode == "pose":
        source = _stored_rotations(path, len(points))
        # Anisotropic scaling changes tangent and normal differently. Rebuild a
        # right-handed orthonormal frame; never send a scale matrix to IK.
        normals = source[:, :, 2] @ np.linalg.inv(linear)
        normals /= np.linalg.norm(normals, axis=1)[:, None]
        tangent = source[:, :, 0] @ linear.T
        tangent -= np.sum(tangent * normals, axis=1)[:, None] * normals
        tangent /= np.linalg.norm(tangent, axis=1)[:, None]
        return world_points, np.stack((tangent, np.cross(normals, tangent), normals), axis=2)
    if "normals_m" in path:
        source_normals = _vectors(path["normals_m"], len(points))
    elif "rotations" in path or "rpy_deg" in path:
        source_normals = _stored_rotations(path, len(points))[:, :, 2]
    else:
        raise ValueError("法向轨迹缺少已保存的 normals_m 或完整姿态，请先更新轨迹点定义")
    normals = source_normals @ np.linalg.inv(linear)
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    reference = initial_rotation[:, 0].copy()
    reference -= normals[0] * (normals[0] @ reference)
    if np.linalg.norm(reference) <= 1e-8:
        reference = initial_rotation[:, 1].copy()
        reference -= normals[0] * (normals[0] @ reference)
    reference = _unit(reference, "首点横向参考轴")
    rotations = np.empty((len(points), 3, 3))
    for index, normal in enumerate(normals):
        if index:
            reference = _transport(reference, normals[index - 1], normal)
        rotations[index] = np.column_stack((reference, np.cross(normal, reference), normal))
    return world_points, rotations
