"""Explicit tool geometry snapshots and flange-relative TCP definitions.

Lengths are metres and XYZ Euler angles are degrees. All inputs to a geometric
operation must use the same coordinate system. Persistent features belong to a
fixed parent link (normally the flange), never to the current world pose.
This module does not infer a calibrated TCP or alter robot joint coordinates.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import re
import warnings

import numpy as np
from scipy.spatial.transform import Rotation


_ID = re.compile(r"^[A-Za-z_][A-Za-z0-9_-]*$")
_LENGTH_EPS = 1e-12
_ANGLE_EPS = 1e-8


def _vector(value, label):
    try:
        result = np.array(value, dtype=float, copy=True)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} 必须包含三个有限数值") from exc
    if result.shape != (3,) or not np.all(np.isfinite(result)):
        raise ValueError(f"{label} 必须包含三个有限数值")
    return result


def _point(value, label="点"):
    return _vector(value.get("point_m") if isinstance(value, dict) else value, label)


def _unit(value, label):
    result = _vector(value, label)
    scale = float(np.max(np.abs(result)))
    if scale == 0:
        raise ValueError(f"{label} 不能为零向量")
    result /= scale
    return result / np.linalg.norm(result)


def _scalar(value, label, allow_zero=False):
    if isinstance(value, (str, bool)):
        raise ValueError(f"{label} 必须为有限正数")
    try:
        result = float(value)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"{label} 必须为有限正数") from exc
    if not math.isfinite(result) or (result < 0 if allow_zero else result <= 0):
        raise ValueError(f"{label} 必须为有限{'非负数' if allow_zero else '正数'}")
    return result


def _rigid(value):
    try:
        result = np.array(value, dtype=float, copy=True)
    except (ValueError, TypeError) as exc:
        raise ValueError("父坐标变换必须为有限 4×4 刚体变换") from exc
    if result.shape != (4, 4) or not np.all(np.isfinite(result)):
        raise ValueError("父坐标变换必须为有限 4×4 刚体变换")
    r = result[:3, :3]
    if (not np.allclose(result[3], [0, 0, 0, 1], atol=1e-10, rtol=0)
            or not np.allclose(r.T @ r, np.eye(3), atol=1e-8, rtol=0)
            or not np.isclose(np.linalg.det(r), 1, atol=1e-8, rtol=0)):
        raise ValueError("父坐标变换必须为右手刚体变换，不能包含缩放或反射")
    return result


def world_to_parent(parent_transform, world_point):
    """Freeze a world pick in the parent-link frame at the time of the pick."""
    transform = _rigid(parent_transform)
    return transform[:3, :3].T @ (_point(world_point) - transform[:3, 3])


def parent_to_world(parent_transform, local_point):
    transform = _rigid(parent_transform)
    return transform[:3, :3] @ _point(local_point) + transform[:3, 3]


def world_to_parent_direction(parent_transform, world_direction):
    return _rigid(parent_transform)[:3, :3].T @ _unit(world_direction, "世界方向")


def parent_to_world_direction(parent_transform, local_direction):
    return _rigid(parent_transform)[:3, :3] @ _unit(local_direction, "局部方向")


@dataclass(frozen=True)
class RayHit:
    point: np.ndarray
    normal: np.ndarray
    triangle_index: int
    distance: float
    barycentric: np.ndarray


def ray_mesh_hit(vertices, faces, ray_origin, ray_direction, *,
                 max_distance=None, backface_culling=False):
    """Nearest nonnegative Möller–Trumbore hit, without trimesh/rtree.

    Vertices and the ray share one frame. The ray direction is normalized, so
    distance is in metres. Normals retain triangle winding; double-sided hits
    do not silently flip normals toward the viewer. Degenerate triangles are
    ignored. Equal-distance edge hits choose the first triangle in mesh order.
    """
    origin, direction = _point(ray_origin), _unit(ray_direction, "射线方向")
    limit = math.inf if max_distance is None else _scalar(max_distance, "射线距离", True)
    try:
        points = np.asarray(vertices, dtype=float)
        indices = np.asarray(faces)
    except (TypeError, ValueError) as exc:
        raise ValueError("网格必须提供 N×3 顶点及 M×3 整数三角形索引") from exc
    if (points.ndim != 2 or points.shape[1:] != (3,) or not np.all(np.isfinite(points))
            or indices.ndim != 2 or indices.shape[1:] != (3,)
            or not np.issubdtype(indices.dtype, np.integer)):
        raise ValueError("网格必须提供 N×3 有限顶点及 M×3 整数三角形索引")
    if indices.size == 0:
        return None
    if indices.min() < 0 or indices.max() >= len(points):
        raise ValueError("三角形索引超出顶点范围")
    triangles = points[indices]
    edge1 = triangles[:, 1] - triangles[:, 0]
    edge2 = triangles[:, 2] - triangles[:, 0]
    cross_direction = np.cross(direction, edge2)
    determinant = np.einsum("ij,ij->i", edge1, cross_direction)
    scale = np.linalg.norm(edge1, axis=1) * np.linalg.norm(edge2, axis=1)
    threshold = 1e-12 * scale
    valid = determinant > threshold if backface_culling else np.abs(determinant) > threshold
    valid &= np.isfinite(scale) & (scale > 0)
    candidate = np.flatnonzero(valid)
    if candidate.size == 0:
        return None
    inverse = 1.0 / determinant[candidate]
    offset = origin - triangles[candidate, 0]
    u = np.einsum("ij,ij->i", offset, cross_direction[candidate]) * inverse
    cross_offset = np.cross(offset, edge1[candidate])
    v = np.einsum("j,ij->i", direction, cross_offset) * inverse
    distance = np.einsum("ij,ij->i", edge2[candidate], cross_offset) * inverse
    valid = ((u >= -1e-10) & (v >= -1e-10) & (u + v <= 1 + 1e-10)
             & (distance >= 0) & (distance <= limit) & np.isfinite(distance))
    hits = np.flatnonzero(valid)
    if hits.size == 0:
        return None
    nearest = hits[np.argmin(distance[hits])]
    triangle_index = int(candidate[nearest])
    barycentric = np.array([1-u[nearest]-v[nearest], u[nearest], v[nearest]])
    point = barycentric @ triangles[triangle_index]
    normal = _unit(np.cross(edge1[triangle_index], edge2[triangle_index]), "三角面法向")
    return RayHit(point.copy(), normal, triangle_index, float(distance[nearest]), barycentric)


def _source(operation, **features):
    result = {"operation": operation}
    for label, feature in features.items():
        if isinstance(feature, dict) and isinstance(feature.get("id"), str):
            result[f"{label}_feature_id"] = feature["id"]
    return result


def point_feature(point):
    """Return geometry only; the UI assigns the stable feature id and name."""
    return {"kind": "point", "point_m": _point(point).tolist()}


def normalize_line(line):
    if not isinstance(line, dict) or line.get("kind", "line") != "line":
        raise ValueError("直线必须包含 point_m 和 direction")
    result = _json_snapshot(line)
    result.update(kind="line", point_m=_point(line, "直线锚点").tolist(),
                  direction=_unit(line.get("direction"), "直线方向").tolist())
    return result


def line_from_points(point1, point2):
    p, q = _point(point1), _point(point2)
    delta = q-p
    if np.linalg.norm(delta) <= _LENGTH_EPS:
        raise ValueError("两点重合或过近，无法定义直线")
    return {"kind": "line", "point_m": p.tolist(), "direction": _unit(delta, "直线方向").tolist(),
            "source": _source("line_from_points", point1=point1, point2=point2)}


def circle_from_points(point1, point2, point3):
    """Circumcircle axis: point_m is its centre; radius_m is also returned.

    The normal follows the order (point2-point1) × (point3-point1). This is an
    explicit three-point construction, not a fitted cylinder/calibrated axis.
    """
    p, q, r = _point(point1), _point(point2), _point(point3)
    u, v = q-p, r-p
    lengths = [np.linalg.norm(u), np.linalg.norm(v), np.linalg.norm(r-q)]
    if not np.all(np.isfinite(lengths)) or min(lengths) <= _LENGTH_EPS:
        raise ValueError("三点存在重合点或过近点，无法构造圆")
    x_axis, v_unit = u/lengths[0], v/lengths[1]
    normal = np.cross(x_axis, v_unit)
    if np.linalg.norm(normal) <= _ANGLE_EPS:
        raise ValueError("三点共线或近乎共线，无法构造稳定的圆")
    normal = _unit(normal, "圆法向")
    y_axis = np.cross(normal, x_axis)
    x, y = np.dot(v, x_axis), np.dot(v, y_axis)
    local_x = lengths[0]/2
    local_y = (lengths[1]**2 - lengths[0]*x)/(2*y)
    centre = _vector(p + local_x*x_axis + local_y*y_axis, "圆心")
    radius = _scalar(np.linalg.norm(centre-p), "圆半径")
    return {"kind": "line", "point_m": centre.tolist(), "direction": normal.tolist(),
            "radius_m": radius,
            "source": _source("circle_from_points", point1=point1, point2=point2, point3=point3)}


def line_intersection(line1, line2, tolerance_m=1e-6):
    """Return a unique intersection within tolerance; reject skew/parallel lines."""
    tolerance = _scalar(tolerance_m, "交线容差")
    first, second = normalize_line(line1), normalize_line(line2)
    p, q = np.asarray(first["point_m"]), np.asarray(second["point_m"])
    u, v = np.asarray(first["direction"]), np.asarray(second["direction"])
    difference = _vector(q-p, "直线相对位置")
    sine = float(np.linalg.norm(np.cross(u, v)))
    if sine <= _ANGLE_EPS:
        distance = float(np.linalg.norm(np.cross(difference, u)))
        label = "重合" if sine <= 1e-12 and distance <= tolerance else "平行或近乎平行"
        raise ValueError(f"两条直线{label}，没有唯一稳定交点")
    parameters = np.linalg.lstsq(np.column_stack((u, -v)), difference, rcond=None)[0]
    closest1, closest2 = p + parameters[0]*u, q + parameters[1]*v
    distance = float(np.linalg.norm(closest2-closest1))
    if not math.isfinite(distance) or distance > tolerance:
        raise ValueError(f"异面直线没有交点：最近距离 {distance:.9g} m，大于容差 {tolerance:.9g} m")
    result = point_feature(closest1/2 + closest2/2)
    result["source"] = _source("line_intersection", line1=line1, line2=line2)
    result["source"].update(distance_m=distance, tolerance_m=tolerance)
    return result


def frame_from_features(origin_point, z_line, x_line, reverse_z=False, reverse_x=False):
    """Keep the signed Z direction and orthogonally project the signed X hint."""
    if not isinstance(reverse_z, (bool, np.bool_)) or not isinstance(reverse_x, (bool, np.bool_)):
        raise ValueError("反向选项必须是布尔值")
    z = np.asarray(normalize_line(z_line)["direction"]) * (-1 if reverse_z else 1)
    x_hint = np.asarray(normalize_line(x_line)["direction"]) * (-1 if reverse_x else 1)
    x = x_hint - np.dot(x_hint, z)*z
    if np.linalg.norm(x) <= _ANGLE_EPS:
        raise ValueError("X 参考方向与 Z 平行或近乎平行，无法建立坐标系")
    x = _unit(x, "X 方向")
    y = _unit(np.cross(z, x), "Y 方向")
    x = _unit(np.cross(y, z), "X 方向")
    rotation = np.column_stack((x, y, z))
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Gimbal lock detected.*", category=UserWarning)
        rpy = Rotation.from_matrix(rotation).as_euler("xyz", degrees=True)
    source = _source("frame_from_features", origin=origin_point, z=z_line, x=x_line)
    source.update(reverse_z=bool(reverse_z), reverse_x=bool(reverse_x))
    return {"kind": "frame", "point_m": _point(origin_point).tolist(),
            "rpy_deg": rpy.tolist(), "source": source}


def feature_axis(frame, axis_name):
    if not isinstance(frame, dict) or frame.get("kind") != "frame":
        raise ValueError("需要坐标系特征")
    if not isinstance(axis_name, str) or not re.fullmatch(r"[+-]?[XYZ]", axis_name.upper()):
        raise ValueError("轴名称必须为 X/Y/Z 或带正负号的轴名")
    axis_name = axis_name.upper()
    sign = -1 if axis_name.startswith("-") else 1
    rotation = Rotation.from_euler("xyz", _vector(frame.get("rpy_deg"), "rpy_deg"), degrees=True).as_matrix()
    return {"kind": "line", "point_m": _point(frame).tolist(),
            "direction": (sign*rotation[:, "XYZ".index(axis_name[-1])]).tolist(),
            "source": dict(_source("frame_axis", frame=frame), axis=axis_name)}


def _json_snapshot(value):
    """Make an independent, finite JSON-compatible snapshot of metadata too."""
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)) and math.isfinite(float(value)):
        return float(value)
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_json_snapshot(item) for item in value]
    if isinstance(value, dict) and all(isinstance(key, str) for key in value):
        return {key: _json_snapshot(item) for key, item in value.items()}
    raise ValueError("几何特征及 TCP 元数据必须为有限数值和可保存的 JSON 数据")


def validate_features(features):
    """Return normalized snapshots; ids are unique and Chinese names are valid.

    Geometry has no dynamic source dependency. Every feature in this list uses
    the enclosing tool setup's parent-link frame, including imported snapshots.
    """
    if not isinstance(features, list):
        raise ValueError("features 必须为列表")
    result, seen = [], set()
    for feature in features:
        if not isinstance(feature, dict):
            raise ValueError("每个几何特征必须为对象")
        item = _json_snapshot(feature)
        feature_id = item.get("id")
        if not isinstance(feature_id, str) or not _ID.fullmatch(feature_id):
            raise ValueError("feature.id 必须是稳定的字母/数字/下划线/连字符标识符")
        if feature_id in seen:
            raise ValueError(f"几何特征 ID 重复：{feature_id}")
        seen.add(feature_id)
        if not isinstance(item.get("name"), str) or not item["name"].strip():
            raise ValueError(f"特征 {feature_id} 的名称不能为空")
        item["point_m"] = _point(item).tolist()
        kind = item.get("kind")
        if kind == "line":
            item = normalize_line(item)
            if "radius_m" in item:
                item["radius_m"] = _scalar(item["radius_m"], "圆半径")
        elif kind == "frame":
            item["rpy_deg"] = _vector(item.get("rpy_deg"), "rpy_deg").tolist()
            Rotation.from_euler("xyz", item["rpy_deg"], degrees=True)
        elif kind != "point":
            raise ValueError("feature.kind 必须为 point、line 或 frame")
        if "source" in item and not isinstance(item["source"], dict):
            raise ValueError("feature.source 必须为字典")
        result.append(item)
    return result


def validate_tcp(spec, model=None, *, allowed_links=None):
    """Validate/normalize TCP data without modifying it or the model.

    Optional link lookup checks existence only. The workcell model is responsible
    for checking that the parent follows the arm and is rigidly fixed to the tool.
    """
    if not isinstance(spec, dict):
        raise ValueError("TCP 必须是包含 parent_link、xyz_m、rpy_deg 的对象")
    result = _json_snapshot(spec)
    parent = result.get("parent_link")
    if not isinstance(parent, str) or not parent.strip():
        raise ValueError("TCP parent_link 不能为空")
    result["xyz_m"] = _vector(result.get("xyz_m"), "TCP xyz_m").tolist()
    result["rpy_deg"] = _vector(result.get("rpy_deg"), "TCP rpy_deg").tolist()
    Rotation.from_euler("xyz", result["rpy_deg"], degrees=True)
    if model is not None:
        owner = getattr(model, "urdf", model)
        links = getattr(owner, "link_map", owner)
        if isinstance(links, str) or not isinstance(links, (dict, list, tuple, set, frozenset)):
            raise ValueError("model 必须提供 urdf.link_map 或有效连杆集合")
        if parent not in links:
            raise ValueError(f"TCP 父连杆不存在：{parent}")
    if allowed_links is not None:
        if isinstance(allowed_links, str) or parent not in allowed_links:
            raise ValueError(f"TCP 父连杆不在允许列表中：{parent}")
    if "source" in result and not isinstance(result["source"], dict):
        raise ValueError("TCP source 必须为字典")
    return result


def tcp_transform(spec):
    """Return T_parent_tcp; world TCP is T_world_parent(q) @ this matrix."""
    data = validate_tcp(spec)
    result = np.eye(4)
    result[:3, :3] = Rotation.from_euler("xyz", data["rpy_deg"], degrees=True).as_matrix()
    result[:3, 3] = data["xyz_m"]
    return result
