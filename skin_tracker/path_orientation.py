"""Apply a non-accumulating orientation edit to a path stored in source CAD."""
from collections.abc import Mapping
from copy import deepcopy
from numbers import Real

import numpy as np

from .path_pose import _from_rpy, path_poses


_FIELDS = ("definition", "normals_m", "rotations", "rpy_deg", "normal_reference_face")


def _angles(original, mode, rpy_deg):
    definition = original.get("definition", "position")
    if definition not in ("position", "normal", "pose"):
        raise ValueError("原始轨迹点定义无效")
    if mode not in ("fixed", "local", "world"):
        raise ValueError("轨迹姿态调整方式必须是 fixed、local 或 world")
    if definition == "position" and mode != "fixed":
        raise ValueError("原始轨迹只有位置，请使用固定世界姿态")
    values = np.asarray(rpy_deg, dtype=object)
    if values.shape != (3,) or any(isinstance(v, bool) or not isinstance(v, Real) for v in values):
        raise ValueError("轨迹姿态调整需要三个有限欧拉角")
    try:
        angles = values.astype(float)
    except OverflowError as exc:
        raise ValueError("轨迹姿态调整需要三个有限欧拉角") from exc
    if not np.isfinite(angles).all():
        raise ValueError("轨迹姿态调整需要三个有限欧拉角")
    if np.any(np.abs(angles) > 360.):
        raise ValueError("Rx、Ry、Rz 必须在 −360° 到 360° 之间")
    return angles.tolist()


def _read(path):
    """Read the edit header without scanning the original point arrays."""
    if not isinstance(path, Mapping):
        raise ValueError("轨迹必须是对象")
    if "orientation_edit" not in path:
        original = {key: value for key, value in path.items() if key in _FIELDS}
        mode = "fixed" if original.get("definition", "position") == "position" else "local"
        return original, mode, [0., 0., 0.]
    edit = path["orientation_edit"]
    if (not isinstance(edit, dict) or set(edit) != {"original", "mode", "rpy_deg"}
            or path.get("definition") != "pose"):
        raise ValueError("轨迹姿态调整记录 orientation_edit 无效")
    original = edit["original"]
    if not isinstance(original, dict) or not set(original) <= set(_FIELDS):
        raise ValueError("轨迹姿态调整的原始定义 original 无效")
    face = original.get("normal_reference_face")
    if "normal_reference_face" in original and (not isinstance(face, str) or not face.strip()):
        raise ValueError("原始轨迹的法向参考面无效")
    return original, edit["mode"], _angles(original, edit["mode"], edit["rpy_deg"])


def orientation_args(path):
    """Return the saved edit mode and three degree values, or initial control values."""
    _, mode, angles = _read(path)
    return mode, angles


def _world_frames(path, original, world, mode, angles, indices=None):
    definition = original.get("definition", "position") if mode != "fixed" else "position"
    source = dict(original, points_m=path.get("points_m"),
                  coordinate_frame=path.get("coordinate_frame", "source_cad"))
    for key in ("normals_m", "rotations", "rpy_deg"):
        if source.get(key) is None:
            source.pop(key, None)
    if indices is not None:
        # Normal frames use parallel transport and need the preceding normals.
        # Full poses are independent. A singleton is doubled for path_poses.
        if definition == "normal" and path.get("closed"):
            indices = np.where(indices == len(path["points_m"]) - 1, 0, indices)
        fields = ["points_m"]
        if definition == "normal" and "normals_m" in source:
            fields.append("normals_m")
        elif definition in ("normal", "pose"):
            fields.append("rotations" if "rotations" in source else "rpy_deg")
        for key in fields:
            if key not in source or len(source[key]) != len(path["points_m"]):
                raise ValueError("轨迹姿态必须与路径点一一对应")
            if definition == "normal":
                source[key] = source[key][:max(2, int(indices.max()) + 1)]
            else:
                selected = indices if len(indices) > 1 else [indices[0], indices[0]]
                source[key] = [source[key][int(i)] for i in selected]
    rotation = _from_rpy([angles], 1)[0]
    _, frames = path_poses(source, world, mode=definition, fixed_rotation=rotation if mode == "fixed" else None)
    if definition == "normal" and path.get("closed") and indices is None:
        # The repeated endpoint represents the same CAD vertex. Transport
        # around a closed sequence of normals may introduce residual roll.
        frames[-1] = frames[0]
    if indices is not None:
        frames = frames[indices] if definition == "normal" else frames[:len(indices)]
    if mode == "local":
        return frames @ rotation
    if mode == "world":
        return rotation @ frames
    return frames


def preview_rotation(path, world, index, mode, rpy_deg):
    """World rotations for a zero-based integer index or a vector of indices."""
    original, _, _ = _read(path)
    angles = _angles(original, mode, rpy_deg)
    ids = np.asarray(index)
    count = len(path.get("points_m", ()))
    if (count < 2 or ids.ndim > 1 or ids.dtype.kind not in "iu" or not ids.size
            or np.any(ids < 0) or np.any(ids >= count)):
        raise ValueError("轨迹预览点号无效或超出范围")
    frames = _world_frames(path, original, world, mode, angles, ids.reshape(-1))
    return frames[0] if ids.ndim == 0 else frames


def _source_frames(frames, world):
    """Invert the normal and tangent mappings used by path_poses, including scale."""
    linear = np.asarray(world, dtype=float)[:3, :3]
    normal = frames[:, :, 2] @ linear
    tangent = frames[:, :, 0] @ np.linalg.inv(linear).T
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    tangent -= (tangent * normal).sum(axis=1, keepdims=True) * normal
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    if not np.isfinite(normal).all() or not np.isfinite(tangent).all():
        raise ValueError("模型缩放无法转换轨迹姿态")
    return np.stack((tangent, np.cross(normal, tangent), normal), axis=2)


def _unchanged(path):
    return {k: v for k, v in path.items() if k not in _FIELDS and k != "orientation_edit"}


def adjusted_path(path, world, mode, rpy_deg):
    """Return a full pose path. Every adjustment uses the first unedited definition."""
    original, _, _ = _read(path)
    angles = _angles(original, mode, rpy_deg)
    source = _source_frames(_world_frames(path, original, world, mode, angles), world)
    edit = dict(mode=mode, rpy_deg=angles, original=original)
    result = deepcopy(dict(_unchanged(path), orientation_edit=edit))
    result.update(definition="pose", rotations=source.tolist(), normals_m=source[:, :, 2].tolist())
    return result


def restore_path(path):
    """Return a detached path with its exact pre-edit orientation fields."""
    original, _, _ = _read(path)
    if "orientation_edit" not in path:
        return deepcopy(dict(path))
    return deepcopy({**_unchanged(path), **original})
