"""Finite laser-segment occlusion against actual, rigidly placed meshes.

All lengths are metres. Endpoint margins trim only those lengths of the beam;
they never disable an entire object, link, STS or tracker assembly. Open meshes
are checked as double-sided surfaces. Closed meshes also block a segment whose
checked start lies inside their volume, including segments wholly inside them.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math

import numpy as np
import trimesh

from .tool_geometry import ray_mesh_hit

try:
    import rtree as _rtree  # noqa: F401: optional broad-phase acceleration
except (ImportError, OSError):
    _rtree = None


@dataclass(frozen=True)
class Occlusion:
    blocked: bool
    object_id: str | None = None
    label: str | None = None
    point_world: np.ndarray | None = None
    distance_m: float | None = None
    category: str | None = None
    link: str | None = None
    triangle_index: int | None = None
    inside: bool = False


def _field(obj, name, default=None):
    return obj.get(name, default) if isinstance(obj, Mapping) else getattr(obj, name, default)


def _point(value, name):
    try:
        point = np.array(value, dtype=float, copy=True)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} 必须是三个有限坐标") from exc
    if point.shape != (3,) or not np.isfinite(point).all():
        raise ValueError(f"{name} 必须是三个有限坐标")
    return point


def _margin(value, name):
    if isinstance(value, (str, bool, np.bool_)):
        raise ValueError(f"{name} 必须为非负有限长度")
    try:
        value = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} 必须为非负有限长度") from exc
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} 必须为非负有限长度")
    return value


def _rigid(value):
    try:
        transform = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("遮挡物 transform 必须为有限 4×4 刚体变换") from exc
    if transform.shape != (4, 4) or not np.isfinite(transform).all():
        raise ValueError("遮挡物 transform 必须为有限 4×4 刚体变换")
    rotation = transform[:3, :3]
    if (not np.allclose(transform[3], [0, 0, 0, 1], atol=1e-10, rtol=0)
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-8, rtol=0)
            or not np.isclose(np.linalg.det(rotation), 1., atol=1e-8, rtol=0)):
        raise ValueError("遮挡物 transform 必须为右手刚体变换；缩放应预先应用于网格")
    return transform


def _validate_mesh(mesh):
    if not isinstance(mesh, trimesh.Trimesh):
        raise ValueError("遮挡物 mesh 必须是 trimesh.Trimesh")
    # Trimesh invalidates its cache when vertices/faces change. Validation and
    # welded-solid preparation therefore remain correct after an asset edit.
    key = "skin_tracker_visibility_valid_v1"
    if key in mesh._cache:
        return
    vertices, faces = np.asarray(mesh.vertices), np.asarray(mesh.faces)
    if (vertices.ndim != 2 or vertices.shape[1:] != (3,)
            or not np.isfinite(vertices).all() or faces.ndim != 2 or faces.shape[1:] != (3,)
            or not np.issubdtype(faces.dtype, np.integer)):
        raise ValueError("遮挡网格必须具有有限顶点和整数三角形索引")
    if faces.size and (faces.min() < 0 or faces.max() >= len(vertices)):
        raise ValueError("遮挡网格三角形索引超出顶点范围")
    mesh._cache[key] = True


def _intersects_box(origin, direction, length, bounds):
    """Slab test for a finite ray; exact parallel directions need no divide."""
    lower, upper = 0., length
    for axis in range(3):
        if abs(direction[axis]) <= 1e-15:
            if origin[axis] < bounds[0, axis] or origin[axis] > bounds[1, axis]:
                return False
        else:
            a, b = (bounds[:, axis] - origin[axis]) / direction[axis]
            lower = max(lower, min(a, b))
            upper = min(upper, max(a, b))
            if lower > upper:
                return False
    return True


def _surface_hit(mesh, origin, direction, length):
    indices = None
    if _rtree is not None:
        endpoint = origin + direction * length
        # The small expansion is only an acceleration-box tolerance; the exact
        # ray test still enforces the requested finite distance.
        epsilon = max(1e-12, float(np.max(np.abs([origin, endpoint]))) * 1e-13)
        box = np.r_[np.minimum(origin, endpoint) - epsilon,
                    np.maximum(origin, endpoint) + epsilon]
        indices = np.fromiter(mesh.triangles_tree.intersection(box), dtype=np.int64)
        if len(indices) == 0:
            return None, None
        indices.sort()  # deterministic equal-distance triangle selection
    faces = mesh.faces if indices is None else mesh.faces[indices]
    hit = ray_mesh_hit(mesh.vertices, faces, origin, direction, max_distance=length)
    index = None if hit is None else int(hit.triangle_index if indices is None else indices[hit.triangle_index])
    return hit, index


def _closed_mesh(mesh):
    if mesh.is_watertight:
        return mesh
    key = "skin_tracker_visibility_closed_v1"
    if key not in mesh._cache:
        # STL commonly repeats the vertices of every triangle. Welding only a
        # private copy recovers its closed topology without changing visible
        # geometry or the original triangle indices used for ray hits.
        welded = mesh.copy(include_cache=False)
        welded.merge_vertices(digits_vertex=10)
        mesh._cache[key] = welded if welded.is_watertight else False
    value = mesh._cache[key]
    return value if isinstance(value, trimesh.Trimesh) else None


def _contains_without_rtree(mesh, point):
    """Parity fallback for closed meshes; never treats uncertainty as clear."""
    length = float(np.linalg.norm(mesh.bounds[1] - mesh.bounds[0])) * 2.
    epsilon = max(1e-11, length * 1e-12)
    directions = ([.4395064455, .617598629942, .652231566745],
                  [.8137, -.3713, .4471], [-.2917, .9139, .2783])
    for vector in directions:
        direction = np.asarray(vector) / np.linalg.norm(vector)
        parity = []
        for sign in (1., -1.):
            moved, count = 0., 0
            for _ in range(10000):
                hit = ray_mesh_hit(mesh.vertices, mesh.faces, point + sign * direction * moved,
                                   sign * direction, max_distance=max(0., length - moved))
                if hit is None:
                    break
                count += 1
                moved += hit.distance + epsilon
                if moved >= length:
                    break
            else:
                raise ValueError("网格内部判定超过交点数上限")
            parity.append(count % 2)
        if parity[0] == parity[1]:
            return bool(parity[0])
    raise ValueError("光路起点位于网格边界附近，无法稳定判定实体内部")


def _inside(mesh, point):
    if np.any(point <= mesh.bounds[0]) or np.any(point >= mesh.bounds[1]):
        return False
    solid = _closed_mesh(mesh)
    if solid is None:
        return False
    if _rtree is None:
        return _contains_without_rtree(solid, point)
    return bool(solid.ray.contains_points(np.asarray([point]))[0])


def check_occlusion(start_world, end_world, objects, *, start_margin_m=0.,
                    end_margin_m=0., check_inside=True):
    """Return the nearest obstruction on the remaining closed line segment.

    Objects may be dataclasses or mappings with id, label, mesh, transform,
    category and link. ``transform`` maps mesh-local metres to world metres;
    only right-handed rigid transforms are accepted. Distance is always from
    the original emitter, including the trimmed start margin. Hits exactly at
    the trimmed boundaries are included. An inside-volume hit is reported at
    the checked start with inside=True and triangle_index=None.

    Zero length, non-finite input, invalid objects or margins covering the
    entire segment raise ValueError, so callers cannot label an invalid beam
    as visible. No object is excluded based on its name, category or link.
    Mesh caches are populated lazily; vertices/faces and transforms are not
    modified. Rtree is optional: its absence selects exact full-triangle tests.
    """
    start, end = _point(start_world, "发射光心"), _point(end_world, "接收光心")
    start_margin = _margin(start_margin_m, "发射端排除长度")
    end_margin = _margin(end_margin_m, "接收端排除长度")
    if not isinstance(check_inside, (bool, np.bool_)):
        raise ValueError("check_inside 必须为布尔值")
    delta = end - start
    length = float(np.linalg.norm(delta))
    if not np.isfinite(length) or length <= 1e-12:
        raise ValueError("光路两端必须具有非零有限距离")
    checked_length = length - start_margin - end_margin
    if checked_length <= 1e-12:
        raise ValueError("端点排除长度覆盖了整条光路，不能判定通视")
    direction = delta / length
    checked_start = start + direction * start_margin
    nearest = Occlusion(False)
    try:
        iterator = iter(objects)
    except TypeError as exc:
        raise ValueError("遮挡物必须是可迭代的对象集合") from exc
    for obj in iterator:
        object_id = _field(obj, "id")
        if not isinstance(object_id, str) or not object_id:
            raise ValueError("遮挡物必须提供非空字符串 id")
        mesh, transform = _field(obj, "mesh"), _rigid(_field(obj, "transform"))
        _validate_mesh(mesh)
        if len(mesh.faces) == 0:
            continue
        rotation = transform[:3, :3]
        local_start = rotation.T @ (checked_start - transform[:3, 3])
        local_direction = rotation.T @ direction
        limit = checked_length if nearest.distance_m is None else min(
            checked_length, max(0., nearest.distance_m - start_margin))
        if not _intersects_box(local_start, local_direction, limit, mesh.bounds):
            continue
        hit, triangle_index = _surface_hit(mesh, local_start, local_direction, limit)
        inside = bool(check_inside and (hit is None or hit.distance > 1e-10)
                      and _inside(mesh, local_start))
        if inside:
            distance, point, triangle_index = start_margin, checked_start.copy(), None
        elif hit is not None:
            distance = start_margin + hit.distance
            point = rotation @ hit.point + transform[:3, 3]
        else:
            continue
        # Object order resolves exact ties; object identity remains stable.
        if nearest.distance_m is None or distance < nearest.distance_m:
            nearest = Occlusion(True, object_id, str(_field(obj, "label", object_id)),
                np.asarray(point).copy(), float(distance), _field(obj, "category"),
                _field(obj, "link"), triangle_index, inside)
    return nearest
