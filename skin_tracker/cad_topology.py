"""Read CAD topology and query finite boundaries without an OCCT dependency."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


def _points(value, minimum=2):
    points = np.asarray(value, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < minimum or not np.isfinite(points).all():
        raise ValueError(f"points_m 必须包含至少 {minimum} 个有限 XYZ 点")
    return points


def _query(value):
    point = np.asarray(value, dtype=float)
    if point.shape != (3,) or not np.isfinite(point).all():
        raise ValueError("query_m 必须包含三个有限数值")
    return point


def _closed(points, closed):
    if closed and not np.allclose(points[0], points[-1], atol=1e-12, rtol=0):
        return np.vstack((points, points[0]))
    if closed:
        points = points.copy()
        points[-1] = points[0]
    return points


def _digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def load_topology(path, verify_sources=False):
    """Load metre CAD coordinates; optionally verify both source STEP and mesh.

    Mesh and picker paths are relative to this JSON; the original STEP path can
    be absolute. Ordinary runtime loading does not require that STEP to exist.
    """
    path = Path(path).resolve()
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema_version") != 1 or data.get("coordinate_unit") != "m":
        raise ValueError("不支持的 CAD 拓扑格式或单位")
    edges, faces = data.get("edges"), data.get("faces")
    if not isinstance(edges, list) or not isinstance(faces, list) or not faces:
        raise ValueError("CAD 拓扑必须包含 edges 和非空 faces 列表")
    edge_ids = [edge["id"] for edge in edges]
    face_ids = [face["id"] for face in faces]
    if len(set(edge_ids)) != len(edges) or len(set(face_ids)) != len(faces):
        raise ValueError("CAD 面或边编号重复")
    known = set(edge_ids)
    for edge in edges:
        _points(edge["points_m"], minimum=1)
    for face in faces:
        bounds = _points(face["bounds_m"])
        if bounds.shape != (2, 3) or np.any(bounds[0] > bounds[1]):
            raise ValueError("CAD 面 bounds_m 无效")
        for wire in [face["outer_wire"], *face.get("inner_wires", [])]:
            points = _points(wire["points_m"], minimum=1)
            if not wire.get("closed") or not np.allclose(points[0], points[-1], atol=1e-8, rtol=0):
                raise ValueError("CAD 面轮廓必须闭合")
            if not set(wire["edge_ids"]) <= known:
                raise ValueError("CAD 轮廓引用了不存在的边")
            if len(wire["edge_ids"]) != len(wire["edge_reversed"]):
                raise ValueError("CAD 轮廓边方向数量不匹配")
    if verify_sources:
        for prefix in ("step", "mesh"):
            source = Path(data["source"][prefix + "_path"])
            source = source if source.is_absolute() else path.parent / source
            if not source.is_file() or _digest(source) != data["source"][prefix + "_sha256"]:
                raise ValueError(f"CAD 拓扑的 {prefix} 源文件缺失或 hash 不一致")
    return data


def load_picker_mesh(topology_path, topology=None):
    """Read validated finite face triangles; face_indices index JSON faces."""
    path = Path(topology_path).resolve()
    topology = load_topology(path) if topology is None else topology
    spec = topology["picker_mesh"]
    source = Path(spec["path"])
    source = source if source.is_absolute() else path.parent / source
    if _digest(source) != spec["sha256"]:
        raise ValueError("CAD 面拾取网格 hash 不一致，请重新导出")
    with np.load(source, allow_pickle=False) as archive:
        vertices = _points(archive["vertices_m"], minimum=3).copy()
        triangles = np.asarray(archive["triangles"])
        indices = np.asarray(archive["face_indices"])
        if (triangles.ndim != 2 or triangles.shape[1] != 3 or len(triangles) == 0
                or not np.issubdtype(triangles.dtype, np.integer)
                or triangles.min() < 0 or triangles.max() >= len(vertices)
                or indices.shape != (len(triangles),) or not np.issubdtype(indices.dtype, np.integer)
                or indices.min() < 0 or indices.max() >= len(topology["faces"])):
            raise ValueError("CAD 面拾取网格索引无效")
        return {"vertices_m": vertices, "triangles": triangles.copy(), "face_indices": indices.copy()}


def resample_polyline(points_m, spacing_m, closed=False, max_points=1_000_000):
    """Sample fixed global arc-length stations and retain every original corner.

    Original vertices are also kept, including already fine curve samples, so
    no corner is cut. Distances along the input polyline are at most spacing;
    intervals adjacent to preserved vertices may be shorter. A closed output
    contains exactly one repeated closing endpoint. No spline is fitted.
    """
    points = _closed(_points(points_m), closed)
    if not np.isscalar(spacing_m) or not np.isfinite(spacing_m) or spacing_m <= 0:
        raise ValueError("spacing_m 必须是正的有限数值")
    lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    keep = np.r_[True, lengths > 1e-12]
    points = points[keep]
    if len(points) < 2:
        raise ValueError("路径长度为零")
    lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    stations = np.r_[0., np.cumsum(lengths)]
    if stations[-1] / spacing_m + len(stations) > max_points:
        raise ValueError("重采样点数过多，请增大步距")
    uniform = np.arange(0, stations[-1], spacing_m)
    # Global spacing can land one ULP from a CAD corner. Snap those stations
    # to the exact original vertex before merging, retaining the corner while
    # avoiding consecutive numerical duplicates rejected by the path editor.
    following = np.clip(np.searchsorted(stations, uniform), 0, len(stations) - 1)
    preceding = np.maximum(following - 1, 0)
    nearest = np.where(np.abs(uniform - stations[preceding]) <= np.abs(uniform - stations[following]),
                       preceding, following)
    close = np.abs(uniform - stations[nearest]) <= 1e-12
    uniform[close] = stations[nearest[close]]
    positions = np.unique(np.r_[uniform, stations])
    indices = np.clip(np.searchsorted(stations, positions, side="right") - 1, 0, len(lengths) - 1)
    fractions = (positions - stations[indices]) / lengths[indices]
    sampled = points[indices] + fractions[:, None] * (points[indices + 1] - points[indices])
    sampled[0], sampled[-1] = points[0], points[-1]
    sampled = sampled[np.r_[True, np.linalg.norm(np.diff(sampled, axis=0), axis=1) > 1e-12]]
    # Preserve the exact endpoint even if a preceding station was numerically
    # indistinguishable from it; closed paths still end exactly at their start.
    if np.linalg.norm(sampled[-1] - points[-1]) <= 1e-12:
        sampled[-1] = points[-1]
    else:
        sampled = np.vstack((sampled, points[-1]))
    return sampled


def nearest_polyline(points_m, query_m, closed=False):
    """Closest point on finite segments, including the optional closing edge."""
    points = _closed(_points(points_m), closed)
    query = _query(query_m)
    delta = np.diff(points, axis=0)
    squared = np.einsum("ij,ij->i", delta, delta)
    t = np.divide(np.einsum("ij,ij->i", query - points[:-1], delta), squared,
                  out=np.zeros(len(delta)), where=squared > 0)
    t = np.clip(t, 0, 1)
    nearest = points[:-1] + t[:, None] * delta
    distance = np.linalg.norm(nearest - query, axis=1)
    index = int(np.argmin(distance))
    lengths = np.sqrt(squared)
    return {"point_m": nearest[index].copy(), "distance_m": float(distance[index]),
            "segment_index": index, "t": float(t[index]),
            "arc_length_m": float(lengths[:index].sum() + t[index] * lengths[index])}


def nearest_face(topology, picker, point_m):
    """Pick the nearest bounded CAD face triangle, including holes and trims.

    Input/output use the original CAD metre frame. Transform a scene hit back
    into that frame first. Analytic plane/cylinder extensions are not picked.
    """
    point = _query(point_m)
    vertices = np.asarray(picker["vertices_m"])
    triangles = vertices[picker["triangles"]]
    a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    ab, ac, ap = b - a, c - a, point - a
    aa = np.einsum("ij,ij->i", ab, ab)
    bb = np.einsum("ij,ij->i", ab, ac)
    cc = np.einsum("ij,ij->i", ac, ac)
    d = np.einsum("ij,ij->i", ab, ap)
    e = np.einsum("ij,ij->i", ac, ap)
    denominator = aa * cc - bb * bb
    valid = denominator > np.maximum(aa * cc * 1e-14, 1e-40)
    u = np.divide(cc * d - bb * e, denominator, out=np.zeros_like(d), where=valid)
    v = np.divide(aa * e - bb * d, denominator, out=np.zeros_like(e), where=valid)
    inside = valid & (u >= 0) & (v >= 0) & (u + v <= 1)
    projected = a + u[:, None] * ab + v[:, None] * ac
    choices = []
    for start, end in ((a, b), (b, c), (c, a)):
        delta = end - start
        squared = np.einsum("ij,ij->i", delta, delta)
        t = np.divide(np.einsum("ij,ij->i", point - start, delta), squared,
                      out=np.zeros_like(squared), where=squared > 0)
        choices.append(start + np.clip(t, 0, 1)[:, None] * delta)
    candidates = np.stack(choices, axis=1)
    distances = np.linalg.norm(candidates - point, axis=2)
    nearest = candidates[np.arange(len(triangles)), np.argmin(distances, axis=1)]
    nearest[inside] = projected[inside]
    distances = np.linalg.norm(nearest - point, axis=1)
    triangle_index = int(np.argmin(distances))
    face_index = int(picker["face_indices"][triangle_index])
    return {"face_id": topology["faces"][face_index]["id"], "face_index": face_index,
            "triangle_index": triangle_index, "point_m": nearest[triangle_index].copy(),
            "distance_m": float(distances[triangle_index])}
