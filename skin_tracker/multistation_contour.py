"""Match ordered contour runs to CAD edges and locate process and optional boundaries."""
from dataclasses import dataclass, replace
from bisect import bisect_right

import numpy as np
from scipy.spatial import cKDTree

from .multistation_toolpath import matches_feed_reference


@dataclass(frozen=True)
class ContourPolicy:
    point_count: int  # one complete lap including its repeated seam
    line_ranges: tuple  # inclusive, zero-based intervals of usable interior samples
    same_mode_at_ends: bool
    source: str = "unknown"
    line_count: int = 0
    arc_count: int = 0
    other_count: int = 0
    operations: tuple = ()  # (original start index, outgoing CAD kind), cyclically ordered
    feed_reference: bool = False

    @property
    def mandatory_seams(self):
        return tuple(i for i, _ in self.operations if i > 0)

    def kind_at(self, index):
        if not self.operations:
            return "unknown"
        index = index % (self.point_count - 1)
        i = bisect_right(self.operations, (index, "\uffff")) - 1
        return self.operations[i][1]

    @property
    def summary(self):
        if self.source == "unknown":
            return "缺少可核实的 CAD 边类型，整圈按单段连续切削规划。"
        total = sum(b - a + 1 for a, b in self.line_ranges)
        return (f"CAD 直线 {self.line_count} 条、圆弧 {self.arc_count} 条、其他曲线 {self.other_count} 条。"
                f"直线内部可选 {total} 个附加切分点。")

    def boundaries(self, arc, max_intervals):
        if len(arc) != self.point_count:
            raise ValueError("CAD 切缝索引与闭合轨迹点数不匹配")
        # Give each straight run a midpoint first, then allocate the remaining
        # resolution by its unrepresented length. Ranges are indexed by the
        # ORIGINAL path samples and arc is measured in the scaled world frame.
        ranges = self.line_ranges
        allocation = np.zeros(len(ranges), dtype=int)
        capacity = np.array([b-a+1 for a,b in ranges], dtype=int)
        lengths = np.array([(arc[b+1]+arc[b]-arc[a]-arc[a-1])/2 for a,b in ranges])
        for _ in range(min(max_intervals-1, int(sum(capacity)))):
            free = allocation < capacity
            virgin = free & (allocation == 0)
            choose = virgin if virgin.any() else free
            i = int(np.argmax(np.where(choose, lengths / (allocation+1), -1.)))
            allocation[i] += 1
        cuts = [0]
        for (a,b), n in zip(ranges, allocation):
            if n == 0:
                continue
            # Pick distinct real points even for non-uniformly sampled paths.
            targets = np.linspace((arc[a-1]+arc[a])/2, (arc[b]+arc[b+1])/2, n+2)[1:-1]
            lo = a
            for j, target in enumerate(targets):
                hi = b - (n-1-j)
                upper = int(np.clip(np.searchsorted(arc, target), lo, hi))
                nearest = upper-1 if upper > lo and target-arc[upper-1] <= arc[upper]-target else upper
                cuts.append(nearest)
                lo = nearest+1
        return np.array([*cuts, len(arc)-1], dtype=int)


def _straight_interiors(operations, size):
    """Straight interior indices, excluding the displayed lap seam and CAD vertices."""
    ranges = []
    for j, (start, kind) in enumerate(operations):
        if kind != "line":
            continue
        end = operations[(j + 1) % len(operations)][0]
        spans = [(start + 1, end - 1)] if end > start else [(1, end - 1), (start + 1, size - 1)]
        ranges.extend((a, b) for a, b in spans if a <= b)
    return tuple(sorted(ranges))


def rebase_operations(frames, arc, seams):
    """Start an independent-operation lap at a CAD junction, preserving source point labels."""
    if len(frames) != len(arc) or len(arc) != seams.point_count:
        raise ValueError("CAD 工序索引与闭合轨迹点数不匹配")
    source_ids = np.arange(len(arc))
    if not seams.operations or not seams.operations[0][0]:
        return frames, arc, seams, source_ids
    size = len(arc) - 1
    offset = seams.operations[0][0]
    source_ids = (source_ids + offset) % size
    operations = tuple((i - offset, kind) for i, kind in seams.operations)
    rotated = replace(seams, operations=operations, same_mode_at_ends=False,
                      line_ranges=_straight_interiors(operations, size))
    steps = np.roll(np.diff(arc), -offset)
    return frames[source_ids], np.r_[0., np.cumsum(steps)], rotated, source_ids


def _follows_polyline(run, edge):
    """Check the source geometry retained by CAD sampling, including curved chords."""
    deltas = np.diff(edge, axis=0)
    keep = np.r_[True, np.linalg.norm(deltas, axis=1) > 1e-12]
    edge = edge[keep]
    if len(edge) < 2:
        return False
    lengths = np.linalg.norm(np.diff(edge, axis=0), axis=1)
    cad_s = np.r_[0., np.cumsum(lengths)]
    path_s = np.r_[0., np.cumsum(np.linalg.norm(np.diff(run, axis=0), axis=1))]
    tol = max(1.e-8, cad_s[-1] * 1.e-9)
    if abs(cad_s[-1] - path_s[-1]) > tol:
        return False
    segment = np.searchsorted(cad_s[1:], path_s).clip(max=len(lengths) - 1)
    fraction = (path_s - cad_s[segment]) / lengths[segment]
    projected = edge[segment] + fraction[:, None] * np.diff(edge, axis=0)[segment]
    return bool(np.all(np.linalg.norm(run - projected, axis=1) <= tol))


def _match_operations(points, curves):
    kinds = [edge.get("kind") if edge.get("kind") in ("line", "circle") else "other"
             for edge in curves]
    unique_points = points[:-1]
    tree = cKDTree(unique_points)
    if len(curves) == 1:
        edge = curves[0]
        poly = np.asarray(edge["points_m"], dtype=float)
        if np.linalg.norm(poly[-1] - poly[0]) > 1.e-8:
            if not edge.get("closed"):
                return ()
            poly = np.vstack((poly, poly[0]))
        distance, start = tree.query(poly[0])
        if distance > 1.e-8:
            return ()
        run = np.concatenate((unique_points[start:], points[:start + 1]))
        return ((0, kinds[0]),) if (_follows_polyline(run, poly)
                                     or _follows_polyline(run, poly[::-1])) else ()
    candidates = {}
    junctions = set()
    for edge, kind in zip(curves, kinds):
        poly = np.asarray(edge["points_m"], dtype=float)
        distances, endpoints = tree.query(poly[[0, -1]])
        if np.max(distances) > 1.e-8 or endpoints[0] == endpoints[1]:
            return ()
        a, b = map(int, endpoints)
        junctions.update((a, b))
        candidates.setdefault((a, b), []).append((kind, poly))
        candidates.setdefault((b, a), []).append((kind, poly[::-1]))
    starts = sorted(junctions)
    if len(starts) != len(curves):
        return ()
    operations = []
    for a, b in zip(starts, starts[1:] + starts[:1]):
        run = points[a:b + 1] if b > a else np.concatenate((unique_points[a:], points[:b + 1]))
        matched = [kind for kind, poly in candidates.get((a, b), ()) if _follows_polyline(run, poly)]
        if len(matched) != 1:
            return ()
        operations.append((a, matched[0]))
    return tuple(operations)


def classify_contour(path, topology):
    """Identify CAD operations along the closed path and their editable split sites.

    Resampling creates multiple collinear points even on individual chords of
    a tessellated circle. Each run must follow its source CAD polyline before
    the geometry type is used for planning.
    """
    points = np.asarray(path["points_m"], dtype=float)
    if points.ndim != 2 or points.shape[1:] != (3,) or len(points) < 3:
        raise ValueError("闭合轨迹至少需要三个三维点")
    if np.linalg.norm(points[-1] - points[0]) > 1e-9:
        points = np.vstack((points, points[0]))
    unknown = ContourPolicy(len(points), (), True)
    if (not topology or not path.get("mesh_sha256") or
            path["mesh_sha256"] != topology.get("source", {}).get("mesh_sha256")):
        return unknown
    boundary = path.get("source_boundary")
    edges = {e["id"]:e for e in topology["edges"]}
    if boundary in edges:
        ids = [boundary]
    else:
        face = next((f for f in topology["faces"] if f["id"] == boundary), None)
        ids = (face.get("outer_wire") or {}).get("edge_ids", []) if face else []
    if not ids or any(identifier not in edges for identifier in ids):
        return unknown
    # Work in source coordinates so rail/world transforms, anisotropic skin
    # scaling, reversed traversal and old path sampling densities do not affect
    # which analytic feature contains a point.
    curves = [edges[i] for i in ids]
    operations = _match_operations(points, curves)
    if not operations:
        return unknown
    kinds = [kind for _, kind in operations]
    lines, arcs = kinds.count("line"), kinds.count("circle")
    wrapped_curve = (operations[0][0] != 0 or len(operations) == 1) and kinds[-1] != "line"
    return ContourPolicy(len(points), _straight_interiors(operations, len(points) - 1),
                         wrapped_curve, "cad", lines, arcs, len(kinds) - lines - arcs,
                         operations, matches_feed_reference(path))
