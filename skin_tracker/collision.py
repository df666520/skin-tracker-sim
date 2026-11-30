"""Discrete collision queries on original triangle meshes, without a viewer.

FCL BVHs provide triangle-surface intersection and minimum separation. AABB
overlap is only a broad-phase filter. Closed connected mesh components also
support containment through ray parity; component winding signs combine nested
cavities and overlapping solids. Open components retain surface detection but
have no inferred interior. No convex hull, simplification, or swept-motion
guarantee is used. This is simulation geometry, not a robot safety controller.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from itertools import combinations
from threading import RLock
from time import perf_counter

import numpy as np
import trimesh

try:
    import fcl
except ImportError:
    fcl = None


def _transform(value):
    value = np.asarray(value, dtype=float)
    if (value.shape != (4, 4) or not np.isfinite(value).all()
            or not np.allclose(value[3], [0, 0, 0, 1], atol=1e-10, rtol=0)
            or not np.allclose(value[:3, :3].T @ value[:3, :3], np.eye(3), atol=1e-7, rtol=0)
            or not np.isclose(np.linalg.det(value[:3, :3]), 1, atol=1e-7, rtol=0)):
        raise ValueError("碰撞对象 transform 必须是有限的米制 4×4 刚体变换；缩放需先应用到网格")
    return value.copy()


@dataclass
class CollisionObject:
    id: str
    label: str
    mesh: trimesh.Trimesh
    transform: np.ndarray = field(default_factory=lambda: np.eye(4))
    category: str = "robot"
    link: str | None = None
    enabled: bool = True

    def __post_init__(self):
        if not isinstance(self.id, str) or not self.id.strip():
            raise ValueError("碰撞对象需要非空 id")
        if not isinstance(self.label, str) or not self.label.strip():
            raise ValueError("碰撞对象需要非空 label")
        if not isinstance(self.mesh, trimesh.Trimesh):
            raise ValueError("碰撞对象 mesh 必须是 Trimesh 三角网格")
        vertices, faces = np.asarray(self.mesh.vertices), np.asarray(self.mesh.faces)
        if (vertices.ndim != 2 or vertices.shape[1:] != (3,) or len(vertices) < 3
                or not np.isfinite(vertices).all() or faces.ndim != 2
                or faces.shape[1:] != (3,) or not len(faces)
                or np.any(faces < 0) or np.any(faces >= len(vertices))):
            raise ValueError("碰撞网格必须包含有限顶点及有效三角面")
        if not isinstance(self.enabled, (bool, np.bool_)):
            raise ValueError("碰撞对象 enabled 必须为布尔值")
        self.transform = _transform(self.transform)


@dataclass(frozen=True)
class CollisionContact:
    id_a: str
    id_b: str
    label_a: str
    label_b: str
    kind: str
    distance_m: float
    point_world: tuple[float, float, float] | None = None

    @property
    def pair(self):
        return self.id_a, self.id_b


@dataclass(frozen=True)
class CollisionReport:
    contacts: list[CollisionContact]
    backend: str
    elapsed_s: float
    checked_pairs: int
    broadphase_pairs: int
    warnings: list[str]
    approximate: bool = False

    @property
    def colliding(self):
        """Includes touch contacts within the configured separation margin."""
        return bool(self.contacts)


@dataclass
class _Geometry:
    bvh: object
    corners: np.ndarray
    representatives: np.ndarray
    solids: list[tuple[trimesh.Trimesh, int]]
    open_components: int
    inconsistent_components: int
    nonvolume_components: int


def _prepare(mesh):
    # FCL receives the original triangles and coordinates, with no simplification.
    bvh = fcl.BVHModel()
    bvh.beginModel(len(mesh.vertices), len(mesh.faces))
    bvh.addSubModel(np.asarray(mesh.vertices, dtype=np.float64), np.asarray(mesh.faces, dtype=np.int32))
    bvh.endModel()
    bounds = np.asarray(mesh.bounds)
    corners = np.array([[bounds[x, 0], bounds[y, 1], bounds[z, 2]]
                        for x in (0, 1) for y in (0, 1) for z in (0, 1)])
    # STL can repeat a vertex per triangle. Weld exact duplicates only for the
    # connectivity/volume interpretation; the FCL geometry above stays intact.
    vertices, inverse = np.unique(np.asarray(mesh.vertices), axis=0, return_inverse=True)
    connected = trimesh.Trimesh(vertices=vertices, faces=inverse[np.asarray(mesh.faces)], process=False)
    components = trimesh.graph.connected_components(connected.face_adjacency,
        nodes=np.arange(len(connected.faces)), engine="scipy")
    representatives, solids = [], []
    open_count = inconsistent = nonvolume = 0
    for component in components:
        representatives.append(connected.vertices[connected.faces[component[0]]].mean(axis=0))
        body = connected if len(components) == 1 else connected.submesh([component], append=True, repair=False)
        if not body.is_watertight:
            open_count += 1
            continue
        if not body.is_winding_consistent:
            inconsistent += 1
            # No oriented volume can be inferred for inconsistent winding.
            continue
        # A double-sided planar shell can be closed yet have no volume. Compute
        # signed tetrahedron volume directly instead of requesting a centre of
        # mass (undefined for zero volume) through Trimesh.mass_properties.
        triangles = body.triangles - body.bounds.mean(axis=0)
        volume = np.einsum("ij,ij->i", triangles[:, 0],
            np.cross(triangles[:, 1], triangles[:, 2])).sum() / 6
        scale = float(np.max(body.extents))
        if abs(volume) <= max(scale, 1e-12)**3 * 1e-13:
            nonvolume += 1
            continue
        solids.append((body, -1 if volume < 0 else 1))
    return _Geometry(bvh, corners, np.asarray(representatives), solids,
                     open_count, inconsistent, nonvolume)


def _bbox_distance(a, b):
    separation = np.maximum(0, np.maximum(a[0] - b[1], b[0] - a[1]))
    return float(np.linalg.norm(separation))


def _contained(representatives_world, geometry, world_transform):
    """Return a representative strictly inside the oriented closed components."""
    if not geometry.solids or not len(representatives_world):
        return None
    points = (representatives_world - world_transform[:3, 3]) @ world_transform[:3, :3]
    winding = np.zeros(len(points), dtype=np.int32)
    for solid, sign in geometry.solids:
        # Local bounds eliminate most ray casts for large multi-part CAD models.
        bounds = solid.bounds
        selected = np.flatnonzero(np.all(points >= bounds[0], axis=1) & np.all(points <= bounds[1], axis=1))
        if len(selected):
            winding[selected] += sign * solid.contains(points[selected]).astype(np.int32)
    inside = np.flatnonzero(winding != 0)
    return None if not len(inside) else representatives_world[inside[0]]


class CollisionChecker:
    """Cache original mesh BVHs and check discrete transformed snapshots.

    Update each input object's ``transform``/``enabled`` before ``check()``, or
    pass an id->world-transform mapping for a non-mutating snapshot. Geometry,
    IDs, and membership are fixed for a checker: rebuild after changing meshes.
    Exclusions are unordered id pairs, supplied by the scene inventory. No link
    adjacency, category, or mounting exclusion is silently inferred here.

    ``surface`` means triangle surfaces intersect/touch; ``containment`` means
    a connected surface lies inside a closed oriented solid. Their distance_m
    is zero, not a penetration-depth estimate. ``touch`` means a positive FCL
    separation <= touch_tolerance_m; its point is the nearest-point midpoint.
    The report's checked_pairs counts enabled non-excluded pairs, while
    broadphase_pairs counts those entering actual narrow-phase evaluation.
    """

    backend = "python-fcl BVH + closed-component ray containment"

    def __init__(self, objects, exclude_pairs=(), touch_tolerance_m=0.):
        if fcl is None:
            raise RuntimeError("精确网格碰撞需要 python-fcl；请在当前环境安装 python-fcl==0.7.0.11")
        if (not np.isscalar(touch_tolerance_m) or not np.isfinite(touch_tolerance_m)
                or touch_tolerance_m < 0):
            raise ValueError("touch_tolerance_m 必须是有限非负米值")
        self.objects = list(objects)
        if any(not isinstance(obj, CollisionObject) for obj in self.objects):
            raise ValueError("objects 必须是 CollisionObject 列表")
        self._ids = {obj.id for obj in self.objects}
        if len(self._ids) != len(self.objects):
            raise ValueError("碰撞对象 id 不可重复")
        self.touch_tolerance_m = float(touch_tolerance_m)
        self._lock = RLock()
        self.set_exclusions(exclude_pairs)
        self._geometry, self._fcl = {}, {}
        cache = {}
        for obj in self.objects:
            key = id(obj.mesh)
            if key not in cache:
                cache[key] = _prepare(obj.mesh)
            geometry = cache[key]
            self._geometry[obj.id] = geometry
            self._fcl[obj.id] = fcl.CollisionObject(geometry.bvh)

    def set_exclusions(self, exclude_pairs):
        pairs = set()
        for pair in exclude_pairs:
            if isinstance(pair, str):
                raise ValueError("排除项必须是两个对象 id 的序列")
            pair = tuple(pair)
            if len(pair) != 2 or pair[0] == pair[1] or not set(pair) <= self._ids:
                raise ValueError(f"排除碰撞对象对无效: {pair!r}")
            pairs.add(frozenset(pair))
        with self._lock:
            self.exclude_pairs = frozenset(pairs)

    def check(self, transforms: Mapping | None = None):
        started = perf_counter()
        with self._lock:
            if transforms is not None and (not isinstance(transforms, Mapping) or not set(transforms) <= self._ids):
                raise ValueError("transforms 必须按已有碰撞对象 id 指定变换")
            overrides = {} if transforms is None else transforms
            # Validate the complete snapshot before mutating any cached FCL pose.
            snapshot = {obj.id: _transform(overrides.get(obj.id, obj.transform)) for obj in self.objects}
            active = []
            for obj in self.objects:
                if not isinstance(obj.enabled, (bool, np.bool_)):
                    raise ValueError("碰撞对象 enabled 必须为布尔值")
                if obj.enabled:
                    active.append(obj)
            bounds, representatives, warnings = {}, {}, []
            for obj in active:
                matrix, geometry = snapshot[obj.id], self._geometry[obj.id]
                self._fcl[obj.id].setTransform(fcl.Transform(matrix[:3, :3], matrix[:3, 3]))
                corners = geometry.corners @ matrix[:3, :3].T + matrix[:3, 3]
                bounds[obj.id] = np.array([corners.min(axis=0), corners.max(axis=0)])
                representatives[obj.id] = geometry.representatives @ matrix[:3, :3].T + matrix[:3, 3]
                if geometry.open_components or geometry.inconsistent_components or geometry.nonvolume_components:
                    warnings.append(f"{obj.label}: {geometry.open_components} 个开放分量、"
                        f"{geometry.inconsistent_components} 个朝向不一致分量、"
                        f"{geometry.nonvolume_components} 个零体积分量仅检测表面，未推定其内部")
            contacts, checked, narrowed = [], 0, 0
            request = fcl.CollisionRequest(num_max_contacts=1, enable_contact=True)
            for a, b in combinations(active, 2):
                if frozenset((a.id, b.id)) in self.exclude_pairs:
                    continue
                checked += 1
                gap = _bbox_distance(bounds[a.id], bounds[b.id])
                if gap > self.touch_tolerance_m + 1e-12:
                    continue
                narrowed += 1
                first, second = self._fcl[a.id], self._fcl[b.id]
                result = fcl.CollisionResult()
                fcl.collide(first, second, request, result)
                kind, distance, point = None, 0., None
                if result.is_collision:
                    kind = "surface"
                    if result.contacts:
                        candidate = np.asarray(result.contacts[0].pos)
                        if candidate.shape == (3,) and np.isfinite(candidate).all():
                            point = candidate
                elif gap <= 1e-12:
                    point = _contained(representatives[a.id], self._geometry[b.id], snapshot[b.id])
                    if point is None:
                        point = _contained(representatives[b.id], self._geometry[a.id], snapshot[a.id])
                    if point is not None:
                        kind = "containment"
                if kind is None and self.touch_tolerance_m > 0:
                    result_distance = fcl.DistanceResult()
                    distance = float(fcl.distance(first, second,
                        fcl.DistanceRequest(enable_nearest_points=True), result_distance))
                    if np.isfinite(distance) and 0 <= distance <= self.touch_tolerance_m + 1e-12:
                        kind = "touch"
                        candidate = np.asarray(result_distance.nearest_points)
                        if candidate.shape == (2, 3) and np.isfinite(candidate).all():
                            point = candidate.mean(axis=0)
                if kind is not None:
                    point_tuple = None if point is None else tuple(float(v) for v in point)
                    contacts.append(CollisionContact(a.id, b.id, a.label, b.label,
                                                     kind, distance, point_tuple))
            return CollisionReport(contacts, self.backend, perf_counter()-started, checked, narrowed, warnings)
