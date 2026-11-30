"""Horizontal skin/fixture assembly on a height-adjustable ground platform."""
from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

from .appearance import validate_appearance
from .kinematics import matrix_to_wxyz
from .mesh_scaling import scaling_matrix, validate_scaling


COLORS = {"skin_color": [112,172,198], "fixture_color": [144,153,163],
          "platform_color": [73,88,107]}


def _vector(value, size, label):
    result = np.asarray(value, dtype=float)
    if result.shape != (size,) or not np.isfinite(result).all():
        raise ValueError(f"{label} 必须包含 {size} 个有限数值")
    return result


def validate_setup(spec):
    """Validate without changing scene state. Lengths are metres throughout."""
    if not isinstance(spec, dict):
        raise ValueError("workpiece_setup 必须是对象")
    fixtures = spec.get("fixture_meshes")
    if not isinstance(fixtures, list) or not fixtures:
        raise ValueError("加工平台必须配置夹具网格列表 fixture_meshes")
    for path in [spec.get("skin_mesh"), *fixtures]:
        if not isinstance(path, str) or not Path(path).is_file():
            raise ValueError(f"找不到蒙皮/夹具网格：{path}")
        if Path(path).suffix.lower() not in {".stl", ".obj", ".ply", ".glb", ".gltf"}:
            raise ValueError("请使用已转换为米单位的蒙皮/夹具网格")
    _vector(spec.get("platform_xy_m"), 2, "平台中心 XY")
    if np.any(_vector(spec.get("platform_size_m"), 2, "平台长宽") <= 0):
        raise ValueError("平台长宽必须为正数")
    for field in ("platform_height_m", "platform_yaw_deg"):
        value = spec.get(field)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
            raise ValueError(f"{field} 必须是有限数值")
    if spec["platform_height_m"] <= 0:
        raise ValueError("平台高度必须大于零")
    registration = spec.get("skin_registration", {})
    if not isinstance(registration, dict):
        raise ValueError("skin_registration 必须是对象")
    _vector(registration.get("xyz_m", [0,0,0]), 3, "蒙皮装配平移")
    _vector(registration.get("rpy_deg", [0,0,0]), 3, "蒙皮装配旋转")
    validate_appearance({"part_colors": {key: spec.get(key, color) for key, color in COLORS.items()}})
    scaling = spec.get("scaling", {})
    allowed = {"assembly", "skin", *(f"fixture_{i+1}" for i in range(len(fixtures)))}
    if not isinstance(scaling, dict) or set(scaling) - allowed:
        raise ValueError("蒙皮/夹具缩放包含未知部件")
    for value in scaling.values():
        validate_scaling(value)


def _load_mesh(path):
    mesh = trimesh.load_scene(path).to_mesh()
    if not len(mesh.faces) or not len(mesh.vertices) or not np.isfinite(mesh.vertices).all():
        raise ValueError(f"蒙皮/夹具网格为空或包含无效坐标：{path}")
    return mesh


@dataclass
class PreparedWorkpiece:
    meshes: list
    anchor_cad_m: np.ndarray
    bounds: np.ndarray
    fixture_bounds: np.ndarray
    base_meshes: list
    base_source_to_local: list
    source_to_local: list

    def validate_layout(self, spec):
        # The support covers the fixtures' full projected envelope.
        minimum = 2*np.max(np.abs(self.fixture_bounds[:, :2]), axis=0)
        if np.any(np.asarray(spec["platform_size_m"])+1e-8 < minimum):
            raise ValueError(f"平台长宽至少需要 {minimum[0]:.3f} × {minimum[1]:.3f} m 才能覆盖夹具")


def rescale_prepared(prepared, spec, *, expand_platform=False):
    """Always scale the original registered meshes; applying twice never compounds."""
    validate_setup(spec)
    scales = spec.get("scaling", {})
    base = prepared.base_meshes
    bounds = np.array([np.min([m.bounds[0] for m in base], axis=0),
                       np.max([m.bounds[1] for m in base], axis=0)])
    assembly = scaling_matrix(bounds, scales.get("assembly"))
    meshes, transforms = [], []
    for index, mesh in enumerate(base):
        key = "skin" if index == 0 else f"fixture_{index}"
        matrix = assembly @ scaling_matrix(mesh.bounds, scales.get(key))
        transformed = mesh.copy()
        transformed.apply_transform(matrix)
        meshes.append(transformed)
        transforms.append(matrix @ prepared.base_source_to_local[index])
    bounds = np.array([np.min([m.bounds[0] for m in meshes], axis=0),
                       np.max([m.bounds[1] for m in meshes], axis=0)])
    fixture_bounds = np.array([np.min([m.bounds[0] for m in meshes[1:]], axis=0),
                               np.max([m.bounds[1] for m in meshes[1:]], axis=0)])
    result = PreparedWorkpiece(meshes, prepared.anchor_cad_m, bounds, fixture_bounds,
                              base, prepared.base_source_to_local, transforms)
    if expand_platform:
        minimum = 2*np.max(np.abs(fixture_bounds[:, :2]), axis=0)
        spec["platform_size_m"] = np.maximum(spec["platform_size_m"], minimum).tolist()
    result.validate_layout(spec)
    return result


def prepare_setup(spec):
    """Load and register all CAD before a scene reset; never recenter parts separately."""
    validate_setup(spec)
    skin = _load_mesh(spec["skin_mesh"])
    registration = spec.get("skin_registration", {})
    transform = np.eye(4)
    transform[:3,:3] = Rotation.from_euler("xyz", registration.get("rpy_deg", [0,0,0]), degrees=True).as_matrix()
    transform[:3,3] = registration.get("xyz_m", [0,0,0])
    skin.apply_transform(transform)
    fixtures = [_load_mesh(path) for path in spec["fixture_meshes"]]
    meshes = [skin, *fixtures]
    low = np.min([mesh.bounds[0] for mesh in meshes], axis=0)
    high = np.max([mesh.bounds[1] for mesh in meshes], axis=0)
    fixture_low = np.min([mesh.bounds[0] for mesh in fixtures], axis=0)
    fixture_high = np.max([mesh.bounds[1] for mesh in fixtures], axis=0)
    anchor = np.r_[(low[:2]+high[:2])/2, fixture_low[2]]
    for mesh in meshes:
        mesh.apply_translation(-anchor)
    recenter = np.eye(4)
    recenter[:3, 3] = -anchor
    transforms = [recenter @ transform, *(recenter.copy() for _ in fixtures)]
    prepared = PreparedWorkpiece(meshes, anchor, np.array([low,high])-anchor,
                                 np.array([fixture_low,fixture_high])-anchor,
                                 meshes, transforms, transforms)
    return rescale_prepared(prepared, spec)


class WorkpieceAssembly:
    """Platform stays on the ground; fixtures and skin share one elevating frame."""
    def __init__(self, server, spec, root_node_name="/assets/workpiece/assembly"):
        self.prepared = prepare_setup(spec)
        self.spec = copy.deepcopy(spec)
        self.root = server.scene.add_frame(root_node_name, show_axes=False)
        self.content = server.scene.add_frame(root_node_name+"/cad", show_axes=False)
        self.platform = server.scene.add_box(root_node_name+"/platform",
            dimensions=(*spec["platform_size_m"], spec["platform_height_m"]),
            color=tuple(spec.get("platform_color", COLORS["platform_color"])))
        self.mesh_handles = []
        for index, mesh in enumerate(self.prepared.meshes):
            role = "skin" if index == 0 else f"fixture_{index}"
            color_key = "skin_color" if index == 0 else "fixture_color"
            self.mesh_handles.append(server.scene.add_mesh_simple(root_node_name+"/cad/"+role,
                vertices=mesh.vertices, faces=mesh.faces,
                color=tuple(spec.get(color_key, COLORS[color_key])), flat_shading=False))
        self.set_layout(spec)

    def set_layout(self, spec):
        validate_setup(spec)
        self.prepared.validate_layout(spec)
        # Asset changes require a new prepared assembly, not a layout update.
        for field in ("skin_mesh", "fixture_meshes", "skin_registration", "scaling"):
            if spec.get(field) != self.spec.get(field):
                raise ValueError("更换蒙皮或夹具文件后请重新读取场景")
        height = float(spec["platform_height_m"])
        self.platform.dimensions = (*spec["platform_size_m"], height)
        self.platform.position = (0., 0., height/2)
        self.content.position = (0., 0., height)
        self.root.position = (*spec["platform_xy_m"], 0.)
        self.root.wxyz = matrix_to_wxyz(Rotation.from_euler("z", spec["platform_yaw_deg"], degrees=True).as_matrix())
        self.platform.color = tuple(spec.get("platform_color", COLORS["platform_color"]))
        for index, handle in enumerate(self.mesh_handles):
            key = "skin_color" if index == 0 else "fixture_color"
            handle.color = tuple(spec.get(key, COLORS[key]))
        self.spec = copy.deepcopy(spec)

    def set_scaling(self, spec, *, expand_platform=False):
        candidate = copy.deepcopy(spec)
        for field in ("skin_mesh", "fixture_meshes", "skin_registration"):
            if candidate.get(field) != self.spec.get(field):
                raise ValueError("缩放不能更换源模型或装配关系")
        prepared = rescale_prepared(self.prepared, candidate, expand_platform=expand_platform)
        # Keep handles (and the skin's picking callbacks) alive.
        for handle, mesh in zip(self.mesh_handles, prepared.meshes):
            handle.vertices = np.asarray(mesh.vertices, dtype=np.float32)
        self.prepared = prepared
        self.spec = candidate
        self.set_layout(candidate)

    def world_bounds(self):
        height = self.spec["platform_height_m"]
        half = np.asarray(self.spec["platform_size_m"])/2
        low = np.minimum(self.prepared.bounds[0]+[0,0,height], [-half[0],-half[1],0])
        high = np.maximum(self.prepared.bounds[1]+[0,0,height], [half[0],half[1],height])
        corners = trimesh.bounds.corners(np.array([low,high]))
        corners = Rotation.from_euler("z", self.spec["platform_yaw_deg"], degrees=True).apply(corners)
        corners += [*self.spec["platform_xy_m"],0]
        return np.array([corners.min(axis=0), corners.max(axis=0)])
