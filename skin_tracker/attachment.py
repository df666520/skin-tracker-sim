"""A two-axis URDF attachment whose exported geometry remains authoritative.

This module only computes display poses. It does not infer an optical centre,
replace the exported joint axes, require intersecting axes, or aim at a tracker.
URDF geometry/translations remain in metres; joint commands are radians.
"""
from __future__ import annotations

import copy
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation
from yourdfpy import URDF


_LIMIT_TOL = 1e-9


def _vector(value, size, label):
    try:
        result = np.array(value, dtype=float, copy=True)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} 必须包含 {size} 个有限数值") from exc
    if result.shape != (size,) or not np.all(np.isfinite(result)):
        raise ValueError(f"{label} 必须包含 {size} 个有限数值")
    return result


def _pose(value, label):
    try:
        result = np.array(value, dtype=float, copy=True)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} 必须为有限的 4×4 刚体变换") from exc
    if result.shape != (4, 4) or not np.all(np.isfinite(result)):
        raise ValueError(f"{label} 必须为有限的 4×4 刚体变换")
    rotation = result[:3, :3]
    if (not np.allclose(result[3], [0, 0, 0, 1], atol=1e-9, rtol=0)
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-7, rtol=0)
            or not np.isclose(np.linalg.det(rotation), 1, atol=1e-7, rtol=0)):
        raise ValueError(f"{label} 必须为右手刚体变换，不能包含缩放或反射")
    return result


def _xml_preflight(source: Path):
    """Check the tree before yourdfpy builds its graph or silently skips assets."""
    try:
        root = ET.parse(source).getroot()
    except (ET.ParseError, OSError) as exc:
        raise ValueError(f"无法读取附加机构 URDF：{source}") from exc
    if root.tag != "robot":
        raise ValueError("附加机构 URDF 必须以 robot 为根元素")
    links, joints = root.findall("link"), root.findall("joint")
    link_names = [item.get("name") for item in links]
    joint_names = [item.get("name") for item in joints]
    if not links or any(not name or not name.strip() for name in link_names):
        raise ValueError("附加机构 URDF 必须有具名连杆")
    if len(set(link_names)) != len(link_names):
        raise ValueError("附加机构 URDF 中存在重复连杆名称")
    if any(not name or not name.strip() for name in joint_names) or len(set(joint_names)) != len(joint_names):
        raise ValueError("附加机构 URDF 的关节名称不能为空或重复")
    known = set(link_names)
    children = {name: [] for name in known}
    parent_of = {}
    active = []
    for joint in joints:
        name, kind = joint.get("name"), joint.get("type")
        if kind not in {"fixed", "revolute", "continuous"}:
            raise ValueError(f"附加机构关节 {name} 仅支持 fixed/revolute/continuous，角度接口不支持 {kind}")
        if joint.find("mimic") is not None:
            raise ValueError(f"附加机构关节 {name} 不能使用 mimic；需要两个独立自由度")
        parents, child_elements = joint.findall("parent"), joint.findall("child")
        if len(parents) != 1 or len(child_elements) != 1:
            raise ValueError(f"关节 {name} 必须有唯一 parent 和 child")
        parent, child = parents[0].get("link"), child_elements[0].get("link")
        if parent not in known or child not in known:
            raise ValueError(f"关节 {name} 引用了不存在的连杆")
        if parent == child or child in parent_of:
            raise ValueError("附加机构 URDF 必须为无环单父级树，不能自连接或给连杆指定多个父级")
        parent_of[child] = parent
        children[parent].append(child)
        if kind != "fixed":
            active.append(name)
            axis_element = joint.find("axis")
            axis = _vector((axis_element.get("xyz", "1 0 0") if axis_element is not None else "1 0 0").split(), 3, f"{name}.axis")
            if np.linalg.norm(axis) <= 1e-12:
                raise ValueError(f"关节 {name} 的 axis 不能为零向量")
        if kind == "revolute":
            limit = joint.find("limit")
            if limit is None or limit.get("lower") is None or limit.get("upper") is None:
                raise ValueError(f"关节 {name} 必须定义 lower/upper 限位")
            lower, upper = _vector([limit.get("lower"), limit.get("upper")], 2, f"{name}.limit")
            if lower > upper:
                raise ValueError(f"关节 {name} 的下限不能大于上限")
    roots = known - set(parent_of)
    if len(roots) != 1:
        raise ValueError("附加机构 URDF 必须是只有一个根连杆的完整树，不能有断开的连杆或闭环")
    root_name = next(iter(roots))
    pending, visited = [root_name], set()
    while pending:
        link = pending.pop()
        if link in visited:
            raise ValueError("附加机构 URDF 存在循环")
        visited.add(link)
        pending.extend(children[link])
    if visited != known:
        raise ValueError("附加机构 URDF 存在断开的连杆或循环，必须构成完整树")
    for origin in root.iter("origin"):
        _vector(origin.get("xyz", "0 0 0").split(), 3, "URDF origin.xyz")
        _vector(origin.get("rpy", "0 0 0").split(), 3, "URDF origin.rpy")
    for mesh in root.iter("mesh"):
        filename = mesh.get("filename", "")
        if not filename or "://" in filename:
            raise ValueError("附加机构 mesh 必须使用本地绝对路径或相对 URDF 的路径；请先导出完整网格目录")
        asset = Path(filename).expanduser()
        asset = asset if asset.is_absolute() else source.parent / asset
        if not asset.is_file():
            raise ValueError(f"找不到附加机构网格：{asset}")
        _vector(mesh.get("scale", "1 1 1").split(), 3, "URDF mesh.scale")
    return root_name, active


class AttachedMechanism:
    """Load two independent rotary joints without changing their URDF frames.

    ``update`` receives angles in ``joint_names`` order. ``cfg`` instead follows
    ``urdf.actuated_joint_names`` and is ready for ``ViserUrdf.update_cfg``.
    ``spec`` is an owned copy; only ``set_mount`` updates its mounting fields.
    """

    def __init__(self, spec: dict):
        if not isinstance(spec, dict):
            raise ValueError("附加机构配置 spec 必须为对象")
        self.spec = copy.deepcopy(spec)
        raw_path = spec.get("urdf")
        if not isinstance(raw_path, (str, Path)) or not str(raw_path).strip():
            raise ValueError("附加机构配置必须提供 urdf 绝对路径")
        source = Path(raw_path).expanduser()
        if not source.is_absolute():
            raise ValueError("附加机构 urdf 必须为绝对路径")
        source = source.resolve()
        if not source.is_file():
            raise ValueError(f"找不到附加机构 URDF：{source}")
        parent = spec.get("parent_link", "flange")
        if not isinstance(parent, str) or not parent.strip():
            raise ValueError("parent_link 必须为非空连杆名称")
        names = spec.get("joint_names")
        if (not isinstance(names, (list, tuple)) or len(names) != 2
                or any(not isinstance(name, str) or not name.strip() for name in names)
                or len(set(names)) != 2):
            raise ValueError("joint_names 必须列出两个不同的独立转动关节")
        labels = spec.get("joint_labels", names)
        if (not isinstance(labels, (list, tuple)) or len(labels) != 2
                or any(not isinstance(label, str) or not label.strip() for label in labels)):
            raise ValueError("joint_labels 必须包含两个非空名称")
        self.joint_names = list(names)
        self.joint_labels = list(labels)
        self.parent_link = parent
        root_name, active = _xml_preflight(source)
        if len(active) != 2 or set(active) != set(self.joint_names):
            raise ValueError("URDF 的全部活动关节必须恰好为 joint_names 指定的两个独立转动关节")
        try:
            self.urdf = URDF.load(
                str(source), mesh_dir=str(source.parent),
                build_scene_graph=True, load_meshes=True,
                build_collision_scene_graph=False, load_collision_meshes=False,
            )
        except Exception as exc:
            raise ValueError(f"无法加载附加机构 URDF {source}: {exc}") from exc
        if (self.urdf.base_link != root_name or len(self.urdf.actuated_joint_names) != 2
                or set(self.urdf.actuated_joint_names) != set(self.joint_names)):
            raise ValueError("附加机构 URDF 的根连杆或活动关节解析结果不一致")
        self.spec.update(urdf=str(source), parent_link=parent,
                         joint_names=self.joint_names.copy(), joint_labels=self.joint_labels.copy())
        self.set_mount(spec.get("mount_xyz_m", [0, 0, 0]), spec.get("mount_rpy_deg", [0, 0, 0]))
        initial = _vector(spec.get("initial_joint_deg", [0, 0]), 2, "initial_joint_deg")
        self.spec["initial_joint_deg"] = initial.tolist()
        self.update(np.deg2rad(initial))

    @property
    def cfg(self) -> np.ndarray:
        """Copy of the current actuated-joint vector in yourdfpy's order."""
        return self.urdf.cfg.copy()

    @property
    def mount_transform(self) -> np.ndarray:
        """Root-to-parent mounting pose, independent of attached joint angles."""
        return self._mount_transform.copy()

    def joint_limits(self, index: int) -> tuple[float | None, float | None]:
        if isinstance(index, bool) or not isinstance(index, (int, np.integer)) or not 0 <= index < 2:
            raise ValueError("关节索引必须为 0 或 1")
        joint = self.urdf.joint_map[self.joint_names[index]]
        if joint.type == "continuous":
            return None, None
        lower, upper = _vector([joint.limit.lower, joint.limit.upper], 2, f"{joint.name}.limit")
        return float(lower), float(upper)

    def update(self, angles_rad) -> np.ndarray:
        """Validate both commands before changing FK; return a copy of cfg."""
        angles = _vector(angles_rad, 2, "附加机构关节角 angles_rad")
        for index in range(2):
            lower, upper = self.joint_limits(index)
            if lower is not None:
                if angles[index] < lower - _LIMIT_TOL or angles[index] > upper + _LIMIT_TOL:
                    raise ValueError(f"附加机构关节 {self.joint_names[index]} 的角度超出 URDF 限位 [{lower:g}, {upper:g}] rad")
                angles[index] = np.clip(angles[index], lower, upper)
        commands = dict(zip(self.joint_names, angles))
        configuration = np.array([commands[name] for name in self.urdf.actuated_joint_names])
        previous = self.cfg
        try:
            self.urdf.update_cfg(configuration)
        except Exception as exc:
            self.urdf.update_cfg(previous)
            raise ValueError(f"附加机构关节更新失败：{exc}") from exc
        return self.cfg

    def set_mount(self, xyz_m, rpy_deg):
        """Atomically replace the mount and owned spec after validating both."""
        xyz = _vector(xyz_m, 3, "mount_xyz_m")
        angles = _vector(rpy_deg, 3, "mount_rpy_deg")
        transform = np.eye(4)
        transform[:3, :3] = Rotation.from_euler("xyz", angles, degrees=True).as_matrix()
        transform[:3, 3] = xyz
        self._mount_transform = _pose(transform, "安装变换")
        self.spec.update(mount_xyz_m=xyz.tolist(), mount_rpy_deg=angles.tolist())

    def world_transform(self, parent_T, link: str | None = None) -> np.ndarray:
        """Compose parent world pose, mount, and optional exported link FK."""
        world_root = _pose(parent_T, "parent_T") @ self._mount_transform
        if link is None:
            return world_root
        return self._world_from_root(world_root, link)

    def _world_from_root(self, world_root, link):
        """Evaluate one link against a validated root from the same sample."""
        if link not in self.urdf.link_map:
            raise ValueError(f"附加机构中不存在连杆：{link}")
        return world_root @ self.urdf.get_transform(link, self.urdf.base_link)
