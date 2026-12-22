"""Editable display colours without changing exported geometry or kinematics."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import warnings

import numpy as np
import trimesh

from .kinematics import matrix_to_wxyz


DEFAULT_PALETTES = {
    "rail": {"base": (57, 67, 79), "rotating": (171, 184, 199), "head": (171, 184, 199)},
    "sts": {"base": (57, 67, 79), "rotating": (43, 137, 163), "head": (204, 215, 224)},
    "tracker": {"base": (53, 63, 76), "rotating": (48, 116, 170), "head": (206, 216, 226)},
}
DEFAULT_PART_COLORS = {
    "rail": {},
    "sts": {"p0018": (202, 210, 218), "p0019": (56, 191, 211)},
    "tracker": {"p0024": (39, 109, 133), "p0034": (191, 199, 207), "p0036": (135, 146, 157)},
}


def _rgb(value):
    if (not isinstance(value, (tuple, list, np.ndarray))
            or (isinstance(value, np.ndarray) and value.shape != (3,))
            or len(value) != 3):
        raise ValueError("颜色必须包含三个 0..255 的整数 RGB 分量")
    if any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer))
           or not 0 <= int(v) <= 255 for v in value):
        raise ValueError("颜色必须包含三个 0..255 的整数 RGB 分量")
    return tuple(int(v) for v in value)


def validate_appearance(appearance):
    """Validate schema/RGB before a scene reset; return an owned JSON copy.

    IDs are model-specific and checked when building the view. ``None`` keeps
    its meaning of using recommended defaults; omitted mappings remain omitted
    so loading an explicit empty part map preserves a user's uniform colours.
    """
    if appearance is None:
        return None
    if not isinstance(appearance, dict) or set(appearance) - {"group_colors", "part_colors"}:
        raise ValueError("appearance 仅支持 group_colors 和 part_colors 对象")
    result = {}
    for field, values in appearance.items():
        if not isinstance(values, dict):
            raise ValueError(f"{field} 必须为颜色映射对象")
        result[field] = {}
        for identifier, color in values.items():
            if not isinstance(identifier, str) or not identifier.strip():
                raise ValueError(f"{field} 中的部位编号必须是非空字符串")
            result[field][identifier] = list(_rgb(color))
    return result


def _zero_fk(urdf):
    """Evaluate q=0 from URDF joint origins without touching its current cfg."""
    transforms = {urdf.base_link: np.eye(4)}
    pending = list(urdf.robot.joints)
    while pending:
        advanced = False
        for joint in pending[:]:
            if joint.parent not in transforms:
                continue
            origin = np.eye(4) if joint.origin is None else np.asarray(joint.origin, dtype=float)
            transforms[joint.child] = transforms[joint.parent] @ origin
            pending.remove(joint)
            advanced = True
        if not advanced:
            raise ValueError("无法从 URDF 树计算零位连杆坐标")
    return transforms


def _mesh_arrays(mesh, transform):
    if not isinstance(mesh, trimesh.Trimesh) or not len(mesh.vertices) or not len(mesh.faces):
        raise ValueError("模型没有可显示的三角网格")
    vertices = trimesh.transform_points(np.asarray(mesh.vertices, dtype=float), transform)
    faces = np.asarray(mesh.faces, dtype=np.int64).copy()
    if not np.all(np.isfinite(vertices)) or faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError("模型包含无效顶点或非三角面")
    return vertices, faces


class MechanismView:
    """One selectable mesh per CAD part, driven solely by the original URDF.

    Exported ``project.json`` parts are in the common CAD zero-pose root frame.
    They are mapped into group-local coordinates with inverse zero-pose FK.
    If a group's individual parts are unavailable, all its URDF visual meshes
    are displayed instead. ``warnings`` records such fallbacks explicitly.
    Colour operations never change either the mechanism cfg or geometry.
    """

    def __init__(self, server, mechanism, root_node_name, appearance=None, kind="sts"):
        if kind not in DEFAULT_PALETTES:
            raise ValueError("机构配色 kind 必须为 sts、tracker 或 rail")
        if (not isinstance(root_node_name, str) or not root_node_name.startswith("/")
                or (len(root_node_name) > 1 and root_node_name.endswith("/"))):
            raise ValueError("机构显示根节点必须是以 / 开头、无末尾 / 的绝对节点名")
        self.server, self.mechanism, self.urdf = server, mechanism, mechanism.urdf
        self.kind, self.root_node_name = kind, root_node_name
        self.warnings = []
        self._click_callback = None
        self._group_frames, self._part_handles = {}, {}
        self._part_groups = {}
        self._zero_transforms = _zero_fk(self.urdf)
        records, labels = self._geometry_records()
        self.geometry_records = records
        self.groups, self.parts = [], []
        self._defaults = {"group_colors": {}, "part_colors": {}}
        for group in self.urdf.link_map:
            if not records.get(group):
                continue
            self.groups.append({"id": group, "label": labels.get(group, group)})
            self._defaults["group_colors"][group] = list(self._group_default(group))
            for part in records[group]:
                identifier = part["id"]
                if identifier in self._part_groups:
                    raise ValueError(f"显示模型存在重复零件编号：{identifier}")
                self._part_groups[identifier] = group
                self.parts.append({"id": identifier, "label": part["label"], "group": group})
        if not self.parts:
            raise ValueError("机构 URDF 和项目中都没有可显示的网格")
        for identifier, color in DEFAULT_PART_COLORS[kind].items():
            if identifier in self._part_groups:
                self._defaults["part_colors"][identifier] = list(color)
        self.appearance = self._normalize_appearance(appearance)
        prefix = root_node_name.rstrip("/") + "/appearance"
        for index, group in enumerate(self.groups):
            identifier = group["id"]
            frame_name = f"{prefix}/group_{index:04d}"
            self._group_frames[identifier] = server.scene.add_frame(frame_name, show_axes=False)
            for part_index, part in enumerate(records[identifier]):
                part_id = part["id"]
                handle = server.scene.add_mesh_simple(
                    f"{frame_name}/part_{part_index:04d}",
                    vertices=part["vertices"], faces=part["faces"],
                    color=self.get_color("part", part_id),
                    side="double", flat_shading=False,
                )
                self._part_handles[part_id] = handle

                def clicked(event, selected=part_id):
                    callback = self._click_callback
                    if callback is not None:
                        callback(selected, event)

                # Registration happens exactly once per mesh; replacing the
                # public callback or changing colours does not add listeners.
                handle.on_click(clicked)
        self._refresh_transforms()

    def _warn(self, message):
        self.warnings.append(message)
        warnings.warn(message, UserWarning, stacklevel=3)

    def _urdf_records(self):
        records = {}
        scene = self.urdf.scene
        if scene is None:
            return records
        parents = scene.graph.transforms.parents
        for index, node in enumerate(scene.graph.nodes_geometry):
            group, visited = node, set()
            while group not in self.urdf.link_map and group in parents and group not in visited:
                visited.add(group)
                group = parents[group]
            if group not in self.urdf.link_map:
                raise ValueError(f"URDF 网格 {node} 无法映射到任何连杆，不能安全显示")
            local_transform, geometry_name = scene.graph.get(node, frame_from=group)
            vertices, faces = _mesh_arrays(scene.geometry[geometry_name], local_transform)
            records.setdefault(group, []).append({
                "id": f"urdf:{group}:{index:04d}", "label": f"{group} · 网格 {index + 1}",
                "vertices": vertices, "faces": faces,
            })
        return records

    def _geometry_records(self):
        fallback = self._urdf_records()
        source = Path(self.mechanism.spec["urdf"]).parent / "project.json"
        if not source.is_file():
            self._warn("未找到 project.json；按 URDF 连杆显示和配色，原有网格已保留。")
            return fallback, {}
        try:
            project = json.loads(source.read_text(encoding="utf-8-sig"))
            groups = project["groups"]
            parts = project["manifest"]["parts"]
            if not isinstance(groups, list) or not isinstance(parts, list):
                raise ValueError("groups/parts 必须为列表")
            part_map = {part["id"]: part for part in parts}
            if len(part_map) != len(parts):
                raise ValueError("项目零件编号重复")
            assigned = [part for group in groups for part in group["part_ids"]]
            if len(set(assigned)) != len(assigned):
                raise ValueError("项目零件重复归组")
            if len({group["id"] for group in groups}) != len(groups):
                raise ValueError("项目分组编号重复")
        except (KeyError, TypeError, ValueError, OSError) as exc:
            self._warn(f"无法读取项目零件信息，已保留全部 URDF 网格：{exc}")
            return fallback, {}
        records, labels = dict(fallback), {}
        for group in groups:
            identifier = group["id"]
            if identifier not in self._zero_transforms:
                self._warn(f"项目分组 {identifier} 不在此 URDF 中；对应导出模型未替换。")
                continue
            labels[identifier] = str(group.get("name") or identifier)
            if not group["part_ids"]:
                continue
            try:
                loaded = []
                inverse_zero = np.linalg.inv(self._zero_transforms[identifier])
                for part_id in group["part_ids"]:
                    part = part_map[part_id]
                    path = Path(part["mesh_path"])
                    path = path if path.is_absolute() else source.parent / path
                    if not path.is_file():
                        raise ValueError(f"零件文件不存在：{path}")
                    mesh = trimesh.load_scene(path, process=False).to_mesh()
                    vertices, faces = _mesh_arrays(mesh, inverse_zero)
                    loaded.append({"id": part_id, "label": str(part.get("name") or part_id),
                                   "vertices": vertices, "faces": faces})
                records[identifier] = loaded
            except (KeyError, TypeError, ValueError, OSError) as exc:
                if not fallback.get(identifier):
                    raise ValueError(f"分组 {identifier} 的零件不可用，URDF 也没有替代网格：{exc}") from exc
                self._warn(f"分组 {identifier} 的独立零件不可用，已保留该组全部 URDF 网格：{exc}")
        return records, labels

    def _group_default(self, group):
        joint_by_child = {joint.child: joint for joint in self.urdf.robot.joints}
        moving = 0
        while group in joint_by_child:
            joint = joint_by_child[group]
            moving += joint.type != "fixed"
            group = joint.parent
        role = "base" if moving == 0 else "rotating" if moving == 1 else "head"
        return DEFAULT_PALETTES[self.kind][role]

    def _normalize_appearance(self, appearance):
        result = copy.deepcopy(self._defaults)
        appearance = validate_appearance(appearance)
        if appearance is None:
            return result
        for field, known in (("group_colors", self._defaults["group_colors"]), ("part_colors", self._part_groups)):
            values = appearance.get(field, {})
            # An explicitly saved part map represents all overrides. Keeping a
            # missing default lens here would undo the user's uniform group colour.
            if field == "part_colors" and field in appearance:
                result[field] = {}
            for identifier, color in values.items():
                rgb = _rgb(color)
                if identifier not in known:
                    self._warn(f"配色项 {identifier} 未在当前显示网格中找到；配置已保留，当前不应用。")
                result[field][identifier] = list(rgb)
        return result

    def get_color(self, scope, identifier):
        if scope == "group":
            if identifier not in self._group_frames and identifier not in self._defaults["group_colors"]:
                raise ValueError(f"不存在显示分组：{identifier}")
            return tuple(self.appearance["group_colors"][identifier])
        if scope == "part":
            if identifier not in self._part_groups:
                raise ValueError(f"不存在显示零件：{identifier}")
            return tuple(self.appearance["part_colors"].get(
                identifier, self.appearance["group_colors"][self._part_groups[identifier]]))
        raise ValueError("配色 scope 必须为 group 或 part")

    def set_color(self, scope, identifier, rgb):
        color = _rgb(rgb)
        self.get_color(scope, identifier)  # Validate selection before any edit.
        if scope == "group":
            self.appearance["group_colors"][identifier] = list(color)
            selected = [part for part, group in self._part_groups.items() if group == identifier]
            for part in selected:
                self.appearance["part_colors"].pop(part, None)
        else:
            self.appearance["part_colors"][identifier] = list(color)
            selected = [identifier]
        for part in selected:
            self._part_handles[part].color = self.get_color("part", part)

    def reset_colors(self):
        self.appearance = copy.deepcopy(self._defaults)
        for part, handle in self._part_handles.items():
            handle.color = self.get_color("part", part)

    def on_part_click(self, callback):
        """Replace the current ``callback(part_id, event)`` without re-registering."""
        if callback is not None and not callable(callback):
            raise ValueError("零件点击回调必须可调用或为 None")
        self._click_callback = callback
        return callback

    def _refresh_transforms(self):
        for group, handle in self._group_frames.items():
            transform = self.urdf.get_transform(group, self.urdf.base_link)
            handle.position = transform[:3, 3]
            handle.wxyz = matrix_to_wxyz(transform[:3, :3])

    def update_cfg(self, configuration):
        """Match ViserUrdf's cfg order while using only the original URDF FK."""
        values = np.asarray(configuration, dtype=float)
        expected = self.mechanism.cfg
        if values.shape != expected.shape or not np.all(np.isfinite(values)):
            raise ValueError("显示关节配置必须匹配 URDF 活动关节顺序并包含有限数值")
        # Usually the model already has these values. Avoid a redundant graph
        # update while retaining the existing ViserUrdf update_cfg contract.
        if not np.array_equal(values, expected):
            selected = [values[self.urdf.actuated_joint_names.index(name)]
                        for name in self.mechanism.joint_names]
            self.mechanism.update(selected)
        self._refresh_transforms()
