"""Validated URDF workcell shared by kinematics and the Viser renderer."""

from __future__ import annotations

import copy
import io
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation
from yourdfpy import URDF

from .config import vector
from .attachment import AttachedMechanism
from .optics import OpticalReference
from .tracker import TrackerModel
from .tool_geometry import validate_tcp, tcp_transform as local_tcp_transform
from .robot_errors import validate_robot_errors, perturb_origin


_LIMIT_TOL = 1e-9


class WorkcellModel:
    """One rail, six arm joints, and an intersecting-axis tracking target.

    Configuration positions are in metres and arm UI values are in degrees.
    URDF joint configurations and ``joint_limits`` use metres/radians. The URDF
    root is the simulation world frame. The optical centre is the origin of
    the target pitch joint's child link, whose +X axis receives the beam.
    """

    def __init__(self, config: dict):
        self.config = copy.deepcopy(config)
        required = (
            "robot_urdf", "rail_joint", "arm_joints", "target_mount_link",
            "target_yaw_joint", "target_pitch_joint", "tool_link", "carriage_link",
            "rail_limits_m", "initial_rail_m", "initial_arm_deg",
            "target_pitch_limits_deg",
        )
        missing = [name for name in required if name not in config]
        if missing:
            raise ValueError(f"场景配置缺少字段: {', '.join(missing)}")
        source = Path(config["robot_urdf"]).expanduser()
        if not source.is_file():
            raise ValueError(f"找不到 URDF: {source}")
        try:
            urdf_source = str(source)
            if config.get("attached_target"):
                # Keep the legacy target's FK for old scene compatibility, but
                # remove its visuals when a configured mechanism replaces it.
                root = ET.parse(source).getroot()
                hidden = {config["target_mount_link"]}
                while True:
                    children = {j.find("child").get("link") for j in root.findall("joint")
                                if j.find("parent").get("link") in hidden}
                    if children <= hidden:
                        break
                    hidden.update(children)
                for link in root.findall("link"):
                    if link.get("name") in hidden:
                        for visual in list(link.findall("visual")):
                            link.remove(visual)
                urdf_source = io.BytesIO(ET.tostring(root))
            self.urdf = URDF.load(
                urdf_source, mesh_dir=str(source.parent), build_scene_graph=True, load_meshes=True,
                build_collision_scene_graph=False, load_collision_meshes=False,
            )
        except Exception as exc:
            raise ValueError(f"无法加载 URDF {source}: {exc}") from exc

        self._validate_model()
        self.rail_installation = None
        if config.get("rail_metadata", {}).get("integrated"):
            self._rail_origin = self.urdf.joint_map["world_to_rail"].origin.copy()
            self._rail_zero = self.urdf.get_transform(config["carriage_link"]).copy()
            self.set_rail_installation(config.get("rail_installation", {
                "xyz_m": self._rail_zero[:3, 3].tolist(),
                "rpy_deg": Rotation.from_matrix(self._rail_zero[:3, :3]).as_euler("xyz", degrees=True).tolist()}))
        elif config.get("rail_installation") is not None:
            raise ValueError("当前机构不支持导轨安装设置")
        # Installation is upstream of A1, separate from the six joint angles.
        self.base_joint = self._find_base_joint()
        self.base_rpy_deg = None
        if self.base_joint is not None:
            origin = self.urdf.joint_map[self.base_joint].origin
            origin = np.eye(4) if origin is None else origin
            angles = config.get("robot_base_rpy_deg", Rotation.from_matrix(origin[:3,:3]).as_euler("xyz", degrees=True))
            self.set_base_orientation(angles)
        elif config.get("robot_base_rpy_deg") is not None:
            raise ValueError("机器人基座与滑台之间没有可配置的固定安装关节")
        self._nominal_joint_origins={name:(np.eye(4) if self.urdf.joint_map[name].origin is None
                                          else self.urdf.joint_map[name].origin.copy())
                                     for name in config["arm_joints"]}
        self.set_parameter_errors(config.get("robot_parameter_errors"))
        self._tcp_spec = None
        self._tcp_local = None
        self.set_tcp(config.get("tool_tcp"))
        self.attachment = None
        self.optics = None
        self.tracker_device = None
        if config.get("attached_target"):
            spec = config["attached_target"]
            parent = spec["parent_link"]
            if parent not in self.urdf.link_map:
                raise ValueError(f"STS 安装连杆不存在: {parent}")
            if not {config["rail_joint"], *config["arm_joints"]} <= self._ancestors(parent):
                raise ValueError("STS 必须安装在导轨和机器人六个关节之后")
            self.attachment = AttachedMechanism(spec)
            if spec.get("optical") is not None:
                self.optics = OpticalReference(self.attachment, spec["optical"])
                self.attachment.spec["optical"] = copy.deepcopy(self.optics.spec)
        if config.get("tracker_mechanism"):
            if any(slot in config.get("meshes", {}) for slot in ("tracker_body", "tracker_head")):
                raise ValueError("完整跟踪仪机构不能同时配置 tracker_body/tracker_head 静态替换模型")
            self.tracker_device = TrackerModel(config["tracker_mechanism"], config["tracker_position_m"])
        target = np.deg2rad(vector(config.get("initial_target_deg", [0, 0]), 2, "initial_target_deg"))
        self.update(config["initial_rail_m"], config["initial_arm_deg"], *target)

    def nominal_joint_origin(self,name):
        origin=self._nominal_joint_origins.get(name,self.urdf.joint_map[name].origin)
        return np.eye(4) if origin is None else origin.copy()

    def set_rail_installation(self, value):
        from .rail_setup import validate_installation, installation_matrix
        spec = validate_installation(value)
        if not hasattr(self, "_rail_zero"):
            raise ValueError("当前机构不支持导轨安装设置")
        self.rail_world_delta = installation_matrix(spec) @ np.linalg.inv(self._rail_zero)
        self.urdf.joint_map["world_to_rail"].origin = self.rail_world_delta @ self._rail_origin
        self.urdf.update_cfg({"world_to_rail": 0.})
        self.rail_installation = spec
        self.config["rail_installation"] = copy.deepcopy(spec)

    def _find_base_joint(self):
        parents = {joint.child: joint for joint in self.urdf.robot.joints}
        link = self.urdf.joint_map[self.config["arm_joints"][0]].parent
        while link in parents and link != self.config["carriage_link"]:
            joint = parents[link]
            if joint.type != "fixed":
                return None
            if joint.parent == self.config["carriage_link"]:
                return joint.name
            link = joint.parent
        return None

    def set_base_orientation(self, degrees):
        if self.base_joint is None:
            raise ValueError("机器人基座与滑台之间没有可配置的固定安装关节")
        angles = vector(degrees, 3, "基座安装角 Rx / Ry / Rz")
        joint = self.urdf.joint_map[self.base_joint]
        origin = np.eye(4) if joint.origin is None else joint.origin.copy()
        origin[:3,:3] = Rotation.from_euler("xyz", angles, degrees=True).as_matrix()
        joint.origin = origin
        # update_cfg(actuated_vector) does NOT refresh fixed joints in yourdfpy.
        self.urdf.update_cfg({joint.name: 0.0})
        self.base_rpy_deg = angles.copy()
        self.config["robot_base_rpy_deg"] = angles.tolist()

    def reference_zero_deg(self):
        """CAD reference posture in the existing controller/display convention."""
        result = vector(self.config.get("robot_metadata", {}).get("cad_pose_raw_deg", [0]*6), 6, "参考零位")
        for name, angle in zip(self.config["arm_joints"], np.deg2rad(result)):
            lo, hi = self.joint_limits(name)
            if lo is not None and not lo-_LIMIT_TOL <= angle <= hi+_LIMIT_TOL:
                raise ValueError(f"参考零位超出 {name} 的关节限位，请检查机器人零位定义")
        return result.copy()

    def set_parameter_errors(self,value):
        settings=validate_robot_errors(value)
        for i,name in enumerate(self.config["arm_joints"]):
            joint=self.urdf.joint_map[name]
            origin=self._nominal_joint_origins[name]
            joint.origin=(perturb_origin(origin,joint.axis,settings["zero_deg"][i],
                          settings["origin_mm"][i],settings["tilt_deg"][i])
                          if settings["enabled"] else origin.copy())
        self.config["robot_parameter_errors"]=settings
        self.urdf.update_cfg(self.urdf.cfg)

    def joint_limits(self, name: str) -> tuple[float | None, float | None]:
        """Return physical URDF limits; continuous joints return (None, None)."""
        if name not in self.urdf.joint_map:
            raise ValueError(f"URDF 中不存在关节: {name}")
        joint = self.urdf.joint_map[name]
        if joint.type == "continuous":
            return None, None
        if joint.type == "fixed":
            return 0.0, 0.0
        if joint.type not in {"revolute", "prismatic"}:
            raise ValueError(f"关节 {name} 的类型 {joint.type} 不受第一版支持")
        if joint.limit is None or joint.limit.lower is None or joint.limit.upper is None:
            raise ValueError(f"关节 {name} 必须在 URDF 中定义有限 lower/upper 限位")
        lower, upper = vector(
            [joint.limit.lower, joint.limit.upper], 2, f"关节 {name} 限位"
        )
        if lower > upper:
            raise ValueError(f"关节 {name} 的下限不能大于上限")
        return float(lower), float(upper)

    def _ancestors(self, link: str) -> set[str]:
        parents = {joint.child: joint for joint in self.urdf.robot.joints}
        ancestors: set[str] = set()
        while link in parents:
            joint = parents[link]
            if joint.name in ancestors:
                raise ValueError("URDF 运动链包含循环")
            ancestors.add(joint.name)
            link = joint.parent
        return ancestors

    def _validate_model(self):
        config = self.config
        if len(self.urdf.joint_map) != len(self.urdf.robot.joints):
            raise ValueError("URDF 中存在重复关节名称")
        if len(self.urdf.link_map) != len(self.urdf.robot.links):
            raise ValueError("URDF 中存在重复连杆名称")
        arm = config["arm_joints"]
        if not isinstance(arm, (tuple, list)) or len(arm) != 6 or len(set(arm)) != 6:
            raise ValueError("arm_joints 必须列出六个不同的转动关节")
        required_joints = [
            config["rail_joint"], *arm,
            config["target_yaw_joint"], config["target_pitch_joint"],
        ]
        if len(set(required_joints)) != 9:
            raise ValueError("导轨、机械臂和靶标必须配置九个不同关节")
        for name in required_joints:
            if name not in self.urdf.joint_map:
                raise ValueError(f"URDF 中缺少配置要求的关节: {name}")
            if name not in self.urdf.actuated_joint_names:
                raise ValueError(f"关节 {name} 必须是独立可动关节，不能为 fixed 或 mimic")
        for key in ("target_mount_link", "tool_link", "carriage_link"):
            if config[key] not in self.urdf.link_map:
                raise ValueError(f"URDF 中缺少 {key} 指定的连杆: {config[key]}")

        rail = self.urdf.joint_map[config["rail_joint"]]
        if rail.type != "prismatic":
            raise ValueError(f"导轨关节 {rail.name} 必须是 prismatic 平移关节")
        for name in [*arm, config["target_yaw_joint"], config["target_pitch_joint"]]:
            if self.urdf.joint_map[name].type not in {"revolute", "continuous"}:
                raise ValueError(f"关节 {name} 必须是 revolute 或 continuous 转动关节")
        for name in self.urdf.actuated_joint_names:
            self.joint_limits(name)

        chain_required = {config["rail_joint"], *arm}
        for key in ("target_mount_link", "tool_link"):
            missing = chain_required - self._ancestors(config[key])
            if missing:
                raise ValueError(
                    f"{key} 必须安装在导轨和六轴机械臂之后，缺少上游关节: "
                    + ", ".join(sorted(missing))
                )
        if config["rail_joint"] not in self._ancestors(config["carriage_link"]):
            raise ValueError("carriage_link 必须随 rail_joint 一起移动")

        yaw = self.urdf.joint_map[config["target_yaw_joint"]]
        pitch = self.urdf.joint_map[config["target_pitch_joint"]]
        if yaw.parent != config["target_mount_link"]:
            raise ValueError("target_yaw 的 parent 必须为 target_mount_link")
        if pitch.parent != yaw.child:
            raise ValueError("target_pitch 的 parent 必须为 target_yaw 的 child")
        for joint, expected_axis in ((yaw, [0, 0, 1]), (pitch, [0, -1, 0])):
            origin = np.eye(4) if joint.origin is None else np.asarray(joint.origin)
            if not np.allclose(origin, np.eye(4), atol=1e-9, rtol=0):
                raise ValueError(
                    f"靶标关节 {joint.name} 的 origin 必须为单位变换；"
                    "第一版要求两轴与光学中心相交，安装偏置请放在 target_mount 上游"
                )
            axis = np.asarray(joint.axis, dtype=float)
            if axis.shape != (3,) or not np.all(np.isfinite(axis)) or np.linalg.norm(axis) < 1e-12:
                raise ValueError(f"靶标关节 {joint.name} 必须定义有效 axis")
            axis = axis / np.linalg.norm(axis)
            if not np.allclose(axis, expected_axis, atol=1e-9, rtol=0):
                label = "+Z" if joint is yaw else "-Y"
                raise ValueError(f"靶标关节 {joint.name} 的 axis 必须为 {label}")
        self.optical_link = pitch.child

        lower, upper = vector(config["rail_limits_m"], 2, "rail_limits_m")
        if lower >= upper:
            raise ValueError("rail_limits_m 下限必须小于上限")
        rail_lower, rail_upper = self.joint_limits(rail.name)
        if lower < rail_lower - _LIMIT_TOL or upper > rail_upper + _LIMIT_TOL:
            raise ValueError("rail_limits_m 必须位于 URDF 导轨关节限位内")
        self._rail_limits = (float(lower), float(upper))
        pitch_lower, pitch_upper = np.deg2rad(
            vector(config["target_pitch_limits_deg"], 2, "target_pitch_limits_deg")
        )
        if pitch_lower >= pitch_upper:
            raise ValueError("target_pitch_limits_deg 下限必须小于上限")
        physical_lower, physical_upper = self.joint_limits(pitch.name)
        if physical_lower is not None and (
            pitch_lower < physical_lower - _LIMIT_TOL
            or pitch_upper > physical_upper + _LIMIT_TOL
        ):
            raise ValueError("target_pitch_limits_deg 必须位于 URDF 靶标俯仰限位内")

    def update(self, rail_m, arm_deg, yaw=0.0, pitch=0.0) -> np.ndarray:
        """Update FK atomically and return the actuated-joint configuration.

        This vector is directly compatible with ``ViserUrdf.update_cfg``.
        Invalid commands raise before changing the current model. Unmapped
        one-axis joints, if present, retain their previous configuration.
        """
        rail_m, yaw, pitch = vector([rail_m, yaw, pitch], 3, "导轨/靶标关节值")
        arm_rad = np.deg2rad(vector(arm_deg, 6, "机械臂关节角 arm_deg"))
        if not self._rail_limits[0] - _LIMIT_TOL <= rail_m <= self._rail_limits[1] + _LIMIT_TOL:
            raise ValueError(f"导轨位置 {rail_m:g} m 超出场景 rail_limits_m")
        rail_m = float(np.clip(rail_m, *self._rail_limits))
        positions = dict(zip(self.urdf.actuated_joint_names, self.urdf.cfg))
        positions.update(zip(self.config["arm_joints"], arm_rad))
        positions[self.config["rail_joint"]] = rail_m
        positions[self.config["target_yaw_joint"]] = yaw
        positions[self.config["target_pitch_joint"]] = pitch
        for name, value in positions.items():
            lower, upper = self.joint_limits(name)
            if not np.isfinite(value):
                raise ValueError(f"关节 {name} 必须为有限数值")
            if lower is not None:
                if value < lower - _LIMIT_TOL or value > upper + _LIMIT_TOL:
                    unit = "m" if self.urdf.joint_map[name].type == "prismatic" else "rad"
                    raise ValueError(
                        f"关节 {name} 的值 {value:g} {unit} 超出 URDF 限位 "
                        f"[{lower:g}, {upper:g}]"
                    )
                positions[name] = float(np.clip(value, lower, upper))
        configuration = np.array(
            [positions[name] for name in self.urdf.actuated_joint_names], dtype=float
        )
        self.urdf.update_cfg(configuration)
        return configuration.copy()

    def transform(self, link: str) -> np.ndarray:
        """Return a copy of the link-to-world homogeneous transform."""
        if link not in self.urdf.link_map:
            raise ValueError(f"URDF 中不存在连杆: {link}")
        return self.urdf.get_transform(link, self.urdf.base_link).copy()

    @property
    def tcp_reference_link(self) -> str:
        """Validated flange reference for direct position/Euler TCP entry.

        An explicitly configured flange is authoritative. Otherwise prefer
        the named flange when it belongs to the rigid tool body, then use the
        sixth arm joint's child frame. Existing TCP coordinates are untouched.
        """
        configured = self.config.get("flange_link")
        if configured is None:
            configured = self.config.get("robot_metadata", {}).get("flange_link")
        if configured is not None:
            self.validate_tcp_spec({"parent_link": configured,
                                    "xyz_m": [0., 0., 0.], "rpy_deg": [0., 0., 0.]})
            return configured
        if "flange" in self.urdf.link_map:
            try:
                self.validate_tcp_spec({"parent_link": "flange",
                                        "xyz_m": [0., 0., 0.], "rpy_deg": [0., 0., 0.]})
            except ValueError:
                pass
            else:
                return "flange"
        candidate = self.urdf.joint_map[self.config["arm_joints"][-1]].child
        self.validate_tcp_spec({"parent_link": candidate,
                                "xyz_m": [0., 0., 0.], "rpy_deg": [0., 0., 0.]})
        return candidate

    def validate_tcp_spec(self, spec: dict) -> dict:
        """Validate and normalize a tool reference without changing any state.

        A TCP parent must follow the rail and all six arm joints. Only fixed
        joints may separate it from tool_link; a rotating target frame cannot
        be used as a tool reference. Also suitable for workbench preflight.
        """
        normalized = validate_tcp(spec)
        parent = normalized["parent_link"]
        if parent not in self.urdf.link_map:
            raise ValueError(f"TCP 参考连杆不存在: {parent}")
        ancestors = self._ancestors(parent)
        required = {self.config["rail_joint"], *self.config["arm_joints"]}
        if not required <= ancestors:
            raise ValueError("TCP 参考连杆必须位于导轨和六个机械臂关节之后")
        if {self.config["target_yaw_joint"], self.config["target_pitch_joint"]} & ancestors:
            raise ValueError("TCP 参考连杆不能随主动靶标的转动关节运动")
        fixed_neighbors = {link: set() for link in self.urdf.link_map}
        for joint in self.urdf.joint_map.values():
            if joint.type == "fixed":
                fixed_neighbors[joint.parent].add(joint.child)
                fixed_neighbors[joint.child].add(joint.parent)
        connected = {self.config["tool_link"]}
        pending = list(connected)
        while pending:
            for link in fixed_neighbors[pending.pop()] - connected:
                connected.add(link)
                pending.append(link)
        if parent not in connected:
            raise ValueError("TCP 参考连杆必须与刀具连杆通过固定关节刚性连接")
        return normalized

    def set_tcp(self, spec: dict | None) -> dict | None:
        """Set an independent TCP atomically, or clear it with None."""
        if spec is None:
            self._tcp_spec = None
            self._tcp_local = None
            self.config.pop("tool_tcp", None)
            return None
        normalized = self.validate_tcp_spec(spec)
        local = local_tcp_transform(normalized)
        self._tcp_spec = copy.deepcopy(normalized)
        self._tcp_local = local.copy()
        self.config["tool_tcp"] = copy.deepcopy(normalized)
        return copy.deepcopy(normalized)

    @property
    def tcp_spec(self) -> dict | None:
        """A detached copy of the configured tool TCP, independent of STS."""
        return copy.deepcopy(self._tcp_spec)

    @property
    def tcp_transform(self) -> np.ndarray | None:
        """Current TCP-to-world pose, or None until the user defines it."""
        if self._tcp_spec is None:
            return None
        return self.transform(self._tcp_spec["parent_link"]) @ self._tcp_local

    @property
    def mount_transform(self) -> np.ndarray:
        return self.transform(self.config["target_mount_link"])
