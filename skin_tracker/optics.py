"""A confirmed CAD optical reference rigidly carried by an attachment link.

The CAD reference is expressed in the attachment root at zero joint angles.
It is converted once into the selected link's local frame. Subsequent queries
evaluate a cached kinematic chain without changing the rendered mechanism.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from functools import partial
import math

import numpy as np
from scipy.spatial.transform import Rotation

from .attachment import AttachedMechanism, _pose, _vector


_AXES = {
    "+X": (1.0, 0.0, 0.0), "-X": (-1.0, 0.0, 0.0),
    "+Y": (0.0, 1.0, 0.0), "-Y": (0.0, -1.0, 0.0),
    "+Z": (0.0, 0.0, 1.0), "-Z": (0.0, 0.0, -1.0),
}


@dataclass(frozen=True)
class _Segment:
    origin: np.ndarray
    angle_index: int | None
    skew: np.ndarray | None = None
    skew_squared: np.ndarray | None = None


class OpticalReference:
    """Pure optical FK for an independently loaded two-axis attachment.

    ``angles_rad`` follows ``attachment.joint_names``, which may differ from
    ``attachment.urdf.actuated_joint_names``. Omission reads the current cfg.
    Queries intentionally do not enforce or clamp joint limits: optimizers must
    apply those bounds, and attachment.update validates executed commands.
    Recreate this object if the URDF structure changes; mount edits are read on
    every query and require no reconstruction.
    """

    def __init__(self, attachment: AttachedMechanism, spec: dict):
        if not isinstance(spec, dict):
            raise ValueError("光学参考配置 spec 必须为对象")
        self.attachment = attachment
        self.spec = copy.deepcopy(spec)
        link = spec.get("link")
        if not isinstance(link, str) or link not in attachment.urdf.link_map:
            raise ValueError(f"光学参考 link 不存在于附加机构: {link}")
        self.link = link
        centre = _vector(spec.get("center_cad_m"), 3, "center_cad_m")
        rpy = _vector(spec.get("frame_cad_rpy_deg"), 3, "frame_cad_rpy_deg")
        if "source" in spec and not isinstance(spec["source"], dict):
            raise ValueError("光学参考 source 必须为元数据字典")
        self.spec.update(link=link, center_cad_m=centre.tolist(), frame_cad_rpy_deg=rpy.tolist())
        self._joint_names = tuple(attachment.joint_names)
        self._cfg_indices = np.array([
            attachment.urdf.actuated_joint_names.index(name) for name in self._joint_names
        ], dtype=int)
        angle_indices = {name: index for index, name in enumerate(self._joint_names)}
        joint_by_child = {joint.child: joint for joint in attachment.urdf.robot.joints}
        reversed_chain = []
        current = link
        visited = set()
        while current != attachment.urdf.base_link:
            if current in visited or current not in joint_by_child:
                raise ValueError(f"光学参考连杆 {link} 无法连接到机构根连杆")
            visited.add(current)
            joint = joint_by_child[current]
            origin = _pose(np.eye(4) if joint.origin is None else joint.origin, f"{joint.name}.origin")
            if joint.type == "fixed":
                segment = _Segment(origin=origin, angle_index=None)
            else:
                if joint.type not in {"revolute", "continuous"} or joint.name not in angle_indices:
                    raise ValueError(f"光学参考链中关节 {joint.name} 不是已声明的独立转动关节")
                axis = _vector(joint.axis, 3, f"{joint.name}.axis")
                length = float(np.linalg.norm(axis))
                if not math.isfinite(length) or length <= 1e-12:
                    raise ValueError(f"光学参考链中关节 {joint.name} 的轴无效")
                x, y, z = axis / length
                skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]], dtype=float)
                segment = _Segment(origin, angle_indices[joint.name], skew, skew @ skew)
            reversed_chain.append(segment)
            current = joint.parent
        self._chain = tuple(reversed(reversed_chain))

        zero_link = self._link_fk(np.zeros(len(self._joint_names)))
        root_optical = np.eye(4)
        root_optical[:3, :3] = Rotation.from_euler("xyz", rpy, degrees=True).as_matrix()
        root_optical[:3, 3] = centre
        link_root = np.eye(4)
        link_root[:3, :3] = zero_link[:3, :3].T
        link_root[:3, 3] = -zero_link[:3, :3].T @ zero_link[:3, 3]
        self._local_optical = link_root @ root_optical
        self._axis = None
        self._axis_vector = None
        self.set_axis(spec.get("receiver_axis"))

    @property
    def axis(self) -> str | None:
        return self._axis

    @property
    def axis_vector(self) -> np.ndarray:
        """Selected direction in the optical frame, useful for one-FK residuals."""
        if self._axis_vector is None:
            raise ValueError("尚未选择光学接收轴，请先确认 +X/-X/+Y/-Y/+Z/-Z")
        return self._axis_vector.copy()

    def set_axis(self, value):
        """Atomically update the selected signed axis and the owned spec."""
        if value is not None and (not isinstance(value, str) or value not in _AXES):
            raise ValueError("receiver_axis 必须为 +X/-X/+Y/-Y/+Z/-Z 或 None")
        vector = None if value is None else np.asarray(_AXES[value], dtype=float)
        self._axis, self._axis_vector = value, vector
        self.spec["receiver_axis"] = value

    def _link_fk(self, angles):
        transform = np.eye(4)
        for segment in self._chain:
            transform = transform @ segment.origin
            if segment.angle_index is not None:
                angle = float(angles[segment.angle_index])
                rotation = (np.eye(3) + math.sin(angle) * segment.skew
                            + (1.0 - math.cos(angle)) * segment.skew_squared)
                transform[:3, :3] = transform[:3, :3] @ rotation
        return transform

    def pose(self, parent_T, angles_rad=None) -> np.ndarray:
        """Return world optical pose; never call update_cfg or change cfg."""
        return self._pose_from_root(self._world_root(parent_T), angles_rad)

    def _world_root(self, parent_T):
        return _pose(parent_T, "parent_T") @ self.attachment.mount_transform

    def _pose_from_root(self, world_root, angles_rad):
        if angles_rad is None:
            angles = self.attachment.cfg[self._cfg_indices]
        else:
            angles = _vector(angles_rad, len(self._joint_names), "angles_rad")
        return world_root @ self._link_fk(angles) @ self._local_optical

    def direction(self, parent_T, angles_rad=None) -> np.ndarray:
        """Return the chosen receiver axis as a world-space unit vector."""
        direction = self.pose(parent_T, angles_rad)[:3, :3] @ self.axis_vector
        return direction / np.linalg.norm(direction)


def _bind_pose(optics, parent_T):
    """Hold one validated mount fixed for one solve, respecting custom FK."""
    pose = optics.pose
    if getattr(pose, "__func__", None) is OpticalReference.pose:
        return partial(optics._pose_from_root, optics._world_root(parent_T))
    return partial(pose, parent_T)
