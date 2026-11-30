"""A fixed tracker base with an articulated, explicitly defined optical head."""
from __future__ import annotations

import copy

import numpy as np

from .attached_aim import evaluate_attached_aim, solve_attached_aim
from .attachment import AttachedMechanism, _pose, _vector
from .optics import OpticalReference


def _angles(mechanism):
    indices = [mechanism.urdf.actuated_joint_names.index(name) for name in mechanism.joint_names]
    return mechanism.cfg[indices]


def _legal_angles(mechanism, values):
    angles = _vector(values, 2, "关节角 angles_rad")
    for i in range(2):
        lower, upper = mechanism.joint_limits(i)
        if lower is not None:
            if angles[i] < lower - 1e-9 or angles[i] > upper + 1e-9:
                raise ValueError(f"关节 {mechanism.joint_names[i]} 的角度超出 URDF 限位")
            angles[i] = np.clip(angles[i], lower, upper)
    return angles


class TrackerModel:
    """Keep the tracker anchor fixed while its original URDF joints rotate.

    ``position_m`` is the zero-pose optical anchor, not the moving optical
    centre. The configured mount supplies that CAD-to-anchor alignment; this
    class never recentres or reorients the exported model. All joint methods
    use radians in ``mechanism.joint_names`` order. ``spec`` is an owned,
    normalized configuration updated by public controls for persistence.
    """

    def __init__(self, spec: dict, position_m):
        if not isinstance(spec, dict):
            raise ValueError("跟踪仪配置必须为对象")
        auto = spec.get("auto_aim", True)
        if not isinstance(auto, bool):
            raise ValueError("跟踪仪 auto_aim 必须为 true 或 false")
        position = _vector(position_m, 3, "tracker_position_m")
        if not isinstance(spec.get("optical"), dict):
            raise ValueError("跟踪仪配置必须包含 optical 光学参考")
        self.mechanism = AttachedMechanism(spec)
        self.optics = OpticalReference(self.mechanism, spec["optical"])
        self.spec = self.mechanism.spec
        self.spec["optical"] = copy.deepcopy(self.optics.spec)
        self._position = position
        self._auto_aim = False
        self.auto_aim = auto if self.optics.axis is not None else False

    @property
    def auto_aim(self) -> bool:
        return self._auto_aim

    @auto_aim.setter
    def auto_aim(self, value):
        if not isinstance(value, bool):
            raise ValueError("跟踪仪 auto_aim 必须为 true 或 false")
        if value and self.optics.axis is None:
            raise ValueError("请先选择跟踪仪出光轴，再启用自动对准")
        self._auto_aim = value
        self.spec["auto_aim"] = value

    @property
    def position(self) -> np.ndarray:
        return self._position.copy()

    def set_position(self, position_m):
        """Move only the base anchor, retaining joint angles and mount frames."""
        self._position = _vector(position_m, 3, "tracker_position_m")

    @property
    def parent_transform(self) -> np.ndarray:
        transform = np.eye(4)
        transform[:3, 3] = self._position
        return transform

    @property
    def angles(self) -> np.ndarray:
        return _angles(self.mechanism)

    def update(self, angles_rad) -> np.ndarray:
        """Execute a validated command and retain its angles in saved spec."""
        self.mechanism.update(angles_rad)
        angles = self.angles
        self.spec["initial_joint_deg"] = np.rad2deg(angles).tolist()
        return angles

    @property
    def optical_center(self) -> np.ndarray:
        return self.optics.pose(self.parent_transform)[:3, 3].copy()

    @property
    def root_transform(self) -> np.ndarray:
        return self.mechanism.world_transform(self.parent_transform)

    def aim_at(self, world_point):
        """Explicitly aim and execute a command, independent of auto mode."""
        result = solve_attached_aim(self.optics, self.parent_transform, world_point, self.angles)
        self.update([result.yaw, result.pitch])
        # Report the executed configuration, including inclusive-limit clamps.
        return self.evaluate(world_point)

    def evaluate(self, world_point):
        """Measure actual pointing; no selected axis has no defined error."""
        if self.optics.axis is None:
            return None
        return evaluate_attached_aim(self.optics, self.parent_transform, world_point, self.angles)

    def set_axis(self, signed_axis):
        self.optics.set_axis(signed_axis)
        self.spec["optical"] = copy.deepcopy(self.optics.spec)
        if signed_axis is None:
            self.auto_aim = False


def aim_tracking_pair(sts_optics, sts_parent, tracker: TrackerModel, sts_angles,
                      sts_auto: bool = True):
    """Couple both moving optical centres, then evaluate the final two poses.

    The STS input angles are authoritative in manual mode. A manual side is
    still evaluated when its signed axis is known; an unknown axis returns
    ``None`` while its centre remains available to the other mechanism.
    Up to six alternating pure-FK solves account for small axis offsets.
    Commands are committed only after final evaluation, so malformed input or
    coincident centres do not leave either mechanism half updated. The tracker
    anchor and both mounting transforms are never changed here.
    """
    if not isinstance(sts_auto, bool):
        raise ValueError("sts_auto 必须为 true 或 false")
    parent = _pose(sts_parent, "sts_parent")
    sts_mechanism = sts_optics.attachment
    q_sts = _legal_angles(sts_mechanism, sts_angles)
    q_tracker = tracker.angles
    tracker_parent = tracker.parent_transform
    move_sts = sts_auto and sts_optics.axis is not None
    move_tracker = tracker.auto_aim and tracker.optics.axis is not None

    def centres():
        return (sts_optics.pose(parent, q_sts)[:3, 3],
                tracker.optics.pose(tracker_parent, q_tracker)[:3, 3])

    def evaluate_final():
        sts_centre, tracker_centre = centres()
        # Even without selected axes, a common optical centre cannot define a
        # tracking segment. Check this once rather than returning a fake zero.
        if np.linalg.norm(sts_centre - tracker_centre) <= 1e-12:
            raise ValueError("激光跟踪仪与 STS 光心重合，无法定义对准方向")
        sts_result = (evaluate_attached_aim(sts_optics, parent, tracker_centre, q_sts)
                      if sts_optics.axis is not None else None)
        tracker_result = (evaluate_attached_aim(tracker.optics, tracker_parent, sts_centre, q_tracker)
                          if tracker.optics.axis is not None else None)
        return sts_result, tracker_result

    # Validate the initial centres before attempting any iteration.
    evaluate_final()
    for _ in range(6 if move_sts and move_tracker else 1):
        before_sts, before_tracker = q_sts.copy(), q_tracker.copy()
        if move_sts:
            tracker_centre = tracker.optics.pose(tracker_parent, q_tracker)[:3, 3]
            result = solve_attached_aim(sts_optics, parent, tracker_centre, q_sts)
            q_sts = np.array([result.yaw, result.pitch])
        if move_tracker:
            sts_centre = sts_optics.pose(parent, q_sts)[:3, 3]
            result = solve_attached_aim(tracker.optics, tracker_parent, sts_centre, q_tracker)
            q_tracker = np.array([result.yaw, result.pitch])
        results = evaluate_final()
        if (not move_sts or results[0].reachable) and (not move_tracker or results[1].reachable):
            break
        if max(np.linalg.norm(q_sts - before_sts), np.linalg.norm(q_tracker - before_tracker)) <= 1e-10:
            break

    # Recompute from the final two centres, never reuse a result whose target
    # was the other mechanism's earlier optical centre.
    results = evaluate_final()
    old_sts, old_tracker = _angles(sts_mechanism), tracker.angles
    old_tracker_initial = copy.deepcopy(tracker.spec.get("initial_joint_deg"))
    try:
        sts_mechanism.update(q_sts)
        tracker.update(q_tracker)
    except Exception:
        sts_mechanism.update(old_sts)
        tracker.mechanism.update(old_tracker)
        tracker.spec["initial_joint_deg"] = old_tracker_initial
        raise
    return results
