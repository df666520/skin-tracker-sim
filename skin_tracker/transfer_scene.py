"""Private workcell and optical continuation for an RRT* simulator transfer."""
from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from .config import WORKPIECE_CLEARANCE_KEY, vector
from .model import WorkcellModel
from .multistation_engine import _nearby_aim
from .multistation_geometry import capture_safety, validate_workpiece_clearance_mm
from .multistation_ui import live_config
from .tracker import aim_tracking_pair


def _optical_pair(model):
    sts, tracker = model.attachment, model.tracker_device
    if (sts is None or tracker is None or model.optics is None or
            not model.optics.axis or not tracker.optics.axis):
        raise ValueError("转移规划需要已配置光学中心和有向轴的 STS 与激光跟踪仪")
    return sts, tracker


def _tool_point(model):
    pose = model.tcp_transform
    if pose is None:
        pose = model.transform(model.tcp_reference_link)
    return pose[:3, 3].tolist()


def capture_endpoint(sim):
    """Capture a rendered state on the simulator thread, including both head windings."""
    _, tracker = _optical_pair(sim.model)
    return dict(rail_m=float(sim.rail), arm_deg=np.asarray(sim.arm).tolist(),
                sts_rad=[float(sim.yaw), float(sim.pitch)], tracker_rad=tracker.angles.tolist(),
                tcp_world_m=_tool_point(sim.model), phase="transfer")


def capture_transfer_scene(sim):
    """Freeze live CAD and FK inputs. Test the whole beam, even near the windows."""
    _optical_pair(sim.model)
    clearance = validate_workpiece_clearance_mm(sim.config.get(WORKPIECE_CLEARANCE_KEY, 0.))
    snapshot = capture_safety(sim)
    settings = {**snapshot.settings, "start_margin_mm": 0., "end_margin_mm": 0.}
    return live_config(sim), replace(snapshot, settings=settings, workpiece_clearance_mm=clearance)


def _heads(record):
    return (vector(record["sts_rad"], 2, "STS 关节角"),
            vector(record["tracker_rad"], 2, "跟踪仪关节角"))


def _configuration(record):
    return np.r_[vector([record["rail_m"]], 1, "导轨位置"),
                 vector(record["arm_deg"], 6, "机械臂关节角")]


class TransferScene:
    """A worker-owned physical model; every accepted record is directly replayable."""

    def __init__(self, config, safety_factory, start, goal, *, collision_only=False):
        self.start, self.goal = _configuration(start), _configuration(goal)
        self.start_heads, self.goal_heads = _heads(start), _heads(goal)
        if (np.array_equal(self.start, self.goal) and
                not np.allclose(self.start_heads, self.goal_heads, rtol=0., atol=1e-8)):
            raise ValueError("起终点导轨与机械臂位置相同，但两端光学关节不同，请重新采集")
        self.model = WorkcellModel(config)
        self.collision_only = collision_only
        if collision_only:
            if not np.allclose(self.start_heads, self.goal_heads, rtol=0., atol=1e-8):
                raise ValueError("论文模式转移时测量机构的关节角应保持不变")
            for device, angles in zip((self.model.attachment, self.model.tracker_device), self.start_heads):
                if device is not None:
                    device.update(angles)
        else:
            self.sts, self.tracker = _optical_pair(self.model)
            self.tracker.auto_aim = True
            self.head_axes = self.model.optics.axis_vector, self.tracker.optics.axis_vector
            limits = [head.joint_limits(i) for head in (self.sts, self.tracker.mechanism)
                      for i in range(2)]
            self.head_limits = (np.array([-np.inf if a is None else a for a, _ in limits]),
                                np.array([np.inf if b is None else b for _, b in limits]))
        bounds = [config["rail_limits_m"]]
        for i, name in enumerate(config["arm_joints"], 1):
            lo, hi = self.model.joint_limits(name)
            # A continuous joint has no physical stop. Sample a finite search
            # window around both commanded windings, keeping their exact values.
            bounds.append((min(self.start[i], self.goal[i]) - 180.,
                           max(self.start[i], self.goal[i]) + 180.)
                          if lo is None else np.rad2deg([lo, hi]))
        self.lower, self.upper = np.asarray(bounds).T
        self.safety = safety_factory(self.model)

    def _solve_heads(self, parent, prior):
        reference = SimpleNamespace(sts=prior[0], tracker=prior[1])
        try:
            nearby = _nearby_aim((self.model.optics, self.tracker.optics),
                                 (parent, self.tracker.parent_transform), self.head_axes,
                                 self.head_limits, reference)
        except (ValueError, np.linalg.LinAlgError):
            nearby = None
        if nearby is not None:
            return nearby
        self.tracker.update(prior[1])
        a, b = aim_tracking_pair(self.model.optics, parent, self.tracker, prior[0])
        if a is None or b is None or not a.reachable or not b.reachable:
            raise ValueError("STS 与跟踪仪光轴无法同时对准")
        return np.array([a.yaw, a.pitch]), np.array([b.yaw, b.pitch])

    def validate_state(self, q, previous):
        """Validate after posing *all* links; continue from this edge's actual head angles."""
        q = vector(q, 7, "导轨与机器人关节")
        if np.any(q < self.lower-1e-9) or np.any(q > self.upper+1e-9):
            return None, "导轨或机器人关节超出规划范围"
        self.model.update(q[0], q[1:])
        if self.collision_only:
            reason = self.safety(None, None, "transfer")
            if reason:
                return None, reason
            return dict(rail_m=float(q[0]), arm_deg=q[1:].tolist(),
                        sts_rad=self.start_heads[0].tolist(), tracker_rad=self.start_heads[1].tolist(),
                        tcp_world_m=_tool_point(self.model), phase="transfer"), None
        parent = self.model.transform(self.sts.parent_link)
        prior = _heads(previous) if previous is not None else None
        try:
            if np.array_equal(q, self.start):
                heads = self.start_heads
            elif np.array_equal(q, self.goal):
                heads = self.goal_heads
            else:
                heads = self._solve_heads(parent, self.start_heads if prior is None else prior)
            # A branch flip must not become an instantaneous unverified motion.
            # Use unwrapped actuator coordinates, including axes with hard stops.
            if prior is not None and np.max(np.abs(np.subtract(heads, prior))) > np.deg2rad(10.):
                return None, "光学关节不连续（相邻采样变化超过 10°）"
            self.sts.update(heads[0])
            self.tracker.update(heads[1])
            recv = self.model.optics.pose(parent, heads[0])
            emit = self.tracker.optics.pose(self.tracker.parent_transform, heads[1])
            beam = recv[:3, 3] - emit[:3, 3]
            length = np.linalg.norm(beam)
            if length <= 1e-12:
                return None, "光心重合"
            beam /= length
            if (np.linalg.norm(emit[:3, :3] @ self.head_axes[1] - beam) > 1.01e-8 or
                    np.linalg.norm(recv[:3, :3] @ self.head_axes[0] + beam) > 1.01e-8):
                return None, "光轴未对准，请启用 STS 和跟踪仪自动对准后重新采集位姿"
        except ValueError as exc:
            return None, f"光学关节或对准无效：{exc}"
        reason = self.safety(emit[:3, 3], recv[:3, 3], "transfer")
        if reason:
            return None, reason
        return dict(rail_m=float(q[0]), arm_deg=q[1:].tolist(),
                    sts_rad=heads[0].tolist(), tracker_rad=heads[1].tolist(),
                    tcp_world_m=_tool_point(self.model), phase="transfer"), None


def plan_scene_transfer(config, safety_factory, start, goal, *, options=None, cancelled=None,
                        progress=None, collision_only=False):
    from .transfer_rrt import plan_transfer

    scene = TransferScene(config, safety_factory, start, goal, collision_only=collision_only)
    return plan_transfer(scene.start, scene.goal, np.column_stack((scene.lower, scene.upper)),
                         scene.validate_state, options=options, cancelled=cancelled, progress=progress)
