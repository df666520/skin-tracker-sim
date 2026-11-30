"""Serialized TCP-gizmo following for simulation, with bounded joint motion.

The asynchronous Viser callback only captures the newest target and queues one
wake-up token. All IK, simulator changes and GUI writes happen on the app thread.
This does not perform collision checking or control a physical robot.
"""
from __future__ import annotations

from .menu_layout import menu_folder, menu_help

import copy
import threading
import uuid

import numpy as np
from scipy.spatial.transform import Rotation

from .kinematics import matrix_to_wxyz
from .trajectory import RobotKinematics


DRAG_MODES = {"仅位置 XYZ": "position", "完整位姿 XYZ + 旋转": "pose"}


class TCPDragController:
    def __init__(self, sim):
        self.sim = sim
        self.enabled = False
        self.mode = "position"
        self.max_step_deg = 2.
        self.speed_deg_s = 30.
        self.max_solution_jump_deg = 25.
        self.last_result = None
        self._kin = None
        self._reference = None
        self._rail = None
        self._last_arm = None
        self._goal_arm = None
        self._target = None
        self._needs_solve = False
        self._has_target = False
        self._lock = threading.Lock()
        self._controller_id = uuid.uuid4().hex
        self._generation = 0
        self._latest = None
        self._wake_queued = False
        self.gizmo = sim.server.scene.add_transform_controls(
            "/tool_tcp/drag", scale=.18, line_width=2., disable_rotations=True,
            depth_test=False, visible=False)

        @self.gizmo.on_update
        async def capture(event):
            # No awaits: Viser preserves gesture order on its event loop.
            if event.client_id is None:
                return
            position = np.asarray(event.target.position, dtype=float).copy()
            quaternion = np.asarray(event.target.wxyz, dtype=float).copy()
            with self._lock:
                if not self.enabled:
                    return
                self._latest = (position, quaternion)
                if not self._wake_queued:
                    self._wake_queued = True
                    sim.events.put(("drag:target", {"controller": self._controller_id,
                                                   "generation": self._generation}))

        g = sim.server.gui
        with menu_folder(sim,"拖动 TCP 跟随", expand_by_default=False):
            self.enable_ui = sim.watch(g.add_checkbox("启用 TCP 拖动", False), "drag:enable")
            self.mode_ui = sim.watch(g.add_dropdown("拖动约束", list(DRAG_MODES)), "drag:mode")
            self.step_ui = sim.watch(g.add_number("单帧关节变化上限 / °", self.max_step_deg,
                                                  min=.1, max=10., step=.1), "drag:step")
            self.speed_ui = sim.watch(g.add_number("跟随关节速度上限 / °/s", self.speed_deg_s,
                                                   min=1., max=180., step=1.), "drag:speed")
            self.reset_button = sim.button("目标回到当前 TCP", "drag:reset")
            self.status_ui = g.add_markdown("默认关闭。设置 TCP 后启用，在三维视图中拖动坐标轴。")
            menu_help(self.sim,"导轨固定；不可达目标保持最后有效姿态。大幅改变解支会被拒绝，请分段拖动。"
                           "碰撞结果见碰撞与断光检测面板；随动不自动避障。")
        self.update()

    @property
    def active(self):
        return self.enabled and (self._needs_solve or self._goal_arm is not None)

    def _current_reference(self):
        return (id(self.sim.model), self.sim.model.tcp_spec,
                self.sim.config.get("robot_urdf"), tuple(self.sim.config.get("arm_joints", ())))

    def _discard_targets(self):
        with self._lock:
            self._generation += 1
            self._latest = None
            self._wake_queued = False
        self._goal_arm = None
        self._needs_solve = False
        self._has_target = False
        self.last_result = None

    def _stop_other_motion(self):
        self.sim.stop()
        execution = getattr(self.sim, "execution", None)
        if execution is not None:
            execution.manual_stop("已切换到 TCP 拖动，请重新规划后执行轨迹。")
        geometry = getattr(self.sim, "geometry", None)
        if geometry is not None:
            geometry.set_pick(None)

    def _show_pose(self, pose):
        self.gizmo.position = tuple(pose[:3, 3])
        self.gizmo.wxyz = tuple(matrix_to_wxyz(pose[:3, :3]))

    def _reset_current(self):
        # Snapshot from authoritative joint values, even if render is pending.
        kin = RobotKinematics(self.sim.model)
        pose = kin.pose(self.sim.rail, self.sim.arm)
        self._discard_targets()
        self._kin = kin
        self._reference = copy.deepcopy(self._current_reference())
        self._rail = float(self.sim.rail)
        self._last_arm = np.asarray(self.sim.arm, float).copy()
        self._target = pose
        self._show_pose(pose)
        self.status_ui.content = "目标已放到当前 TCP；拖动坐标轴开始跟随。"

    def invalidate(self, reason="TCP 或机器人状态已改变，请重新启用拖动。"):
        self.enabled = False
        self._discard_targets()
        self._kin = None
        self._reference = None
        self.enable_ui.value = False
        self.gizmo.visible = False
        self.status_ui.content = reason

    def manual_stop(self, reason="已停止 TCP 拖动，机器人保持当前位置。"):
        self.invalidate(reason)

    def _matches(self):
        return (self._reference == self._current_reference()
                and abs(float(self.sim.rail) - self._rail) <= 1e-9
                and np.allclose(self.sim.arm, self._last_arm, atol=1e-8, rtol=0))

    def dispatch(self, action, value=None):
        action = action.removeprefix("drag:")
        if action == "enable":
            if not isinstance(value, bool):
                raise ValueError("TCP 拖动开关必须为布尔值")
            if not value:
                self.invalidate("已关闭 TCP 拖动。")
                return
            # Validate before interrupting an existing motion.
            try:
                self._reset_current()
            except Exception:
                self.enable_ui.value = self.enabled
                raise
            self._stop_other_motion()
            self.enabled = True
            self.enable_ui.value = True
            self.gizmo.visible = True
        elif action == "mode":
            mode = DRAG_MODES.get(value, value)
            if mode not in DRAG_MODES.values():
                raise ValueError("拖动约束仅支持 position / pose")
            self.mode = mode
            self.mode_ui.value = next(label for label, key in DRAG_MODES.items() if key == mode)
            self.gizmo.disable_rotations = mode == "position"
            if self.sim.model.tcp_spec is not None:
                self._reset_current()
        elif action == "reset":
            self._reset_current()
            if self.enabled:
                self._stop_other_motion()
        elif action in {"step", "speed"}:
            number = float(value)
            maximum = 10. if action == "step" else 180.
            if isinstance(value, bool) or not np.isfinite(number) or not 0 < number <= maximum:
                raise ValueError(f"跟随参数必须在 (0,{maximum:g}] 内")
            if action == "step":
                self.max_step_deg = number
                self.step_ui.value = number
            else:
                self.speed_deg_s = number
                self.speed_ui.value = number
        elif action == "target":
            if not isinstance(value, dict):
                return
            with self._lock:
                if (not self.enabled or value.get("controller") != self._controller_id
                        or value.get("generation") != self._generation):
                    return
                latest = self._latest
                self._latest = None
                self._wake_queued = False
            if latest is None:
                return
            if not self._matches():
                self.invalidate()
                return
            position, quaternion = latest
            if (position.shape != (3,) or quaternion.shape != (4,)
                    or not np.isfinite(position).all() or not np.isfinite(quaternion).all()
                    or np.linalg.norm(quaternion) < 1e-12):
                self._goal_arm = None
                self._needs_solve = False
                self.status_ui.content = "拖动目标无效，保持最后有效姿态。"
                return
            target = np.eye(4)
            target[:3, 3] = position
            target[:3, :3] = Rotation.from_quat(quaternion[[1, 2, 3, 0]]).as_matrix()
            if self.mode == "position":
                target[:3, :3] = self._kin.pose(self._rail, self.sim.arm)[:3, :3]
            self._stop_other_motion()
            self._target = target
            self._has_target = True
            self._needs_solve = True
            self._goal_arm = None

    def tick(self, dt):
        if not self.enabled:
            return False
        dt = float(dt)
        if not np.isfinite(dt) or dt < 0:
            raise ValueError("TCP 拖动时间步必须为有限非负数")
        if not self._matches():
            self.invalidate()
            return False
        if self._needs_solve:
            self._needs_solve = False
            result = self._kin.solve(self._target, self._rail, self.sim.arm,
                                     constraint=self.mode, multi_seed=False, max_nfev=60)
            self.last_result = result
            if not result.success:
                self._goal_arm = None
                self.status_ui.content = (f"目标不可达，保持最后有效姿态。位置残差 {result.position_error_m * 1000:.3f} mm"
                                          + (f"，姿态残差 {result.orientation_error_deg:.3f}°。" if self.mode == "pose" else "。"))
                return False
            jump = float(np.max(np.abs(result.arm_deg - self.sim.arm)))
            if jump > self.max_solution_jump_deg:
                self._goal_arm = None
                self.status_ui.content = (f"解的关节变化 {jump:.1f}° 超过连续跟随上限 {self.max_solution_jump_deg:g}°，"
                                          "保持最后有效姿态；请分段拖动。")
                return False
            self._goal_arm = result.arm_deg.copy()
        if self._goal_arm is None:
            return False
        difference = self._goal_arm - self.sim.arm
        maximum = float(np.max(np.abs(difference)))
        step = min(self.max_step_deg, self.speed_deg_s * min(dt, .1))
        alpha = 1. if maximum < 1e-10 else min(1., step / maximum)
        if alpha == 0:
            return True
        self.sim.arm = np.asarray(self.sim.arm) + difference * alpha
        self._last_arm = self.sim.arm.copy()
        self.sim.dirty = True
        self.sim.phase = "TCP 拖动跟随"
        actual = self._kin.pose(self._rail, self.sim.arm)
        position_error = float(np.linalg.norm(actual[:3, 3] - self._target[:3, 3]))
        text = f"{'已跟随' if alpha == 1 else '正在平滑跟随'} · 位置偏差 {position_error * 1000:.3f} mm"
        if self.mode == "pose":
            orientation_error = np.rad2deg(Rotation.from_matrix(actual[:3, :3] @ self._target[:3, :3].T).magnitude())
            text += f" · 姿态偏差 {orientation_error:.3f}°"
        self.status_ui.content = text
        if alpha == 1:
            self._goal_arm = None
        return True

    def update(self):
        """Refresh after render; robot/STS/tracker updates remain app-owned."""
        available = self.sim.model.tcp_spec is not None
        self.enable_ui.disabled = not available
        self.reset_button.disabled = not available
        if self.enabled and (not available or not self._matches()):
            self.invalidate()
        self.gizmo.visible = self.enabled and available
        if available and not self._has_target:
            pose = self.sim.model.tcp_transform
            if pose is not None:
                self._show_pose(pose)
