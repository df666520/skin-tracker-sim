"""Cancelable path planning and main-thread simulation playback.

The worker owns a detached kinematics snapshot and arrays. It communicates only
through the simulator event queue; live URDFs, renderer handles and GUI controls
are used exclusively by the simulation thread.
"""
from __future__ import annotations

from .menu_layout import menu_folder, menu_help

import copy
import hashlib
import json
import threading
import uuid

import numpy as np

from .path_pose import path_poses
from .trajectory import RobotKinematics, plan_path


MODES = {"仅 TCP 位置 XYZ": "position", "位置 + TCP Z 轴同向法向": "normal",
         "完整 TCP 位姿": "pose"}


def _worker(planner, kin, points, rotations, rail, seed, constraint,
            events, job_id, cancel):
    """No simulator/controller reference is passed into the worker."""
    def progress(done, total):
        events.put(("exec:progress", {"job_id": job_id, "done": done, "total": total}))
    try:
        plan = planner(kin, points, rotations, rail, seed, constraint=constraint,
                       progress_callback=progress, cancel_event=cancel)
        events.put(("exec:done", {"job_id": job_id, "plan": plan}))
    except Exception as exc:
        events.put(("exec:error", {"job_id": job_id, "message": str(exc)}))


def _json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return str(value)


class ExecutionController:
    """App contract: dispatch ``exec:*``, then call tick(dt) before demo motion.

    Call invalidate after changing TCP, workpiece, selected path or robot data.
    Call manual_stop before any other motion control. A stopped successful plan
    can be restarted through a fresh, explicitly labelled approach motion.
    """

    def __init__(self, sim):
        self.sim = sim
        self.stage = "idle"
        self.playing = False
        self.planning = False
        self.plan = None
        self._kin = None
        self._job_id = None
        self._cancel = None
        self._thread = None
        self._snapshot = None
        self._fingerprint = None
        self._distance = 0.
        self._entry_elapsed = 0.
        self._entry_duration = 0.
        self._entry_start = None
        self._last_command = None
        self._check_elapsed = 0.
        self._button_state = None
        self.mode = "position"
        self.speed_mm_s = 30.
        self.entry_speed_deg_s = 15.
        self.failure_marker = sim.server.scene.add_icosphere(
            "/execution/failure", radius=.008, color=(255, 45, 60), visible=False)
        self.failure_label = sim.server.scene.add_label(
            "/execution/failure_label", "", visible=False)
        self.gui()

    @property
    def active(self):
        return self.playing or self.planning

    @property
    def paused(self):
        return self.stage in {"entry", "path"} and not self.playing

    def gui(self):
        g = self.sim.server.gui
        with menu_folder(self.sim,"轨迹执行", expand_by_default=True):
            self.mode_ui = self.sim.watch(g.add_dropdown("执行约束", list(MODES)), "exec:mode")
            self.speed_ui = self.sim.watch(g.add_number("沿轨迹速度 / mm/s", self.speed_mm_s,
                min=.1, max=500., step=1.), "exec:speed")
            self.entry_speed_ui = self.sim.watch(g.add_number("入轨关节速度上限 / °/s",
                self.entry_speed_deg_s, min=.1, max=60., step=1.), "exec:entry_speed")
            self.plan_button = self.sim.button("规划当前所选轨迹", "exec:plan")
            self.cancel_button = self.sim.button("取消规划", "exec:cancel", disabled=True)
            self.play_button = self.sim.button("开始执行", "exec:play", disabled=True)
            self.stop_button = self.sim.button("停止执行", "exec:stop", disabled=True)
            self.progress_ui = g.add_progress_bar(0.)
            self.status_ui = g.add_markdown("在“蒙皮边界与轨迹”中选择已保存轨迹，先规划，再开始执行。")
            menu_help(self.sim,"导轨固定在开始规划时的位置。入轨阶段为限速关节空间定位，随后按轨迹弧长播放。"
                           "仅位置模式不约束姿态；法向模式约束 TCP +Z，绕 Z 转角自由。"
                           "规划检查运动学与关节限位；运动中的碰撞和遮挡结果见检测面板，不自动避障。")
        self._sync_buttons()

    def _sync_buttons(self):
        busy = self._thread is not None and self._thread.is_alive()
        state = (busy, self.planning, self.playing, self.plan is not None, self.stage)
        if state == self._button_state:
            return
        self._button_state = state
        self.plan_button.disabled = busy or self.playing
        self.cancel_button.disabled = not self.planning
        self.play_button.disabled = self.plan is None or self.planning
        self.play_button.label = "暂停执行" if self.playing else ("继续执行" if self.paused else "开始执行")
        self.stop_button.disabled = not (self.playing or self.paused or self.planning)

    def _report(self, message):
        self.status_ui.content = message
        self._sync_buttons()

    def _selected(self):
        geometry = self.sim.geometry
        choice = getattr(geometry, "currentpath_choice", None)
        if choice is None:
            choice = getattr(geometry, "path_choice", None)
        key = getattr(choice, "value", choice)
        path = geometry.path_map.get(key)
        if path is None:
            raise ValueError("请先选择一条已保存轨迹")
        target = self.sim.scene.geometry_targets().get(path.get("target", "skin"))
        if target is None:
            raise ValueError("轨迹对应的蒙皮模型当前不可用")
        world = np.asarray(target["world_transform"], float) @ np.asarray(target["source_to_local"], float)
        return path, target, world

    def _current_fingerprint(self):
        path, target, world = self._selected()
        config = self.sim.config
        data = {"path": path, "world": world, "mesh": target.get("mesh_path"),
                "tcp": self.sim.model.tcp_spec, "mode": self.mode,
                "robot": {k: config.get(k) for k in ("robot_urdf", "arm_joints", "rail_joint", "rail_limits_m", "robot_base_rpy_deg", "rail_installation")}}
        return hashlib.sha256(json.dumps(data, ensure_ascii=False, sort_keys=True,
            separators=(",", ":"), default=_json_default).encode("utf-8")).hexdigest()

    def _state_matches(self, state):
        return (state is not None and abs(float(self.sim.rail) - state[0]) <= 1e-9
                and np.allclose(np.asarray(self.sim.arm), state[1], atol=1e-8, rtol=0))

    def _hide_failure(self):
        self.failure_marker.visible = False
        self.failure_label.visible = False

    def cancel_planning(self):
        if self._cancel is not None:
            self._cancel.set()
        self._job_id = None
        self.planning = False
        self.progress_ui.animated = False
        if self.stage == "planning":
            self.stage = "idle"
        self._sync_buttons()

    def stop(self):
        """Keep the robot where it is; a restart performs a new approach."""
        self.cancel_planning()
        self.playing = False
        self.stage = "ready" if self.plan is not None else "idle"
        self._distance = 0.
        self._entry_elapsed = 0.
        self.progress_ui.value = 0.
        self._last_command = None
        self._report("已停止，机器人保持当前位置。" + ("再次开始将重新入轨。" if self.plan is not None else ""))

    def pause(self):
        if self.playing:
            self.playing = False
            self._report("已暂停；继续执行时从当前位置和进度恢复。")

    def invalidate(self, reason="轨迹或场景已改变，请重新规划"):
        self.cancel_planning()
        self.playing = False
        self.plan = None
        self._kin = None
        self._fingerprint = None
        self._last_command = None
        self.stage = "idle"
        self._distance = 0.
        self.progress_ui.value = 0.
        self._hide_failure()
        self._report(reason)

    def manual_stop(self, reason="已切换到手动操作，请重新规划"):
        self.invalidate(reason)

    def _begin_plan(self):
        if self._thread is not None and self._thread.is_alive():
            raise ValueError("上一轮规划仍在结束，请稍后再规划")
        self.invalidate("正在准备规划…")
        path, target, world = self._selected()
        path = copy.deepcopy(path)
        kin = RobotKinematics(self.sim.model)
        rail, arm = float(self.sim.rail), np.asarray(self.sim.arm, float).copy()
        pose = kin.pose(rail, arm)
        points, rotations = path_poses(path, world, mode=self.mode,
                                       fixed_rotation=pose[:3, :3])
        if len(points) < 2:
            raise ValueError("轨迹至少需要两个点")
        topology = getattr(self.sim.geometry, "topologies", {}).get(path.get("target", "skin"))
        if (topology and path.get("mesh_sha256")
                and path["mesh_sha256"] != topology.get("source", {}).get("mesh_sha256")):
            raise ValueError("轨迹与当前蒙皮模型不匹配，请重新生成轨迹")
        fingerprint = self._current_fingerprint()
        self._snapshot = {"fingerprint": fingerprint, "start": (rail, arm.copy()),
                          "points": points.copy(), "path_name": path.get("name", path.get("id", "轨迹"))}
        self._kin = kin
        self._cancel = threading.Event()
        self._job_id = uuid.uuid4().hex
        self.planning = True
        self.stage = "planning"
        self.progress_ui.value = 0.
        self.progress_ui.animated = True
        self._thread = threading.Thread(target=_worker, daemon=True,
            name="trajectory-planner", args=(plan_path, kin, points.copy(), rotations.copy(),
                rail, arm.copy(), self.mode, self.sim.events, self._job_id, self._cancel))
        self._thread.start()
        self._report(f"正在规划 **{self._snapshot['path_name']}**；导轨固定 {rail:.3f} m。")

    def _result_is_current(self, payload):
        if not self.planning or payload.get("job_id") != self._job_id:
            return False
        try:
            valid = (self._current_fingerprint() == self._snapshot["fingerprint"]
                     and self._state_matches(self._snapshot["start"]))
        except Exception:
            valid = False
        if not valid:
            self.invalidate("规划期间场景、轨迹或机器人位置已改变，已丢弃过期结果。")
        return valid

    def _accept_result(self, payload):
        if not self._result_is_current(payload):
            return
        plan = payload["plan"]
        self.planning = False
        self._job_id = None
        self.progress_ui.animated = False
        if not plan.success or getattr(plan, "cancelled", False):
            self.plan = None
            self.stage = "failed"
            index = plan.failed_index
            points = self._snapshot["points"]
            if index is not None and 0 <= index < len(points):
                self.failure_marker.position = points[index]
                self.failure_marker.visible = True
                self.failure_label.position = points[index] + [0, 0, .02]
                self.failure_label.text = f"规划失败：原轨迹第 {index + 1} 点"
                self.failure_label.visible = True
            suffix = f"；失败点 {index + 1}" if index is not None else ""
            self._report(f"规划未通过{suffix}：{plan.message}。未完成的轨迹不会执行。")
            return
        distance = np.asarray(plan.distance_m, float)
        joints = np.asarray(plan.arm_deg, float)
        if (len(distance) < 2 or joints.shape != (len(distance), 6)
                or not np.isfinite(joints).all() or not np.isfinite(distance).all()
                or abs(distance[0]) > 1e-9 or np.any(np.diff(distance) <= 0)):
            self.stage = "failed"
            self._report("规划输出不能按弧长播放：路径需至少两个点，且不能包含零长度的姿态变化段。")
            return
        self.plan = plan
        self._fingerprint = self._snapshot["fingerprint"]
        self.stage = "ready"
        self.progress_ui.value = 100.
        self._report(f"规划完成：{len(distance)} 个执行点，长度 {distance[-1] * 1000:.1f} mm。"
                     f"{self._residual_text()} 点击开始后先进行关节空间入轨定位。")

    def _residual_text(self):
        if self.plan is None:
            return ""
        text = f"最大位置残差 {self.plan.max_position_error_m * 1000:.3f} mm"
        if self.mode != "position":
            text += f"，{'法向' if self.mode == 'normal' else '姿态'}残差 {self.plan.max_orientation_error_deg:.3f}°"
        return text + "。"

    def _validate_playback(self):
        try:
            valid = self.plan is not None and self._current_fingerprint() == self._fingerprint
        except Exception:
            valid = False
        if not valid:
            self.invalidate("TCP、蒙皮布局、执行约束或轨迹已改变，请重新规划。")
        return valid

    def _start(self):
        if self.playing:
            self.pause()
            return
        if not self._validate_playback():
            return
        if self.paused:
            if not self._state_matches(self._last_command):
                self.invalidate("暂停期间机器人位置已改变，请重新规划。")
                return
            self.playing = True
            self._report("继续执行。")
            return
        if not np.isclose(self.sim.rail, self.plan.rail_m, atol=1e-9, rtol=0):
            self.invalidate("导轨已移到其它位置，请重新规划。")
            return
        self._entry_start = np.asarray(self.sim.arm, float).copy()
        delta = np.max(np.abs(self.plan.arm_deg[0] - self._entry_start))
        # smoothstep's maximum derivative is 1.5; this duration bounds every
        # commanded joint speed, independent of frame rate.
        self._entry_duration = max(.2, 1.5 * float(delta) / self.entry_speed_deg_s)
        self._entry_elapsed = 0.
        self._distance = 0.
        self._last_command = (float(self.sim.rail), self._entry_start.copy())
        self._check_elapsed = 0.
        online=getattr(self.sim,"closed_loop",None)
        if online is not None:
            online.begin()
        self.stage = "entry"
        self.playing = True
        self.progress_ui.value = 0.
        self._report(f"入轨定位：关节空间平滑移动，速度不超过 {self.entry_speed_deg_s:g}°/s。")

    def _command(self, arm):
        self.sim.arm = np.asarray(arm, float).copy()
        self.sim.rail = float(self.plan.rail_m)
        self.sim.dirty = True
        self._last_command = (self.sim.rail, self.sim.arm.copy())

    def tick(self, dt):
        """Advance only while playing. Paused time never accumulates."""
        self._sync_buttons()
        if not self.playing:
            return False
        dt = float(dt)
        if not np.isfinite(dt) or dt < 0:
            raise ValueError("执行时间步必须为非负有限数")
        if not self._state_matches(self._last_command):
            self.invalidate("机器人已被其它操作移动，请重新规划。")
            return False
        self._check_elapsed += dt
        if self._check_elapsed >= .25:
            self._check_elapsed = 0.
            if not self._validate_playback():
                return False
        if self.stage == "entry":
            used = min(dt, self._entry_duration - self._entry_elapsed)
            self._entry_elapsed += used
            dt -= used
            u = min(1., self._entry_elapsed / self._entry_duration)
            blend = u * u * (3. - 2. * u)
            self._command(self._entry_start + blend * (self.plan.arm_deg[0] - self._entry_start))
            self.sim.phase = f"轨迹入轨定位 {u * 100:.0f}%"
            self.status_ui.content = f"入轨定位 {u * 100:.0f}%（关节空间；尚未沿轨迹加工）。"
            if u < 1:
                return True
            self.stage = "path"
        length = float(self.plan.distance_m[-1])
        online=getattr(self.sim,"closed_loop",None)
        if online is not None and online.active:
            online.advance(self,dt)
            if not self.playing:
                return True
        else:
            self._distance = min(length, self._distance + self.speed_mm_s / 1000. * dt)
            right = min(int(np.searchsorted(self.plan.distance_m, self._distance, side="right")),
                        len(self.plan.distance_m) - 1)
            left = max(0, right - 1)
            span = self.plan.distance_m[right] - self.plan.distance_m[left]
            alpha = 0. if span == 0 else (self._distance - self.plan.distance_m[left]) / span
            self._command(self.plan.arm_deg[left] + alpha * (self.plan.arm_deg[right] - self.plan.arm_deg[left]))
        progress = min(100., 100. * self._distance / length)
        self.progress_ui.value = progress
        self.sim.phase = f"轨迹执行 {progress:.1f}%"
        self.status_ui.content = f"沿轨迹执行 {progress:.1f}% · {self.speed_mm_s:g} mm/s。{self._residual_text()}"
        if self._distance >= length:
            if online is None or not online.active:
                self._command(self.plan.arm_deg[-1])
            self.playing = False
            self.stage = "complete"
            self.sim.phase = "轨迹执行完成"
            self._report("轨迹执行完成，机器人停在末点。" + self._residual_text())
        return True

    def dispatch(self, action, value=None):
        """All GUI callbacks and worker events are committed on this thread."""
        action = action.removeprefix("exec:")
        try:
            if action == "plan":
                self._begin_plan()
            elif action == "play":
                self._start()
            elif action == "stop":
                self.stop()
            elif action == "cancel":
                self.cancel_planning()
                self._report("已取消规划；机器人保持当前位置。")
            elif action == "mode":
                mode = MODES.get(value, value)
                if mode not in MODES.values():
                    raise ValueError("未知轨迹执行约束")
                self.mode = mode
                self.invalidate("执行约束已改变，请重新规划。")
            elif action in {"speed", "entry_speed"}:
                speed = float(value)
                if not np.isfinite(speed) or speed <= 0:
                    raise ValueError("速度必须是有限正数")
                if action == "speed":
                    self.speed_mm_s = speed
                else:
                    if self.stage == "entry":
                        self.invalidate("入轨速度已改变，请重新规划。")
                    self.entry_speed_deg_s = speed
            elif action == "progress":
                if self.planning and value.get("job_id") == self._job_id:
                    total = max(1, value["total"])
                    self.progress_ui.value = float(np.clip(100. * value["done"] / total, 0, 100))
            elif action == "done":
                self._accept_result(value)
            elif action == "error" and self._result_is_current(value):
                self.cancel_planning()
                self.stage = "failed"
                self._report("规划失败：" + value["message"])
        except Exception as exc:
            if action in {"plan", "done"}:
                self.cancel_planning()
                self.plan = None
                self.stage = "failed"
            self._report(str(exc))
