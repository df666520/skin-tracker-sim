"""Capture two simulated workcell poses and plan a tracked transfer between them."""
from __future__ import annotations

import json
import threading
import time

import numpy as np

from .config import WORKPIECE_CLEARANCE_KEY
from .menu_layout import TRANSFER_PAGE, menu_folder
from .multistation_geometry import validate_workpiece_clearance_mm
from .transfer_rrt import TransferOptions
from .transfer_scene import capture_endpoint, capture_transfer_scene, plan_scene_transfer


PREFIX = "transfer_plan:"


def _scene_key(sim):
    # Exclude live arm, rail and optical angles: those change as the user teaches
    # the second endpoint. Mesh replacements and physical installation do matter.
    cfg = {k: sim.config.get(k) for k in ("robot_urdf", "rail_limits_m", "rail_installation",
           "robot_base_rpy_deg", "robot_parameter_errors", "workpiece_setup", "meshes")}
    cfg.update(model=id(sim.model), tcp=sim.model.tcp_spec, tracker=np.asarray(sim.tracker).tolist(),
               optical_windows=sim.detection.settings.get("optical_windows_transmit"))
    for key, device in (("sts", sim.model.attachment), ("laser", sim.model.tracker_device)):
        if device is not None:
            cfg[key] = {k: v for k, v in device.spec.items()
                        if k not in ("initial_joint_deg", "appearance", "auto_aim")}
    for attr in ("physical_meshes", "external_meshes"):
        cfg[attr] = {k: id(mesh) for k, mesh in getattr(sim.scene, attr).items()
                     if not k.startswith("/stations/")}
    return json.dumps(cfg, sort_keys=True)


def _run(events, cancel, snapshot, start, goal, options):
    reported = 0.

    def progress(iterations, nodes, found):
        nonlocal reported
        now = time.monotonic()
        if now - reported > .25 and not cancel.is_set():
            events.put((PREFIX + "progress", (cancel, iterations, nodes, found)))
            reported = now

    try:
        result = plan_scene_transfer(*snapshot, start, goal, options=options,
                                     cancelled=cancel.is_set, progress=progress)
        if not cancel.is_set():
            events.put((PREFIX + "done", (cancel, result)))
    except Exception as exc:
        if not cancel.is_set():
            events.put((PREFIX + "error", (cancel, str(exc))))


class TransferPlanningUI:
    def __init__(self, sim):
        self.sim = sim
        self.start_pose = self.goal_pose = self.result = None
        self.cancel = self.worker = self.preview = self.scene_key = None
        self.playing = self._hold_first = self._final_frame = False
        self.motion_token = None
        self._next_check = 0.
        clearance = validate_workpiece_clearance_mm(sim.config.get(WORKPIECE_CLEARANCE_KEY, 0.))
        sim.config[WORKPIECE_CLEARANCE_KEY] = clearance
        gui = sim.server.gui
        with menu_folder(sim, TRANSFER_PAGE, expand_by_default=True):
            self.capture_start = sim.button("记录当前位置为起点", PREFIX + "capture_start")
            self.start_label = gui.add_markdown("起点未记录")
            self.capture_goal = sim.button("记录当前位置为终点", PREFIX + "capture_goal")
            self.goal_label = gui.add_markdown("终点未记录")
            with gui.add_folder("搜索设置", expand_by_default=False):
                opts = TransferOptions()
                self.seconds = gui.add_number("搜索时间上限 / s", opts.time_limit_s, min=1., max=3600., step=1.)
                self.iterations = gui.add_number("搜索迭代上限", opts.max_iterations, min=1, max=100000, step=1)
                self.seed = gui.add_number("随机种子", opts.seed, min=0, max=2147483647, step=1)
                self.rail_step = gui.add_number("滑台校验步长 / mm", 1000.*opts.rail_step_m,
                                                min=1., max=10., step=1.)
                self.arm_step = gui.add_number("关节校验步长 / °", opts.joint_step_deg,
                                               min=.1, max=1., step=.1)
                for field in (self.seconds, self.iterations, self.seed, self.rail_step, self.arm_step):
                    sim.watch(field, PREFIX + "settings")
            self.clearance_ui = sim.watch(gui.add_number("工件安全距离 / mm", clearance, min=0., step=.1,
                hint="机器人、刀具与 STS 到工件表面的最小间距。0 mm 时仅检查实际碰撞。"), PREFIX + "clearance")
            self.plan = sim.button(TRANSFER_PAGE, PREFIX + "start", disabled=True)
            self.cancel_button = sim.button("取消搜索", PREFIX + "cancel", disabled=True)
            self.show_path = sim.watch(gui.add_checkbox("显示末端转移路径", True), PREFIX + "preview")
            self.play = sim.button("从记录起点回放", PREFIX + "play", disabled=True)
            self.stop = sim.button("停止转移回放", PREFIX + "stop", disabled=True)
            self.status = gui.add_markdown("调整机器人和滑台，分别记录起点与终点。")

    @property
    def active(self):
        return self.cancel is not None

    @property
    def use_recorded_angles(self):
        return self.playing or self._final_frame

    def _controls(self):
        busy = self.active or self.playing
        draining = self.worker is not None and self.worker.is_alive()
        self.plan.disabled = busy or draining or self.start_pose is None or self.goal_pose is None
        self.capture_start.disabled = self.capture_goal.disabled = self.playing
        self.seconds.disabled = self.iterations.disabled = self.seed.disabled = busy
        self.rail_step.disabled = self.arm_step.disabled = busy
        self.cancel_button.disabled = not self.active
        self.play.disabled = busy or self.result is None
        self.stop.disabled = not self.playing

    def stop_playback(self, reason="已停止转移回放，机器人停在当前样点。"):
        if self.use_recorded_angles:
            self.sim.phase = self.status.content = reason
            self.sim.dirty = True
        self.playing = self._final_frame = False
        self.motion_token = None
        self._controls()

    def _discard(self):
        if self.cancel is not None:
            self.cancel.set()
            self.cancel = None
        self.stop_playback()
        self.result = None
        if self.preview is not None:
            self.preview.remove()
            self.preview = None

    def close(self):
        self._discard()
        self.scene_key = self.start_pose = self.goal_pose = None
        self._controls()

    def _check_scene(self):
        if self.scene_key is not None and self.scene_key != _scene_key(self.sim):
            self.close()
            self.start_label.content = "起点未记录"
            self.goal_label.content = "终点未记录"
            self.status.content = "安装、测量或场景几何已变化，请重新记录起点和终点。"
            return False
        return True

    def _sync_clearance(self):
        # Read the live handle even if its update event is behind a worker completion or a play click.
        previous = self.sim.config[WORKPIECE_CLEARANCE_KEY]
        try:
            clearance = validate_workpiece_clearance_mm(self.clearance_ui.value)
        except ValueError:
            self.clearance_ui.value = previous
            self._discard()
            raise
        if clearance == previous:
            return False
        self.sim.config[WORKPIECE_CLEARANCE_KEY] = clearance
        self._discard()
        self.status.content = f"工件安全距离已设为 {clearance:g} mm。"
        if self.start_pose is not None and self.goal_pose is not None:
            self.status.content += "可使用已记录的起终点重新规划。"
        return True

    def _other_motion(self):
        sim = self.sim
        return (sim.playing or sim.entry is not None or sim.transfer is not None
                or sim.execution.active or sim.execution.paused or sim.path_manager.active
                or sim.closed_loop.comparison.active or sim.calibration.active
                or sim.multistation.playback.active)

    def _capture(self, is_start):
        if self.playing or self._other_motion():
            raise ValueError("请等当前运动结束或停止回放，再记录位姿。")
        if self.sim.dirty:
            self.sim.render()
        self._check_scene()
        pose = capture_endpoint(self.sim)
        self._discard()
        self.scene_key = _scene_key(self.sim)
        name = "起点" if is_start else "终点"
        if is_start:
            self.start_pose, label = pose, self.start_label
        else:
            self.goal_pose, label = pose, self.goal_label
        arm = " / ".join(f"{q:.1f}" for q in pose["arm_deg"])
        label.content = f'{name} · 滑台 {pose["rail_m"]*1000:.1f} mm · J1–J6（°） {arm}'
        self.status.content = f"{name}已记录。"

    def _begin(self):
        if self.active or self.playing or (self.worker and self.worker.is_alive()):
            raise ValueError("已有搜索或回放正在进行。")
        if self.sim.dirty:
            self.sim.render()
        if not self._check_scene():
            return
        if self.start_pose is None or self.goal_pose is None:
            raise ValueError("请先记录起点与终点。")
        self._discard()
        options = TransferOptions(max_iterations=int(self.iterations.value), seed=int(self.seed.value),
                                  time_limit_s=float(self.seconds.value),
                                  rail_step_m=float(self.rail_step.value)/1000.,
                                  joint_step_deg=float(self.arm_step.value))
        snapshot = capture_transfer_scene(self.sim)
        self.cancel = threading.Event()
        self.worker = threading.Thread(
            target=_run, name="tracked-transfer-planner", daemon=True,
            args=(self.sim.events, self.cancel, snapshot, self.start_pose, self.goal_pose, options))
        self.status.content = "正在校验端点并搜索无碰撞、通光的转移路径…"
        self.worker.start()

    def _show_path(self):
        pts = np.array([p["tcp_world_m"] for p in self.result.payloads], dtype=np.float32)
        if len(pts) > 1:
            self.preview = self.sim.server.scene.add_line_segments(
                "/transfer_plan/path", np.stack((pts[:-1], pts[1:]), axis=1),
                (30, 160, 190), thickness=2., thickness_units="screen", visible=self.show_path.value)

    def _play(self):
        if not self._check_scene():
            return
        if self.result is None or self.playing:
            raise ValueError("请先完成转移路径规划。")
        if self._other_motion():
            raise ValueError("请先停止当前运动，再回放转移路径。")
        if self.sim.tcp_drag.enabled:
            self.sim.tcp_drag.manual_stop("已切换到转移回放。")
        self._frame = 0
        self._credit = 0.
        self._hold_first = True
        self._final_frame = False
        self.playing = True
        self.motion_token = object()
        self._apply_frame()
        self.status.content = "正在从记录起点回放。"

    def _apply_frame(self):
        sample = self.result.payloads[self._frame]
        sim = self.sim
        sim.model.tracker_device.update(sample["tracker_rad"])
        sim.rail = float(sample["rail_m"])
        sim.arm = np.array(sample["arm_deg"], dtype=float)
        sim.yaw, sim.pitch = sample["sts_rad"]
        sim.phase = f"转移回放 · {self._frame+1}/{len(self.result.payloads)}"
        sim.dirty = True

    def before_action(self, action):
        if action == "save":
            self._sync_clearance()
        if not self.use_recorded_angles:
            return
        if action.startswith(("joint:", "tracker_joint:")) or action in {
            "play", "timeline", "go_station", "reset", "rail", "robot_zero", "station_stop",
            "robot_base_apply", "rail_install_apply", "load", "tracker", "tracker_auto",
            "tracker_axis", "tracker_zero", "auto", "receiver_axis", "yaw", "pitch", "target_zero",
            "target_mount", "workpiece_layout", "import_mesh", "remove_mesh", "scale:apply",
            "scale:reset", "geo:tcp_apply", "geo:tcp_clear", "paths:goto", "paths:move",
            "exec:plan", "exec:play", "drag:enable", "loop:plan", "loop:play", "loop:apply_errors",
            "loop:ideal", "loop:example", "cal:generate", "cal:preview", "cal:run", "cal:methods",
            "cal:selections", "compare:start", "multi:start", "multi:play", "multi:pause",
            "detect:optical_windows_transmit"}:
            self.stop_playback("已切换操作，转移回放停止。")

    def tick(self, dt):
        if self.playing:
            try:
                self._sync_clearance()
            except ValueError as exc:
                self.status.content = str(exc)
        now = time.monotonic()
        if now >= self._next_check:
            self._next_check = now + .3
            self._check_scene()
            self._controls()
        if not self.playing:
            self._final_frame = False
            return False
        if self._hold_first:
            self._hold_first = False
            return True
        self._credit += max(0., float(dt))*30.
        if self._credit >= 1.:
            advance = int(self._credit)
            self._credit -= advance
            self._frame = min(len(self.result.payloads)-1, self._frame+advance)
            self._apply_frame()
            if self._frame == len(self.result.payloads)-1:
                self.playing = False
                self._final_frame = True
                self.motion_token = None
                self.sim.phase = self.status.content = "转移回放完成，已到达记录终点。"
                self._controls()
        return True

    def dispatch(self, action, value=None):
        op = action.removeprefix(PREFIX)
        try:
            clearance_changed = self._sync_clearance()
            if op == "clearance" or (op == "play" and clearance_changed):
                return
            if op in ("capture_start", "capture_goal"):
                self._capture(op == "capture_start")
            elif op == "start":
                self._begin()
            elif op == "cancel":
                self._discard()
                self.status.content = "已取消转移路径搜索。"
            elif op == "play":
                self._play()
            elif op == "stop":
                self.stop_playback()
            elif op == "preview" and self.preview is not None:
                self.preview.visible = self.show_path.value
            elif op == "settings" and (self.result is not None or self.active):
                self._discard()
                self.status.content = "搜索设置已更新，请重新规划。"
            elif op in ("progress", "done", "error"):
                if value[0] is not self.cancel or not self._check_scene():
                    return
                if op == "progress":
                    phase = "优化已找到的路径" if value[3] else "搜索可行路径"
                    self.status.content = f"{phase} · 第 {value[1]} 次迭代，{value[2]} 个节点。"
                else:
                    self.cancel = None
                    if op == "done":
                        self.result = value[1]
                        self._show_path()
                        self.status.content = (f"规划完成 · {len(self.result.payloads)} 个已校验样点，"
                                               f"{self.result.iterations} 次迭代，"
                                               f"工件安全距离 {self.sim.config[WORKPIECE_CLEARANCE_KEY]:g} mm。")
                    else:
                        self.status.content = "转移规划未完成：" + value[1]
        except (ValueError, RuntimeError, OSError) as exc:
            self.status.content = str(exc)
        finally:
            self._controls()
