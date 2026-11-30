"""Execution ownership, cancellation and time-based playback without sockets."""
from __future__ import annotations

from queue import SimpleQueue
from types import SimpleNamespace
import threading

import numpy as np
from numpy.testing import assert_allclose
import pytest

from skin_tracker import execution
from skin_tracker.execution import ExecutionController


class Handle:
    def __init__(self, owner, value=None, **kwargs):
        object.__setattr__(self, "owner", owner)
        self.value = value
        self.visible = kwargs.pop("visible", True)
        self.disabled = kwargs.pop("disabled", False)
        for key, item in kwargs.items():
            setattr(self, key, item)

    def __setattr__(self, key, value):
        assert threading.get_ident() == self.owner, "worker attempted a GUI write"
        object.__setattr__(self, key, value)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False


class FakeGUI:
    def __init__(self):
        self.owner = threading.get_ident()

    def add_folder(self, *_args, **kwargs):
        return Handle(self.owner, **kwargs)

    def add_dropdown(self, label, options):
        return Handle(self.owner, options[0], label=label, options=options)

    def add_number(self, label, value, **kwargs):
        return Handle(self.owner, value, label=label, **kwargs)

    def add_progress_bar(self, value):
        return Handle(self.owner, value, animated=False)

    def add_markdown(self, content):
        return Handle(self.owner, content=content)

    def add_button(self, label, **kwargs):
        return Handle(self.owner, label=label, **kwargs)


class FakeScene:
    def __init__(self):
        self.owner = threading.get_ident()
        self.target = {"world_transform": np.eye(4), "source_to_local": np.eye(4),
                       "mesh_path": "skin.stl"}

    def geometry_targets(self):
        assert threading.get_ident() == self.owner
        return {"skin": self.target}

    def add_icosphere(self, *_args, **kwargs):
        return Handle(self.owner, **kwargs)

    def add_label(self, _name, text, **kwargs):
        return Handle(self.owner, text=text, **kwargs)


class FakeKin:
    def __init__(self, model):
        assert threading.get_ident() == model.owner
        self.snapshot = dict(model.tcp_spec)

    def pose(self, rail, arm):
        pose = np.eye(4)
        pose[0, 3] = rail
        return pose


@pytest.fixture
def controller(monkeypatch):
    monkeypatch.setattr(execution, "RobotKinematics", FakeKin)
    scene = FakeScene()
    gui = FakeGUI()
    path = {"id": "p1", "name": "路径一", "target": "skin",
            "coordinate_frame": "source_cad", "definition": "position",
            "points_m": [[0., 0., 0.], [.01, 0., 0.], [.04, 0., 0.]],
            "mesh_sha256": "abc"}
    sim = SimpleNamespace(
        server=SimpleNamespace(gui=gui, scene=scene), scene=scene,
        model=SimpleNamespace(owner=threading.get_ident(), tcp_spec={
            "parent_link": "flange", "xyz_m": [0., 0., 0.], "rpy_deg": [0., 0., 0.]}),
        config={"robot_urdf": "robot.urdf", "rail_joint": "rail", "rail_limits_m": [0, 4]},
        arm=np.zeros(6), rail=1., events=SimpleQueue(), dirty=False, phase="idle",
        geometry=SimpleNamespace(path_map={"路径一 · p1": path},
            path_choice=SimpleNamespace(value="路径一 · p1"),
            topologies={"skin": {"source": {"mesh_sha256": "abc"}}}))
    sim.watch = lambda handle, _event: handle
    sim.button = lambda label, _event, **kwargs: gui.add_button(label, **kwargs)
    return ExecutionController(sim)


def make_plan(success=True, arm=None, failed_index=None):
    if arm is None:
        arm = np.zeros((3, 6))
        arm[:, 0] = [10., 20., 50.]
    return SimpleNamespace(success=success, arm_deg=np.asarray(arm, float),
        points_world=np.array([[0., 0., 0.], [.01, 0., 0.], [.04, 0., 0.]]),
        rotations_world=np.repeat(np.eye(3)[None], 3, axis=0),
        distance_m=np.array([0., .01, .04]), source_indices=np.arange(3.),
        rail_m=1., max_position_error_m=.00012, max_orientation_error_deg=.04,
        failed_index=failed_index, message="ok" if success else "不可达", cancelled=False)


def ready(controller, plan=None):
    c = controller
    c.planning, c.stage, c._job_id = True, "planning", "test-job"
    c._snapshot = {"fingerprint": c._current_fingerprint(),
                   "start": (c.sim.rail, c.sim.arm.copy()),
                   "points": np.array([[0, 0, 0], [.01, 0, 0], [.04, 0, 0]])}
    c._accept_result({"job_id": "test-job", "plan": plan or make_plan()})
    return c


def drain(c):
    while not c.sim.events.empty():
        c.dispatch(*c.sim.events.get_nowait())


def test_closed_loop_completion_keeps_corrected_command(controller):
    c=ready(controller)
    corrected=c.plan.arm_deg[-1]+.05
    def advance(owner,dt):
        owner._command(corrected)
        owner._distance=owner.plan.distance_m[-1]
    c.sim.closed_loop=SimpleNamespace(active=True,begin=lambda:None,advance=advance)
    c.dispatch('exec:play')
    c.tick(c._entry_duration+.01)
    assert c.stage=='complete' and not c.playing
    assert_allclose(c.sim.arm,corrected)


def test_closed_loop_pause_preserves_path_stage_and_last_command(controller):
    c=ready(controller)
    def advance(owner,dt):owner.pause()
    c.sim.closed_loop=SimpleNamespace(active=True,begin=lambda:None,advance=advance)
    c.dispatch('exec:play');c.tick(c._entry_duration+.01)
    assert c.stage=='path' and c.paused
    saved=c.sim.arm.copy();c.tick(100.)
    assert_allclose(c.sim.arm,saved)


def test_worker_only_queues_and_transforms_cad_points(controller, monkeypatch):
    c = controller
    c.sim.scene.target["world_transform"][:3, 3] = [1., 2., 3.]
    c.sim.scene.target["source_to_local"][:3, 3] = [.1, .2, .3]
    captured = {}
    def planner(kin, points, rotations, rail, seed, **kwargs):
        assert threading.get_ident() != c.sim.model.owner
        assert not hasattr(kin, "model")
        captured.update(points=points.copy(), rotations=rotations.copy(), constraint=kwargs["constraint"])
        kwargs["progress_callback"](1, 3)
        return make_plan()
    monkeypatch.setattr(execution, "plan_path", planner)
    before = c.sim.arm.copy()
    c.dispatch("exec:plan")
    c._thread.join(2)
    assert not c._thread.is_alive()
    assert c.plan is None and c.planning  # no commit on the worker
    assert_allclose(c.sim.arm, before)
    assert_allclose(captured["points"], [[1.1, 2.2, 3.3], [1.11, 2.2, 3.3], [1.14, 2.2, 3.3]])
    assert captured["constraint"] == "position"
    drain(c)
    assert c.plan.success and c.stage == "ready"
    assert c.progress_ui.value == 100


@pytest.mark.parametrize("changed", ["path", "tcp", "world", "source", "arm", "rail", "robot"])
def test_planning_result_discarded_after_snapshot_changes(controller, changed):
    c = controller
    c.planning, c.stage, c._job_id = True, "planning", "old-job"
    c._snapshot = {"fingerprint": c._current_fingerprint(),
                   "start": (c.sim.rail, c.sim.arm.copy())}
    if changed == "path":
        next(iter(c.sim.geometry.path_map.values()))["points_m"][1][0] += .01
    elif changed == "tcp":
        c.sim.model.tcp_spec["xyz_m"][0] += .01
    elif changed == "world":
        c.sim.scene.target["world_transform"][0, 3] += 1.
    elif changed == "source":
        c.sim.scene.target["source_to_local"][0, 3] += 1.
    elif changed == "arm":
        c.sim.arm[1] += 1.
    elif changed == "rail":
        c.sim.rail += .01
    else:
        c.sim.config["robot_urdf"] = "other.urdf"
    c.dispatch("exec:done", {"job_id": "old-job", "plan": make_plan()})
    assert c.plan is None and not c.planning and not c.playing
    assert "过期" in c.status_ui.content


def test_cancel_inflight_result_never_commits_and_does_not_block_main(controller, monkeypatch):
    c = controller
    entered, release = threading.Event(), threading.Event()
    def planner(_kin, _points, _rotations, _rail, _seed, **kwargs):
        entered.set()
        assert release.wait(2)
        assert kwargs["cancel_event"].is_set()
        return make_plan()
    monkeypatch.setattr(execution, "plan_path", planner)
    c.dispatch("exec:plan")
    assert entered.wait(1)
    try:
        c.dispatch("exec:cancel")
        assert not c.planning and c._job_id is None
        assert c._thread.is_alive()
        assert c.tick(.1) is False
    finally:
        release.set()
        c._thread.join(2)
    drain(c)
    assert c.plan is None and c.stage == "idle"


def test_partial_failure_is_marked_but_cannot_execute(controller):
    c = ready(controller, make_plan(success=False, failed_index=1))
    assert c.plan is None and c.stage == "failed"
    assert c.failure_marker.visible and c.failure_label.visible
    assert_allclose(c.failure_marker.position, [.01, 0, 0])
    c.dispatch("exec:play")
    assert not c.playing
    assert_allclose(c.sim.arm, np.zeros(6))


def test_approach_joint_speed_limit_and_pause_then_arc_length_playback(controller):
    c = ready(controller)
    c.dispatch("exec:speed", 10.)
    c.dispatch("exec:entry_speed", 15.)
    c.dispatch("exec:play")
    assert c.stage == "entry"
    last = c.sim.arm.copy()
    for _ in range(20):
        c.tick(.02)
        assert np.max(np.abs(c.sim.arm - last)) / .02 <= 15. + 1e-9
        last = c.sim.arm.copy()
    elapsed = c._entry_elapsed
    c.pause()
    assert not c.tick(100.)
    assert_allclose(c.sim.arm, last)
    assert c._entry_elapsed == elapsed
    c.dispatch("exec:play")
    c.tick(c._entry_duration - c._entry_elapsed)
    assert c.stage == "path"
    assert_allclose(c.sim.arm, c.plan.arm_deg[0])
    c.tick(2.)  # 20 mm along the 10 mm + 30 mm segments
    assert_allclose(c.sim.arm[0], 30.)
    assert_allclose(c.progress_ui.value, 50.)
    before = c.sim.arm.copy()
    c.pause()
    c.tick(42.)
    assert_allclose(c.sim.arm, before)
    c.dispatch("exec:play")
    c.tick(10.)
    assert c.stage == "complete" and not c.playing
    assert c.progress_ui.value == 100.
    assert_allclose(c.sim.arm, c.plan.arm_deg[-1])


def test_entry_excess_time_consumed_once_and_stop_keeps_current_robot(controller):
    c = ready(controller)
    c.dispatch("exec:speed", 10.)
    c.dispatch("exec:play")
    c.tick(c._entry_duration + .5)
    assert c.stage == "path"
    assert_allclose(c.sim.arm[0], 15.)
    before = c.sim.arm.copy()
    c.stop()
    c.tick(10.)
    assert_allclose(c.sim.arm, before)
    assert c.plan is not None and c.stage == "ready"
    c.dispatch("exec:play")
    assert c.stage == "entry"  # no jump back to plan start
    assert_allclose(c.sim.arm, before)


def test_pause_rejects_other_motion_even_without_external_invalidation(controller):
    c = ready(controller)
    c.dispatch("exec:play")
    c.tick(.1)
    c.pause()
    c.sim.arm[2] += 1.
    c.dispatch("exec:play")
    assert c.plan is None and not c.playing
    assert "暂停期间" in c.status_ui.content


def test_layout_change_during_playback_and_old_job_event_are_ignored(controller):
    c = ready(controller)
    c.dispatch("exec:play")
    c.sim.scene.target["world_transform"][0, 3] += 1.
    c.tick(.3)
    assert c.plan is None and not c.playing
    c.dispatch("exec:done", {"job_id": "test-job", "plan": make_plan()})
    assert c.plan is None


@pytest.mark.parametrize("mode", ["normal", "pose"])
def test_orientation_modes_require_stored_path_data(controller, mode):
    c = controller
    c.dispatch("exec:mode", mode)
    c.dispatch("exec:plan")
    assert c.stage == "failed" and c._thread is None
    assert c.plan is None


@pytest.mark.parametrize("mode", ["position", "normal", "pose"])
def test_mode_is_forwarded_and_world_frames_are_not_reregistered(controller, monkeypatch, mode):
    c = controller
    path = next(iter(c.sim.geometry.path_map.values()))
    path.update(definition="pose", normals_m=[[0, 0, 1]] * 3, rpy_deg=[[0, 0, 0]] * 3)
    c.sim.scene.target["world_transform"][:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    captured = {}
    def planner(_kin, _points, rotations, _rail, _seed, **kwargs):
        captured.update(mode=kwargs["constraint"], rotations=rotations)
        return make_plan()
    monkeypatch.setattr(execution, "plan_path", planner)
    c.dispatch("exec:mode", mode)
    c.dispatch("exec:plan")
    c._thread.join(2)
    drain(c)
    assert c.stage == "ready" and captured["mode"] == mode
    expected = c.sim.scene.target["world_transform"][:3, :3] if mode == "pose" else np.eye(3)
    assert_allclose(captured["rotations"][0], expected)


def test_speed_change_is_safe_but_manual_stop_invalidates(controller):
    c = ready(controller)
    c.dispatch("exec:speed", float("nan"))
    assert c.speed_mm_s == 30.
    c.dispatch("exec:play")
    c.tick(.1)
    before = c.sim.arm.copy()
    c.manual_stop()
    c.tick(10.)
    assert c.plan is None and not c.active
    assert_allclose(c.sim.arm, before)


def test_real_kr300_worker_and_playback_leave_live_model_untouched(controller, monkeypatch):
    from skin_tracker.config import KR300_CONFIG, load_config
    from skin_tracker.model import WorkcellModel
    from skin_tracker.trajectory import RobotKinematics

    c = controller
    config = load_config(KR300_CONFIG)
    config.pop("attached_target", None)
    config.pop("tracker_mechanism", None)
    config["tool_tcp"] = {"parent_link": "flange", "xyz_m": [.264, -.032, -.384],
                          "rpy_deg": [172., 13., -24.]}
    model = WorkcellModel(config)
    c.sim.model, c.sim.config = model, config
    c.sim.rail = 1.7
    c.sim.arm = np.array([-80., -70., 65., 0., 5., 0.])
    model.update(c.sim.rail, c.sim.arm)
    kin = RobotKinematics(model)
    poses = []
    for offset in [0., .02, .04]:
        q = c.sim.arm.copy()
        q[0] += offset
        poses.append(kin.pose(c.sim.rail, q))
    path = next(iter(c.sim.geometry.path_map.values()))
    path["points_m"] = np.array(poses)[:, :3, 3].tolist()
    before = model.urdf.cfg.copy()
    monkeypatch.setattr(execution, "RobotKinematics", RobotKinematics)
    c.dispatch("exec:plan")
    c._thread.join(10)
    assert not c._thread.is_alive()
    assert_allclose(model.urdf.cfg, before)
    drain(c)
    assert c.plan is not None and c.plan.success, c.status_ui.content
    c.dispatch("exec:play")
    c.tick(10.)
    assert c.stage == "complete"
    assert_allclose(kin.pose(c.sim.rail, c.sim.arm)[:3, 3], poses[-1][:3, 3], atol=2e-4)
    assert_allclose(model.urdf.cfg, before)  # render, not playback, owns live FK
