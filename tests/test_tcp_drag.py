"""TCP dragging without sockets: event ownership, coalescing and real IK."""
from contextlib import nullcontext
from queue import SimpleQueue
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest
from scipy.spatial.transform import Rotation

from skin_tracker import tcp_drag
from skin_tracker.tcp_drag import TCPDragController


class Handle:
    def __init__(self, value=None, **kwargs):
        object.__setattr__(self, "owner", threading.get_ident())
        self.value = value
        self.visible = kwargs.pop("visible", True)
        self.disabled = kwargs.pop("disabled", False)
        self.position = kwargs.pop("position", (0., 0., 0.))
        self.wxyz = kwargs.pop("wxyz", (1., 0., 0., 0.))
        for name, item in kwargs.items():
            setattr(self, name, item)

    def __setattr__(self, name, value):
        assert threading.get_ident() == self.owner, "callback attempted GUI mutation"
        object.__setattr__(self, name, value)

    def on_update(self, callback):
        self.callback = callback
        return callback


class FakeGui:
    def add_folder(self, *_args, **_kwargs):
        return nullcontext()

    def add_checkbox(self, _label, value):
        return Handle(value)

    def add_dropdown(self, _label, values):
        return Handle(values[0])

    def add_number(self, _label, value, **kwargs):
        return Handle(value, **kwargs)

    def add_markdown(self, text):
        return Handle(content=text)


class FakeKin:
    instances = []

    def __init__(self, model):
        if model.tcp_spec is None:
            raise ValueError("请先设置 TCP")
        self.calls = []
        self.instances.append(self)

    def pose(self, rail, q):
        pose = np.eye(4)
        pose[:3, 3] = [rail + q[0] / 100, q[1] / 100, q[2] / 100]
        pose[:3, :3] = Rotation.from_euler("xyz", q[3:], degrees=True).as_matrix()
        return pose

    def solve(self, target, rail, seed, **kwargs):
        self.calls.append((target.copy(), rail, seed.copy(), kwargs))
        q = np.r_[(target[:3, 3] - [rail, 0, 0]) * 100,
                   Rotation.from_matrix(target[:3, :3]).as_euler("xyz", degrees=True)]
        if kwargs["constraint"] == "position":
            q[3:] = seed[3:]
        success = np.max(np.abs(q)) < 150
        return SimpleNamespace(success=success, arm_deg=q,
                               position_error_m=0. if success else .8,
                               orientation_error_deg=0. if success else 17.)


def make_sim(model=None, rail=1., arm=None, config=None):
    model = model or SimpleNamespace(tcp_spec={"parent_link": "flange", "xyz_m": [0., 0., 0.],
                                               "rpy_deg": [0., 0., 0.]}, tcp_transform=np.eye(4))
    return SimpleNamespace(
        server=SimpleNamespace(gui=FakeGui(), scene=SimpleNamespace(
            add_transform_controls=lambda *_args, **kwargs: Handle(**kwargs))),
        model=model, config=config or {"robot_urdf": "robot.urdf", "arm_joints": [f"j{i}" for i in range(6)]},
        rail=rail, arm=np.zeros(6) if arm is None else np.asarray(arm).copy(),
        events=SimpleQueue(), dirty=False, phase="idle", stop=Mock(),
        execution=SimpleNamespace(manual_stop=Mock()), geometry=SimpleNamespace(set_pick=Mock()),
        watch=lambda handle, _event: handle,
        button=lambda _label, _event: Handle())


@pytest.fixture
def drag(monkeypatch):
    monkeypatch.setattr(tcp_drag, "RobotKinematics", FakeKin)
    return TCPDragController(make_sim())


def capture(drag, position, rotation=None, client_id=1):
    rotation = np.eye(3) if rotation is None else rotation
    quat = Rotation.from_matrix(rotation).as_quat()
    event = SimpleNamespace(client_id=client_id, target=SimpleNamespace(
        position=np.asarray(position), wxyz=quat[[3, 0, 1, 2]]))
    # The callback deliberately has no awaits. Drive it directly so this unit
    # test does not create Windows asyncio's network-backed socketpair.
    callback = drag.gizmo.callback(event)
    with pytest.raises(StopIteration):
        callback.send(None)


def drain(drag):
    while not drag.sim.events.empty():
        drag.dispatch(*drag.sim.events.get_nowait())


def test_disabled_by_default_and_enable_resets_to_authoritative_current_tcp(drag):
    assert not drag.enabled and not drag.gizmo.visible
    capture(drag, [9, 9, 9])
    assert drag.sim.events.empty()
    drag.sim.arm = np.array([5., -2., 3., 10., 20., 30.])
    before = drag.sim.arm.copy()
    drag.dispatch("drag:enable", True)
    assert drag.enabled and drag.gizmo.visible
    assert_allclose(drag.gizmo.position, [1.05, -.02, .03])
    assert_allclose(Rotation.from_quat(np.asarray(drag.gizmo.wxyz)[[1, 2, 3, 0]]).as_matrix(),
                    Rotation.from_euler("xyz", [10, 20, 30], degrees=True).as_matrix())
    assert_array_equal(drag.sim.arm, before)
    drag.sim.stop.assert_called_once()
    drag.sim.execution.manual_stop.assert_called_once()
    drag.sim.geometry.set_pick.assert_called_once_with(None)


def test_success_is_serialized_speed_limited_and_leaves_rail_fixed(drag):
    drag.dispatch("enable", True)
    before = drag.sim.arm.copy()
    capture(drag, [1.1, .03, 0])
    assert_array_equal(drag.sim.arm, before)
    drain(drag)
    assert not drag._kin.calls
    assert drag.tick(1 / 30)
    assert np.max(np.abs(drag.sim.arm - before)) <= 1. + 1e-12
    assert drag.sim.rail == 1.
    assert len(drag._kin.calls) == 1
    assert drag._kin.calls[0][3]["multi_seed"] is False
    previous = drag.sim.arm.copy()
    for _ in range(20):
        drag.tick(.1)
        assert np.max(np.abs(drag.sim.arm - previous)) <= 2. + 1e-12
        previous = drag.sim.arm.copy()
    assert_allclose(drag.sim.arm, [10, 3, 0, 0, 0, 0], atol=1e-12)
    assert not drag.active
    assert drag.sim.dirty
    assert len(drag._kin.calls) == 1


def test_fast_callback_events_coalesce_and_never_touch_live_state_or_gui(drag):
    drag.dispatch("enable", True)
    before = drag.sim.arm.copy()
    errors = []
    def producer():
        try:
            for index in range(101):
                capture(drag, [1 + index * .0001, 0, 0])
        except Exception as exc:
            errors.append(exc)
    thread = threading.Thread(target=producer)
    thread.start()
    thread.join(2)
    assert not thread.is_alive() and not errors
    assert drag.sim.events.qsize() == 1
    assert_array_equal(drag.sim.arm, before)
    assert not drag._kin.calls
    drain(drag)
    drag.tick(.1)
    assert len(drag._kin.calls) == 1
    assert_allclose(drag._kin.calls[0][0][:3, 3], [1.01, 0, 0])
    # A second wave may queue one new wake-up after the first is consumed.
    capture(drag, [1.02, 0, 0])
    capture(drag, [1.03, 0, 0])
    assert drag.sim.events.qsize() == 1


def test_failed_goal_and_large_solution_jump_keep_last_valid_joints(drag):
    drag.dispatch("enable", True)
    capture(drag, [1.04, 0, 0])
    drain(drag)
    drag.tick(.1)
    before = drag.sim.arm.copy()
    capture(drag, [9, 0, 0])
    drain(drag)
    assert not drag.tick(.1)
    assert_array_equal(drag.sim.arm, before)
    assert "800.000" in drag.status_ui.content
    assert not drag.active
    capture(drag, [1.5, 0, 0])  # valid IK, but a discontinuous 48-degree solution
    drain(drag)
    assert not drag.tick(.1)
    assert_array_equal(drag.sim.arm, before)
    assert "连续" in drag.status_ui.content


def test_reset_and_reenable_discard_stale_targets_and_use_current_tcp(drag):
    drag.dispatch("enable", True)
    capture(drag, [1.1, 0, 0])
    stale = drag.sim.events.get_nowait()
    drag.manual_stop()
    drag.sim.arm = np.array([12., 0, 0, 0, 0, 0])
    drag.dispatch("enable", True)
    drag.dispatch(*stale)
    assert not drag.tick(.1)
    assert_allclose(drag.gizmo.position, [1.12, 0, 0])
    capture(drag, [1.14, 0, 0])
    drag.dispatch("reset")
    drain(drag)
    assert not drag.active
    assert_allclose(drag.gizmo.position, [1.12, 0, 0])
    # Another controller cannot accept events from the previous scene's gizmo.
    fresh = TCPDragController(drag.sim)
    fresh.dispatch("enable", True)
    fresh.dispatch(*stale)
    assert not fresh.active


def test_pose_mode_follows_orientation_position_mode_ignores_it(drag):
    drag.dispatch("enable", True)
    rotated = Rotation.from_euler("z", 8, degrees=True).as_matrix()
    capture(drag, [1, 0, 0], rotated)
    drain(drag)
    drag.tick(.1)
    assert_allclose(drag.sim.arm, np.zeros(6), atol=1e-12)
    drag.dispatch("mode", "pose")
    assert not drag.gizmo.disable_rotations
    capture(drag, [1, 0, 0], rotated)
    drain(drag)
    for _ in range(8):
        drag.tick(.1)
    assert_allclose(drag.sim.arm, [0, 0, 0, 0, 0, 8], atol=1e-10)
    assert drag._kin.calls[-1][3]["constraint"] == "pose"


@pytest.mark.parametrize("change", ["rail", "arm", "tcp", "urdf"])
def test_external_model_motion_or_definition_change_disables_stale_drag(drag, change):
    drag.dispatch("enable", True)
    capture(drag, [1.1, 0, 0])
    drain(drag)
    if change == "rail":
        drag.sim.rail += .1
    elif change == "arm":
        drag.sim.arm[1] += 1
    elif change == "tcp":
        drag.sim.model.tcp_spec["xyz_m"][0] += .01
    else:
        drag.sim.config["robot_urdf"] = "another_robot.urdf"
    before = drag.sim.arm.copy()
    assert not drag.tick(.1)
    assert not drag.enabled and not drag.gizmo.visible
    assert_array_equal(drag.sim.arm, before)


def test_programmatic_gizmo_updates_are_ignored_and_missing_tcp_cannot_enable(drag):
    drag.dispatch("enable", True)
    capture(drag, [9, 9, 9], client_id=None)
    assert drag.sim.events.empty()
    drag.sim.model.tcp_spec = None
    drag.update()
    assert not drag.enabled and drag.enable_ui.disabled
    with pytest.raises(ValueError, match="TCP"):
        drag.dispatch("enable", True)
    assert not drag.enabled


def test_real_kr300_pose_drag_reaches_target_without_mutating_live_urdf():
    from skin_tracker.config import KR300_CONFIG, load_config
    from skin_tracker.model import WorkcellModel
    from skin_tracker.trajectory import RobotKinematics
    config = load_config(KR300_CONFIG)
    config.pop("attached_target", None)
    config.pop("tracker_mechanism", None)
    config["tool_tcp"] = {"parent_link": "flange", "xyz_m": [.265, 0, -.4], "rpy_deg": [0, 0, 0]}
    model = WorkcellModel(config)
    q = np.array([-90., -72., 66., 10., 15., 5.])
    sim = make_sim(model, 3.3, q, config)
    drag = TCPDragController(sim)
    drag.dispatch("mode", "pose")
    drag.dispatch("enable", True)
    kin = RobotKinematics(model)
    target = kin.pose(3.3, q + [1., .5, -.5, .5, -.3, .2])
    before = model.urdf.cfg.copy()
    capture(drag, target[:3, 3], target[:3, :3])
    drain(drag)
    for _ in range(20):
        drag.tick(1 / 30)
    assert drag.last_result.success
    assert not drag.active
    actual = kin.pose(3.3, sim.arm)
    assert np.linalg.norm(actual[:3, 3] - target[:3, 3]) < .0002
    assert np.rad2deg(Rotation.from_matrix(actual[:3, :3] @ target[:3, :3].T).magnitude()) < .2
    assert sim.rail == 3.3
    assert_array_equal(model.urdf.cfg, before)
