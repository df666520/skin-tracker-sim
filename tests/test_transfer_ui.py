from queue import SimpleQueue
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest

from skin_tracker import transfer_ui as ui
from skin_tracker.compact_layout import MENUS, PAGES
from skin_tracker.menu_layout import LEFT_PAGES, SECTIONS, validate_menu_layout
from tests.test_geometry_workbench import FakeGui, FakeScene


@pytest.fixture
def panel(monkeypatch):
    gui = FakeGui()
    device = NS(spec={}, update=Mock())
    sim = NS(server=NS(gui=gui, scene=FakeScene()), config={}, model=NS(attachment=NS(spec={}),
             tracker_device=device, tcp_spec=None), rail=0., arm=np.zeros(6), tracker=np.ones(3),
             scene=NS(physical_meshes={}, external_meshes={}), detection=NS(settings={}),
             events=SimpleQueue(), dirty=True, render=Mock(), playing=False, transfer=None, entry=None,
             execution=NS(active=False, paused=False), tcp_drag=NS(enabled=True, manual_stop=Mock()),
             path_manager=NS(active=False), closed_loop=NS(comparison=NS(active=False)),
             calibration=NS(active=False), multistation=NS(playback=NS(active=False)),
             button=lambda label, action, **kwargs: gui.add_button(label, **kwargs), watch=lambda h, a: h)

    def capture(sim):
        return dict(arm_deg=sim.arm.tolist(), rail_m=sim.rail, sts_rad=[.1, sim.rail],
                    tracker_rad=[.2, sim.rail], tcp_world_m=[.3, .1, sim.rail])

    monkeypatch.setattr(ui, "capture_endpoint", capture)
    monkeypatch.setattr(ui, "capture_transfer_scene", lambda sim: ({}, object()))
    return ui.TransferPlanningUI(sim)


def teach(panel):
    p = panel
    p.dispatch("transfer_plan:capture_start")
    p.sim.rail = .4
    p.sim.arm[:] = 10.
    p.dispatch("transfer_plan:capture_goal")


def test_planning_name_is_visible_in_each_layout_and_old_saved_page_opens(panel):
    title = "无碰撞无断光路径规划"
    assert panel.plan.label == title
    assert PAGES[title] == (title,) and title in MENUS["轨迹"]
    assert title in LEFT_PAGES["轨迹"] and title in SECTIONS["加工轨迹"]
    assert validate_menu_layout({"compact_page": "两位姿转移规划"})["compact_page"] == title
    assert panel.plan.disabled
    teach(panel)
    assert not panel.plan.disabled


def test_two_distinct_stations_replay_from_taught_pose(panel, monkeypatch):
    p = panel
    teach(p)
    assert p.sim.render.call_count == 2 and p.start_pose["arm_deg"] == [0.] * 6
    assert p.start_pose["rail_m"] == 0. and p.goal_pose["rail_m"] == .4
    def plan(cfg, safety, start, goal, *, options, cancelled, progress):
        progress(2, 3, False)
        assert options.rail_step_m == .01
        return NS(payloads=(start, goal), iterations=3)

    monkeypatch.setattr(ui, "plan_scene_transfer", plan)
    p.dispatch("transfer_plan:start")
    p.worker.join(2.)
    while not p.sim.events.empty():
        p.dispatch(*p.sim.events.get_nowait())
    assert p.result is not None and "2 个" in p.status.content
    assert p.sim.rail == .4 and p.preview.visible
    p.dispatch("transfer_plan:play")
    assert p.use_recorded_angles and p.sim.rail == 0.
    p.sim.tcp_drag.manual_stop.assert_called_once()
    p.tick(.1)
    assert p.sim.rail == 0.
    p.tick(.1)
    assert p.sim.rail == .4 and p.sim.pitch == .4 and not p.playing
    p.sim.model.tracker_device.update.assert_called_with([.2, .4])
    assert p.use_recorded_angles
    assert not p.tick(.1) and not p.use_recorded_angles
    p.dispatch("transfer_plan:play")
    p.before_action("joint:1")
    assert not p.playing and not p.use_recorded_angles
    assert p.result is not None


def test_changed_geometry_invalidates_but_manual_arm_motion_preserves_endpoints(panel):
    p = panel
    teach(p)
    p.before_action("rail")
    p.sim.rail += .1
    p.sim.arm[:] += 1.
    p.tick(0.)
    assert p.start_pose is not None and p.goal_pose is not None
    p.sim.scene.external_meshes["fixture"] = object()
    p.dispatch("transfer_plan:start")
    assert p.start_pose is None and p.goal_pose is None and p.worker is None
    assert "重新记录" in p.status.content and p.plan.disabled


def test_cancelled_worker_cannot_repopulate_path(panel, monkeypatch):
    p = panel
    teach(p)
    monkeypatch.setattr(ui, "plan_scene_transfer", Mock(side_effect=ValueError("光路遮挡")))
    p.dispatch("transfer_plan:start")
    p.worker.join(2.)
    late = p.sim.events.get_nowait()
    p.dispatch("transfer_plan:cancel")
    p.dispatch(*late)
    assert "已取消" in p.status.content and p.result is None and not p.playing
    p.dispatch("transfer_plan:start")
    p.worker.join(2.)
    p.dispatch(*p.sim.events.get_nowait())
    assert "光路遮挡" in p.status.content and p.result is None


def test_cannot_capture_moving_station_or_replay_with_competing_motion(panel):
    p = panel
    p.sim.transfer = object()
    p.dispatch("transfer_plan:capture_start")
    assert p.start_pose is None
    p.sim.transfer = None
    teach(p)
    p.result = NS(payloads=(p.start_pose, p.goal_pose))
    p.sim.execution.paused = True
    p.dispatch("transfer_plan:play")
    assert not p.playing and p.sim.rail == .4


def test_clearance_survives_scene_save_and_load_with_taught_endpoints_unchanged(panel):
    teach(panel)
    start, goal = panel.start_pose, panel.goal_pose
    assert panel.clearance_ui.label == "工件安全距离 / mm" and panel.clearance_ui.value == 0.
    panel.clearance_ui.value = 12.5
    panel.before_action("save")
    assert panel.sim.config[ui.WORKPIECE_CLEARANCE_KEY] == 12.5
    assert panel.start_pose is start and panel.goal_pose is goal
    assert ui.TransferPlanningUI(panel.sim).clearance_ui.value == 12.5


def test_new_clearance_wins_against_delayed_result_and_queued_play(panel, monkeypatch):
    teach(panel)
    start, goal = panel.start_pose, panel.goal_pose
    result = NS(payloads=(start, goal), iterations=3)
    monkeypatch.setattr(ui, "plan_scene_transfer", Mock(return_value=result))
    panel.dispatch("transfer_plan:start")
    cancel = panel.cancel
    panel.worker.join(2.)
    panel.clearance_ui.value = 20.
    panel.dispatch(*panel.sim.events.get_nowait())
    assert cancel.is_set() and panel.result is None and panel.preview is None
    assert panel.start_pose is start and panel.goal_pose is goal and not panel.plan.disabled
    panel.dispatch("transfer_plan:start")
    panel.worker.join(2.)
    panel.dispatch(*panel.sim.events.get_nowait())
    assert panel.result is result and "20 mm" in panel.status.content
    panel.clearance_ui.value = 25.
    panel.dispatch("transfer_plan:play")
    assert panel.result is None and not panel.playing and panel.play.disabled


def test_clearance_change_during_replay_stops_before_next_sample(panel):
    teach(panel)
    panel.result = NS(payloads=(panel.start_pose, panel.goal_pose))
    panel.dispatch("transfer_plan:play")
    panel.clearance_ui.value = 30.
    assert not panel.tick(.1)
    assert not panel.playing and panel.result is None
    assert panel.sim.rail == panel.start_pose["rail_m"]
    panel.clearance_ui.value = -1.
    panel.dispatch("transfer_plan:clearance")
    assert panel.clearance_ui.value == panel.sim.config[ui.WORKPIECE_CLEARANCE_KEY] == 30.
