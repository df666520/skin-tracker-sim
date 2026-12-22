"""Integration of the trajectory editor with the scene, execution and planner."""
from copy import deepcopy
import json
from unittest.mock import Mock

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from skin_tracker.geometry_state import validate_workbench
from skin_tracker.interface_language import _markup, english
from skin_tracker.kinematics import matrix_to_wxyz
from skin_tracker.mdp_experiment_ui import MDPExperimentPanel, MODES
from skin_tracker.multistation_toolpath import matches_feed_reference
from skin_tracker.multistation_ui import world_frames
from tests.test_multistation_ui import Gui, default_panel, linked_panel


@pytest.fixture
def manager(linked_panel):
    sim = linked_panel.sim
    sim.feedback = Mock()
    sim.persist_settings = Mock()
    path = sim.path_manager.path("second")
    path["points_m"] = [[0., 0., 0.], [.4, 0., 0.], [.8, 0., 0.]]
    path["rpy_deg"] = [[0., 0., a] for a in (10., 20., 30.)]
    linked_panel.open_mdg(paper=True)
    sim.path_manager.select("second", 1)
    sim.path_manager.update()
    return sim.path_manager


def _angle(manager, angles):
    for ui, angle in zip(manager.orientation.angles, angles, strict=True):
        ui.value = angle
    manager.dispatch("paths:orientation_angle")


def test_editor_preview_select_another_point_and_cancel(manager):
    edit, sim = manager.orientation, manager.sim
    before = deepcopy(sim.geometry.state)
    assert edit.mode.value == "相对原姿态 · 局部轴" and not edit.previewing
    _angle(manager, [10., 0., 0.])
    assert edit.previewing and manager.move_button.disabled
    assert not sim.geometry.path_frame.visible and not sim.geometry.path_normal.visible
    assert "Preview only" in _markup(edit.info.content)
    assert sum(frame.visible for frame in edit.frames) == 2
    manager.select("second", 2)
    manager.update()
    world = Rotation.from_euler("xyz", [10., 0., 30.], degrees=True).as_matrix()
    np.testing.assert_allclose(manager.frame.wxyz, matrix_to_wxyz(world))
    assert "10.000, 0.000, 30.000" in manager.details.content
    with pytest.raises(ValueError, match="取消预览"):
        manager.begin("second", 2)
    manager.before_action("menu:language")
    assert edit.previewing
    manager.dispatch("paths:orientation_preview")
    assert not edit.previewing and not manager.move_button.disabled
    assert not any(frame.visible for frame in edit.frames)
    assert sim.geometry.path_frame.visible and sim.geometry.path_normal.visible
    assert "0.000, 0.000, 30.000" in manager.details.content
    assert before == sim.geometry.state
    sim.persist_settings.assert_not_called()


def test_apply_fixed_world_pose_resave_and_exact_restore(manager):
    sim, edit = manager.sim, manager.orientation
    p = sim.multistation
    before = deepcopy(sim.geometry.state["paths"])
    arm, rail = sim.arm.copy(), sim.rail
    manager.dispatch("paths:orientation_read")
    assert edit.previewing and edit.mode.value == "统一世界姿态"
    np.testing.assert_allclose([h.value for h in edit.angles], [0., 0., 20.])
    _angle(manager, [22., -12., 34.])
    manager.dispatch("paths:orientation_apply")
    stored = validate_workbench(json.loads(json.dumps(sim.config["geometry_workbench"])))
    assert stored["paths"][0] == before[0]
    path = stored["paths"][1]
    assert path["points_m"] == before[1]["points_m"]
    assert path["orientation_edit"]["mode"] == "fixed"
    frames = world_frames(path, manager.world(path), allow_open=True)
    R = Rotation.from_euler("xyz", [22., -12., 34.], degrees=True).as_matrix()
    np.testing.assert_allclose(frames[:, :3, :3], np.broadcast_to(R, (3, 3, 3)), atol=1.e-12)
    assert manager.selected == ("second", 1)
    assert p._paths[p.path_choice.value] is manager.path("second")
    p._set_run_metadata(p._settings(), path, frames, manager.world(path),
                        dict(initial_rail_m=rail, initial_arm_deg=arm.tolist(), tool_tcp=sim.model.tcp_spec,
                             stations_m=sim.config["stations_m"]), None)
    assert p.run_metadata["orientation_edit"] == dict(mode="fixed", rpy_deg=[22., -12., 34.])
    assert edit.restore.disabled is False and edit.previewing is False
    sim.execution.invalidate.assert_called_with("轨迹姿态已更改，请重新规划。")
    assert sim.persist_settings.call_count == 1

    # Switching toolpaths drops a pending change. Reselecting loads only the saved angles.
    _angle(manager, [5., 10., 15.])
    manager.select("first", 0)
    assert not edit.previewing and edit.restore.disabled
    manager.select("second", 0)
    assert [h.value for h in edit.angles] == [22., -12., 34.]
    manager.dispatch("paths:orientation_restore")
    assert sim.config["geometry_workbench"]["paths"] == before
    assert sim.persist_settings.call_count == 2
    np.testing.assert_array_equal(sim.arm, arm)
    assert sim.rail == rail


def test_fixed_zero_is_available_for_position_only_and_reversible(manager):
    path = manager.path("first")
    path["definition"] = "position"
    path.pop("rpy_deg")
    manager.select("first", 0)
    edit = manager.orientation
    assert edit.mode.disabled and edit.mode.value == "统一世界姿态"
    manager.dispatch("paths:orientation_preview")
    assert edit.previewing and not edit.apply.disabled
    manager.dispatch("paths:orientation_apply")
    assert manager.path("first")["definition"] == "pose"
    manager.dispatch("paths:orientation_restore")
    assert manager.path("first") == path
    assert not manager.frame.visible


def test_edits_invalidate_only_the_matching_orientation_and_flag_previous_batch(manager):
    sim, planner = manager.sim, manager.sim.multistation
    sim.server.gui = Gui()
    sim.mdp_tests = batch = MDPExperimentPanel(sim)
    batch.mode_ui.value = next(name for name, mode in MODES.items() if mode == "mdg_paper")
    batch.update(force=True)
    batch.report = {"metadata": {"path_id": "second"}, "runs": []}
    _angle(manager, [0., 0., 10.])
    manager.dispatch("paths:orientation_apply")
    assert "修改前" in batch.input_notice.content
    assert batch.paths[batch.path.value] is manager.path("second")
    assert planner._paths[planner.path_choice.value] is manager.path("second")
    assert english("所选轨迹已改变，请重新规划。").startswith("Toolpath changed")
    _angle(manager, [0., 0., 30.])
    manager.before_action("menu:command")
    assert not manager.orientation.previewing
    assert manager.path("second")["orientation_edit"]["rpy_deg"][-1] == 10.


def test_invalid_preview_cannot_change_stored_poses(manager):
    before = deepcopy(manager.path("second"))
    _angle(manager, [0., 90., 0.])
    _angle(manager, [0., 90., np.inf])
    assert not manager.orientation.previewing
    assert manager.path("second") == before
    assert "360°" in manager.status.content


def test_explicit_pose_is_not_rebuilt_as_a_feed_reference(manager):
    path = manager.path("second")
    path["rpy_deg"] = [[0., 0., 0.]] * 3
    assert matches_feed_reference(path)
    _angle(manager, [20., 0., 0.])
    manager.dispatch("paths:orientation_apply")
    assert not matches_feed_reference(manager.path("second"))
    manager.dispatch("paths:orientation_restore")
    assert matches_feed_reference(manager.path("second"))
