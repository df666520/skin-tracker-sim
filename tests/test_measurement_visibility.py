"""Measurement visuals can be hidden independently of the physical workcell."""
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest

from skin_tracker.app import Simulator
from skin_tracker.compact_layout import workcell_status
from skin_tracker.config import DEFAULT_CONFIG, STS_CONFIG, load_config, save_config
from skin_tracker.model import WorkcellModel
from skin_tracker.scene import WorkcellScene
from skin_tracker.scene_geometry import SceneGeometry


PREFERENCES = ("show_laser_tracker", "show_sts", "show_laser_beam", "show_tracking_annotations")


def test_view_switches_during_motion_keep_status_and_controls_in_sync():
    sim = Simulator.__new__(Simulator)
    sim.config = load_config(STS_CONFIG)
    sim.phase, sim.rail, sim.status = "手动控制", 1.7, NS(content="STS · 跟踪仪")
    sim.path_manager = Mock(active=True)
    sim.model = NS(attachment=object())
    sim.scene = NS(gizmo=NS(visible=False))
    sim.drag_ui = NS(value=False)
    sim.tracker_view_controls = [sim.drag_ui, NS()]
    sim.target_view_controls = [NS()]
    sim.view_tracker_ui, sim.view_sts_ui = NS(value=False), NS(value=False)
    sim.tool_close_ui, sim.beam_ui, sim.view_beam_ui = NS(), NS(), NS()
    sim._sync_measurement_views()
    assert all(h.disabled for h in sim.tracker_view_controls + sim.target_view_controls)
    assert "手动控制" in workcell_status(sim) and "STS" not in workcell_status(sim)
    sim.dispatch("show_laser_tracker", True)
    assert not sim.drag_ui.disabled and workcell_status(sim) == sim.status.content
    sim.drag_ui.value = sim.scene.gizmo.visible = True
    sim.dispatch("show_sts", True)
    assert not sim.target_view_controls[0].disabled and "STS" in sim.tool_close_ui.label
    sim.dispatch("show_laser_tracker", False)
    assert not sim.scene.gizmo.visible and not sim.drag_ui.value and sim.drag_ui.disabled
    sim.dispatch("show_sts", False)
    for visible in (True, False):
        sim.dispatch("show_laser_beam", visible)
        assert sim.beam_ui.value == sim.view_beam_ui.value == sim.config["show_laser_beam"] == visible
    assert "STS" not in workcell_status(sim) and "1.700 m" in workcell_status(sim)
    sim.path_manager.before_action.assert_not_called()


class _OfflineScene:
    """Use real ViserUrdf and MechanismView with in-memory display handles."""
    def __init__(self):
        self.world_axes = NS()

    def set_up_direction(self, direction):
        pass

    def __getattr__(self, method):
        if not method.startswith("add_"):
            raise AttributeError(method)
        return lambda name, *args, **kwargs: NS(
            name=name, visible=kwargs.get("visible", True), on_click=lambda callback: None,
            position=kwargs.get("position", (0., 0., 0.)), wxyz=kwargs.get("wxyz", (1., 0., 0., 0.)))


@pytest.mark.parametrize("key", PREFERENCES)
def test_scene_display_defaults_round_trip_and_validate(tmp_path, key):
    config = load_config(DEFAULT_CONFIG)
    path = tmp_path / "scene.json"
    config.pop(key, None)
    assert load_config(save_config(config, path))[key] is False
    for value in (True, False):
        config[key] = value
        assert load_config(save_config(config, path))[key] is value
    for invalid in ("false", 0, None):
        config[key] = invalid
        with pytest.raises(ValueError, match=key):
            load_config(save_config(config, path))


@pytest.mark.parametrize("source", [DEFAULT_CONFIG, STS_CONFIG])
def test_devices_stay_hidden_during_motion_and_restore_independently(source):
    config = load_config(source)
    # The demo URDF's tcp is an empty frame. Use its physical tool link for the tool toggle.
    config["tool_link"] = "tool"
    model = WorkcellModel(config)
    scene = WorkcellScene(NS(scene=_OfflineScene()), model, config)
    slots = [scene.slots[key] for key in ("tracker_body", "tracker_head")]
    if model.attachment:
        sts = [scene.attached_root, scene.bracket_root]
        tracker = [scene.tracker_root, scene.tracker_support_root]
        part = scene.tracker_robot.parts[0]["id"]
        scene.tracker_robot.set_color("part", part, (16, 42, 78))
        old_leg = scene.physical_meshes["/laser_tracker_support/leg0"]
        model.tracker_device.set_position(model.tracker_device.position + [0., 0., .2])
    else:
        visuals = model.urdf.scene
        sts = [handle for node, handle in zip(visuals.geometry, scene.robot._meshes, strict=True)
               if visuals.graph.transforms.parents[node] in {"target_mount", "target_yoke", "target_head"}]
        tracker = slots
    assert sts and scene._tool_handles
    assert not any(handle.visible for handle in (*tracker, *sts, scene.beam))
    config["show_tracking_annotations"] = True
    for i, (show_tracker, show_sts, show_beam) in enumerate(
            [(False, False, False), (True, False, False), (False, True, False),
             (True, True, True), (False, False, True), (False, False, False)]):
        if i:
            config.update(show_laser_tracker=show_tracker, show_sts=show_sts, show_laser_beam=show_beam)
        scene.set_tool_visible(i % 2 == 0)
        cfg = model.update(config["initial_rail_m"] + i * .01, config["initial_arm_deg"])
        scene.update(cfg, config["tracker_position_m"], None)
        assert all(handle.visible == show_sts for handle in sts)
        assert all(handle.visible == show_tracker for handle in tracker)
        assert scene.tracker_label.visible == show_tracker and scene.target_label.visible == show_sts
        assert scene.beam.visible == show_beam
        assert all(handle.visible == scene.tool_visible == (i % 2 == 0) for handle in scene._tool_handles)
        if model.attachment:
            assert not any(handle.visible for handle in slots)
            assert scene.physical_meshes["/laser_tracker_support/leg0"] is not old_leg
            np.testing.assert_allclose(scene.tracker_support_root.position, model.tracker_device.position)
            assert scene.tracker_robot.get_color("part", part) == (16, 42, 78)
        if i == 0:
            geometry = SceneGeometry(NS(scene=scene, config=config, model=model))
            fingerprint = geometry.fingerprint()
            ids = {obj.id for obj in geometry.objects}
            assert any(key.startswith("tracker:" if model.attachment else "/assets/tracker_") for key in ids)
            assert any(key.startswith("sts:" if model.attachment else "robot:target_") for key in ids)
        else:
            assert geometry.fingerprint() == fingerprint
