"""Measurement annotations hide together without changing physical state."""
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from skin_tracker.app import Simulator
from skin_tracker.config import DEFAULT_CONFIG, STS_CONFIG, load_config, save_config
from skin_tracker.model import WorkcellModel
from skin_tracker.scene import WorkcellScene


@pytest.mark.parametrize("path", [DEFAULT_CONFIG, STS_CONFIG])
def test_annotations_stay_hidden_during_motion_and_can_be_restored(path):
    config=load_config(path)
    config.update(show_sts=True,show_laser_tracker=True)
    model=WorkcellModel(config)
    scene=WorkcellScene.__new__(WorkcellScene)
    scene.config,scene.model=config,model
    for name in ("robot","attached_robot","tracker_robot","_update_tracker_support"):
        setattr(scene,name,Mock())
    for name in ("tcp_frame","tcp_marker","tcp_label","bracket_root","attached_root",
                 "center","mount_frame","mount_label","optical_frame","optical_negative_axes",
                 "receiver_arrow","receiver_label","target_label","tracker_label",
                 "tracker_center_marker","tracker_optical_frame","tracker_emitter_arrow",
                 "tracker_emitter_label","tracker_root","gizmo","beam","axis"):
        setattr(scene,name,SimpleNamespace(visible=True))
    scene.joint_axes=[SimpleNamespace(visible=True) for _ in range(2)]
    scene.optical_axis_labels={sign+axis:SimpleNamespace(visible=True)
                               for sign in ("+","-") for axis in "XYZ"}
    scene.slots={key:SimpleNamespace(visible=True)
                 for key in ("tracker_body","tracker_head","carriage","workpiece")}
    annotations=[scene.center,scene.target_label,scene.tracker_label,scene.mount_frame,
                 scene.mount_label,scene.optical_frame,scene.optical_negative_axes,
                 scene.receiver_arrow,scene.receiver_label,scene.tracker_center_marker,
                 scene.tracker_optical_frame,scene.tracker_emitter_arrow,scene.tracker_emitter_label,
                 *scene.optical_axis_labels.values()]
    if model.attachment:
        annotations.extend(scene.joint_axes)
    for show,offset in ((False,0.),(False,.01),(True,.01),(False,.02)):
        cfg=model.update(config["initial_rail_m"]+offset,config["initial_arm_deg"])
        pose=model.mount_transform.copy()
        scene.update(cfg,config["tracker_position_m"],None,show_axes=show,show_beam=True)
        np.testing.assert_array_equal(model.mount_transform,pose)
        assert scene.beam.visible
        if not show:
            assert all(not h.visible for h in annotations)
        else:
            assert scene.center.visible and scene.target_label.visible and scene.mount_frame.visible
            if model.optics is not None:
                assert all(h.visible for h in scene.optical_axis_labels.values())


def test_both_menu_switches_share_state_and_persist(tmp_path):
    sim=Simulator.__new__(Simulator)
    sim.config=load_config(DEFAULT_CONFIG)
    sim.axes_ui=SimpleNamespace(value=True)
    sim.view_axes_ui=SimpleNamespace(value=True)
    for visible in (False,True,False):
        sim.dispatch("tracking_annotations",visible)
        assert sim.axes_ui.value is visible and sim.view_axes_ui.value is visible
        assert sim.dirty
        saved=save_config(sim.config,tmp_path/"scene.json")
        assert load_config(saved)["show_tracking_annotations"] is visible


@pytest.mark.parametrize("invalid", ["false",0,None])
def test_invalid_annotation_preference_rejected(tmp_path,invalid):
    config=load_config(DEFAULT_CONFIG)
    config["show_tracking_annotations"]=invalid
    saved=save_config(config,tmp_path/"invalid.json")
    with pytest.raises(ValueError,match="show_tracking_annotations"):
        load_config(saved)
