"""Exercise optical selection and persistence through the application actions."""
import copy
import json
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from skin_tracker.app import Simulator
from skin_tracker.config import STS_CONFIG, load_config
from skin_tracker.model import WorkcellModel


def test_receiver_axis_mount_and_auto_mode_round_trip(tmp_path):
    config = load_config(STS_CONFIG)
    model = WorkcellModel(config)
    sim = Simulator.__new__(Simulator)
    sim.config, sim.model = copy.deepcopy(config), model
    sim.yaw, sim.pitch = np.deg2rad([20, 135])
    sim.rail, sim.arm = 2.5, np.array(config["initial_arm_deg"])
    sim.tracker = np.array(config["tracker_position_m"])
    sim.auto = True
    for name in ("auto_ui", "yaw_ui", "pitch_ui", "zero_ui"):
        setattr(sim, name, SimpleNamespace(value=True, disabled=False))
    sim.feedback = SimpleNamespace(content="")
    sim.mount_xyz = SimpleNamespace(value=[.03, -.02, .31])
    sim.mount_rpy = SimpleNamespace(value=[91., 10., 12.])
    sim.scene_path = SimpleNamespace(value=str(tmp_path / "optical_scene.json"))
    sim.dispatch("receiver_axis", "-Y")
    assert sim.auto and sim.zero_ui.disabled and sim.yaw_ui.disabled
    sim.dispatch("target_mount", None)
    sim.dispatch("save", None)
    restored_config = load_config(sim.scene_path.value)
    restored = WorkcellModel(restored_config)
    assert restored_config["auto_aim"] is True
    assert restored.optics.axis == "-Y"
    np.testing.assert_allclose(restored.attachment.mount_transform, model.attachment.mount_transform)
    np.testing.assert_allclose(restored.attachment.cfg, [sim.yaw, sim.pitch])
    assert restored.optics.spec["source"] == config["attached_target"]["optical"]["source"]
    sim.dispatch("receiver_axis", "待指定")
    assert not sim.auto and sim.auto_ui.disabled
    assert not sim.yaw_ui.disabled and not sim.zero_ui.disabled
    sim.dispatch("receiver_axis", "+Y")
    assert not sim.auto_ui.disabled
    sim.dispatch("auto", True)
    assert sim.auto


@pytest.mark.parametrize("field,value", [("receiver_axis", "+W"), ("link", "missing_head"),
                                         ("center_cad_m", [0, 1])])
def test_bad_optical_scene_leaves_current_scene_intact(tmp_path, field, value):
    config = load_config(STS_CONFIG)
    config["attached_target"]["optical"][field] = value
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    sim = Simulator.__new__(Simulator)
    sim.server = Mock()
    sim.stop, sim.build = Mock(), Mock()
    sim.scene_path = SimpleNamespace(value=str(path))
    with pytest.raises(ValueError):
        sim.dispatch("load", None)
    sim.server.scene.reset.assert_not_called()
    sim.server.gui.reset.assert_not_called()
    sim.stop.assert_not_called()
    sim.build.assert_not_called()
