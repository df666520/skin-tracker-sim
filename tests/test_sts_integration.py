"""Configured STS attachment must follow the robot and survive scene saves."""
import copy
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from skin_tracker.app import Simulator
from skin_tracker.config import DEFAULT_CONFIG, ROOT, load_config
from skin_tracker.model import WorkcellModel


def attached_scene():
    config = load_config(DEFAULT_CONFIG)
    config["attached_target"] = {
        "urdf": str(ROOT / "assets/sts_configured/mechanism.urdf"),
        "parent_link": "flange",
        "joint_names": ["group_joint_g002", "group_joint_g003"],
        "initial_joint_deg": [0, 0],
        "mount_xyz_m": [-0.105, 0.019, 0.320],
        "mount_rpy_deg": [101.76, 0, 90],
    }
    return config


def test_exported_sts_follows_rail_and_all_six_robot_joints():
    config = attached_scene()
    model = WorkcellModel(config)
    target = model.attachment
    target.update(np.deg2rad([37, -56]))
    for link in ("g001", "g002", "g003"):
        expected_local = target.mount_transform @ target.urdf.get_transform(link, "cad_world")
        original = target.world_transform(model.transform("flange"), link)
        model.update(config["initial_rail_m"] + 0.4, config["initial_arm_deg"])
        np.testing.assert_allclose(target.world_transform(model.transform("flange"), link)[:3, 3],
                                   original[:3, 3] + [0.4, 0, 0], atol=1e-10)
        for index in range(6):
            arm = config["initial_arm_deg"].copy()
            arm[index] += 11
            model.update(2.1, arm)
            parent = model.transform("flange")
            world = target.world_transform(parent, link)
            np.testing.assert_allclose(np.linalg.inv(parent) @ world, expected_local, atol=1e-10)
        model.update(config["initial_rail_m"], config["initial_arm_deg"])


def test_original_target_visuals_are_replaced_only_in_attached_scene():
    attached = WorkcellModel(attached_scene())
    original = WorkcellModel(load_config(DEFAULT_CONFIG))
    for name in ("target_mount", "target_yoke", "target_head"):
        assert not attached.urdf.link_map[name].visuals
        assert original.urdf.link_map[name].visuals
    assert len(attached.attachment.urdf.scene.geometry) == 3


def test_actual_save_action_preserves_mount_and_full_exported_joint_range(tmp_path):
    config = attached_scene()
    model = WorkcellModel(config)
    model.attachment.set_mount([.1, .2, .3], [10, 20, 30])
    config["attached_target"] = copy.deepcopy(model.attachment.spec)
    sim = Simulator.__new__(Simulator)
    sim.config, sim.model = config, model
    sim.rail, sim.arm = 1.7, np.array(config["initial_arm_deg"])
    sim.tracker = np.array(config["tracker_position_m"])
    sim.yaw, sim.pitch = np.deg2rad([-123, 135])
    sim.auto = False
    sim.scene_path = SimpleNamespace(value=str(tmp_path / "saved_sts.json"))
    sim.feedback = SimpleNamespace(content="")
    sim.dispatch("save", None)
    restored_config = load_config(sim.scene_path.value)
    restored = WorkcellModel(restored_config)
    assert Path(restored_config["attached_target"]["urdf"]).is_absolute()
    np.testing.assert_allclose(restored.attachment.cfg, [sim.yaw, sim.pitch])
    np.testing.assert_allclose(restored.attachment.mount_transform, model.attachment.mount_transform)
    assert restored_config["initial_target_deg"] == [0, 0]
