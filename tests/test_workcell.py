"""Integration checks against the actual supplied workcell URDF."""

import copy
import math
from pathlib import Path
import tempfile
import unittest
import xml.etree.ElementTree as ET

import numpy as np

from skin_tracker.config import DEFAULT_CONFIG, load_config
from skin_tracker.kinematics import solve_aim
from skin_tracker.model import WorkcellModel


class WorkcellTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = load_config(DEFAULT_CONFIG)

    def setUp(self):
        self.model = WorkcellModel(self.config)

    def test_initial_configuration_and_vector_order(self):
        expected_names = [
            self.config["rail_joint"], *self.config["arm_joints"],
            self.config["target_yaw_joint"], self.config["target_pitch_joint"],
        ]
        expected_values = [
            self.config["initial_rail_m"], *np.deg2rad(self.config["initial_arm_deg"]), 0, 0
        ]
        expected = dict(zip(expected_names, expected_values))
        for name, value in zip(self.model.urdf.actuated_joint_names, self.model.urdf.cfg):
            self.assertAlmostEqual(value, expected[name])
        result = self.model.update(1.1, self.config["initial_arm_deg"], yaw=7.2, pitch=0.4)
        np.testing.assert_array_equal(result, self.model.urdf.cfg)
        self.assertAlmostEqual(result[self.model.urdf.actuated_joint_names.index("target_yaw")], 7.2)

    def test_rail_moves_arm_mount_and_tool_together(self):
        before_mount = self.model.mount_transform
        before_tool = self.model.transform(self.config["tool_link"])
        self.model.update(self.config["initial_rail_m"] + 0.3, self.config["initial_arm_deg"])
        np.testing.assert_allclose(self.model.mount_transform[:3, 3] - before_mount[:3, 3], [0.3, 0, 0], atol=1e-12)
        np.testing.assert_allclose(self.model.transform(self.config["tool_link"])[:3, 3] - before_tool[:3, 3], [0.3, 0, 0], atol=1e-12)
        np.testing.assert_allclose(self.model.mount_transform[:3, :3], before_mount[:3, :3], atol=1e-12)

    def test_random_arm_rail_and_target_tracking_matches_real_urdf(self):
        rng = np.random.default_rng(821)
        previous_yaw = 0.0
        for _ in range(100):
            arm = []
            for name in self.config["arm_joints"]:
                lower, upper = self.model.joint_limits(name)
                arm.append(math.degrees(rng.uniform(lower + 0.01, upper - 0.01)))
            rail = rng.uniform(*self.config["rail_limits_m"])
            self.model.update(rail, arm)
            mount = self.model.mount_transform
            direction = rng.normal(size=3)
            direction /= np.linalg.norm(direction)
            tracker = mount[:3, 3] + rng.uniform(0.5, 8) * direction
            aim = solve_aim(mount, tracker, previous_yaw)
            self.assertTrue(aim.reachable)
            cfg = self.model.update(rail, arm, aim.yaw, aim.pitch)
            head = self.model.transform(self.model.optical_link)
            np.testing.assert_allclose(head[:3, 0], direction, atol=2e-11)
            np.testing.assert_allclose(head[:3, 3], mount[:3, 3], atol=1e-12)
            np.testing.assert_allclose(self.model.mount_transform, mount, atol=1e-12)
            np.testing.assert_array_equal(self.model.urdf.cfg, cfg)
            previous_yaw = aim.yaw

    def test_limits_and_rejected_updates_do_not_change_state(self):
        before = self.model.urdf.cfg.copy()
        arm = list(self.config["initial_arm_deg"])
        _, upper = self.model.joint_limits(self.config["arm_joints"][1])
        arm[1] = math.degrees(upper) + 0.1
        with self.assertRaisesRegex(ValueError, "joint_2.*URDF"):
            self.model.update(1.2, arm)
        np.testing.assert_array_equal(self.model.urdf.cfg, before)
        with self.assertRaisesRegex(ValueError, "rail_limits_m"):
            self.model.update(100, self.config["initial_arm_deg"])
        np.testing.assert_array_equal(self.model.urdf.cfg, before)
        self.assertEqual(self.model.joint_limits("target_yaw"), (None, None))

    def test_transforms_are_copies(self):
        transform = self.model.mount_transform
        original = transform.copy()
        transform[:] = 0
        np.testing.assert_array_equal(self.model.mount_transform, original)

    def test_missing_joint_and_link_are_rejected(self):
        for key in ("rail_joint", "tool_link"):
            config = copy.deepcopy(self.config)
            config[key] = "missing_name"
            with self.assertRaisesRegex(ValueError, "missing_name"):
                WorkcellModel(config)

    def test_invalid_initial_arm_and_rail_limits_are_rejected(self):
        config = copy.deepcopy(self.config)
        config["initial_arm_deg"][0] = 1000
        with self.assertRaisesRegex(ValueError, "joint_1"):
            WorkcellModel(config)
        config = copy.deepcopy(self.config)
        config["rail_limits_m"][1] = 5
        with self.assertRaisesRegex(ValueError, "rail_limits_m"):
            WorkcellModel(config)

    def test_target_joint_geometry_contract_is_validated(self):
        modifications = (
            ("target_yaw", "axis", {"xyz": "0 1 0"}, "axis.*\\+Z"),
            ("target_pitch", "axis", {"xyz": "0 1 0"}, "axis.*-Y"),
            ("target_pitch", "origin", {"xyz": "0.001 0 0"}, "origin"),
            ("target_yaw", "parent", {"link": "flange"}, "parent"),
            ("target_pitch", "parent", {"link": "target_mount"}, "parent"),
        )
        with tempfile.TemporaryDirectory() as directory:
            for joint_name, element, attributes, message in modifications:
                with self.subTest(joint=joint_name, element=element):
                    tree = ET.parse(self.config["robot_urdf"])
                    node = tree.getroot().find(f"joint[@name='{joint_name}']/{element}")
                    node.attrib.update(attributes)
                    path = Path(directory) / "modified.urdf"
                    tree.write(path, encoding="utf-8", xml_declaration=True)
                    config = copy.deepcopy(self.config)
                    config["robot_urdf"] = str(path)
                    with self.assertRaisesRegex(ValueError, message):
                        WorkcellModel(config)


if __name__ == "__main__":
    unittest.main()
