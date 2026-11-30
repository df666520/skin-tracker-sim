"""Tracker anchors, true optical centres, and two-sided tracking regression."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from numpy.testing import assert_allclose

from skin_tracker.attached_aim import evaluate_attached_aim
from skin_tracker.attachment import AttachedMechanism
from skin_tracker.optics import OpticalReference
from skin_tracker.tracker import TrackerModel, aim_tracking_pair


ROOT = Path(__file__).resolve().parents[1]
SIMPLE_URDF = """<robot name="offset_tracker">
<link name="base"/><link name="pan"/><link name="head"/>
<joint name="azimuth" type="continuous"><parent link="base"/><child link="pan"/>
  <axis xyz="0 0 1"/></joint>
<joint name="elevation" type="revolute"><parent link="pan"/><child link="head"/>
  <origin xyz="0.04 0.02 0"/><axis xyz="0 -1 0"/>
  <limit lower="-1.55" upper="1.55" effort="0" velocity="0"/>
</joint></robot>"""


class TrackerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.source = Path(self.temp.name) / "offset.urdf"
        self.source.write_text(SIMPLE_URDF, encoding="utf-8")
        self.spec = {
            "urdf": str(self.source), "parent_link": "world",
            "joint_names": ["azimuth", "elevation"],
            "mount_xyz_m": [-0.09, -0.03, -0.02], "mount_rpy_deg": [0, 0, 0],
            "initial_joint_deg": [0, 0], "auto_aim": True,
            "optical": {"link": "head", "center_cad_m": [0.09, 0.03, 0.02],
                        "frame_cad_rpy_deg": [0, 0, 0], "receiver_axis": "+X"},
        }

    def sts(self, offset=False):
        spec = copy.deepcopy(self.spec)
        if not offset:
            # A point at the pan origin still follows the offset pitch joint;
            # the tests intentionally retain the true exported geometry.
            spec["optical"]["center_cad_m"] = [0.04, 0.02, 0]
            spec["mount_xyz_m"] = [-0.04, -0.02, 0]
        attachment = AttachedMechanism(spec)
        return attachment, OpticalReference(attachment, spec["optical"])

    def test_anchor_root_and_position_are_distinct_from_moving_optical_centre(self):
        tracker = TrackerModel(self.spec, [1, -2, 1.5])
        assert_allclose(tracker.optical_center, tracker.position, atol=1e-14)
        root = tracker.root_transform.copy()
        tracker.update([0.7, -0.3])
        assert_allclose(tracker.root_transform, root)
        self.assertGreater(np.linalg.norm(tracker.optical_center - tracker.position), 0.01)
        assert_allclose(tracker.parent_transform[:3, :3], np.eye(3))
        position_copy = tracker.position
        position_copy[:] = 100
        assert_allclose(tracker.position, [1, -2, 1.5])
        before_centre, before_angles = tracker.optical_center, tracker.angles
        tracker.set_position([1.3, -1.8, 1.4])
        assert_allclose(tracker.optical_center - before_centre, [0.3, 0.2, -0.1])
        assert_allclose(tracker.angles, before_angles)

    def test_saved_owned_spec_preserves_controls_and_reordered_joints(self):
        spec = copy.deepcopy(self.spec)
        spec["joint_names"] = ["elevation", "azimuth"]
        tracker = TrackerModel(spec, [1, 2, 3])
        tracker.update([0.4, 1.2])
        tracker.auto_aim = False
        tracker.set_axis("-X")
        restored = TrackerModel(json.loads(json.dumps(tracker.spec)), tracker.position)
        assert_allclose(restored.angles, [0.4, 1.2])
        assert_allclose(restored.mechanism.cfg, [1.2, 0.4])
        assert_allclose(restored.optical_center, tracker.optical_center)
        self.assertFalse(restored.auto_aim)
        self.assertEqual(restored.optics.axis, "-X")
        self.assertEqual(spec["optical"]["receiver_axis"], "+X")
        self.assertTrue(spec["auto_aim"])
        self.assertEqual(spec["initial_joint_deg"], [0, 0])

    def test_unknown_axis_disables_auto_and_direction_switch_changes_error(self):
        tracker = TrackerModel(self.spec, [0, 0, 0])
        self.assertTrue(tracker.evaluate([2, 0, 0]).reachable)
        tracker.set_axis("-X")
        self.assertAlmostEqual(tracker.evaluate([2, 0, 0]).error_deg, 180)
        tracker.set_axis(None)
        self.assertFalse(tracker.auto_aim)
        self.assertFalse(tracker.spec["auto_aim"])
        self.assertIsNone(tracker.spec["optical"]["receiver_axis"])
        self.assertIsNone(tracker.evaluate([2, 0, 0]))
        with self.assertRaises(ValueError):
            tracker.auto_aim = True
        self.assertFalse(tracker.auto_aim)
        restored = TrackerModel({**self.spec, "optical": {**self.spec["optical"], "receiver_axis": None}}, [0, 0, 0])
        self.assertFalse(restored.auto_aim)
        tracker.set_axis("+X")
        self.assertFalse(tracker.auto_aim)
        tracker.auto_aim = True
        self.assertTrue(tracker.spec["auto_aim"])

    def test_invalid_updates_and_axis_changes_leave_valid_state_intact(self):
        tracker = TrackerModel(self.spec, [1, 2, 3])
        tracker.update([0.3, 0.2])
        before_spec, before_position, before_angles = copy.deepcopy(tracker.spec), tracker.position, tracker.angles
        for action in (lambda: tracker.update([0.8, 2]), lambda: tracker.set_position([1, np.nan, 3]),
                       lambda: tracker.set_axis("Y"), lambda: setattr(tracker, "auto_aim", "yes")):
            with self.assertRaises(ValueError):
                action()
            self.assertEqual(tracker.spec, before_spec)
            assert_allclose(tracker.position, before_position)
            assert_allclose(tracker.angles, before_angles)

    def test_manual_tracker_is_targeted_at_true_centre_not_anchor(self):
        sts, optics = self.sts()
        tracker = TrackerModel(self.spec, [1.1, -1.6, 0.5])
        tracker.auto_aim = False
        tracker.update([0.9, -0.45])
        manual = tracker.angles
        anchor = tracker.position
        sts_result, tracker_result = aim_tracking_pair(optics, np.eye(4), tracker, [0, 0])
        self.assertTrue(sts_result.reachable)
        self.assertIsNotNone(tracker_result)
        assert_allclose(tracker.angles, manual)
        assert_allclose(tracker.position, anchor)
        actual = evaluate_attached_aim(optics, np.eye(4), tracker.optical_center, [sts_result.yaw, sts_result.pitch])
        self.assertAlmostEqual(actual.error_deg, sts_result.error_deg, places=12)
        wrong_anchor = evaluate_attached_aim(optics, np.eye(4), tracker.position, [sts_result.yaw, sts_result.pitch])
        self.assertGreater(wrong_anchor.error_deg, 0.1)

    def test_manual_sts_and_unselected_axes_still_supply_real_optical_points(self):
        sts, optics = self.sts()
        tracker = TrackerModel(self.spec, [1.2, -1.7, 0.6])
        manual = np.array([0.2, -0.3])
        sts_result, tracker_result = aim_tracking_pair(optics, np.eye(4), tracker, manual, sts_auto=False)
        assert_allclose(sts.cfg, manual)
        self.assertFalse(sts_result.reachable)
        self.assertTrue(tracker_result.reachable)
        optics.set_axis(None)
        result = aim_tracking_pair(optics, np.eye(4), tracker, manual, sts_auto=True)
        self.assertIsNone(result[0])
        self.assertTrue(result[1].reachable)
        assert_allclose(sts.cfg, manual)
        tracker.set_axis(None)
        tracker_before = tracker.angles
        result = aim_tracking_pair(optics, np.eye(4), tracker, manual)
        self.assertEqual(result, (None, None))
        assert_allclose(tracker.angles, tracker_before)

    def test_pair_final_errors_use_final_two_centres_after_iteration(self):
        sts, optics = self.sts(offset=True)
        tracker = TrackerModel(self.spec, [0.7, -0.8, 0.25])
        tracker_root = tracker.root_transform.copy()
        sts_result, tracker_result = aim_tracking_pair(optics, np.eye(4), tracker, [0, 0])
        final_sts = optics.pose(np.eye(4))[:3, 3]
        final_tracker = tracker.optical_center
        sts_evaluated = evaluate_attached_aim(optics, np.eye(4), final_tracker, sts.cfg)
        tracker_evaluated = tracker.evaluate(final_sts)
        self.assertAlmostEqual(sts_result.error_deg, sts_evaluated.error_deg, places=12)
        self.assertAlmostEqual(tracker_result.error_deg, tracker_evaluated.error_deg, places=12)
        self.assertEqual(sts_result.reachable, sts_evaluated.reachable)
        self.assertEqual(tracker_result.reachable, tracker_evaluated.reachable)
        assert_allclose(tracker.root_transform, tracker_root)
        assert_allclose(sts_result.direction_world, -tracker_result.direction_world, atol=2e-8)

    def test_pair_coincidence_failure_does_not_apply_partial_manual_state(self):
        sts, optics = self.sts()
        sts.update([0.3, 0.1])
        manual = [0.7, -0.2]
        centre = optics.pose(np.eye(4), manual)[:3, 3]
        tracker = TrackerModel(self.spec, centre)
        before_sts, before_tracker, before_spec = sts.cfg, tracker.angles, copy.deepcopy(tracker.spec)
        with self.assertRaisesRegex(ValueError, "重合"):
            aim_tracking_pair(optics, np.eye(4), tracker, manual)
        assert_allclose(sts.cfg, before_sts)
        assert_allclose(tracker.angles, before_tracker)
        self.assertEqual(tracker.spec, before_spec)


class RealRadianTests(unittest.TestCase):
    def real_tracker(self):
        source = ROOT / "configs" / "radian_tracker.json"
        spec = json.loads(source.read_text(encoding="utf-8"))
        spec["urdf"] = str((source.parent / spec["urdf"]).resolve())
        return TrackerModel(spec, [1.7, -2.2, 1.65])

    def test_real_radian_zero_anchor_and_fixed_base_during_aiming(self):
        tracker = self.real_tracker()
        tracker.update([0, 0])
        assert_allclose(tracker.optical_center, tracker.position, atol=1e-12)
        root = tracker.root_transform.copy()
        base = tracker.mechanism.world_transform(tracker.parent_transform, "g001").copy()
        for target in ([0, 1, 1.2], [2, 1.5, 2], [4, -0.5, 0.8]):
            result = tracker.aim_at(target)
            self.assertTrue(result.reachable, result)
            assert_allclose(tracker.root_transform, root, atol=1e-12)
            assert_allclose(tracker.mechanism.world_transform(tracker.parent_transform, "g001"), base, atol=1e-12)
            assert_allclose(tracker.position, [1.7, -2.2, 1.65])

    def test_real_radian_and_sts_follow_station_motion_with_final_collinear_axes(self):
        from skin_tracker.config import STS_CONFIG, load_config
        from skin_tracker.model import WorkcellModel
        from skin_tracker.motion import demo_state

        config = load_config(STS_CONFIG)
        robot = WorkcellModel(config)
        tracker = self.real_tracker()
        root = tracker.root_transform.copy()
        previous = np.array([0.0, 0.0])
        for progress in np.linspace(0, 1, 17):
            rail, arm, _ = demo_state(progress, config["stations_m"], config["initial_arm_deg"])
            robot.update(rail, arm)
            parent = robot.transform(robot.attachment.parent_link)
            sts_result, tracker_result = aim_tracking_pair(robot.optics, parent, tracker, previous)
            self.assertTrue(sts_result.reachable, (progress, sts_result))
            self.assertTrue(tracker_result.reachable, (progress, tracker_result))
            sts_centre = robot.optics.pose(parent)[:3, 3]
            direction = tracker.optical_center - sts_centre
            direction /= np.linalg.norm(direction)
            assert_allclose(sts_result.direction_world, direction, atol=1e-8)
            assert_allclose(tracker_result.direction_world, -direction, atol=1e-8)
            measured = tracker.evaluate(sts_centre)
            self.assertAlmostEqual(tracker_result.error_deg, measured.error_deg, places=12)
            assert_allclose(tracker.root_transform, root, atol=1e-12)
            previous = np.array([sts_result.yaw, sts_result.pitch])


if __name__ == "__main__":
    unittest.main()
