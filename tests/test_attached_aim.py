"""Signed aiming, joint limits and continuity for original exported geometry."""
from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
from numpy.testing import assert_allclose
from scipy.spatial.transform import Rotation

from skin_tracker.attached_aim import evaluate_attached_aim, solve_attached_aim
from skin_tracker.attachment import AttachedMechanism
from skin_tracker.optics import OpticalReference


def transform(xyz=(0, 0, 0), rpy=(0, 0, 0)):
    value = np.eye(4)
    value[:3, :3] = Rotation.from_euler("xyz", rpy).as_matrix()
    value[:3, 3] = xyz
    return value


class PureOptics:
    """Independent FK fixture with an optional moving, offset optical centre."""
    def __init__(self, bounds=((None, None), (-math.pi / 2, math.pi / 2)), offset=(0, 0, 0), sign=1):
        self.attachment = SimpleNamespace(joint_limits=lambda i: bounds[i])
        self.axis_vector = np.array([sign, 0.0, 0.0])
        self.offset = np.array(offset, dtype=float)
        self.calls = 0

    def pose(self, parent, q):
        self.calls += 1
        yaw, pitch = q
        turn = transform(rpy=[0, 0, yaw])
        # Deliberately offset the pitch axis from yaw and the optical point
        # from pitch; the centre therefore moves in both joint coordinates.
        tilt = transform(self.offset, [0, -pitch, 0])
        return parent @ turn @ tilt @ transform(self.offset * 0.37)


class AttachedAimTests(unittest.TestCase):
    def setUp(self):
        self.parent = np.eye(4)

    def target_from(self, optics, q, distance=2.0, parent=None):
        parent = self.parent if parent is None else parent
        pose = optics.pose(parent, q)
        return pose[:3, 3] + distance * pose[:3, :3] @ optics.axis_vector

    def test_evaluation_distinguishes_forward_from_reverse(self):
        optics = PureOptics()
        forward = evaluate_attached_aim(optics, self.parent, [2, 0, 0], [0, 0])
        reverse = evaluate_attached_aim(optics, self.parent, [-2, 0, 0], [0, 0])
        self.assertTrue(forward.reachable)
        self.assertFalse(reverse.reachable)
        self.assertAlmostEqual(reverse.error_deg, 180)
        assert_allclose(reverse.direction_world, [1, 0, 0])
        negative_axis = PureOptics(sign=-1)
        self.assertTrue(evaluate_attached_aim(negative_axis, self.parent, [-2, 0, 0], [0, 0]).reachable)

    def test_antipodal_stationary_start_escapes_and_keeps_nearby_winding(self):
        optics = PureOptics()
        result = solve_attached_aim(optics, self.parent, [-2, 0, 0], [0, 0])
        self.assertTrue(result.reachable, result)
        self.assertAlmostEqual(abs(result.yaw), math.pi, places=6)
        near = solve_attached_aim(optics, self.parent, [-2, 0, 0], [2 * math.pi + 0.1, 0])
        self.assertTrue(near.reachable)
        self.assertAlmostEqual(near.yaw, 3 * math.pi, places=6)

    def test_zero_pi_limits_and_poles_are_reachable(self):
        optics = PureOptics(bounds=((-math.pi, math.pi), (-math.pi / 2, math.pi / 2)))
        for q in ([0, 0], [math.pi, 0.31], [-math.pi, -0.4], [1.7, math.pi / 2], [-0.9, -math.pi / 2]):
            with self.subTest(q=q):
                result = solve_attached_aim(optics, self.parent, self.target_from(optics, q), [0, 0])
                self.assertTrue(result.reachable, result)
                self.assertLess(result.error_deg, 1e-6)
                self.assertTrue(-math.pi <= result.yaw <= math.pi)
                self.assertTrue(-math.pi / 2 <= result.pitch <= math.pi / 2)

    def test_limits_saturate_and_report_the_actual_finite_error(self):
        optics = PureOptics(bounds=((-0.25, 0.25), (-0.2, 0.2)))
        result = solve_attached_aim(optics, self.parent, [0, 3, 0], [0, 0])
        self.assertFalse(result.reachable)
        self.assertAlmostEqual(result.yaw, 0.25, places=7)
        self.assertAlmostEqual(result.pitch, 0, places=5)
        self.assertAlmostEqual(result.error_deg, 90 - math.degrees(0.25), places=6)
        measured = evaluate_attached_aim(optics, self.parent, [0, 3, 0], [result.yaw, result.pitch])
        self.assertAlmostEqual(measured.error_deg, result.error_deg, places=12)
        frozen = PureOptics(bounds=((0, 0), (0, 0)))
        result = solve_attached_aim(frozen, self.parent, [-3, 0, 0], [0, 0])
        self.assertEqual(result.error_deg, 180)
        self.assertFalse(result.reachable)

    def test_moving_optical_centre_uses_trial_configuration_not_zero_pose(self):
        optics = PureOptics(offset=[0.04, -0.03, 0.06])
        desired_q = [0.63, -0.51]
        parent = transform([1.3, -0.8, 0.7], [0.2, -0.3, 0.8])
        target = self.target_from(optics, desired_q, distance=0.25, parent=parent)
        result = solve_attached_aim(optics, parent, target, [0.5, -0.4])
        self.assertTrue(result.reachable, result)
        assert_allclose([result.yaw, result.pitch], desired_q, atol=2e-8)
        pose = optics.pose(parent, [result.yaw, result.pitch])
        desired_direction = target - pose[:3, 3]
        desired_direction /= np.linalg.norm(desired_direction)
        assert_allclose(result.direction_world, desired_direction, atol=1e-8)

    def test_continuous_joint_does_not_jump_at_pi_and_uses_fast_warm_start(self):
        optics = PureOptics()
        previous = np.array([3.0, 0.25])
        maximum_calls = 0
        for yaw in np.linspace(3.0, 3.4, 25):
            target = self.target_from(optics, [yaw, 0.25])
            before = optics.calls
            result = solve_attached_aim(optics, self.parent, target, previous)
            maximum_calls = max(maximum_calls, optics.calls - before)
            self.assertTrue(result.reachable)
            q = np.array([result.yaw, result.pitch])
            self.assertLess(np.linalg.norm(q - previous), 0.03)
            assert_allclose(q, [yaw, 0.25], atol=1e-8)
            previous = q
        # Count FK work, avoiding a timing assertion dependent on machine load.
        self.assertLess(maximum_calls, 40)

    def test_competing_solution_branches_favour_the_previous_pose(self):
        optics = PureOptics(bounds=((None, None), (-math.pi, math.pi)))
        target = self.target_from(optics, [0.2, 0.3])
        previous = np.array([math.pi + 0.25, math.pi - 0.35])
        result = solve_attached_aim(optics, self.parent, target, previous)
        self.assertTrue(result.reachable)
        assert_allclose([result.yaw, result.pitch], [math.pi + 0.2, math.pi - 0.3], atol=1e-8)

    def test_coincidence_invalid_inputs_and_evaluation_limits_raise(self):
        optics = PureOptics(offset=[0.01, -0.02, 0.03])
        q = [0.2, 0.3]
        centre = optics.pose(self.parent, q)[:3, 3]
        for function in (solve_attached_aim, evaluate_attached_aim):
            with self.subTest(function=function.__name__), self.assertRaisesRegex(ValueError, "重合"):
                function(optics, self.parent, centre, q)
            with self.assertRaises(ValueError):
                function(optics, self.parent, [1, np.nan, 0], q)
            with self.assertRaises(ValueError):
                function(optics, self.parent, [1, 0, 0], [np.nan, 0])
        with self.assertRaises(ValueError):
            evaluate_attached_aim(optics, self.parent, [2, 1, 0], [0, 2])


class RealSTSAttachedAimTests(unittest.TestCase):
    def setUp(self):
        assets = Path(__file__).resolve().parents[1] / "assets" / "sts_configured"
        self.attachment = AttachedMechanism({
            "urdf": str(assets / "mechanism.urdf"),
            "joint_names": ["group_joint_g002", "group_joint_g003"],
            "mount_xyz_m": [0.07, -0.03, 0.2], "mount_rpy_deg": [15, -20, 35],
            "initial_joint_deg": [12, -23],
        })
        project = json.loads((assets / "project.json").read_text(encoding="utf-8"))
        centre = next(f for f in project["features"] if f["kind"] == "point")
        frame = next(f for f in project["features"] if f["kind"] == "frame")
        # +Y is an explicit test assumption, not a receiver-axis calibration.
        self.optics = OpticalReference(self.attachment, {
            "link": "g003", "center_cad_m": centre["point_m"],
            "frame_cad_rpy_deg": frame["rpy_deg"], "receiver_axis": "+Y",
        })

    def test_real_export_known_reachable_angles_and_unchanged_scene_state(self):
        rng = np.random.default_rng(1729)
        original_cfg = self.attachment.cfg
        original_head = self.attachment.urdf.get_transform("g003", "cad_world").copy()
        cases = [[0, 0], [math.pi, 0.37], [-math.pi, -0.28], [1.1, math.pi], [-0.7, -math.pi]]
        cases.extend(rng.uniform(-2.9, 2.9, size=(8, 2)).tolist())
        for index, known in enumerate(cases):
            parent = transform([0.4 + index * 0.13, -0.7, 1.2], [0.2, -0.3, index * 0.17])
            pose = self.optics.pose(parent, known)
            tracker = pose[:3, 3] + (0.3 + index * 0.2) * self.optics.direction(parent, known)
            with self.subTest(known=known):
                result = solve_attached_aim(self.optics, parent, tracker, [0, 0])
                self.assertTrue(result.reachable, result)
                measured = evaluate_attached_aim(self.optics, parent, tracker, [result.yaw, result.pitch])
                self.assertLess(measured.error_deg, 1e-6)
                assert_allclose(result.direction_world, measured.direction_world, atol=1e-12)
                assert_allclose(self.attachment.cfg, original_cfg)
                assert_allclose(self.attachment.urdf.get_transform("g003", "cad_world"), original_head)

    def test_real_export_station_motion_maintains_pointing_and_continuity(self):
        from skin_tracker.config import DEFAULT_CONFIG, load_config
        from skin_tracker.model import WorkcellModel
        from skin_tracker.motion import demo_state

        config = load_config(DEFAULT_CONFIG)
        robot = WorkcellModel(config)
        tracker = np.asarray(config["tracker_position_m"])
        previous = np.array([0.0, 0.0])
        original_cfg = self.attachment.cfg
        for index, progress in enumerate(np.linspace(0, 1, 81)):
            rail, arm, _ = demo_state(progress, config["stations_m"], config["initial_arm_deg"])
            robot.update(rail, arm)
            parent = robot.transform("flange")
            result = solve_attached_aim(self.optics, parent, tracker, previous)
            self.assertTrue(result.reachable, (progress, result))
            current = np.array([result.yaw, result.pitch])
            if index:
                self.assertLess(np.linalg.norm(current - previous), 0.4)
            self.assertLess(evaluate_attached_aim(self.optics, parent, tracker, current).error_deg, 1e-6)
            previous = current
        assert_allclose(self.attachment.cfg, original_cfg)

    def test_real_reference_requires_an_explicit_signed_axis(self):
        self.optics.set_axis(None)
        with self.assertRaisesRegex(ValueError, "接收轴"):
            solve_attached_aim(self.optics, np.eye(4), [1, 2, 3], [0, 0])


if __name__ == "__main__":
    unittest.main()
