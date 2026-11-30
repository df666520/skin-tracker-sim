"""Numerical checks for the target's physical aiming constraints."""

import math
import unittest

import numpy as np

from skin_tracker.kinematics import (
    aiming_rotation,
    matrix_to_wxyz,
    solve_aim,
    transform_point,
)


def random_rotation(rng):
    rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(rotation) < 0:
        rotation[:, 0] *= -1
    return rotation


class AimingTests(unittest.TestCase):
    def test_joint_axis_convention(self):
        np.testing.assert_allclose(
            aiming_rotation(math.pi / 2, 0)[:, 0], [0, 1, 0], atol=1e-14
        )
        np.testing.assert_allclose(
            aiming_rotation(0, math.pi / 2)[:, 0], [0, 0, 1], atol=1e-14
        )

    def test_random_mounts_and_target_directions(self):
        rng = np.random.default_rng(742)
        for _ in range(300):
            mount = np.eye(4)
            mount[:3, :3] = random_rotation(rng)
            mount[:3, 3] = rng.uniform(-10, 10, 3)
            desired = rng.normal(size=3)
            desired /= np.linalg.norm(desired)
            tracker = mount[:3, 3] + rng.uniform(0.01, 30) * desired
            previous = rng.uniform(-10 * math.pi, 10 * math.pi)
            result = solve_aim(mount, tracker, previous_yaw=previous)
            self.assertTrue(result.reachable)
            self.assertLess(result.error_deg, 1e-8)
            self.assertLessEqual(abs(result.yaw - previous), math.pi + 1e-12)
            np.testing.assert_allclose(result.direction_world, desired, atol=1e-12)
            reconstructed = mount[:3, :3] @ aiming_rotation(result.yaw, result.pitch)[:, 0]
            np.testing.assert_allclose(reconstructed, desired, atol=1e-12)

    def test_yaw_continuity_across_pi(self):
        previous = math.radians(178)
        results = []
        for degrees in (179, 180, 181, 182, 179, 178):
            angle = math.radians(degrees)
            result = solve_aim(np.eye(4), [math.cos(angle), math.sin(angle), 0], previous)
            self.assertTrue(result.reachable)
            self.assertLess(abs(result.yaw - previous), math.radians(4))
            results.append(math.degrees(result.yaw))
            previous = result.yaw
        np.testing.assert_allclose(results, [179, 180, 181, 182, 179, 178], atol=1e-10)

    def test_poles_preserve_previous_yaw(self):
        for yaw in (-7.9, 0.5, 17.2):
            for sign in (-1, 1):
                result = solve_aim(np.eye(4), [0, 0, sign], previous_yaw=yaw)
                self.assertAlmostEqual(result.yaw, yaw)
                self.assertAlmostEqual(result.pitch, sign * math.pi / 2)
                self.assertTrue(result.reachable)
        result = solve_aim(np.eye(4), [0, 0, 1], previous_yaw=4, yaw_limits=(-1, 1))
        self.assertAlmostEqual(result.yaw, 1)
        self.assertTrue(result.reachable)

    def test_finite_yaw_limits_find_equivalent_angle(self):
        target_angle = math.radians(-179)
        result = solve_aim(
            np.eye(4), [math.cos(target_angle), math.sin(target_angle), 0],
            previous_yaw=math.radians(180),
            yaw_limits=tuple(np.radians([170, 190])),
        )
        self.assertTrue(result.reachable)
        self.assertAlmostEqual(math.degrees(result.yaw), 181)

    def test_unreachable_pitch_reports_actual_direction(self):
        result = solve_aim(np.eye(4), [0, 0, 1], pitch_limits=(-0.5, 0.5))
        self.assertFalse(result.reachable)
        self.assertAlmostEqual(result.pitch, 0.5)
        self.assertAlmostEqual(result.error_deg, 90 - math.degrees(0.5))
        np.testing.assert_allclose(result.direction_world, [math.cos(0.5), 0, math.sin(0.5)])

    def test_unreachable_yaw_uses_closest_circular_boundary(self):
        angle = math.radians(-179)
        result = solve_aim(
            np.eye(4), [math.cos(angle), math.sin(angle), 0],
            yaw_limits=tuple(np.radians([170, 175])),
        )
        self.assertFalse(result.reachable)
        self.assertAlmostEqual(math.degrees(result.yaw), 175)
        self.assertAlmostEqual(result.error_deg, 6)

    def test_nonstandard_pitch_can_point_behind_yaw_axis(self):
        result = solve_aim(
            np.eye(4), [-1, 0, 0], yaw_limits=(0, 0),
            pitch_limits=(math.pi - 0.2, math.pi + 0.2),
        )
        self.assertTrue(result.reachable)
        self.assertAlmostEqual(result.pitch, math.pi)

    def test_limited_solution_is_at_least_as_good_as_dense_feasible_grid(self):
        rng = np.random.default_rng(743)
        for _ in range(16):
            target = rng.normal(size=3)
            target /= np.linalg.norm(target)
            yaw_bounds = sorted(rng.uniform(-4, 4, 2))
            pitch_bounds = sorted(rng.uniform(-4, 4, 2))
            result = solve_aim(
                np.eye(4), target, yaw_limits=yaw_bounds, pitch_limits=pitch_bounds
            )
            yaw = np.linspace(*yaw_bounds, 151)[:, None]
            pitch = np.linspace(*pitch_bounds, 151)[None, :]
            grid_dot = (
                target[0] * np.cos(yaw) * np.cos(pitch)
                + target[1] * np.sin(yaw) * np.cos(pitch)
                + target[2] * np.sin(pitch)
            )
            actual_dot = float(np.dot(target, result.direction_world))
            self.assertGreaterEqual(actual_dot + 1e-12, float(grid_dot.max()))
            self.assertGreaterEqual(result.yaw, yaw_bounds[0])
            self.assertLessEqual(result.yaw, yaw_bounds[1])
            self.assertGreaterEqual(result.pitch, pitch_bounds[0])
            self.assertLessEqual(result.pitch, pitch_bounds[1])

    def test_coincident_target_is_rejected(self):
        mount = np.eye(4)
        mount[:3, 3] = [2, 3, 4]
        with self.assertRaisesRegex(ValueError, "distinct"):
            solve_aim(mount, [2, 3, 4])

    def test_invalid_input_is_rejected(self):
        scaled = np.diag([2, 1, 1, 1])
        for kwargs in (
            {"mount_transform": scaled, "tracker_position": [1, 0, 0]},
            {"mount_transform": np.eye(4), "tracker_position": [np.nan, 0, 0]},
            {"mount_transform": np.eye(4), "tracker_position": [1, 0, 0], "yaw_limits": (1, -1)},
        ):
            with self.assertRaises(ValueError):
                solve_aim(**kwargs)


class TransformTests(unittest.TestCase):
    def test_transform_point(self):
        transform = np.eye(4)
        transform[:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
        transform[:3, 3] = [3, 4, 5]
        np.testing.assert_allclose(transform_point(transform, [2, 0, 1]), [3, 6, 6])

    def test_quaternion_is_wxyz_and_handles_half_turns(self):
        np.testing.assert_allclose(matrix_to_wxyz(np.eye(3)), [1, 0, 0, 0])
        np.testing.assert_allclose(
            matrix_to_wxyz(np.diag([1, -1, -1])), [0, 1, 0, 0], atol=1e-14
        )
        np.testing.assert_allclose(
            matrix_to_wxyz(np.diag([-1, 1, -1])), [0, 0, 1, 0], atol=1e-14
        )
        np.testing.assert_allclose(
            matrix_to_wxyz(np.diag([-1, -1, 1])), [0, 0, 0, 1], atol=1e-14
        )

    def test_random_quaternions_reconstruct_rotation(self):
        rng = np.random.default_rng(744)
        for _ in range(100):
            expected = random_rotation(rng)
            quaternion = matrix_to_wxyz(expected)
            w, x, y, z = quaternion
            vector = quaternion[1:]
            skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
            reconstructed = (
                (w * w - np.dot(vector, vector)) * np.eye(3)
                + 2 * np.outer(vector, vector) + 2 * w * skew
            )
            np.testing.assert_allclose(reconstructed, expected, atol=1e-12)
            self.assertAlmostEqual(float(np.linalg.norm(quaternion)), 1)


if __name__ == "__main__":
    unittest.main()
