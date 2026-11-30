"""Trajectory semantics, continuity, and joint-limit guarantees."""

import unittest

import numpy as np

from skin_tracker.motion import demo_state


class DemoMotionTests(unittest.TestCase):
    def setUp(self):
        self.stations = [0.9, 1.7, 2.5, 3.3]
        self.home = np.array([90.0, -25.0, 15.0, 0.0, 10.0, 0.0])
        self.folded = self.home + [0, 18, -24, 0, 6, 0]

    def test_endpoints_and_station_centres_preserve_folded_home_semantics(self):
        segments = 2 * len(self.stations) - 1
        for progress, rail in ((0, self.stations[0]), (1, self.stations[-1])):
            actual_rail, pose, _ = demo_state(progress, self.stations, self.home)
            self.assertEqual(actual_rail, rail)
            np.testing.assert_allclose(pose, self.folded, atol=1e-12)
        for index, station in enumerate(self.stations):
            actual_rail, pose, _ = demo_state((2 * index + 0.5) / segments, self.stations, self.home)
            self.assertEqual(actual_rail, station)
            np.testing.assert_allclose(pose, self.home, atol=1e-12)

    def test_stationary_and_transfer_segments_across_full_cycle(self):
        segments = 2 * len(self.stations) - 1
        for segment in range(segments):
            previous_rail = self.stations[segment // 2]
            for local in np.linspace(0.001, 0.999, 31):
                rail, pose, status = demo_state((segment + local) / segments, self.stations, self.home)
                if segment % 2 == 0:
                    self.assertEqual(rail, self.stations[segment // 2])
                    self.assertIn("姿态演示", status)
                else:
                    lower = self.stations[segment // 2]
                    upper = self.stations[segment // 2 + 1]
                    self.assertGreaterEqual(rail, previous_rail)
                    self.assertGreater(rail, lower)
                    self.assertLess(rail, upper)
                    np.testing.assert_allclose(pose, self.folded, atol=1e-12)
                    self.assertIn("换站", status)
                previous_rail = rail

    def test_all_segment_boundaries_are_continuous_with_and_without_limits(self):
        tight_limits = [
            (89.5, 90.5), (-26, -23), (14, 16), (-1, 1), (9, 11), (-2, 2)
        ]
        segments = 2 * len(self.stations) - 1
        for limits in (None, tight_limits):
            for boundary in range(1, segments):
                progress = boundary / segments
                left = demo_state(progress - 1e-7, self.stations, self.home, limits)
                right = demo_state(progress + 1e-7, self.stations, self.home, limits)
                self.assertAlmostEqual(left[0], right[0], places=9)
                np.testing.assert_allclose(left[1], right[1], atol=1e-8)

    def test_boundary_home_stays_legal_at_every_sample(self):
        home = np.array([170.0, 85.0, -150.0, -360.0, 120.0, 360.0])
        limits = [(-170, 170), (-130, 85), (-150, 140), (-360, 360), (-120, 120), (-360, 360)]
        for progress in np.linspace(0, 1, 501):
            _, pose, _ = demo_state(progress, self.stations, home, limits)
            self.assertTrue(np.all(pose >= np.array(limits)[:, 0] - 1e-10))
            self.assertTrue(np.all(pose <= np.array(limits)[:, 1] + 1e-10))
            # Each selected boundary blocks its respective fold or symmetric sweep.
            np.testing.assert_allclose(pose, home, atol=1e-12)

    def test_near_boundary_home_preserves_smooth_sweep_instead_of_clipping(self):
        home = np.zeros(6)
        limits = [(-1, 1), (-1, 2), (-3, 1), (-2, 2), (-1, 0.5), (-4, 4)]
        for progress in np.linspace(0, 1, 1001):
            _, pose, _ = demo_state(progress, [1.0], home, limits)
            self.assertTrue(np.all(pose >= np.array(limits)[:, 0] - 1e-10))
            self.assertTrue(np.all(pose <= np.array(limits)[:, 1] + 1e-10))
        _, peak, _ = demo_state(1 / 3, [1], home, limits)
        _, early, _ = demo_state(0.25, [1], home, limits)
        _, late, _ = demo_state(0.4, [1], home, limits)
        self.assertAlmostEqual(peak[0], 1.0)
        self.assertGreater(early[0], 0)
        self.assertLess(early[0], 0.9)
        self.assertGreater(late[0], 0)
        self.assertLess(late[0], 0.9)
        # The extremum is smooth; a clipped original sweep would have a plateau.
        epsilon = 1e-5
        _, before, _ = demo_state(1 / 3 - epsilon, [1], home, limits)
        _, after, _ = demo_state(1 / 3 + epsilon, [1], home, limits)
        self.assertLess(abs((after[0] - before[0]) / (2 * epsilon)), 1e-6)

    def test_partial_limits_and_fixed_joint_are_supported(self):
        limits = [(None, None), (None, -24), (14, None), None, (10, 10), (None, None)]
        for progress in np.linspace(0, 1, 101):
            _, pose, _ = demo_state(progress, self.stations, self.home, limits)
            self.assertLessEqual(pose[1], -24 + 1e-10)
            self.assertGreaterEqual(pose[2], 14 - 1e-10)
            self.assertAlmostEqual(pose[4], 10)
        _, folded, _ = demo_state(0, self.stations, self.home, limits)
        np.testing.assert_allclose(folded, [90, -24, 14, 0, 10, 0])

    def test_unconstrained_behavior_matches_original_motion(self):
        for progress in np.linspace(0, 1, 101):
            phase = progress * (2 * len(self.stations) - 1)
            segment = min(int(phase), 2 * len(self.stations) - 2)
            local = phase - segment
            rail, pose, status = demo_state(progress, self.stations, self.home)
            if segment % 2 == 0:
                weight = np.sin(np.pi * local) ** 2
                sweep = np.sin(2 * np.pi * local)
                expected = self.folded + weight * (self.home - self.folded)
                expected += weight * np.array([12 * sweep, 0, 0, 18 * sweep, 0, 25 * sweep])
                self.assertEqual(rail, self.stations[segment // 2])
            else:
                blend = local * local * (3 - 2 * local)
                expected = self.folded
                self.assertAlmostEqual(rail, (1 - blend) * self.stations[segment // 2] + blend * self.stations[segment // 2 + 1])
            np.testing.assert_allclose(pose, expected, atol=1e-12)
            for limits in ([None] * 6, [(None, None)] * 6, [(-10000, 10000)] * 6):
                limited = demo_state(progress, self.stations, self.home, limits)
                self.assertEqual(limited[0], rail)
                self.assertEqual(limited[2], status)
                np.testing.assert_allclose(limited[1], pose, atol=1e-12)

    def test_invalid_home_or_limits_are_rejected(self):
        invalid_limits = (
            [(0, 1)] * 6,
            [(-100, 100)] * 5,
            [(None, None)] * 5 + [(2, 1)],
            [(None, None)] * 5 + [(0, np.inf)],
            [(None, None)] * 5 + [(0,)],
        )
        for limits in invalid_limits:
            with self.subTest(limits=limits):
                with self.assertRaises(ValueError):
                    demo_state(0.5, self.stations, self.home, limits)

    def test_progress_clamping_and_inputs_are_unchanged(self):
        home_copy = self.home.copy()
        for value, expected in ((-1, 0), (2, 1)):
            actual = demo_state(value, self.stations, self.home)
            endpoint = demo_state(expected, self.stations, self.home)
            self.assertEqual(actual[0], endpoint[0])
            np.testing.assert_array_equal(actual[1], endpoint[1])
        np.testing.assert_array_equal(self.home, home_copy)
        with self.assertRaises(ValueError):
            demo_state(np.nan, self.stations, self.home)


if __name__ == "__main__":
    unittest.main()
