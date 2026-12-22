from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest

from skin_tracker import multistation_placement as placement
from skin_tracker.multistation_engine import validate_settings


def test_bounded_real_search_finds_between_grid_and_reaches_limits():
    for ideal in [-1., -.14317, 1.]:
        def measure(x):
            cost = np.array([(x - ideal) ** 2])
            return cost, cost

        stations, report = placement._search(-1., 1., 1, [], measure, None, None)
        assert stations == pytest.approx([ideal], abs=3e-4)
        assert report["evaluated_positions"] > 7
        assert report["covered_windows"] == 1


def test_shared_shortlist_covers_disjoint_operation_ranges():
    def costs(x):
        offsets = x - np.array([.21, .83])
        return np.where(np.abs(offsets) < .13, offsets**2, np.inf)

    positions, diagnostics = placement._search(0., 1., 2, [], lambda x: (costs(x), costs(x)), None, None)
    assert positions == pytest.approx([.21, .83], abs=.002)
    assert diagnostics["covered_windows"] == 2


def test_unsplittable_cut_gets_alternative_whole_cut_stations():
    def measure(x):
        full = (x - .57) ** 2 if .2 < x < .8 else np.inf
        # Extreme rails improve only individual points and cannot execute a
        # whole cut. They used to displace usable stations from the shortlist.
        points = np.array([x, 1. - x])
        return np.array([full]), points

    stations, _ = placement._search(0., 1., 4, [], measure, None, None, whole_operations=True)
    assert len(stations) == 4
    assert all(.2 < s < .8 for s in stations)
    assert stations[-1] - stations[0] > .44


def test_projected_hints_follow_rotated_reversed_rail_and_ignore_station_presets(monkeypatch):
    class ReverseRail:
        lower_rad, upper_rad = np.full(6, -np.pi), np.full(6, np.pi)

        def pose(self, rail, q):
            frame = np.eye(4)
            frame[1, 3] = .45 - rail
            return frame

        def solve(self, *args, **kwargs):
            return SimpleNamespace(success=False)

    monkeypatch.setattr(placement, "WorkcellModel", lambda cfg: object())
    monkeypatch.setattr(placement, "RobotKinematics", lambda model, nominal: ReverseRail())
    frames = np.tile(np.eye(4), (3, 1, 1))
    frames[:, :3, 3] = [[1., .05, 0.], [1., .10, 0.], [1., .15, 0.]]
    settings = validate_settings(dict(continuous_station_count=1))
    config = dict(rail_limits_m=[-.2, .8], initial_arm_deg=[0.] * 6)
    positions, info = placement.propose_stations(config, frames, [(0, 2)], settings)
    assert positions == pytest.approx([.35])
    assert info["covered_windows"] == 0
    assert info["pilot_ik_calls"] == info["evaluated_positions"] * 3 * 4
    config["stations_m"] = [-.19, -.18]
    assert positions == placement.propose_stations(config, frames, [(0, 2)], settings)[0]


def test_across_cad_corner_each_side_keeps_its_own_tangent():
    poses = np.tile(np.eye(4), (3, 1, 1))
    poses[:, :3, 3] = [[0., 0., 0.], [0., 1., 0.], [1., 1., 0.]]
    samples, _, windows, runs = placement._samples(poses, [(0, 1), (1, 2)], validate_settings(), True)
    np.testing.assert_allclose(samples[1, :3, 3], samples[2, :3, 3])
    np.testing.assert_allclose(samples[1, :3, 0], [0., 1., 0.])
    np.testing.assert_allclose(samples[2, :3, 0], [1., 0., 0.])
    assert windows == runs == [(0, 2), (2, 4)]


@pytest.mark.parametrize("limits", [[.1, .1], [2., 1.], [np.nan, 1.]])
def test_invalid_rail_span_is_rejected_before_loading_geometry(limits):
    with pytest.raises(ValueError, match="导轨行程"):
        placement.propose_stations({"rail_limits_m": limits}, [], [], validate_settings())


def test_cancel_mid_search_stops_evaluations():
    cancelled = Event()
    visited = []

    def evaluate(x):
        visited.append(x)
        cancelled.set()
        return np.zeros(1), np.zeros(1)

    with pytest.raises(RuntimeError, match="取消"):
        placement._search(0., 1., 2, [], evaluate, cancelled, None)
    assert len(visited) == 1
