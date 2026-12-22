"""The commanded local-Z roll must stay in range between original CAD vertices."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from skin_tracker import multistation_placement as placement
from skin_tracker.multistation_assignment import plan_line_assignment
from skin_tracker.multistation_contour import ContourPolicy
from skin_tracker.multistation_engine import _Planner, _State, validate_settings
from skin_tracker.multistation_graph import rotate_local_z
from skin_tracker.multistation_preview import _verify_paper_cut
from skin_tracker.multistation_sequence import SequenceOracle, _Lattice
from tests.test_coupled_workflow import turning_frames


def _planner(start, end, step=1.):
    p = _Planner.__new__(_Planner)
    p.settings = validate_settings(dict(gamma_start_deg=start, gamma_end_deg=end, gamma_step_deg=step))
    p.config = dict(stations_m=[0.], rail_limits_m=[-1., 1.], initial_arm_deg=[0.]*6)
    p.names = ["A"]
    p.seams = ContourPolicy(3, (), True)
    p.frames = np.tile(np.eye(4), (3, 1, 1))
    p.arc = np.array([0., .005, .01])
    p.frames[:, 0, 3] = p.arc
    p.feed = np.tile([1., 0., 0.], (2, 1))
    p.force = np.ones(3)
    p.seed = np.zeros(6)
    p.ik_calls, p.cancel_event = 0, None
    p.notice = lambda *args, **kw: None
    p.solve_ik = lambda *args: p.seed
    p.score = lambda *args: 1.
    p.cartesian_move = lambda state, pose, goal, *a, **kw: [replace(state, pose=goal)]
    p._init_segment_tables()
    return p


@pytest.mark.parametrize("start,end,step,angles", [
    (-37., -37., 1., [-37.]),
    (330., 30., 10., [330., 340., 350., 0., 10., 20., 30.]),
    (1., 50., 1., np.arange(1., 51.)),
])
def test_segment_modes_and_sequence_refinement_use_only_allowed_samples(start, end, step, angles):
    p = _planner(start, end, step)
    np.testing.assert_array_equal(p.roll_grid, angles)
    p.refine_modes()
    assert {a for _, a in p.modes} <= set(angles)
    oracle = SequenceOracle(p, 1)
    oracle._metrics = lambda *args: (1., 1.)
    columns = oracle._lattice(0).angles
    assert set(columns) <= set(angles)
    assert angles[0] in columns and angles[-1] in columns


@pytest.mark.parametrize("start,end,step,pilots", [
    (-35., -35., 2., [-35.]),
    (330., 30., 10., [330., 350., 10., 30.]),
    (11., 20., 4., [11., 15., 19.]),
])
def test_continuous_placement_probes_the_requested_sector(monkeypatch, start, end, step, pilots):
    p = _planner(start, end, step)
    kin = SimpleNamespace(lower_rad=np.full(6, -np.pi), upper_rad=np.full(6, np.pi),
                          pose=lambda *args: np.eye(4),
                          solve=lambda *args, **kwargs: SimpleNamespace(success=False))
    monkeypatch.setattr(placement, "WorkcellModel", lambda cfg: object())
    monkeypatch.setattr(placement, "RobotKinematics", lambda *args, **kw: kin)
    _, info = placement.propose_stations(p.config, p.frames, [(0, 2)], p.settings)
    assert info["pilot_rolls_deg"] == pilots
    assert info["pilot_ik_calls"] == info["evaluated_positions"] * 3 * len(pilots)


@pytest.mark.parametrize("start,end,before,after,middle", [
    (10., 350., 15., 345., 180.),   # the short arc through zero is forbidden
    (10., 350., 345., 15., 180.),
    (330., 30., 350., 10., 0.),
    (170., -170., 175., -175., -180.),
    (-30., 20., -25., -5., -15.),
    (-30., -30., -30., -30., -30.),
    (-180., 180., 175., -175., -180.),
    (0., 360., 350., 10., 0.),
])
def test_dense_sequence_follows_the_allowed_arc_and_angle_convention(start, end, before, after, middle):
    p = _planner(start, end)
    p.indices = np.array([0, 2])
    oracle = SequenceOracle(p, 1)
    oracle.lattices[0] = _Lattice(np.array([before, after]), np.zeros((2, 2, 6)), np.ones((2, 2)))
    first = _State(0., p.seed, np.zeros(2), np.zeros(2), rotate_local_z(p.frames[0], before))
    states, angles, _, vertices = oracle._edge(0, 1, 0, 1, first)
    assert angles[vertices[0]] == pytest.approx(middle)
    assert angles[-1] == after
    for state, angle in zip(states, angles):
        assert start <= angle <= end if start <= end else angle >= start or angle <= end
        np.testing.assert_allclose(state.pose[:3, :3], rotate_local_z(np.eye(4), angle)[:3, :3], atol=1e-12)


def test_preview_densifies_a_wide_bounded_arc_without_crossing_zero():
    p = _planner(10., 350.)
    p.sample = lambda *args, **kwargs: None
    poses = [rotate_local_z(p.frames[0], 15.), rotate_local_z(p.frames[-1], 345.)]
    p.kin = SimpleNamespace(pose=lambda rail, arm: poses[int(arm[0])])
    rows = [dict(rail_m=0., arm_deg=[i]*6, sts_rad=[0., 0.], tracker_rad=[0., 0.], gamma_deg=angle)
            for i, angle in enumerate((15., 345.))]
    cut = _verify_paper_cut(p, dict(samples=rows, station_name="A"), 1)
    angles = [row["gamma_deg"] for row in cut["samples"]]
    assert angles[0] == 15. and angles[-1] == 345.
    assert np.all((np.diff(angles) > 0.) & (np.diff(angles) <= 4.))
    assert [cut["samples"][i] for i in cut["vertex_sample_indices"]] == rows


@pytest.mark.parametrize("solver", ["coupled", "mdg"])
def test_real_ik_respects_signed_range_on_a_turning_cut(turning_frames, solver):
    config, frames, seams, _ = turning_frames
    result = plan_line_assignment(config, rotate_local_z(frames, 90.), closed=True, seams=seams,
                                  safety_factory=lambda model: lambda *_: None,
                                  settings=dict(solver_mode=solver, sample_mm=5., gamma_step_deg=45.,
                                                gamma_start_deg=-90., gamma_end_deg=90.))
    assert result["success"], result["message"]
    cut, = result["segments"]
    assert cut["gamma_sequence_deg"] == [-90., -45., 0., 45., 90.]
    assert all(-90. <= row["gamma_deg"] <= 90. for row in cut["samples"])
