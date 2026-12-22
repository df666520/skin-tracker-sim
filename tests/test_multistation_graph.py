from itertools import combinations, product

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from skin_tracker.multistation_graph import candidate_boundaries, prepare_contour, rotate_local_z, solve_segments


def test_declared_closed_frames_include_closing_edge_and_roll_about_local_tool_axis():
    frames = np.tile(np.eye(4), (3, 1, 1))
    frames[:, :3, :3] = Rotation.from_euler("xyz", [32, 81, -14], degrees=True).as_matrix()
    frames[:, :3, 3] = [[0, 0, 0], [3, 0, 0], [3, 4, 0]]
    lap, arc = prepare_contour(frames, closed=True)
    np.testing.assert_allclose(arc, [0, 3, 7, 12])
    replay, second_arc = prepare_contour(lap, closed=True)
    np.testing.assert_array_equal(replay, lap)
    np.testing.assert_array_equal(second_arc, arc)
    rolled = rotate_local_z(lap, 90)
    np.testing.assert_array_equal(rolled[:, :, 3], lap[:, :, 3])
    np.testing.assert_allclose(rolled[:, :3, 2], lap[:, :3, 2])
    np.testing.assert_allclose(rolled[:, :3, 0], lap[:, :3, 1])
    np.testing.assert_allclose(rolled[1], rotate_local_z(frames[1], -270))
    with pytest.raises(ValueError, match="封闭"):
        prepare_contour(frames, closed=False)
    lap[-1] = rolled[-1]
    with pytest.raises(ValueError, match="首尾"):
        prepare_contour(lap, closed=True)
    frames[1, :3, 0] *= -1
    with pytest.raises(ValueError, match="右手"):
        rotate_local_z(frames, 30)


def test_budgeted_solutions_match_exhaustive_search_with_directional_transfers():
    # This oracle enumerates ALL admissible runs, independent of the solver's
    # graph construction. It checks coverage, endpoint sharing, and lazy cuts.
    rng = np.random.default_rng(321)
    for _ in range(12):
        arc = np.r_[0., np.cumsum(rng.uniform(.4, 1.5, 6))]
        errors = rng.integers(0, 10, (3, len(arc))).astype(float)
        cuts_ok = rng.random((3, len(arc) - 1)) > .18
        transfers = rng.random((len(arc), 3, 3)) > .38
        for i in range(len(arc)):
            np.fill_diagonal(transfers[i], False)
        bounds = [0, 1, 3, 4, 6]
        actual = solve_segments(arc, errors, min_length_m=.9, max_interruptions=4,
                                transition_ok=lambda i, a, b: transfers[i, a, b],
                                edge_valid=cuts_ok, boundaries=bounds)
        optimum = []
        for k in range(5):
            level = [optimum[-1]] if optimum else [np.inf]
            for seams in combinations(bounds[1:-1], k):
                starts, ends = (0,) + seams, seams + (len(arc) - 1,)
                for schedule in product(range(3), repeat=k + 1):
                    if not all(transfers[i, u, v] for i, u, v in zip(seams, schedule, schedule[1:])):
                        continue
                    if all(arc[b] - arc[a] >= .9 and np.all(cuts_ok[m, a:b])
                           for m, a, b in zip(schedule, starts, ends)):
                        level.append(max(max(errors[m, a:b + 1]) for m, a, b in zip(schedule, starts, ends)))
            optimum.append(min(level))
        np.testing.assert_array_equal(actual.curve, optimum)
        if np.isfinite(actual.error):
            assert actual.segments[0].start == 0 and actual.segments[-1].end == 6
            assert len(actual.segments) == optimum.index(actual.error) + 1
            assert max(s.error for s in actual.segments) == actual.error
            assert all(a.end == b.start and transfers[a.end, a.mode, b.mode]
                       for a, b in zip(actual.segments, actual.segments[1:]))
        else:
            assert actual.segments == ()


def test_seam_grid_does_not_decimate_cut_errors_or_skip_invalid_cut_edges():
    arc = np.linspace(0., 7.8, 1562)
    bounds = candidate_boundaries(arc)
    assert len(bounds) == 33 and 15 not in bounds
    errors = np.ones((2, len(arc)))
    errors[0, 15] = 8
    edge_valid = np.ones((2, len(arc) - 1), dtype=bool)
    edge_valid[1, 14] = False
    result = solve_segments(arc, errors, edge_valid=edge_valid, min_length_m=.1, max_interruptions=3,
                            transition_ok=lambda *_: True)
    assert result.curve == (8, 8, 8, 8) and len(result.segments) == 1
    errors[0, 15] = np.inf
    result = solve_segments(arc, errors, edge_valid=edge_valid, min_length_m=.1, max_interruptions=3,
                            transition_ok=lambda *_: True)
    assert result.segments == ()


def test_transfer_rejection_recovers_alternative_without_creating_partial_coverage():
    arc = np.arange(7)
    scores = [[1, 1, 1, 1, np.inf, np.inf, np.inf], [np.inf, np.inf, 2, 2, 2, 2, 2]]
    tested = []

    def possible(index, old, new):
        tested.append((index, old, new))
        return (index, old, new) == (3, 0, 1)

    result = solve_segments(arc, scores, min_length_m=2., max_interruptions=3, transition_ok=possible)
    assert result.curve == (np.inf, 2., 2., 2.)
    assert [(s.mode, s.start, s.end) for s in result.segments] == [(0, 0, 3), (1, 3, 6)]
    assert len(tested) == len(set(tested))
    assert not solve_segments(arc, scores, min_length_m=3.5, max_interruptions=3,
                              transition_ok=possible).segments
    with pytest.raises(RuntimeError, match="取消"):
        solve_segments(arc, scores, min_length_m=0, max_interruptions=3,
                       transition_ok=possible, cancelled=lambda: True)


def test_lazy_cut_validation_raises_bottlenecks_and_rejects_unusable_mode_blocks():
    arc = np.arange(9)
    bounds = [0, 2, 5, 8]
    # Mode 0 initially looks best everywhere. Re-evaluating its middle
    # changes the entire budget curve. Mode 1's last block cannot execute.
    fine_errors = np.array([[1., 9., 1.], [2., 2., np.inf]])
    validation = []

    def refine(mode, begin, end):
        block = bounds.index(begin)
        assert end == bounds[block + 1]
        validation.append((mode, begin, end))
        return fine_errors[mode, block]

    result = solve_segments(arc, np.tile([[0.], [1.]], (1, len(arc))),
                            min_length_m=0, max_interruptions=2, transition_ok=lambda *_: True,
                            boundaries=bounds, validate_cut=refine)
    assert result.curve == (9., 2., 2.)
    assert [(s.start, s.end, s.mode, s.error) for s in result.segments] == [
        (0, 5, 1, 2.), (5, 8, 0, 1.)
    ]
    assert len(set(validation)) == len(validation)


def test_cad_operations_are_indivisible_at_zero_extra_splits_and_all_connectors_checked():
    arc = np.arange(7.)
    # Three CAD edges, including one shorter than the optional split threshold.
    errors = np.array([[1., 1., 1., 1., 1., 1., 1.], [3., 3., 3., 3., 3., 3., 3.]])
    calls = []

    def connector(seam, old, new):
        calls.append((seam, old, new))
        return seam != 4 or new == 1

    result = solve_segments(arc, errors, boundaries=range(7), mandatory_seams=(1, 4),
                            min_length_m=2., max_interruptions=0, transition_ok=connector)
    assert result.curve == (3.,)
    assert [(s.start, s.end) for s in result.segments] == [(0, 1), (1, 4), (4, 6)]
    assert result.segments[-1].mode == 1
    assert (1, 0, 0) in calls and (4, 0, 1) in calls
    blocked = solve_segments(arc, errors, mandatory_seams=(1, 4), min_length_m=2.,
                             max_interruptions=3, transition_ok=lambda seam, *_: seam != 4)
    assert not blocked.segments


def test_extra_split_budget_only_applies_inside_cad_edges():
    arc = np.arange(9.)
    errors = np.array([[1, 1, 1, 9, 9, 1, 1, 1, 1], [9, 9, 1, 1, 1, 1, 9, 9, 9]])
    result = solve_segments(arc, errors, mandatory_seams=(5,), boundaries=[0, 2, 5, 8],
                            min_length_m=2., max_interruptions=1, transition_ok=lambda *_: True)
    assert result.curve == (9., 1.)
    assert [(s.start, s.end, s.mode) for s in result.segments] == [(0, 2, 0), (2, 5, 1), (5, 8, 0)]
    with pytest.raises(ValueError, match="固定工艺交界"):
        solve_segments(arc, errors, mandatory_seams=(4,), boundaries=[0, 2, 5, 8],
                       min_length_m=0., max_interruptions=0, transition_ok=lambda *_: True)
