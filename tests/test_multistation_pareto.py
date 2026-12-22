from itertools import combinations, product

import numpy as np
import pytest

from skin_tracker.multistation_pareto import solve_pareto_segments


@pytest.mark.parametrize("same_ends", (True, False))
def test_front_and_every_split_budget_match_exhaustive_with_lazy_checks(same_ends):
    rng = np.random.default_rng(831)
    for _ in range(12):
        arc = np.array([0., .1, .2, .35, .4, .7, .8, .9])
        bounds = [0, 2, 3, 4, 7]
        required = (2,)
        rails = [0., 0., .01]
        actual = rng.integers(1, 9, (4, 3)).astype(float)
        actual[rng.random(actual.shape) < .1] = np.inf
        transfers = rng.random((len(arc), 3, 3)) > .2
        seen_cuts, seen_moves = set(), set()

        def validate(mode, a, b):
            block = bounds.index(a)
            assert b == bounds[block + 1] and (mode, block) not in seen_cuts
            seen_cuts.add((mode, block))
            return actual[block, mode]

        def connect(seam, old, new):
            assert (seam, old, new) not in seen_moves
            seen_moves.add((seam, old, new))
            return transfers[seam, old, new]

        result = solve_pareto_segments(
            arc, block_errors=np.zeros_like(actual), boundaries=bounds, mandatory_seams=required,
            min_length_m=.1, max_interruptions=4, station_positions_m=rails, rail_speed_mm_s=2.,
            lead_time_s=3., validate_cut=validate, transition_ok=connect, same_mode_at_ends=same_ends)
        oracle = []
        for extra in range(3):
            for seams in combinations((3, 4), extra):
                cuts = (0, *sorted((*seams, *required)), 7)
                for modes in product(range(3), repeat=len(cuts) - 1):
                    if same_ends and modes[0] != modes[-1]:
                        continue
                    if any(not transfers[i, u, v] or (u == v and i not in required)
                           for i, u, v in zip(cuts[1:-1], modes, modes[1:])):
                        continue
                    if any(arc[b] - arc[a] < .1 - 1e-12 for a, b in zip(cuts, cuts[1:])):
                        continue
                    error = max(max(actual[bounds.index(a):bounds.index(b), m])
                                for a, b, m in zip(cuts, cuts[1:], modes))
                    if np.isfinite(error):
                        seconds = 3. * len(modes) + sum(5. for a, b in zip(modes, modes[1:])
                                                         if rails[a] != rails[b])
                        oracle.append((error, seconds, extra))
        pairs = {(e, t) for e, t, _ in oracle}
        expected = sorted((e, t) for e, t in pairs if not any(
            ee <= e and tt <= t and (ee < e or tt < t) for ee, tt in pairs))
        assert [(s.error, s.overhead_s) for s in result.plans] == expected
        assert result.curve == tuple(min((e for e, t, k in oracle if k <= cap), default=np.inf)
                                     for cap in range(5))
        for plan in result.plans:
            assert all((curr.start, prev.mode, curr.mode) in seen_moves
                       for prev, curr in zip(plan.segments, plan.segments[1:]))
            assert all((seg.mode, i) in seen_cuts for seg in plan.segments
                       for i in range(bounds.index(seg.start), bounds.index(seg.end)))


def test_slower_rail_can_choose_a_different_schedule_and_no_initial_or_return_charge():
    # Mode 1 stays at 1 m. Moving 0 -> 1 m buys less deflection;
    # starting at 1 m for the full lap avoids rail travel altogether.
    args = dict(arc_m=[0, 1, 2], block_errors=[[1., 4.], [7., 1.]], boundaries=[0, 1, 2],
                mandatory_seams=[1], min_length_m=5., max_interruptions=0,
                station_positions_m=[0., 1.], rail_speed_mm_s=100., lead_time_s=4.)
    actual = solve_pareto_segments(**args)
    assert [(p.error, p.overhead_s) for p in actual.plans] == [(1., 18.), (4., 8.)]
    assert [seg.mode for seg in actual.plans[-1].segments] == [1, 1]
    args.update(rail_speed_mm_s=50.)
    assert actual.plans[0].overhead_s + 10. == solve_pareto_segments(**args).plans[0].overhead_s


def test_no_spurious_split_for_single_mode_and_cancel_supported():
    kwargs = dict(arc_m=[0, 1, 2], errors=[[1., 3., 1.]], min_length_m=0.,
                  max_interruptions=2, station_positions_m=[.25], rail_speed_mm_s=5., lead_time_s=1.)
    actual = solve_pareto_segments(**kwargs)
    assert actual.curve == (3., 3., 3.)
    assert len(actual.plans) == 1 and len(actual.plans[0].segments) == 1
    with pytest.raises(RuntimeError, match="取消"):
        solve_pareto_segments(**kwargs, cancelled=lambda: True)
    with pytest.raises(ValueError, match="导轨速度"):
        solve_pareto_segments(**{**kwargs, "rail_speed_mm_s": 0.})


def test_intermediate_station_on_same_monotone_trip_has_no_extra_rail_time():
    actual = solve_pareto_segments(
        np.arange(4), block_errors=[[1, np.inf, np.inf], [9, 1, np.inf], [np.inf, np.inf, 1]],
        boundaries=np.arange(4), mandatory_seams=[1, 2], min_length_m=1., max_interruptions=0,
        station_positions_m=[0., .01, .42], rail_speed_mm_s=33., lead_time_s=1.234567)
    assert len(actual.plans) == 1
    assert actual.plans[0].error == 1.
    assert actual.plans[0].overhead_s == pytest.approx(3 * 1.234567 + 420 / 33)
