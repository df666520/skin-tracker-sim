from itertools import product
import math
import random

import pytest

from skin_tracker.multistation_mdg_graph import MDGLine, solve_mdg, switch_edge_counts


def test_switch_layer_sizes_match_the_five_station_example():
    nodes = set(product(range(5), range(81)))
    line = MDGLine([0., 1., 2.], [nodes] * 3, [{}, {}], {1})
    assert switch_edge_counts([line]) == (131220, 830)


def _dense_objectives(lines, moves, speed, lead, budget, minimum, exact_station_count=None):
    """Enumerate cutting-edge sequences, explicitly pairing rolls at each seam."""
    paths = [(None, 0, 0., 0., 0., False, frozenset())]
    for line in lines:
        for i, edges in enumerate(line.edges):
            distance = line.arc_mm[i + 1] - line.arc_mm[i]
            following = []
            for previous, used, run, time, area, split_this_line, visited in paths:
                for (left, right), k in edges.items():
                    change = previous is not None and left[0] != previous[0]
                    split = i > 0 and change
                    if i and (left != previous and not (split and i in line.switch_layers)):
                        continue
                    if split and (run < minimum or (budget is not None and used == budget)):
                        continue
                    new_run = distance if not i or split else run + distance
                    has_split = split or (i > 0 and split_this_line)
                    if i == len(line.edges) - 1 and has_split and new_run < minimum:
                        continue
                    overhead = lead if not i or split else 0.
                    if change:
                        overhead += moves[previous[0]][left[0]]
                    if math.isfinite(overhead):
                        following.append((right, used + split, new_run, time + overhead + distance / speed,
                                          area + distance * k, has_split, visited | {left[0]}))
            paths = following
    length = sum(line.arc_mm[-1] - line.arc_mm[0] for line in lines)
    pairs = {(time, area / length) for _, _, _, time, area, _, visited in paths
             if exact_station_count is None or len(visited) == exact_station_count}
    return {p for p in pairs if not any(q != p and q[0] <= p[0] and q[1] >= p[1] for q in pairs)}


def _line(rng, arc):
    nodes = list(product(range(2), range(3)))
    layers = [{n for n in nodes if rng.random() < .85} for _ in arc]
    edges = [{(u, v): rng.randint(1, 30) for u in sorted(left) for v in sorted(right)
              if u[0] == v[0] and rng.random() < .85}
             for left, right in zip(layers, layers[1:])]
    return MDGLine(arc, layers, edges, set(range(1, len(arc) - 1)))


@pytest.mark.parametrize("seed", [17, 51])
@pytest.mark.parametrize(("budget", "minimum"), [(None, 0.), (0, 9.), (1, 2.), (2, 2.)])
@pytest.mark.parametrize("graph_mode", ["sparse", "dense"])
@pytest.mark.parametrize("exact_station_count", [None, 1, 2])
def test_transfer_modes_match_exhaustive_front(seed, budget, minimum, graph_mode, exact_station_count):
    rng = random.Random(seed)
    lines = [_line(rng, (0., 2., 3., 6.)), _line(rng, (0., 2., 5.))]
    # Asymmetric transfers also cover the general directed matrix in the paper.
    moves = [[0., 1.], [3., 0.]]
    front = solve_mdg(lines, moves, feed_mm_s=2., lead_s=.5, min_length_mm=minimum,
                      max_splits=budget, graph_mode=graph_mode, exact_station_count=exact_station_count)
    pairs = {(p.time_s, p.mean_stiffness_n_mm) for p in front}
    assert pairs == _dense_objectives(lines, moves, 2., .5, budget, minimum, exact_station_count)
    assert len(pairs) == len(front)
    if exact_station_count is None:
        assert len(front) >= 1
    for plan in front:
        if exact_station_count is not None:
            assert len({cut.nodes[0][0] for cut in plan.cuts}) == exact_station_count
        travel = area = 0.
        prev = None
        ranges = [[], []]
        for cut in plan.cuts:
            ranges[cut.line].append((cut.start, cut.end))
            line = lines[cut.line]
            assert len(cut.nodes) == cut.end - cut.start + 1
            station = cut.nodes[0][0]
            if prev is not None:
                travel += moves[prev][station]
            for i, (u, v) in enumerate(zip(cut.nodes, cut.nodes[1:]), start=cut.start):
                assert u[0] == v[0] == station
                area += (line.arc_mm[i+1] - line.arc_mm[i]) * line.edges[i][u, v]
            prev = station
        for intervals, line in zip(ranges, lines):
            assert intervals[0][0] == 0 and intervals[-1][1] == len(line.edges)
            assert all(a[1] == b[0] for a, b in zip(intervals, intervals[1:]))
        assert plan.time_s == pytest.approx(11 / 2 + travel + len(plan.cuts) * .5)
        assert plan.mean_stiffness_n_mm == pytest.approx(area / 11)


@pytest.mark.parametrize("graph_mode", ["sparse", "dense"])
def test_identity_cannot_teleport_to_another_roll_via_an_unused_station(graph_mode):
    a, b, unused = (0, 0), (0, 1), (1, 0)
    line = MDGLine((0., 1., 2.), [{a}, {a, b, unused}, {b}],
                   [{(a, a): 5.}, {(b, b): 5.}], {1})
    assert solve_mdg([line], [[0., 0.], [0., 0.]], feed_mm_s=1., lead_s=0., graph_mode=graph_mode) == []


@pytest.mark.parametrize("graph_mode", ["sparse", "dense"])
def test_shared_point_keeps_both_endpoint_configurations_and_costs_one_lift(graph_mode):
    a, b, c, d = (0, 0), (0, 1), (1, 2), (1, 0)
    line = MDGLine((0., 1., 5.), [{a}, {b, c}, {d}],
                   [{(a, b): 10.}, {(c, d): 30.}], {1})
    plan, = solve_mdg([line], [[0., 3.], [3., 0.]], feed_mm_s=1., lead_s=2., graph_mode=graph_mode)
    assert plan.time_s == 5. + 2 * 2 + 3.
    assert plan.mean_stiffness_n_mm == (10. + 4 * 30.) / 5.
    assert [(c.start, c.end, c.nodes) for c in plan.cuts] == [(0, 1, (a, b)), (1, 2, (c, d))]
    blocked = [[0., math.inf], [3., 0.]]
    assert solve_mdg([line], blocked, feed_mm_s=1., lead_s=0., graph_mode=graph_mode) == []


@pytest.mark.parametrize("graph_mode", ["sparse", "dense"])
def test_reset_between_distinct_lines_same_station_is_permitted_and_budget_neutral(graph_mode):
    a, b = (0, 0), (0, 1)
    lines = [MDGLine((0., 1.), [{n}, {n}], [{(n, n): 4.}], set()) for n in (a, b)]
    plan, = solve_mdg(lines, [[0.]], feed_mm_s=1., lead_s=1., max_splits=0, min_length_mm=100.,
                      graph_mode=graph_mode)
    assert [(c.line, c.nodes) for c in plan.cuts] == [(0, (a, a)), (1, (b, b))]
    assert plan.time_s == 4.


@pytest.mark.parametrize("graph_mode", ["sparse", "dense"])
def test_tied_transfers_return_one_valid_witness_for_the_objective_pair(graph_mode):
    a, b, c = (0, 1), (0, 2), (1, 1)
    line = MDGLine([0., 1., 2.], [{a, b}, {a, b, c}, {c}],
                   [{(a, a): 4., (b, b): 4.}, {(c, c): 10.}], {1})
    plan, = solve_mdg([line], [[0., 2.], [2., 0.]], feed_mm_s=1., lead_s=.5, graph_mode=graph_mode)
    first, second = plan.cuts
    assert first.nodes in ((a, a), (b, b)) and second.nodes == (c, c)
    assert plan.time_s == 5. and plan.mean_stiffness_n_mm == 7.


@pytest.mark.parametrize("graph_mode", ["sparse", "dense"])
def test_exact_count_retains_globally_dominated_witness_and_counts_revisits_once(graph_mode):
    # Both histories have used two stations after line 2 and end at B.
    # Only C->B can introduce a third station at the forced final A.
    a, b, c = (0, 0), (1, 0), (2, 0)
    lines = [MDGLine([0., 1.], [set(weights)] * 2, [{(n, n): k for n, k in weights.items()}], set())
             for weights in ({a: 8., c: 2.}, {b: 5.}, {a: 5.})]
    moves = [[abs(i - j) for j in range(3)] for i in range(3)]
    options = dict(feed_mm_s=1., lead_s=1., graph_mode=graph_mode, max_splits=0)
    best, = solve_mdg(lines, moves, **options)
    two, = solve_mdg(lines, moves, exact_station_count=2, **options)
    three, = solve_mdg(lines, moves, exact_station_count=3, **options)
    assert best == two
    assert [cut.nodes[0] for cut in two.cuts] == [a, b, a]
    assert [cut.nodes[0] for cut in three.cuts] == [c, b, a]
    assert two.time_s == three.time_s and two.mean_stiffness_n_mm > three.mean_stiffness_n_mm
    for count in (1, 4):
        assert solve_mdg(lines, moves, exact_station_count=count, **options) == []


def test_solver_honours_cancellation():
    def cancel():
        raise RuntimeError("stop")
    with pytest.raises(RuntimeError, match="stop"):
        solve_mdg([_line(random.Random(42), (0., 1.))], [[0., 1.], [1., 0.]],
                  feed_mm_s=1., lead_s=0., check=cancel)
