from fractions import Fraction
import json

import numpy as np
import pytest

from skin_tracker import multistation_paper as paper
from skin_tracker.multistation_engine import plan_multistation, validate_settings
from skin_tracker.multistation_mdg_graph import MDGLine, solve_mdg
from skin_tracker.multistation_nsga import solve_nsga2
from tests.test_multistation_engine import small_contour


def settings(**options):
    return validate_settings(dict(dict(solver_mode="mdg_paper", paper_method="nsga2",
                                       nsga_generations=8, nsga_population=20, feed_mm_s=2.), **options))


@pytest.mark.parametrize("key,value", [
    ("paper_method", "unknown"), ("nsga_population", 3), ("nsga_population", 20.5),
    ("nsga_generations", False), ("nsga_generations", 0), ("nsga_seed", -1),
    ("nsga_crossover", np.nan), ("nsga_crossover", True), ("nsga_mutation", 1.1),
])
def test_invalid_settings(key, value):
    with pytest.raises(ValueError):
        settings(**{key: value})


def test_short_path_with_known_front_and_forbidden_same_station_reset():
    a, b, c = (0, 0), (0, 1), (1, 0)
    # At the middle CL, a -> b is NOT a legal station switch. A reset would
    # incorrectly produce (2, 17.5). All legitimate witnesses can be enumerated.
    graph = MDGLine([0., 1., 4.], [[a, b, c]]*3,
                    [{(a, a): 10., (b, b): 2., (c, c): 8.},
                     {(a, a): 1., (b, b): 20., (c, c): 9.}], {1})
    moves = [[0, Fraction(5, 3)], [Fraction(5, 3), 0]]
    front, info = solve_nsga2(graph, moves, settings())
    assert [(p.time_s, p.mean_stiffness_n_mm) for p in front] == [(2+5/3, 17.), (2., 15.5)]
    assert front == solve_mdg([graph], moves, feed_mm_s=2., lead_s=0.)
    assert info["evaluations"] == 20 * 9
    assert len(info["history"]) == 9
    assert solve_nsga2(graph, moves, settings(mdg_exact_station_count=2))[0] == front[:1]
    assert solve_nsga2(graph, moves, settings(mdg_exact_station_count=1))[0] == front[1:]
    assert solve_nsga2(graph, moves, settings(mdg_exact_station_count=3))[0] == []


def test_empty_or_unjoinable_layers_and_cancellation():
    a, b = (0, 0), (1, 0)
    graph = MDGLine([0., 1., 2.], [[a, b]]*3, [{(a, a): 1.}, {(b, b): 2.}], set())
    blocked = [[0, float("inf")], [1, 0]]
    moves = [[0, 0], [0, 0]]
    assert solve_nsga2(graph, moves, settings())[0] == []
    graph.switch_layers.add(1)
    assert solve_nsga2(graph, blocked, settings())[0] == []
    single, stats = solve_nsga2(graph, moves, settings(nsga_population=5))
    assert len(single) == 1 and len(single[0].cuts) == 2
    assert stats["evaluations"] == 45
    calls = []

    def check():
        if calls:
            raise InterruptedError()

    with pytest.raises(InterruptedError):
        solve_nsga2(graph, moves, settings(), check=check, progress=lambda f, text: calls.append(f))
    graph.edges[0].clear()
    assert solve_nsga2(graph, moves, settings())[1]["evaluations"] == 0


def test_full_length_synthetic_graph_preserves_a_rare_continuous_cut():
    # A same-station dead end at every step makes an unrestricted random walk
    # overwhelmingly unlikely to retain the unique one-station solution.
    n = 1562
    a, dead, b = (0, 0), (0, 1), (1, 0)
    edges = [{(a, a): 5., (a, dead): 4., (b, b): 7.} for _ in range(n-1)]
    del edges[n//2][b, b]
    # At the terminal CL even a node without an outgoing edge is a valid
    # arrival, so remove that last alternative to make this path unique.
    del edges[-1][a, dead]
    graph = MDGLine(range(n), [[a, dead, b]]*n, edges, set(range(1, n-1)))
    moves = paper._switch_times([0, .9], settings(rail_speed_mm_s=15.123456789123455))
    for target in (0, 1):
        front, info = solve_nsga2(graph, moves, settings(
            nsga_population=8, nsga_generations=2, mdg_exact_station_count=target))
        assert info["evaluations"] == 24
        assert front[-1].time_s == (n-1)/2
        assert front[-1].mean_stiffness_n_mm == 5.
        assert len(front[-1].cuts) == 1


def test_variation_keeps_feasible_paths_and_respects_mdg_bound():
    rng = np.random.default_rng(71)
    nodes = [(i, j) for i in range(3) for j in range(3)]
    edges = [{(u, v): rng.uniform(500., 2000.) for u in nodes for v in nodes
              if u[0] == v[0] and (u == v or rng.random() < .4)} for _ in range(19)]
    graph = MDGLine(np.cumsum(rng.uniform(1., 12., 20)), [nodes]*20, edges, {1, 5, 8, 12, 14})
    moves = [[0, 7, 11], [7, 0, 4], [11, 4, 0]]
    exact = solve_mdg([graph], moves, feed_mm_s=2., lead_s=0.)
    params = settings(nsga_crossover=1., nsga_mutation=1., nsga_generations=30)
    front, stats = solve_nsga2(graph, moves, params)
    again, repeated = solve_nsga2(graph, moves, params)
    assert front and front == again and repeated["history"] == stats["history"]
    for p in front:
        assert p.cuts[0].start == 0 and p.cuts[-1].end == 19
        time = (graph.arc_mm[-1] - graph.arc_mm[0])/2
        area = 0.
        for i, cut in enumerate(p.cuts):
            if i:
                prev = p.cuts[i-1]
                assert prev.end == cut.start and cut.start in graph.switch_layers
                assert prev.nodes[-1][0] != cut.nodes[0][0]
                time += moves[prev.nodes[-1][0]][cut.nodes[0][0]]
            assert cut.end-cut.start == len(cut.nodes)-1
            for h, pair in enumerate(zip(cut.nodes, cut.nodes[1:]), cut.start):
                area += edges[h][pair] * (graph.arc_mm[h+1] - graph.arc_mm[h])
        assert p.time_s == pytest.approx(time)
        assert p.mean_stiffness_n_mm == pytest.approx(area/(graph.arc_mm[-1]-graph.arc_mm[0]))
        assert any(m.time_s <= p.time_s and m.mean_stiffness_n_mm >= p.mean_stiffness_n_mm for m in exact)
    for a, b in zip(front, front[1:]):
        assert a.time_s > b.time_s and a.mean_stiffness_n_mm > b.mean_stiffness_n_mm


def test_nsga_only_independent_of_dp_and_comparison_reuses_one_graph(small_contour, monkeypatch):
    config, frames = small_contour
    params = settings(gamma_step_deg=180., mdg_graph_mode="compare", mdg_exact_station_count=2)
    assert params["mdg_graph_mode"] == "sparse"
    with monkeypatch.context() as m:
        m.setattr(paper, "_validate_front", lambda *args: pytest.fail("standalone called DP"))
        standalone = plan_multistation(config, frames, closed=True, settings=params,
                                       safety_factory=lambda _: lambda *_: None)
    assert standalone["success"] and "dp_s" not in standalone["diagnostics"]["mdg"]
    assert standalone["diagnostics"]["nsga2"]["front_scope"] == "last_population"
    assert standalone["paper"]["switch_count"] >= 1
    for option in standalone["pareto_plans"]:
        decision = option["paper"]
        assert len(decision["A"]) == 5 and len(set(decision["A"])) == 2
        assert decision["gamma_minus_deg"][0] is None and decision["gamma_plus_deg"][-1] is None
        assert decision["A"][-2] == decision["A"][-1]
        for i in range(1, 4):
            if decision["A"][i-1] == decision["A"][i]:
                assert decision["q_minus_deg"][i] == decision["q_plus_deg"][i]
    compare = paper.plan_paper_assignment(config, frames, closed=True, safety_factory=lambda _: lambda *_: None,
        settings=dict(params, paper_method="compare_nsga2", mdg_graph_mode="compare"), comparison_seeds=[42, 43])
    diag = compare["diagnostics"]
    assert diag["ik_calls"] == standalone["diagnostics"]["ik_calls"] == 20
    assert diag["mdg"]["comparison"]["all_rounds_same_objectives"]
    assert diag["mdg"]["shared_build_s"] > 0 and diag["mdg"]["dp_s"] > 0
    assert [r["seed"] for r in diag["nsga2_runs"]] == [42, 43]
    assert diag["nsga2"]["history"] == standalone["diagnostics"]["nsga2"]["history"]
    assert diag["nsga2"]["comparison"]["mdg_count"] == len(compare["pareto_plans"])
    assert diag["nsga2"]["comparison"]["hv_ratio"] <= 1. + 1.e-10
    assert len(standalone["pareto_plans"]) == len(diag["nsga2"]["front"])
    for p, option in zip(diag["nsga2"]["front"], standalone["pareto_plans"]):
        assert p["time_s"] == pytest.approx(option["timing"]["total_s"])
        assert p["mean_stiffness_n_mm"] == pytest.approx(option["mean_stiffness_n_mm"])
        assert p["station_count"] == 2
    single = paper.plan_paper_assignment(config, frames, closed=True, safety_factory=lambda _: lambda *_: None,
        settings=dict(params, paper_method="compare_nsga2"))
    for p in single["diagnostics"]["nsga2"]["front"]:
        assert p["cuts"][0]["start_cl"] == 1 and p["cuts"][-1]["end_cl"] == 5
        assert {c["station"] for c in p["cuts"]} == {1, 2}
    json.dumps(compare, allow_nan=False)
    json.dumps(standalone, allow_nan=False)
