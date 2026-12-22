"""Constrained NSGA-II has no cutting graph, optimising repair or feasible-path seeding."""
from fractions import Fraction
from types import SimpleNamespace as NS
import json

import numpy as np
import pytest

from skin_tracker import multistation_nsga_baseline as base
from skin_tracker import multistation_paper as paper
from skin_tracker.multistation_engine import validate_settings
from skin_tracker.nsga_selection import rank_crowding
from tests.test_multistation_engine import small_contour


def settings(**kwargs):
    return validate_settings(dict(dict(solver_mode="mdg_paper", paper_method="nsga2_baseline",
                                       nsga_population=16, nsga_initial_extra=0, nsga_generations=5, feed_mm_s=1.,
                                       mdg_joint_speeds_deg_s=[5.]*6), **kwargs))


def node(k, q=0.):
    return NS(stiffness=k, state=NS(arm=np.array([0.]*5+[q])))


def test_block_initialization_only_increases_generation_zero_budget_and_preserves_uniform_draws(monkeypatch):
    n = 40
    params = settings(nsga_population=8, nsga_initial_extra=4)
    layers = [{(0, 2): node(100), (1, 1): node(150)} for _ in range(n+1)]
    raw = []
    evaluate = base._Problem.evaluate
    def capture(problem, genes):
        raw.append(genes.copy())
        return evaluate(problem, genes)
    monkeypatch.setattr(base._Problem, "evaluate", capture)
    def solve(extra):
        return base.solve_nsga2_baseline(layers, np.arange(n+1), [[0, 3], [3, 0]],
            dict(params, nsga_initial_extra=extra), angle_count=20, switch_layers={9, 23})
    front, stats = solve(4)
    assert front and stats["initial_population_size"] == 12 and stats["evaluations"] == 52
    assert stats["block_feasible"] == stats["initial_feasible"] == stats["block_initialized"] == 4
    assert stats["first_feasible_generation"] == 0
    assert stats["offspring_count"] == 40 and [len(r) for r in raw] == [12]+[8]*5
    assert all(c.start in (0, 9, 23) for p in front for c in p.cuts)
    first = raw[0]
    raw.clear()
    empty, old = solve(0)
    assert not empty and old["evaluations"] == 48 and old["initialization"] == "uniform"
    np.testing.assert_array_equal(first[:8], raw[0])
    assert solve(4)[1]["history"] == stats["history"]


def test_blocks_do_not_bypass_joint_speed_and_can_fall_back_without_retry():
    params = settings(nsga_initial_extra=3)
    def solve(layers):
        return base.solve_nsga2_baseline(layers, [0., 1.], [[0]], params, angle_count=1, switch_layers=set())
    front, stats = solve([{(0, 0): node(30)}, {(0, 0): node(40, 8)}])
    assert not front and stats["block_initialized"] == 3 and stats["block_feasible"] == 0
    assert stats["history"][0]["best_speed_violations"] == 1
    front, stats = solve([{(0, 0): node(30)}, {}])
    assert not front and stats["block_initialized"] == stats["initial_feasible"] == 0
    assert stats["evaluations"] == 16*6 + 3


def test_seeds_respect_shared_switch_endpoints_fixed_station_count_and_blocked_moves():
    layers = [{(0, 0): node(40)}, {(0, 0): node(40), (1, 1): node(60)}, {(1, 1): node(60)}]
    cfg = settings(mdg_exact_station_count=2, nsga_initial_extra=3)
    def solve(move, legal):
        return base.solve_nsga2_baseline(layers, [0.,1.,2.], [[0,move],[1,0]], cfg,
                                         angle_count=2, switch_layers=legal)
    plans, stats = solve(5, {1})
    assert stats["block_feasible"] == 3 and len(plans) == 1
    assert plans[0].time_s == 7 and plans[0].mean_stiffness_n_mm == 50
    assert plans[0].cuts[0].nodes[-1] == (0,0) and plans[0].cuts[1].nodes[0] == (1,1)
    for move, legal in [(float("inf"),{1}), (5,set())]:
        plans, stats = solve(move, legal)
        assert stats["block_initialized"] == 0 and not plans


@pytest.mark.parametrize("value", [True, 1.5, -1])
def test_extra_seeds_require_nonnegative_integer(value):
    with pytest.raises(ValueError):
        settings(nsga_initial_extra=value)


def test_postcheck_actual_switch_has_two_distinct_cl_poses_and_exact_duration():
    nodes = [{(0, 0): node(20)}, {(0, 0): node(30, 5), (1, 1): node(40, -89)}, {(1, 0): node(60, -79)}]
    params = settings(mdg_exact_station_count=2)
    moves = [[0, Fraction(1, 3)], [float("inf"), 0]]
    genes = np.array([[[0, 0, 0], [1, 1, 0]]])
    problem = base._Problem(nodes, [0, 1, 3], moves, params, 2, {1}, lambda: None)
    score, = problem.evaluate(genes)
    assert score.violation == 0
    result = problem.plan(genes[0], score)
    assert result.time_s == pytest.approx(3 + 1/3)
    assert result.mean_stiffness_n_mm == pytest.approx((25+50*2)/3)
    assert result.cuts[0].nodes[-1] == (0, 0) and result.cuts[1].nodes[0] == (1, 1)
    problem.can_switch[0] = False
    assert problem.evaluate(genes)[0].bad_transfers == 1
    problem.can_switch[0] = True
    problem.blocked[0, 1] = True
    assert problem.evaluate(genes)[0].bad_transfers == 1


def test_continuation_shares_roll_and_checks_all_axes_and_interval_endpoints():
    nodes = [{(0, 0): node(20)}, {(0, 0): node(12), (0, 1): node(18, 16.25)}, {(0, 0): node(23, 32.5)}]
    prob = base._Problem(nodes, [0, 3.25, 6.5], [[0]], settings(), 2, {1}, lambda: None)
    genes = np.array([[[0, 0, 0], [0, 1, 0]], [[0, 0, 1], [0, 0, 0]], [[0, 1, 0], [0, 0, 1]]])
    valid, speed, missing = prob.evaluate(genes)
    assert valid.violation == 0
    assert prob.plan(genes[0], valid).cuts[0].nodes == ((0, 0), (0, 1), (0, 0))
    assert speed.bad_speeds == speed.violation == 1
    assert missing.bad_nodes == missing.violation == 2
    assert prob.evaluate(genes)[0] == valid


def test_constraint_dominance_and_station_count():
    scores = [base._Score(1, 0, 0, 0), base._Score(0, 0, 0, 0, 500, 1000.),
              base._Score(2, 0, 0, 0), base._Score(0, 0, 0, 0, 600, 1000.)]
    assert rank_crowding(base._costs(scores))[0].tolist() == [2, 0, 3, 1]
    layers = [{(0, 0): node(123)}]*2
    front, info = base.solve_nsga2_baseline(layers, [0., 1.], [[0]], settings(mdg_exact_station_count=2),
                                            angle_count=1, switch_layers=set())
    assert not front and info["first_feasible_generation"] is None
    assert info["min_violations"] == info["history"][0]["best_station_error"] == 1
    assert info["evaluations"] == 96 and info["offspring_count"] == 80


def test_infeasible_children_are_counted_before_survival_without_repair(monkeypatch):
    n = 4
    layers = [{(0, 0): node(123)}]*(n+1)
    monkeypatch.setattr(base, "_initial", lambda rng, size, intervals, limits: np.zeros((size, intervals, 3), int))
    def invalid(parents, *args):
        out = parents.copy()
        out[:, 1, 1] = 1  # missing node affects two intervals
        return out
    monkeypatch.setattr(base, "_offspring", invalid)
    front, info = base.solve_nsga2_baseline(layers, list(range(n+1)), [[0]], settings(),
                                            angle_count=2, switch_layers=range(1,n))
    assert len(front) == 1 and info["initial_feasible"] == info["final_feasible"] == 16
    assert info["feasible_offspring"] == 0 and info["feasible_rate"] == 0
    assert info["first_feasible_generation"] == 0
    assert all(row["feasible_count"] == 16 and row["offspring_feasible"] == 0 for row in info["history"])


def test_infeasible_population_can_evolve_and_cancel():
    layers = [{(0, 0): node(123)}]*3
    params = settings(nsga_population=8, nsga_generations=3)
    def run(**kw):
        return base.solve_nsga2_baseline(layers, [0., 1., 2.], [[0]], params, angle_count=2, switch_layers={1}, **kw)
    front, info = run()
    assert info["initial_feasible"] == 0 and front and info["first_feasible_generation"] > 0
    assert info["history"] == run()[1]["history"]
    assert info["feasible_offspring"] == sum(h["offspring_feasible"] for h in info["history"])
    logs = []
    def check():
        if logs:
            raise InterruptedError
    with pytest.raises(InterruptedError):
        run(check=check, progress=lambda f, msg: logs.append(f))


def test_standalone_no_graph_and_comparison_same_seed_same_front(small_contour, monkeypatch):
    cfg, frames = small_contour
    params = settings(gamma_start_deg=0., gamma_end_deg=0., mdg_workers=1, mdg_graph_mode="compare",
                      nsga_initial_extra=5)
    def run(**options):
        return paper.plan_paper_assignment(cfg, frames, closed=True, safety_factory=lambda _: lambda *_: None,
                                           settings=dict(params, **options))
    with monkeypatch.context() as m:
        for obj, name in [(paper._PaperScene, "build"), (paper, "_validate_front"), (paper, "solve_nsga2"),
                          (paper, "switch_edge_counts"), (paper, "_connect")]:
            m.setattr(obj, name, lambda *a, **kw: pytest.fail("baseline constructed or consulted a graph"))
        standalone = run()
        failed = run(mdg_exact_station_count=3)
    assert standalone["success"] and not failed["success"]
    assert standalone["paper"]["q_minus_deg"][0] is None
    diag = standalone["diagnostics"]
    assert not diag["mdg"]["graph_built"] and diag["mdg"]["cutting_graph_s"] == 0
    assert diag["nsga2"]["initial_population_size"] == 21
    assert diag["nsga2"]["evaluations"] == 101
    assert diag["nsga2"]["variant"] == "baseline" and not diag["nsga2"]["graph_used"]
    assert not failed["pareto_plans"] and not failed["diagnostics"]["nsga2"]["front"]
    comparison = paper.plan_paper_assignment(cfg, frames, closed=True, safety_factory=lambda _: lambda *_: None,
        settings=dict(params, paper_method="compare_nsga2_baseline", mdg_graph_mode="compare"),
        comparison_seeds=[42, 43])
    diag2 = comparison["diagnostics"]
    assert diag2["mdg"]["graph_built"] and diag2["mdg"]["comparison"]["all_rounds_same_objectives"]
    assert [v["seed"] for v in diag2["nsga2_runs"]] == [42,43]
    assert diag2["nsga2"]["front"] == diag["nsga2"]["front"]
    assert diag2["nsga2"]["history"] == diag["nsga2"]["history"]
    assert diag2["nsga2"]["comparison"]["hv_ratio"] <= 1.+1e-9
    assert comparison["diagnostics"]["ik_calls"] == diag["ik_calls"]
    json.dumps([standalone, comparison, failed], allow_nan=False)
