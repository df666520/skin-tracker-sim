import json
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from skin_tracker.config import ROOT, load_config
from skin_tracker.model import WorkcellModel
from skin_tracker.multistation_assignment import plan_line_assignment
from skin_tracker.multistation_contour import ContourPolicy
from skin_tracker.multistation_graph import rotate_local_z
from skin_tracker.multistation_preview import prepare_assignment_playback
from skin_tracker.trajectory import RobotKinematics


@pytest.fixture(scope="module")
def workcell():
    config = load_config(ROOT / "configs/kl4000_scene.json")
    rail = config["initial_rail_m"]
    config.update(stations_m=[rail], station_names=["试验站"])
    kin = RobotKinematics(WorkcellModel(config), nominal=False)
    tcp = kin.pose(rail, config["initial_arm_deg"])
    frames = np.tile(tcp, (6, 1, 1))
    for i in range(5):
        frames[i] = rotate_local_z(tcp, -45. * i)
        frames[i, :3, 3] += .005 * i * tcp[:3, 0]
    frames[-1, :3, 3] += .01 * tcp[:3, 1]
    seams = ContourPolicy(7, ((1, 3),), False, source="cad", line_count=1,
                          operations=((0, "line"), (4, "other")))
    return config, frames, seams, kin


@pytest.mark.parametrize("graph_mode", ["sparse", "dense", "compare"])
def test_checked_mdg_rolls_and_times_match_playback_and_physical_path(workcell, graph_mode):
    config, frames, seams, kin = workcell
    safety = lambda model: lambda *_: None
    result = plan_line_assignment(config, frames, closed=True, seams=seams, safety_factory=safety,
                                  settings=dict(solver_mode="mdg", mdg_graph_mode=graph_mode,
                                                gamma_step_deg=45., sample_mm=5.))
    assert result["success"], result["message"]
    assert result["solver_mode"] == "mdg" and not result["transitions_checked"]
    stats = result["diagnostics"]["mdg"]
    assert stats["graph_mode"] == graph_mode and stats["planning_wall_s"] >= stats["graph_build_s"]
    if graph_mode == "compare":
        comparison = stats["comparison"]
        assert comparison["all_rounds_same_objectives"] and comparison["same_witnesses"]
        assert comparison["same_objectives"] and comparison["sparse_front"] == comparison["dense_front"]
        assert len(comparison["paired_walls_s"]["sparse"]) == comparison["repetitions"]
    else:
        assert "comparison" not in stats and stats["dp_s"] > 0
    cut, = result["segments"]
    assert cut["source_indices"] == list(range(5))
    angles = cut["gamma_sequence_deg"]
    assert len(set(angles)) > 1
    assert result["mean_stiffness_n_mm"] == pytest.approx(cut["mean_stiffness_n_mm"])
    assert result["timing"]["total_s"] == pytest.approx((20 + 2 * 30) / 30)
    distances = [row["distance_mm"] for row in cut["samples"]]
    assert all(x < y for x, y in zip(distances, distances[1:]))
    for i, (sample_index, angle) in enumerate(zip(cut["vertex_sample_indices"], angles)):
        sample = cut["samples"][sample_index]
        assert sample["gamma_deg"] == angle
        expected = rotate_local_z(frames[i], angle)
        np.testing.assert_allclose(kin.pose(sample["rail_m"], sample["arm_deg"]), expected, atol=.002)
    verified = prepare_assignment_playback(config, [cut], result["settings"], safety,
                                           threading.Event(), lambda _: None)
    assert verified["entry"]["samples"] and verified["exit"]["samples"]
    json.dumps(result, allow_nan=False)


def test_mdg_does_not_report_blocked_dense_edges(workcell):
    config, frames, seams, _ = workcell
    # All coarse endpoints are clear. Reject only the intermediate pose.
    incoming = (frames[0, :3, 3] + frames[1, :3, 3]) / 2
    def safety(model):
        def check(*_):
            if np.linalg.norm(model.tcp_transform[:3, 3] - incoming) < .0006:
                return "光路遮挡：测试支架"
        return check
    result = plan_line_assignment(config, frames, closed=True, seams=seams, safety_factory=safety,
                                  settings=dict(solver_mode="mdg", gamma_step_deg=45., sample_mm=5.))
    assert not result["success"]
    assert not result["segments"] and not result["pareto_plans"]
    assert result["diagnostics"]["mdg"]["rejected_cut_edges"] > 0
    assert "光路遮挡：测试支架" in result["diagnostics"]["failures"]


def test_paired_check_validates_both_tied_witnesses_before_reporting(monkeypatch):
    from skin_tracker import multistation_mdg as mdg
    from skin_tracker.multistation_mdg_graph import MDGCut, MDGLine, MDGPlan

    a, b = (0, 0), (0, 1)
    costs = {(a, a): 8., (b, b): 8.}
    graph = MDGLine([0., 1.], [{a, b}, {a, b}], [costs], set())
    scene = SimpleNamespace(checked_edges={}, record_cut=lambda cut: cut)
    checked = []

    def check_edge(layer, left, right):
        checked.append(left)
        if left == b:
            return None
        scene.checked_edges[layer, left, right] = True
        return 8.

    def tied_solver(graphs, moves, *, graph_mode, **kwargs):
        node = b if graph_mode == "dense" and (b, b) in graphs[0].edges[0] else a
        return [MDGPlan(1., 8., (MDGCut(0, 0, 1, (node, node)),))]

    scene.check_edge = check_edge
    monkeypatch.setattr(mdg, "solve_mdg", tied_solver)
    config = dict(feed_mm_s=1., assignment_max_interruptions=0, min_length_mm=0.,
                  retract_mm=0., lead_in_mm=0., lead_out_mm=0., mdg_graph_mode="compare")
    stats = {}
    plans, rounds, rejected = mdg._validate_front([scene], [graph], [[0.]], config, lambda: None, None, stats)
    assert checked == [a, b] and rounds == 1 and rejected == 1
    assert plans[0]["segments"][0].nodes == (a, a)
    assert stats["comparison"]["all_rounds_same_objectives"] and stats["comparison"]["same_witnesses"]
