import json

import numpy as np
import pytest

from skin_tracker.config import ROOT, load_config
from skin_tracker.model import WorkcellModel
from skin_tracker.multistation_assignment import _allocate_budget, plan_line_assignment
from skin_tracker.multistation_contour import ContourPolicy
from skin_tracker.multistation_engine import _Planner
from skin_tracker.multistation_graph import rotate_local_z
from skin_tracker.multistation_time import select_pareto_plan
from skin_tracker.trajectory import RobotKinematics


def test_extra_splits_are_shared_across_all_lines():
    def option(error, count):
        return [{"error_mm": error}] * count
    first = [option(8, 1), option(3, 2), option(2, 3)]
    second = [option(6, 1), option(2, 2), option(1, 3)]
    frontier = _allocate_budget([first, second], 2)
    assert [(r[0], r[1]) for r in frontier] == [(8, 0), (6, 1), (3, 2)]
    assert frontier[-1][2] == (1, 1)
    # A second line can mask all benefits of extra splits on the first.
    constant = [option(9, 1)] * 3
    assert _allocate_budget([first, constant], 2)[-1][:2] == (9, 0)
    assert not np.isfinite(_allocate_budget([[[], *first[1:]], [[], *second[1:]]], 1)[-1][0])


@pytest.fixture(scope="module")
def contour():
    cfg = load_config(ROOT / "configs/kl4000_scene.json")
    rail = cfg["initial_rail_m"]
    cfg.update(stations_m=[rail], station_names=["试验站"])
    base = RobotKinematics(WorkcellModel(cfg), nominal=False).pose(rail, cfg["initial_arm_deg"])
    xyz = np.array([(0, 0, 0), (.003, 0, 0), (.006, 0, 0), (.007, .003, 4.),
                    (.006, .006, 0), (.003, .006, 0), (0, .006, 0), (-.003, .003, 4.)])
    frames = np.tile(base, (len(xyz), 1, 1))
    frames[:, :3, 3] += xyz @ base[:3, :3].T
    frames[4:7] = rotate_local_z(frames[4:7], 180.)
    frames[[0, 2, 4, 6]] = rotate_local_z(frames[[0, 2, 4, 6]], 45.)
    seams = ContourPolicy(9, ((1, 1), (5, 5)), False, "cad", 2, 2,
                          operations=((0,"line"),(2,"circle"),(4,"line"),(6,"circle")),
                          feed_reference=True)
    return cfg, frames, seams, base


@pytest.mark.parametrize("wrap,blocked", [(False, False), (True, False), (False, True)])
def test_only_cutting_on_cad_lines_is_evaluated(contour, monkeypatch, wrap, blocked):
    cfg, frames, seams, base = contour
    if wrap:
        frames = np.roll(frames, -1, axis=0)
        seams = ContourPolicy(9, (), False, "cad", 2, 2,
                              operations=((1,"circle"),(3,"line"),(5,"circle"),(7,"line")),
                              feed_reference=True)
    phases = []
    original_ik = _Planner.solve_ik
    def check_ik(planner, pose, rail, seed):
        # The two skipped arc interiors sit 4 m away. Even coarse screening
        # of their poses would violate the scope of the assignment.
        assert abs((pose[:3, 3] - base[:3, 3]) @ base[:3, 2]) < 1e-9
        return original_ik(planner, pose, rail, seed)
    monkeypatch.setattr(_Planner, "solve_ik", check_ik)
    def safety(model):
        def check(start, end, phase):
            phases.append(phase)
            if phase != "cut":
                return "工序转移被遮挡"
            if blocked and (model.tcp_transform[:3, 3] - base[:3, 3]) @ base[:3, 1] > .004:
                return "光路遮挡：试验夹具"
        return check
    result = plan_line_assignment(cfg, frames, closed=True, seams=seams, safety_factory=safety,
                                  settings=dict(gamma_step_deg=180.))
    assert set(phases) == {"cut"}
    assert result["transitions_checked"] is False and result["transfers"] == []
    assert result["straight_length_mm"] == pytest.approx(12.)
    assert result["success"] is (not blocked)
    assert result["diagnostics"]["transfer_trials"] == 0
    json.dumps(result, allow_nan=False)
    if blocked:
        assert result["segments"] == [] and result["frontier"] == [None]
        assert [line["minimum_splits"] for line in result["lines"]] == [0, None]
        assert "直线 2（P5–P7" in result["message"] and "试验夹具" in result["message"]
        return
    ranges = [(s["start_index"], s["end_index"]) for s in result["segments"]]
    assert ranges == ([(3, 5), (7, 1)] if wrap else [(0, 2), (4, 6)])
    assert result["assigned_length_mm"] == pytest.approx(result["straight_length_mm"])
    assert result["frontier"] == [result["worst_error_mm"]]
    assert all(state["phase"] == "cut" for seg in result["segments"] for state in seg["samples"])


def test_assignment_requires_verified_straight_edges():
    with pytest.raises(ValueError, match="CAD 直线"):
        plan_line_assignment({}, None, closed=True, seams=ContourPolicy(5, (), True),
                             safety_factory=None)


def test_single_objective_assignment_runs_without_pareto_search(contour, monkeypatch):
    cfg, frames, seams, _ = contour
    def unexpected(*args, **kwargs):
        pytest.fail("single objective should use the minimax allocation")
    monkeypatch.setattr("skin_tracker.multistation_assignment.solve_pareto_segments", unexpected)
    result = plan_line_assignment(cfg, frames, closed=True, seams=seams,
                                  settings=dict(solver_mode="minimax", gamma_step_deg=180.),
                                  safety_factory=lambda _: lambda *args: None)
    assert result["success"] and "pareto_plans" not in result
    assert result["solver_mode"] == "minimax" and len(result["segments"]) == 2
    assert result["timing"]["total_s"] > 0.
    assert result["worst_error_mm"] == result["frontier"][-1]


def test_staying_at_one_station_trades_peak_error_for_time(contour, monkeypatch):
    original, frames, seams, base = contour
    rail = original["initial_rail_m"]
    cfg = dict(original, stations_m=[rail, rail + .01], station_names=["左站", "右站"])
    settings = dict(gamma_step_deg=180., feed_mm_s=4., rail_speed_mm_s=2.)
    # Each line has its own preferred station; either line can still use the other.
    def score(self, candidate_rail, q, tool_axis, directions, **kwargs):
        forward = directions[0] @ base[:3, 0] > 0
        return 1. if forward == np.isclose(candidate_rail, rail) else 2.
    monkeypatch.setattr(_Planner, "score", score)
    models = []
    checked = set()
    physical_check = _Planner.validate_cut
    def validate(self, mode, a, b, **kwargs):
        key = id(self), mode, a, b
        assert key not in checked
        checked.add(key)
        return physical_check(self, mode, a, b, **kwargs)
    monkeypatch.setattr(_Planner, "validate_cut", validate)
    def safety(model):
        models.append(model)
        return lambda *_: None

    result = plan_line_assignment(cfg, frames, closed=True, seams=seams, settings=settings,
                                  safety_factory=safety)
    assert len(models) == 1
    assert result["frontier"] == [1.]
    options = result["pareto_plans"]
    assert [p["worst_error_mm"] for p in options] == [1., 2.]
    assert [p["timing"]["total_s"] for p in options] == pytest.approx([48., 43.])
    assert options[0]["timing"]["cutting_s"] == pytest.approx(3.)
    assert options[0]["timing"]["lead_s"] == pytest.approx(40.)
    select_pareto_plan(result, 1)
    assert len({s["rail_m"] for s in result["segments"]}) == 1
    assert result["timing"]["rail_s"] == 0.
    assert result["assigned_length_mm"] == pytest.approx(12.)
    assert [s["line_number"] for s in result["segments"]] == [1, 2]


def test_each_line_needs_its_own_split_under_one_shared_budget(contour):
    original, frames, seams, base = contour
    rail = original["initial_rail_m"]
    config = dict(original, stations_m=[rail, rail + .01], station_names=["左站", "右站"])
    def safety(model):
        rail_joint = model.urdf.actuated_joint_names.index(config["rail_joint"])
        def check(start, end, phase):
            assert phase == "cut"
            x = (model.tcp_transform[:3, 3] - base[:3, 3]) @ base[:3, 0]
            left = np.isclose(model.urdf.cfg[rail_joint], rail)
            if (left and x > .0033) or (not left and x < .0027):
                return "当前站位切削范围不足"
        return check
    for budget in (1, 2):
        result = plan_line_assignment(config, frames, closed=True, seams=seams, safety_factory=safety,
                                      settings=dict(gamma_step_deg=180., assignment_max_interruptions=budget,
                                                    min_length_mm=1.))
        assert [line["minimum_splits"] for line in result["lines"]] == [1, 1]
        assert result["frontier"][:2] == [None, None]
        if budget == 1:
            assert not result["success"] and "至少需要 2 次" in result["message"]
        else:
            assert result["success"] and result["extra_interruptions"] == 2
            assert [s["station_index"] for s in result["segments"]] == [0, 1, 1, 0]
