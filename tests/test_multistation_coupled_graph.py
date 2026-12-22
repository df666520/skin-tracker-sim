import json
from itertools import product

import numpy as np
import pytest

from skin_tracker.config import ROOT, load_config
from skin_tracker.model import WorkcellModel
from skin_tracker.multistation_assignment import plan_line_assignment
from skin_tracker.multistation_contour import ContourPolicy
from skin_tracker.multistation_coupled import _Cut, _verified_allocation
from skin_tracker.multistation_engine import validate_settings
from skin_tracker.multistation_graph import rotate_local_z
from skin_tracker.multistation_time import machining_time
from skin_tracker.trajectory import RobotKinematics


@pytest.mark.parametrize("quality", ["deformation", "stiffness"])
@pytest.mark.parametrize("budget", [0, 1])
def test_joint_graph_agrees_with_enumerated_stations_cuts_and_time(quality, budget):
    # Unequal elementary lengths distinguish the mean load stiffness from
    # both an unweighted mean of segment means and the worst segment value.
    rail = [-.034, .087]
    settings = validate_settings(dict(solver_mode="coupled", coupled_quality=quality,
                                      assignment_max_interruptions=budget))
    lookup = {}
    for line, left, right, length, deformations, stiffnesses in [
        (0, 0, 1, 15., (1., 4.), (4000., 1000.)),
        (0, 1, 2, 85., (7., 1.), (550., 3100.)),
        (0, 0, 2, 100., (5., 6.), (1350., 2400.)),
        (1, 2, 3, 60., (2., 8.), (3400., 1250.)),
    ]:
        for s in range(2):
            c = _Cut(line, s, left, right, left, right, length)
            lookup[c] = dict(rail_m=rail[s], length_mm=length, error_mm=deformations[s],
                             mean_stiffness_n_mm=stiffnesses[s])
    key = "error_mm" if quality == "deformation" else "mean_stiffness_n_mm"
    costs = {c: rec[key] for c, rec in lookup.items()}
    checked = set()

    def validate(c):
        assert c not in checked
        checked.add(c)
        return lookup[c]

    plans, curve, stats = _verified_allocation(costs, [2, 3], settings, rail, validate, lambda: None)

    def objectives(cuts):
        score = (max(s["error_mm"] for s in cuts) if quality == "deformation" else
                 -sum(s["mean_stiffness_n_mm"] * s["length_mm"] for s in cuts) / 160.)
        return score, machining_time(cuts, settings)["total_s"]

    variants = [[(0, 2), (2, 3)], [(0, 1), (1, 2), (2, 3)]]
    candidate_values = []
    expected_curve = []
    for intervals in variants[:budget + 1]:
        options = [[s for c, s in lookup.items() if (c.start, c.end) == interval] for interval in intervals]
        candidate_values.extend(objectives(cuts) for cuts in product(*options))
        best_score = min(score for score, _ in candidate_values)
        expected_curve.append(best_score if quality == "deformation" else -best_score)
    expected = {p for p in candidate_values
                if not any(q != p and q[0] <= p[0] and q[1] <= p[1] for q in candidate_values)}
    assert {objectives(plan["segments"]) for plan in plans} == expected
    assert stats["validated_intervals"] == len(checked)
    assert curve == pytest.approx(expected_curve)


@pytest.mark.parametrize("quality", ["deformation", "stiffness"])
def test_replans_when_the_preferred_coupled_sequence_fails_full_geometry(quality):
    settings = validate_settings(dict(solver_mode="coupled", coupled_quality=quality))
    first, second = [_Cut(0, station, 0, 2, 0, 1, 20.) for station in range(2)]
    scores = {first: 1., second: 10.} if quality == "deformation" else {first: 10., second: 1.}
    calls = []

    def validate(c):
        calls.append(c)
        if c == first:
            return None
        return dict(error_mm=13., mean_stiffness_n_mm=.7)

    plans, curve, stats = _verified_allocation(scores, [1], settings, [.25, .5], validate, lambda: None)
    assert calls == [first, second]
    assert len(plans) == 1 and stats["feasible_intervals"] == 1
    assert curve == [13. if quality == "deformation" else .7]


@pytest.mark.parametrize("quality", ["deformation", "stiffness"])
def test_rotating_reference_frame_is_compensated_by_roll_inside_one_physical_cut(quality):
    # The tool axis stays fixed but the reference frame rolls 120 degrees over
    # 20 mm. Tracking that rotation with a fixed roll would exceed the speed cap.
    cfg = load_config(ROOT / "configs/kl4000_scene.json")
    rail = cfg["initial_rail_m"]
    cfg.update(stations_m=[rail], station_names=["A"])
    robot = RobotKinematics(WorkcellModel(cfg), nominal=False)
    tcp = robot.pose(rail, cfg["initial_arm_deg"])
    frames = np.tile(tcp, (10, 1, 1))
    for i in range(9):
        frames[i] = rotate_local_z(tcp, i * 15.)
        frames[i, :3, 3] += i * .0025 * tcp[:3, 0]
    frames[-1, :3, 3] += .006 * tcp[:3, 1]
    policy = ContourPolicy(11, ((1, 7),), False, source="cad", line_count=1,
                           operations=((0, "line"), (8, "circle")))
    result = plan_line_assignment(
        cfg, frames, closed=True, seams=policy, safety_factory=lambda _: lambda *args: None,
        settings=dict(solver_mode="coupled", coupled_quality=quality, sample_mm=5., gamma_step_deg=30.,
                      feed_mm_s=30., sequence_max_joint_speed_deg_s=30.))
    assert result["success"], result["message"]
    expected_metric = "worst_error_mm" if quality == "deformation" else "mean_stiffness_n_mm"
    assert result["frontier_metric"] == expected_metric
    assert result["frontier"] == pytest.approx([result[expected_metric]])
    cut, = result["segments"]
    assert cut["source_indices"] == list(range(9)) and cut["length_mm"] == pytest.approx(20.)
    assert len(set(cut["gamma_sequence_deg"])) > 1
    assert max(np.max(np.abs(np.diff(np.asarray(cut["arm_sequence_deg"]), axis=0)), axis=1)) <= 2.5 + 1.e-8
    for frame, gamma, q in zip(frames, cut["gamma_sequence_deg"], cut["arm_sequence_deg"]):
        target = rotate_local_z(frame, gamma)
        pose = robot.pose(rail, q)
        assert np.linalg.norm(target[:3, 3] - pose[:3, 3]) <= .0002
        assert np.linalg.norm(target[:3, :3] - pose[:3, :3]) < .005
    json.dumps(result, allow_nan=False)
