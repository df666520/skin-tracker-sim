import copy
import json
import threading

import numpy as np
import pytest

from skin_tracker.config import ROOT, load_config
from skin_tracker.model import WorkcellModel
from skin_tracker.multistation_assignment import plan_line_assignment
from skin_tracker.multistation_contour import ContourPolicy
from skin_tracker.multistation_engine import _Planner, plan_multistation
from skin_tracker.multistation_playback import _ordered_phases
from skin_tracker.multistation_preview import prepare_assignment_playback
from skin_tracker.trajectory import RobotKinematics


@pytest.fixture(scope="module")
def rail_cell():
    config = load_config(ROOT / "configs/kl4000_scene.json")
    rail = config["initial_rail_m"]
    config.update(rail_limits_m=[rail - .025, rail + .045],
                  stations_m=[rail, rail + .01], station_names=["左站", "右站"])
    robot = RobotKinematics(WorkcellModel(config), nominal=False)
    tcp = robot.pose(rail, config["initial_arm_deg"])
    corners = np.array([(0., 0.), (.003, 0.), (.003, .003), (0., .003)])
    frames = np.tile(tcp, (4, 1, 1))
    frames[:, :3, 3] += corners @ tcp[:3, :2].T
    policy = ContourPolicy(5, (), False, source="cad", line_count=4,
                           operations=tuple((i, "line") for i in range(4)))
    return config, robot, frames, policy


def clear_scene(_model):
    return lambda start, end, phase: None


@pytest.mark.parametrize("solve", [plan_line_assignment, plan_multistation])
@pytest.mark.parametrize("objective", ["minimax", "pareto"])
@pytest.mark.parametrize("mode", ["preset", "continuous"])
def test_station_coordinates_reach_cuts_timing_and_playback(rail_cell, monkeypatch, solve, objective, mode):
    config, robot, frames, policy = rail_cell
    original = copy.deepcopy(config)
    positions = config["stations_m"]
    if mode == "continuous":
        # Isolate solver integration from the quality of the candidate search.
        # Neither test coordinate is a preset, and their separation also differs.
        rail = config["initial_rail_m"]
        positions = [rail + .003, rail + .024]
        monkeypatch.setattr("skin_tracker.multistation_placement.propose_stations",
                            lambda *args, **kwargs: (positions, {}))
    # Give the positive and negative travel directions distinct best stations.
    # FK, IK, optical alignment, the graph, and validated witnesses remain real.
    diagonal = frames[0, :3, 0] + frames[0, :3, 1]

    def score(self, candidate, q, tool_axis, directions, *, lower_bound=False):
        positive = np.asarray(directions) @ diagonal > 0.
        values = np.where(positive, 1., 6.) if candidate == positions[0] else np.where(positive, 7., 2.)
        return float(values.min() if lower_bound else values.max())

    monkeypatch.setattr(_Planner, "score", score)
    result = solve(config, frames, closed=True, seams=policy, safety_factory=clear_scene,
                   settings=dict(station_mode=mode, continuous_station_count=2,
                                 solver_mode=objective, gamma_step_deg=180., max_interruptions=0,
                                 assignment_max_interruptions=0, rail_speed_mm_s=5.))
    assert result["success"], result["message"]
    report = result["station_search"]
    assert report["mode"] == mode
    assert report["rail_limits_m"] == config["rail_limits_m"]
    assert report["positions_m"] == positions
    cuts = result["segments"]
    assert [c["rail_m"] for c in cuts] == [positions[0], positions[0], positions[1], positions[1]]
    for cut in cuts:
        index = cut["station_index"]
        assert cut["station_name"] == report["names"][index]
        for state in cut["samples"]:
            assert state["rail_m"] == positions[index]
            tcp = robot.pose(state["rail_m"], state["arm_deg"])
            np.testing.assert_allclose(tcp[:3, 3], state["tcp_world_m"], atol=1e-8, rtol=0.)
    expected_mm = 1000. * (positions[1] - positions[0])
    assert result["timing"]["rail_mm"] == pytest.approx(expected_mm)
    assert result["timing"]["rail_s"] == pytest.approx(expected_mm / 5.)
    assert ("pareto_plans" in result) == (objective == "pareto")
    json.dumps(result, allow_nan=False)

    if mode == "continuous" and objective == "pareto":
        preview = result
        if solve is plan_line_assignment:
            preview = prepare_assignment_playback(config, cuts, result["settings"], clear_scene,
                                                  threading.Event(), lambda text: None)
        phases = _ordered_phases(preview)
        assert {p.kind for p in phases} == {"cut", "transfer", "approach", "lead_in", "lead_out", "retract"}
        transfer = next(p.frames[:, 0] for p in phases if p.kind == "transfer" and np.ptp(p.frames[:, 0]) > 0.)
        assert transfer[0] == positions[0] and transfer[-1] == positions[1]
        assert np.all(np.diff(transfer) >= 0.)
        assert np.any((positions[0] < transfer) & (transfer < positions[1]))
    assert original == config


def test_real_single_station_search_can_cut_where_presets_are_blocked(rail_cell):
    original, _, frames, policy = rail_cell
    rail = original["initial_rail_m"]
    presets = [rail - .0222173, rail - .022137]
    config = dict(original, stations_m=presets)
    saved = copy.deepcopy(config)

    def obstacle_at_presets(model):
        joint = model.urdf.actuated_joint_names.index(config["rail_joint"])

        def check(start, end, phase):
            if np.min(np.abs(model.urdf.cfg[joint] - presets)) < 1e-6:
                return "碰撞：试验夹具"
        return check

    settings = dict(solver_mode="minimax", gamma_step_deg=180., continuous_station_count=1)
    kwargs = dict(closed=True, seams=policy, safety_factory=obstacle_at_presets)
    fixed = plan_line_assignment(config, frames, settings=settings, **kwargs)
    assert not fixed["success"] and "试验夹具" in fixed["message"]
    continuous = plan_line_assignment(config, frames, settings=dict(settings, station_mode="continuous"), **kwargs)
    assert continuous["success"], continuous["message"]
    position, = continuous["station_search"]["positions_m"]
    assert config["rail_limits_m"][0] <= position <= config["rail_limits_m"][1]
    assert not np.any(np.isclose(position, presets, atol=1e-6, rtol=0.))
    assert {cut["rail_m"] for cut in continuous["segments"]} == {position}
    assert continuous["timing"]["rail_s"] == 0.
    assert config == saved
