import json
import threading

import numpy as np
import pytest

from skin_tracker.config import ROOT, load_config
from skin_tracker.model import WorkcellModel
from skin_tracker.multistation_assignment import plan_line_assignment
from skin_tracker.multistation_contour import ContourPolicy
from skin_tracker.multistation_engine import plan_multistation, validate_settings
from skin_tracker.multistation_graph import rotate_local_z
from skin_tracker.multistation_preview import prepare_assignment_playback
from skin_tracker.multistation_time import finish_plan_report, select_pareto_plan
from skin_tracker.trajectory import RobotKinematics


def test_report_orders_stiffness_by_length_and_restores_selected_witnesses():
    settings = validate_settings(dict(solver_mode="coupled", coupled_quality="stiffness"))
    short = dict(length_mm=10., rail_m=.3, error_mm=.018, mean_stiffness_n_mm=400.)
    long = dict(length_mm=90., rail_m=.1, error_mm=.016, mean_stiffness_n_mm=1000.)
    fast = dict(length_mm=100., rail_m=.3, error_mm=.014, mean_stiffness_n_mm=900.)
    result = finish_plan_report(dict(planning_mode="line_assignment", line_count=1),
                                [dict(segments=[fast], extra_interruptions=0),
                                 dict(segments=[short, long], extra_interruptions=1)], settings)
    result = json.loads(json.dumps(result, allow_nan=False))
    assert result["mean_stiffness_n_mm"] == pytest.approx(940.)
    assert result["worst_error_mm"] == .018
    select_pareto_plan(result, 1)
    assert result["mean_stiffness_n_mm"] == 900. and result["timing"]["rail_s"] == 0.


@pytest.fixture(scope="module")
def turning_frames():
    config = load_config(ROOT / "configs/kl4000_scene.json")
    rail = config["initial_rail_m"]
    config.update(stations_m=[rail], station_names=["试验站"])
    kin = RobotKinematics(WorkcellModel(config), nominal=False)
    tcp = kin.pose(rail, config["initial_arm_deg"])
    frames = np.tile(tcp, (6, 1, 1))
    for i, angle in enumerate([0., -45., -90., -135., -180.]):
        frames[i] = rotate_local_z(tcp, angle)
        frames[i, :3, 3] += .005 * i * tcp[:3, 0]
    frames[-1, :3, 3] += .01 * tcp[:3, 1]
    policy = ContourPolicy(7, ((1, 3),), False, source="cad", line_count=1,
                           operations=((0, "line"), (4, "other")))
    return config, frames, policy, kin


@pytest.mark.parametrize("quality", ["deformation", "stiffness"])
def test_real_ik_changes_roll_without_interrupting_the_cut(turning_frames, quality):
    cfg, frames, seams, kin = turning_frames
    settings = dict(solver_mode="coupled", coupled_quality=quality, gamma_step_deg=45., sample_mm=5.)
    safety = lambda model: lambda *_: None
    result = plan_line_assignment(cfg, frames, closed=True, seams=seams, settings=settings, safety_factory=safety)
    assert result["success"], result["message"]
    cut, = result["segments"]
    assert cut["source_indices"] == list(range(5))
    gamma = cut["gamma_sequence_deg"]
    assert len(gamma) == 5 and len(set(gamma)) > 1
    assert result["extra_interruptions"] == 0
    assert result["timing"]["cutting_mm"] == pytest.approx(20.)
    assert len(cut["arm_sequence_deg"]) == len(gamma) == len(cut["vertex_sample_indices"])
    for i, angle in enumerate(gamma):
        expected = rotate_local_z(frames[i], angle)
        point = cut["samples"][cut["vertex_sample_indices"][i]]
        np.testing.assert_allclose(point["arm_deg"], cut["arm_sequence_deg"][i])
        pose = kin.pose(point["rail_m"], point["arm_deg"])
        np.testing.assert_allclose(pose[:3, 3], expected[:3, 3], atol=.0005)
        np.testing.assert_allclose(pose[:3, :3], expected[:3, :3], atol=.01)
    if quality == "stiffness":
        assert result["mean_stiffness_n_mm"] == pytest.approx(cut["mean_stiffness_n_mm"])
    verified = prepare_assignment_playback(cfg, [cut], settings, safety, threading.Event(), lambda _: None)
    assert verified["entry"]["samples"] and verified["exit"]["samples"]
    json.dumps(result, allow_nan=False)


def test_invalid_coupled_inputs():
    for field in ("sequence_max_joint_speed_deg_s", "sequence_max_joint_step_deg"):
        with pytest.raises(ValueError):
            validate_settings({field: 0.})
    with pytest.raises(ValueError, match="非零"):
        validate_settings(dict(solver_mode="coupled", coupled_quality="stiffness", force_n=[0., 0., 0.]))
    with pytest.raises(ValueError, match="直线"):
        plan_multistation({}, [], closed=True, safety_factory=None, settings=dict(solver_mode="coupled"))
