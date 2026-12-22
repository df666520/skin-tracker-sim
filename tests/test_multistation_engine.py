import copy
import json
import threading

import numpy as np
import pytest

from skin_tracker.config import ROOT, load_config
from skin_tracker.model import WorkcellModel
from skin_tracker.multistation_engine import (
    _Planner, _Rejected, contour_error_mm, cutting_basis, plan_multistation, validate_settings,
)
from skin_tracker.multistation_graph import prepare_contour
from skin_tracker.multistation_contour import ContourPolicy, classify_contour
from skin_tracker.robot_errors import example_errors
from skin_tracker.trajectory import RobotKinematics


def test_old_scene_keeps_complete_process_budget_and_defaults_to_independent_whole_lines():
    settings = validate_settings({"max_interruptions": 5})
    assert settings["planning_mode"] == "line_assignment"
    assert settings["assignment_max_interruptions"] == 0 and settings["max_interruptions"] == 5
    settings.update(planning_mode="full_process", assignment_max_interruptions=2)
    assert validate_settings(settings) == settings
    with pytest.raises(ValueError):
        validate_settings({"planning_mode": "unknown"})
    with pytest.raises(ValueError):
        validate_settings({"assignment_max_interruptions": 1.5})


@pytest.fixture(scope="module")
def small_contour():
    cfg = load_config(ROOT / "configs/kl4000_scene.json")
    rail = cfg["initial_rail_m"]
    cfg.update(stations_m=[rail, rail + .01], station_names=["左站", "右站"])
    kin = RobotKinematics(WorkcellModel(cfg), nominal=False)
    tcp = kin.pose(rail, cfg["initial_arm_deg"])
    frames = []
    for x, y in [(0, 0), (.003, 0), (.003, .003), (0, .003)]:
        pose = tcp.copy()
        pose[:3, 3] += tcp[:3, 0]*x + tcp[:3, 1]*y
        frames.append(pose)
    return cfg, np.array(frames)


def test_lateral_deflection_uses_actual_world_jacobian_and_force_basis():
    # A 2 m arm about world Z, with the force at its tip directed along Y.
    jac = np.zeros((6, 6))
    jac[1, 0] = 2.
    jac[5, 0] = 1.
    basis = cutting_basis(np.array([0., 0., 1.]), np.array([.8, 0., .6]))
    np.testing.assert_allclose(basis, np.eye(3))
    assert contour_error_mm(jac, basis, [0., 2., 0.], np.full(6, 4000.)) == 2.
    # Move feed through 90 degrees, rotating both loading direction and error projection.
    cross = cutting_basis(np.array([0., 0., 1.]), np.array([0., 1., 0.]))
    assert contour_error_mm(jac, cross, [0., 2., 0.], np.full(6, 4000.)) == 0.


def test_time_objective_keeps_a_faster_station_sequence_with_higher_error(small_contour, monkeypatch):
    config, frames = small_contour
    # The two ordered cuts have different preferred stations. Both are also
    # possible at the first station, saving one rail move at higher deflection.
    policy = ContourPolicy(5, (), False, operations=((0, "line"), (2, "line")))
    preference_axis = frames[0, :3, 0] + frames[0, :3, 1]

    def score(self, rail, q, tool_axis, directions, *, lower_bound=False):
        forward = np.asarray(directions) @ preference_axis > 0.
        values = np.where(forward, 1., 6.) if rail == config["stations_m"][0] else np.where(forward, 7., 2.)
        return float(values.min() if lower_bound else values.max())

    monkeypatch.setattr(_Planner, "score", score)
    result = plan_multistation(config, frames, closed=True, safety_factory=lambda _: lambda *args: None,
                               seams=policy, settings=dict(max_interruptions=0, gamma_step_deg=180.,
                                                           feed_mm_s=10., rail_speed_mm_s=5.))
    assert result["success"], result["message"]
    precise, fast = result["pareto_plans"]
    assert [precise["worst_error_mm"], fast["worst_error_mm"]] == [2., 6.]
    assert precise["timing"]["rail_s"] == pytest.approx(2.)
    assert fast["timing"]["rail_s"] == 0.
    assert [p["timing"]["total_s"] for p in (precise, fast)] == pytest.approx([19.2, 17.2])
    assert result["frontier"] == [2.] and result["selected_plan"] == 0


@pytest.mark.parametrize("solver", ["minimax", "pareto"])
def test_closed_plan_validates_on_private_robot_and_exports_contiguous_witnesses(small_contour, solver):
    cfg, frames = small_contour
    original = copy.deepcopy(cfg)
    verify = []

    def factory(private):
        def check(start, end, phase):
            assert np.linalg.norm(start-end) > .1
            verify.append(phase)
        return check

    result = plan_multistation(cfg, frames, closed=True, safety_factory=factory,
                               settings=dict(solver_mode=solver, min_length_mm=1., max_interruptions=0, gamma_step_deg=180.))
    assert ("pareto_plans" in result) == (solver == "pareto")
    assert result["success"] and result["frontier"] == [result["worst_error_mm"]]
    assert len(result["segments"]) == 1 and set(verify) == {"cut", "lead", "transfer"} and cfg == original
    segment = result["segments"][0]
    assert segment["length_mm"] == pytest.approx(12.)
    assert (segment["start_index"],segment["end_index"]) == (0, 4)
    np.testing.assert_allclose(segment["points_world"][0], segment["points_world"][-1])
    assert len(segment["samples"]) >= 5
    arrival, departure = result["entry"], result["exit"]
    assert [arrival["samples"][i]["phase"] for i in (0,-1)] == ["approach","lead_in"]
    assert [departure["samples"][i]["phase"] for i in (0,-1)] == ["lead_out","retract"]
    # The first edge heads along X, and the last returns along -Y.
    lift = .03 * frames[0,:3,2]
    p0 = frames[0,:3,3]
    np.testing.assert_allclose(arrival["points_world"][0], p0 - .01*frames[0,:3,0]+lift, atol=.0002)
    np.testing.assert_allclose(departure["points_world"][-1], p0 - .01*frames[0,:3,1]+lift, atol=.0002)
    for key in ("rail_m","arm_deg","sts_rad","tracker_rad"):
        np.testing.assert_equal(arrival["samples"][-1][key],segment["samples"][0][key])
        np.testing.assert_equal(departure["samples"][0][key],segment["samples"][-1][key])
    json.dumps(result, allow_nan=False)


def test_unsafe_cut_fails_closed(small_contour):
    cfg, frames = small_contour
    result = plan_multistation(cfg, frames, closed=True,
                               safety_factory=lambda model: lambda start,end,phase:"光路遮挡：夹具",
                               settings=dict(min_length_mm=1., max_interruptions=1, gamma_step_deg=180.))
    assert not result["success"] and not result["segments"]
    assert result["frontier"] == [None, None]
    assert "光路遮挡：夹具" in result["message"]
    examples = [e for e in result["diagnostics"]["failure_examples"] if e["activity"] == "切削"]
    assert len(examples) == 1 and examples[0]["reason"] == "光路遮挡：夹具"
    assert f"第 {examples[0]['point_index']+1} 点" in result["message"]


def test_mode_at_a_corner_only_carries_load_on_its_own_cut(small_contour, monkeypatch):
    cfg, frames = small_contour
    contour, arc = prepare_contour(frames, closed=True)
    settings = validate_settings(dict(min_length_mm=0., gamma_step_deg=180.,
                                      min_position_isotropy=0., min_stiffness_n_mm=0.,
                                      force_n=[0., 1., 0.], stiffness_nm_rad=[1000.]*6))
    planner = _Planner(cfg, contour, arc, settings, lambda model:lambda s,e,p:None, None, None)
    # Rectangular XY cut. A single compliant direction Y yields 1 mm of
    # lateral deflection on either horizontal edge and zero on vertical edges.
    jac = np.zeros((6, 6))
    jac[:3, 0] = frames[0, :3, 1]
    monkeypatch.setattr(planner.kin, "jacobian", lambda rail, q:jac)
    errors = planner.coarse()
    assert errors[0, 0] == pytest.approx(1., abs=1e-7)
    # These polygon corners have no CAD straight-interior certificate; the
    # coarse stage therefore includes the incoming and outgoing cut loads.
    np.testing.assert_allclose(errors[0, 1:3], 1., atol=1e-7)
    assert planner.validate_cut(0, 1, 2) < 1e-7
    assert planner.validate_cut(0, 0, 1) == pytest.approx(1., abs=1e-7)
    # Crossing the corner within the same cutting run must include both loads.
    assert planner.validate_cut(0, 1, 3) == pytest.approx(1., abs=1e-7)


def test_corner_modes_can_serve_one_side_after_the_other_side_fails_ik(small_contour, monkeypatch):
    cfg, frames = small_contour
    contour, arc = prepare_contour(frames, closed=True)
    policy = ContourPolicy(len(arc), (), False, operations=((0,"line"),(1,"line")),
                           feed_reference=True)
    planner = _Planner(cfg, contour, arc, validate_settings(), lambda _:lambda a,b,p:None,
                       None, None, seams=policy)
    arriving = planner.pose_at(0, 1, "end")
    departing = planner.pose_at(0, 1, "start")
    np.testing.assert_allclose(arriving[:3, 3], departing[:3, 3])
    np.testing.assert_allclose(arriving[:3, 2], departing[:3, 2])
    assert abs(arriving[:3, 0] @ departing[:3, 0]) < 1e-8

    def only_incoming(pose, rail, seed):
        if np.allclose(pose, departing):
            raise _Rejected("IK 未达容差")
        return np.asarray(cfg["initial_arm_deg"])

    monkeypatch.setattr(planner, "solve_ik", only_incoming)
    errors = planner.coarse()
    h = planner.coarse_index[1]
    assert np.isfinite(errors[0,h])
    assert planner.endpoint(0, h, "end").rail == planner.rail(0)
    with pytest.raises(_Rejected, match="IK 未达容差"):
        planner.endpoint(0, h, "start")


def test_urdf_fk_and_two_moving_optical_centres_agree_on_perturbed_robot(small_contour):
    old, path = small_contour
    cfg = copy.deepcopy(old)
    cfg["robot_parameter_errors"] = example_errors()
    cfg["tracker_position_m"] = (np.array(cfg["tracker_position_m"]) + [.01, .02, .03]).tolist()
    cfg["robot_base_rpy_deg"] = (np.array(cfg.get("robot_base_rpy_deg", [0, 0, 0])) + [0, 0, 1]).tolist()
    contour, arc = prepare_contour(path, closed=True)
    calls = []

    def factory(private):
        sts = private.optics
        device = private.tracker_device

        def check(start, end, phase):
            parent = private.transform(private.attachment.parent_link)
            np.testing.assert_allclose(device.position, cfg["tracker_position_m"])
            np.testing.assert_allclose(start, device.optics.pose(device.parent_transform)[:3, 3], atol=1e-12)
            np.testing.assert_allclose(end, sts.pose(parent)[:3, 3], atol=1e-12)
            beam = (end - start) / np.linalg.norm(end-start)
            np.testing.assert_allclose(device.optics.direction(device.parent_transform), beam, atol=1e-8, rtol=0)
            np.testing.assert_allclose(sts.direction(parent), -beam, atol=1e-8, rtol=0)
            calls.append(private.tcp_transform)
        return check

    planner = _Planner(cfg, contour, arc, validate_settings(), factory, None, None)
    rail = cfg["initial_rail_m"]
    q = np.asarray(cfg["initial_arm_deg"], dtype=float)
    first = planner.sample(rail, q, None, "cut")
    next_q = q + [.025, .01, 0., 0., -.01, .015]
    second = planner.sample(rail+.003, next_q, first, "transfer")
    # Restore after committing a different robot pose and two different head angles.
    restored = planner.sample(rail, q, second, "lead", anchor=first)
    assert len(calls) == 3
    np.testing.assert_allclose(restored.sts, first.sts, atol=1e-14)
    for state, urdf in zip((first, second, restored), calls):
        np.testing.assert_allclose(planner.kin.pose(state.rail, state.arm), urdf, atol=1e-12)
        np.testing.assert_allclose(state.pose, urdf, atol=1e-12)
    # A nominal-only FK would silently lose these physical joint-origin changes.
    nominal = RobotKinematics(planner.model, nominal=True)
    assert np.linalg.norm(nominal.pose(rail, q) - calls[0]) > 1e-5


def test_transfer_checks_departure_traverse_and_reentry_and_propagates_rejection(small_contour):
    cfg, frames = small_contour
    contour, arc = prepare_contour(frames, closed=True)
    settings = validate_settings(dict(min_length_mm=0., gamma_step_deg=180., retract_mm=5.))
    phases = []
    block_traverse = False

    def check(start, end, phase):
        phases.append(phase)
        if block_traverse and phase == 'transfer':
            return '转移期间断光'

    planner = _Planner(cfg, contour, arc, settings, lambda model:check, None, None)
    planner.coarse()
    assert planner.transition(1, 0, 2)
    states = planner.transfers[1, 0, 2]
    assert len(states) >= 6 and "lead" in phases and phases.count('transfer') >= 2
    labels = [state.record()["phase"] for state in states]
    assert labels[0] == "lead_out" and labels[-1] == "lead_in"
    assert labels.count("transfer") >= 2
    assert labels == sorted(labels, key=("lead_out","retract","transfer","approach","lead_in").index)
    assert states[0].rail == cfg['stations_m'][0] and states[-1].rail == cfg['stations_m'][1]
    np.testing.assert_allclose(states[-1].arm, planner.endpoint(2,1).arm)
    np.testing.assert_allclose(states[-1].sts, planner.endpoint(2,1).sts)
    block_traverse = True
    assert not planner.transition(1, 2, 0)
    assert planner.transfers[1, 2, 0] is None
    reason = planner.failure_examples["转移", "转移期间断光"]
    assert reason["phase"] in ("空移", "抬刀端空移位置") and reason["point_index"] == planner.indices[1]
    assert (reason["station_name"], reason["to_station_name"]) == ("右站", "左站")
    cancel = threading.Event()
    cancel.set()
    planner.cancel_event = cancel
    with pytest.raises(RuntimeError, match="取消"):
        planner.coarse()


def test_plan_switches_on_straights_and_reuses_the_station_on_a_wrapped_arc(small_contour):
    cfg, example = small_contour
    # Lap starts halfway through the left arc, then follows two horizontal
    # straight edges linked by the right arc. An artificial checker forces
    # rail 0 on the left and rail 1 on the right, with a central overlap.
    coords = np.array([[-6,0],[-4,-2],[-2,-2],[0,-2],[2,-2],[4,-2],[6,0],
                       [4,2],[2,2],[0,2],[-2,2],[-4,2],[-6,0]], dtype=float) * .001
    source = np.column_stack((coords, np.zeros(len(coords))))
    path = dict(points_m=source, source_boundary="face", mesh_sha256="test")
    edges = [dict(id=i, kind=k, points_m=source[ix]) for i,k,ix in (
        ("a","circle",[11,0,1]), ("b","line",[1,5]),
        ("c","circle",[5,6,7]), ("d","line",[7,11]))]
    topo = dict(source=dict(mesh_sha256="test"), edges=edges,
                faces=[dict(id="face",outer_wire=dict(edge_ids=list("abcd")))])
    seams = classify_contour(path, topo)
    frames = np.broadcast_to(example[0], (len(source),4,4)).copy()
    frames[:, :3, 3] += source @ example[0, :3, :3].T

    def safety(model):
        rail_index = model.urdf.actuated_joint_names.index(cfg["rail_joint"])
        def check(start, end, phase):
            if phase == "cut":
                x = (model.tcp_transform[:3,3] - example[0,:3,3]) @ example[0,:3,0]
                at_left = np.isclose(model.urdf.cfg[rail_index], cfg["stations_m"][0])
                if (at_left and x > .003) or (not at_left and x < -.003):
                    return "测试站位工作区"
        return check

    result = plan_multistation(cfg, frames, closed=True, seams=seams, safety_factory=safety,
                               settings=dict(min_length_mm=1., boundary_count=9, max_interruptions=2,
                                             gamma_step_deg=180., sample_mm=5., retract_mm=5.))
    assert result["success"], result["message"]
    assert result["mandatory_transfers"] == 3
    assert result["extra_interruptions"] <= 2
    arc_segments = [s for s in result["segments"] if s["kind"] == "circle"]
    assert len(arc_segments) == 2
    assert {s["station_index"] for s in arc_segments} == {0,1}
    assert [s for s in arc_segments if (s["start_index"],s["end_index"]) == (11,1)]
    for transfer in result["transfers"]:
        assert {s["phase"] for s in transfer["samples"]} == {"lead_out","retract","transfer","approach","lead_in"}
        if transfer["mandatory"]:
            assert transfer["boundary_index"] in (1,5,7,11)
        else:
            assert transfer["boundary_index"] in (2,3,4,8,9,10)


@pytest.mark.parametrize("forbidden", ["lead", "transfer"])
def test_first_arrival_and_final_departure_are_mandatory_even_without_station_changes(small_contour, forbidden):
    cfg, frames = small_contour
    result = plan_multistation(cfg, frames, closed=True,
                               safety_factory=lambda m: lambda a,b,p: "测试遮挡" if p == forbidden else None,
                               settings=dict(min_length_mm=1., max_interruptions=0, gamma_step_deg=180.))
    assert not result["success"]
    assert result["entry"] is None and result["exit"] is None
    assert any(example["phase"].startswith("首段") for example in result["diagnostics"]["failure_examples"])
