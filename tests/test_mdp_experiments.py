import csv
from io import StringIO
import json
from threading import Event

import numpy as np
import pytest

from skin_tracker import mdp_experiments as experiments
from skin_tracker.config import ROOT, load_config
from skin_tracker.model import WorkcellModel
from skin_tracker.multistation_contour import ContourPolicy
from skin_tracker.multistation_graph import rotate_local_z
from skin_tracker.trajectory import RobotKinematics


STATIONS = dict(stations_m=[0., .4, 1.4, 2.9, 3.5, 4.], station_names=list("ABCDEF"))


@pytest.mark.parametrize("solver", ["mdg", "mdg_paper"])
def test_step_sweep_preserves_wrapped_bounds_and_does_not_add_an_axis(solver):
    saved = dict(gamma_start_deg=330., gamma_end_deg=30.)
    cfg = dict(STATIONS, multistation_planning=saved)
    settings = dict(solver_mode=solver)
    cases = experiments.prepare_cases(cfg, settings, "gamma_step_deg", "30,15", "1,2")
    assert [(case["settings"]["gamma_step_deg"], case["exact_station_count"]) for case in cases] == [
        (30., 1), (30., 2), (15., 1), (15., 2)]
    for case in cases:
        assert saved.items() <= case["settings"].items()
        if solver == "mdg_paper":
            assert experiments.roll_fields(case["settings"])["gamma_sample_count"] == (3 if case["value"] == 30 else 5)
    fixed, = experiments.prepare_cases(cfg, dict(settings, gamma_start_deg=30.))
    assert fixed["settings"]["gamma_start_deg"] == fixed["settings"]["gamma_end_deg"] == 30.
    for key in saved:
        with pytest.raises(ValueError, match="未支持"):
            experiments.prepare_cases(cfg, settings, key)


def test_cross_product_and_station_subset_preserve_original_indices_and_settings():
    baseline = dict(solver_mode="minimax", station_mode="continuous", lead_in_mm=12.)
    cases = experiments.prepare_cases(STATIONS, baseline, "candidate_station_count", "1，3、3", "2 0;2")
    assert [(c["value"], c["exact_station_count"]) for c in cases] == [(1, 2), (1, 0), (3, 2), (3, 0)]
    assert [s["name"] for s in cases[0]["candidate_stations"]] == ["C"]
    assert [s["source_index"] for s in cases[2]["candidate_stations"]] == [0, 3, 5]
    assert [c["settings"]["mdg_exact_station_count"] for c in cases] == [2, 0, 2, 0]
    assert all(c["settings"]["station_mode"] == "preset" and c["settings"]["lead_in_mm"] == 0. for c in cases)
    assert baseline == dict(solver_mode="minimax", station_mode="continuous", lead_in_mm=12.)
    empty, = experiments.prepare_cases(STATIONS, {"gamma_step_deg": 90.})
    assert empty["value"] == 90. and empty["exact_station_count"] == 0


@pytest.mark.parametrize(("key", "values", "counts"), [
    ("feed_mm_s", "30,nan", "0"), ("candidate_station_count", "1,7", "0"),
    ("assignment_max_interruptions", "1,1.5", "0"), ("gamma_step_deg", "1", "2,-1"),
    ("mdg_graph_mode", "sparse,new", "0"), ("unknown", "", ""), ("sample_mm", "2", "0"),
])
def test_invalid_input_is_rejected_before_first_solver_call(monkeypatch, key, values, counts):
    monkeypatch.setattr(experiments, "plan_line_assignment", lambda *_a, **_kw: pytest.fail("solver started"))
    with pytest.raises(ValueError):
        experiments.run_experiments(STATIONS, [], settings={}, safety_factory=lambda _: None,
                                    sweep_parameter=key, sweep_values=values, station_counts=counts)


def test_cancel_preserves_earlier_results_and_infeasible_rows(monkeypatch):
    stop = Event()
    def solve(config, frames, *, settings, **_):
        # A mutable solver must not leak settings or its temporary station table into another case.
        assert config["station_names"] == ["A", "F"]
        config["station_names"].clear()
        assert settings["force_n"][0] == 50.
        settings["force_n"][0] = -1
        if settings["mdg_exact_station_count"] == 0:
            raise ValueError("test error")
        stop.set()
        raise RuntimeError("test cancellation")

    monkeypatch.setattr(experiments, "plan_line_assignment", solve)
    completed = []
    report = experiments.run_experiments(STATIONS, [], settings={}, safety_factory=lambda _: None,
                                         sweep_parameter="candidate_station_count", sweep_values="2",
                                         station_counts="3,0,1,2", cancel_event=stop, on_case=completed.append)
    assert completed == report["runs"]
    assert report["cancelled"] and report["total_cases"] == 4
    assert [r["status"] for r in completed] == ["infeasible", "error", "cancelled"]
    assert all(r["elapsed_s"] >= 0 and r["settings"]["force_n"][0] == 50. for r in completed)
    rows = list(csv.DictReader(StringIO(experiments.export_csv(report).decode("utf-8-sig"))))
    assert [r["status"] for r in rows] == ["infeasible", "error", "cancelled"]
    assert all(r["solution_index"] == "" and r["time_s"] == "" for r in rows)
    assert all(r["batch_total_cases"] == "4" and r["batch_cancelled"] == "True" for r in rows)


def test_station_upper_bound_uses_actual_cad_operations_and_each_case_split_budget(monkeypatch):
    calls = []
    def no_front(config, frames, *, settings, **_):
        calls.append((settings["assignment_max_interruptions"], settings["mdg_exact_station_count"]))
        return dict(success=False, message="采样图无解", diagnostics={}, transitions_checked=False,
                    lines=[], straight_length_mm=100.)

    monkeypatch.setattr(experiments, "plan_line_assignment", no_front)
    seams = ContourPolicy(12, (), False, source="cad",
                          operations=((1, "line"), (4, "circle"), (6, "line"), (9, "circle")))
    report = experiments.run_experiments(STATIONS, [], settings={}, safety_factory=lambda _: None,
                                         seams=seams, sweep_parameter="assignment_max_interruptions",
                                         sweep_values="0 1", station_counts="3 2")
    assert calls == [(0, 2), (1, 3), (1, 2)]
    assert [r["precheck_reason"] for r in report["runs"]] == ["cut_segment_limit", None, None, None]
    first, *_ = csv.DictReader(StringIO(experiments.export_csv(report).decode("utf-8-sig")))
    assert first["line_count"] == "2" and first["max_cut_segments"] == "2"
    assert first["status"] == "infeasible" and first["precheck_reason"] == "cut_segment_limit"
    assert first["time_s"] == "" and first["used_station_indices"] == ""


def test_real_mdg_front_statistics_and_csv_match_witnesses():
    config = load_config(ROOT / "configs/kl4000_scene.json")
    rail = config["initial_rail_m"]
    config.update(stations_m=[rail-.05, rail, rail+.05], station_names=["左站", "单站", "右站"])
    kin = RobotKinematics(WorkcellModel(config), nominal=False)
    frame = kin.pose(rail, config["initial_arm_deg"])
    frames = np.tile(frame, (6, 1, 1))
    for i in range(5):
        frames[i] = rotate_local_z(frame, -45.*i)
        frames[i, :3, 3] += .005*i*frame[:3, 0]
    frames[-1, :3, 3] += .01*frame[:3, 1]
    policy = ContourPolicy(7, ((1, 3),), False, source="cad", line_count=1, operations=((0, "line"), (4, "other")))
    report = experiments.run_experiments(
        config, frames, settings=dict(gamma_step_deg=45, sample_mm=5),
        safety_factory=lambda _: lambda *_: None, seams=policy,
        sweep_parameter="candidate_station_count", sweep_values="1", station_counts="1,2")
    ok, impossible = report["runs"]
    assert ok["status"] == "success", ok["message"]
    assert impossible["status"] == "infeasible"
    assert ok["diagnostics"]["mdg"]["verified_cut_edges"] > 0 and not ok["transitions_checked"]
    for sol in ok["front"]:
        assert sol["used_stations"] == ["单站"] and sol["used_station_count"] == 1
        cut, = sol["segments"]
        assert cut["station_index"] == 0 and cut["source_station_index"] == 1
        assert sol["used_station_indices"] == [1]
        assert cut["source_indices"] == list(range(5))
        assert len(cut["gamma_sequence_deg"]) == len(cut["source_indices"])
        assert sol["time_s"] == pytest.approx((20. + 60.) / 30.)
        assert sol["mean_stiffness_n_mm"] == pytest.approx(cut["mean_stiffness_n_mm"])
    json.dumps(report, allow_nan=False)
    report["metadata"] = dict(path_id="cad-boundary-01", path_name="蒙皮直线")
    rows = list(csv.DictReader(StringIO(experiments.export_csv(report).decode("utf-8-sig"))))
    assert len(rows) == len(ok["front"]) + 1
    assert all(row["path_id"] == "cad-boundary-01" and row["path_name"] == "蒙皮直线" for row in rows)
    assert json.loads(rows[0]["used_station_indices"]) == [1]
    assert float(rows[0]["elapsed_s"]) == ok["elapsed_s"]
    assert float(rows[0]["time_s"]) == ok["front"][0]["timing"]["total_s"]
    assert float(rows[0]["time_s"]) == pytest.approx(sum(float(rows[0][key]) for key in ("cutting_s", "lead_s", "rail_s")))
    assert rows[-1]["precheck_reason"] == "candidate_station_limit" and rows[-1]["time_s"] == ""
    assert rows[0]["verified_cut_edges"] == str(ok["diagnostics"]["mdg"]["verified_cut_edges"])
    assert json.loads(rows[0]["segments_json"]) == ok["front"][0]["segments"]


def test_paper_sweeps_keep_joint_limits_and_reject_legacy_parameters():
    settings = dict(solver_mode="mdg_paper", mdg_joint_speeds_deg_s=[5, 10, 20, 30, 40, 50])
    cases = experiments.prepare_cases(STATIONS, settings, "mdg_switch_overhead_s", "0,2.5", "1,2")
    assert [case["settings"]["mdg_switch_overhead_s"] for case in cases] == [0., 0., 2.5, 2.5]
    assert all(case["settings"]["mdg_joint_speeds_deg_s"] == settings["mdg_joint_speeds_deg_s"]
               for case in cases)
    for name in ("sample_mm", "boundary_count", "assignment_max_interruptions", "sequence_max_joint_step_deg"):
        with pytest.raises(ValueError, match="未支持"):
            experiments.prepare_cases(STATIONS, settings, name)


def test_paper_worker_sweep_requires_integers_and_keeps_zero_auto():
    settings = dict(solver_mode="mdg_paper")
    cases = experiments.prepare_cases(STATIONS, settings, "mdg_workers", "0,1,2,8,16", "2")
    assert [case["settings"]["mdg_workers"] for case in cases] == [0, 1, 2, 8, 16]
    for invalid in ("2.5", "-1", "17"):
        with pytest.raises(ValueError):
            experiments.prepare_cases(STATIONS, settings, "mdg_workers", invalid)
    with pytest.raises(ValueError, match="未支持"):
        experiments.prepare_cases(STATIONS, dict(solver_mode="mdg"), "mdg_workers", "2")


@pytest.mark.parametrize("repeat_first", [True, False])
def test_paper_station_upper_bound_counts_the_closing_interval_once(monkeypatch, repeat_first):
    frames = np.tile(np.eye(4), (4 if repeat_first else 3, 1, 1))
    frames[1, 0, 3] = frames[2, 1, 3] = .01
    def solve(config, poses, **kw):
        assert kw["closed"] and kw["settings"]["mdg_exact_station_count"] == 3
        return dict(success=False, message="无可行解", diagnostics={}, transitions_checked=False,
                    lines=[], path_length_mm=34.14, contour_normals_world=[[0, 1, 0]]*4)
    monkeypatch.setattr(experiments, "plan_line_assignment", solve)
    report = experiments.run_experiments(STATIONS, frames, settings=dict(solver_mode="mdg_paper"),
                                         closed=True, station_counts="3,4", safety_factory=lambda _: None)
    eligible, excluded = report["runs"]
    assert eligible["status"] == "infeasible" and eligible["precheck_reason"] is None
    assert excluded["max_cut_segments"] == 3 and excluded["precheck_reason"] == "cut_segment_limit"


@pytest.mark.parametrize("end, count", [(360., 4), (0., 1)])
def test_paper_witnesses_reach_csv_and_plot(end, count):
    from skin_tracker.mdp_plot import pareto_svg

    config = load_config(ROOT / "configs/kl4000_scene.json")
    rail = config["initial_rail_m"]
    config.update(stations_m=[rail], station_names=["试验站"],
                  multistation_planning=dict(gamma_start_deg=0., gamma_end_deg=end))
    kin = RobotKinematics(WorkcellModel(config), nominal=False)
    tcp = kin.pose(rail, config["initial_arm_deg"])
    frames = np.tile(tcp, (3, 1, 1))
    frames[1, :3, 3] += .005 * tcp[:3, 0]
    frames[2, :3, 3] += .015 * tcp[:3, 0]
    report = experiments.run_experiments(
        config, frames, settings=dict(solver_mode="mdg_paper", gamma_step_deg=90.), closed=False,
        safety_factory=lambda _: lambda *_: None, station_counts="1")
    run, = report["runs"]
    assert run["status"] == "success", run["message"]
    assert run["diagnostics"]["mdg"]["sampled_angles_deg"] == [i*90. for i in range(count)]
    assert run["max_cut_segments"] == 2 and run["path_length_mm"] == pytest.approx(15.)
    assert len(report["contour_normals_world"]) == 3
    solution, = run["front"]
    paper = solution["paper"]
    assert paper["A"] == [1, 1, 1] and paper["switch_count"] == 0
    assert paper["objective"] == pytest.approx([.5, -solution["mean_stiffness_n_mm"]])
    row, = csv.DictReader(StringIO(experiments.export_csv(report).decode("utf-8-sig")))
    assert row["solver_mode"] == "mdg_paper" and row["closed"] == "False"
    assert (float(row["gamma_start_deg"]), float(row["gamma_end_deg"]),
            float(row["gamma_step_deg"]), int(row["gamma_sample_count"])) == (0., end, 90., count)
    assert row["stiffness_metric"] == "contour_normal" and row["switch_count"] == "0"
    assert row["worker_request"] == "0" and row["worker_count"] == "1"
    assert row["node_validation"] == "eager" and row["collision_checked"] == "True"
    assert row["occlusion_checked"] == "False"
    assert float(row["switch_s"]) == 0. and json.loads(row["paper_json"]) == paper
    assert "轮廓法向刚度" in pareto_svg(report) and "平均载荷刚度" not in pareto_svg(report)
