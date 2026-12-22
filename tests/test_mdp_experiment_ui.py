import csv
import json
import threading
from io import StringIO
from unittest.mock import Mock
from xml.etree import ElementTree

from skin_tracker import mdp_experiment_ui as ui, mdp_experiments
from skin_tracker.multistation_contour import ContourPolicy
from tests.test_multistation_ui import default_panel


def _panel(planner, monkeypatch):
    sim = planner.sim
    sim.multistation = planner
    policy = ContourPolicy(4, (), False, source="cad", line_count=1, operations=((0, "line"),))
    monkeypatch.setattr(ui, "classify_contour", lambda *_: policy)
    monkeypatch.setattr(planner, "_safety_snapshot", Mock(return_value=lambda model: lambda *_: None))
    return ui.MDPExperimentPanel(sim)


def _drain(panel):
    while not panel.sim.events.empty():
        panel.dispatch(*panel.sim.events.get_nowait())


def test_inputs_are_revalidated_independently_of_main_solver(default_panel, monkeypatch):
    sim = default_panel.sim
    sim.multistation = default_panel
    panel = ui.MDPExperimentPanel(sim)
    assert panel.start.disabled and ui.NEEDS_LINES in panel.preview.content
    panel = _panel(default_panel, monkeypatch)
    saved_solver = default_panel.solver_ui.value
    assert not panel.start.disabled and len(panel.path.options) == 1
    panel.parameter.value = ui.SWEEP_PARAMETERS["candidate_station_count"]
    panel.values.value, panel.station_counts.value = "1,2", "1,2"
    panel.dispatch("mdptest:inputs")
    assert not panel.start.disabled and "4 组" in panel.preview.content
    assert "候选站位 2 个" in panel.preview.content and "S1 (800 mm)" in panel.baseline.content
    panel.values.value = "-1"
    panel.dispatch("mdptest:start")
    assert panel.worker is None and panel.start.disabled
    panel.values.value = ""
    panel.parameter.value = ui.SWEEP_PARAMETERS["mdg_graph_mode"]
    panel.dispatch("mdptest:inputs")
    assert not panel.start.disabled and "sparse" in panel.preview.content
    sim.geometry.state["paths"] = []
    panel.update(force=True)
    assert panel.start.disabled and ui.NEEDS_PATH in panel.preview.content
    assert default_panel.solver_ui.value == saved_solver


def test_worker_snapshots_display_and_downloads(default_panel, monkeypatch):
    panel = _panel(default_panel, monkeypatch)
    gui_thread = threading.get_ident()
    solver_calls = []
    def solve(cfg, frames, *, settings, **kwargs):
        assert threading.get_ident() != gui_thread and kwargs["closed"] and kwargs["seams"].line_count
        assert settings["gamma_step_deg"] == 15 and settings["mdg_exact_station_count"] == 1
        assert frames[0, 0, 3] == 1.
        cfg["initial_arm_deg"][0] = 100.
        solver_calls.append(True)
        segment = dict(line_number=1, station_index=0, station_name="S1", rail_m=.8, start_index=0, end_index=1,
                       source_indices=[0, 1], gamma_sequence_deg=[0., 15.], length_mm=200.,
                       mean_stiffness_n_mm=860., error_mm=.004, posture_minima={})
        timing = dict(total_s=5., cutting_s=2., lead_s=2., rail_s=1., cutting_mm=200., lead_mm=10., rail_mm=5.)
        return dict(success=True, witness_pool={"segments": [segment]}, message="可行", transitions_checked=False,
                    pareto_plans=[dict(segment_ids=[0], timing=timing, mean_stiffness_n_mm=860.,
                                       worst_error_mm=.004, extra_interruptions=0)], straight_length_mm=200.,
                    lines=[], diagnostics={"mdg": {"candidate_nodes": 14, "dp_s": .005}})
    monkeypatch.setattr(mdp_experiments, "plan_line_assignment", solve)
    default_panel.fields["gamma_step_deg"].value = 15
    panel.station_counts.value = "1,3"
    panel.dispatch("mdptest:start")
    assert panel.start.disabled and panel.path.disabled
    panel.worker.join(3.)
    assert not panel.worker.is_alive()
    _drain(panel)
    assert solver_calls and panel.job is None and panel.progress.value == 100.
    assert [r["status"] for r in panel.report["runs"]] == ["success", "infeasible"]
    assert "完成 2/2" in panel.status.content and "1 组有可行解" in panel.status.content
    assert "动态规划" in panel.table.content and '<svg ' in panel.chart.content and not panel.enlarge.disabled
    assert not default_panel.result and panel.sim.arm[0] == 0
    assert all(not h.disabled for h in panel.downloads.values())
    client = Mock()
    for fmt in ("svg", "csv", "json"):
        panel.dispatch("mdptest:" + fmt, client)
        name, data = client.send_file_download.call_args.args
        assert name.endswith("." + fmt)
        if fmt == "svg":
            assert ElementTree.fromstring(data).tag.endswith("svg")
        elif fmt == "csv":
            assert len(list(csv.DictReader(StringIO(data.decode("utf-8-sig"))))) == 2
        else:
            report = json.loads(data)
            assert report["metadata"]["path_id"] == "p1" and len(report["metadata"]["world_frames_sha256"]) == 64
            assert report["runs"][0]["front"][0]["used_stations"] == ["S1"]


def test_cancel_keeps_partial_cases_and_late_events_do_not_reopen_panel(default_panel, monkeypatch):
    panel = _panel(default_panel, monkeypatch)
    working = threading.Event()
    def solve(*_, cancel_event, **kwargs):
        working.set()
        assert cancel_event.wait(timeout=3.)
        raise RuntimeError("已取消")
    monkeypatch.setattr(mdp_experiments, "plan_line_assignment", solve)
    panel.station_counts.value = "3,1,0"
    panel.dispatch("mdptest:start")
    token = panel.job
    assert working.wait(timeout=3.)
    _drain(panel)
    assert panel.report["runs"][0]["status"] == "infeasible" and not panel.downloads["csv"].disabled
    panel.dispatch("mdptest:cancel")
    panel.worker.join(3.)
    _drain(panel)
    assert panel.report["cancelled"] and len(panel.report["runs"]) == 2
    assert "已取消" in panel.status.content and "完成 1/3" in panel.status.content
    assert not panel.start.disabled and panel.downloads["svg"].disabled
    panel.close()
    panel.dispatch("mdptest:progress", (token, 1., "过期结果"))
    assert "过期结果" not in panel.status.content


def test_paper_experiment_uses_full_open_pose_path_without_cad_filter(default_panel, monkeypatch):
    panel = _panel(default_panel, monkeypatch)
    panel.parameter.value = ui.SWEEP_PARAMETERS["assignment_max_interruptions"]
    panel.values.value = "0"
    panel.mode_ui.value = next(label for label, key in ui.MODES.items() if key == "mdg_paper")
    panel.dispatch("mdptest:inputs")
    assert not panel.start.disabled and len(panel.path.options) == 2
    assert panel.values.value == "" and panel.parameter.value == ui.SWEEP_PARAMETERS["gamma_step_deg"]
    assert ui.SWEEP_PARAMETERS["assignment_max_interruptions"] not in panel.parameter.options
    assert "轮廓法向刚度" in panel.baseline.content and "J1–J6" in panel.baseline.content
    panel.path.value = next(label for label in panel.path.options if label.endswith("open"))
    panel.parameter.value = ui.PAPER_SWEEP_PARAMETERS["mdg_switch_overhead_s"]
    panel.values.value = "0,2.5"
    panel.station_counts.value = "2"
    calls = []
    def solve(config, frames, *, settings, closed, seams, **_):
        calls.append((settings["solver_mode"], settings["mdg_switch_overhead_s"], closed, seams))
        return dict(success=False, message="无解", diagnostics={}, transitions_checked=False, lines=[],
                    path_length_mm=400., contour_normals_world=[[0, 1, 0]]*len(frames))
    monkeypatch.setattr(mdp_experiments, "plan_line_assignment", solve)
    panel.dispatch("mdptest:start")
    panel.worker.join(3.)
    _drain(panel)
    assert calls == [("mdg_paper", 0., False, None), ("mdg_paper", 2.5, False, None)]
    assert panel.report["metadata"]["path_id"] == "open"
    assert all(run["status"] == "infeasible" and run["max_cut_segments"] == 3 for run in panel.report["runs"])
    panel.mode_ui.value = next(label for label, key in ui.MODES.items() if key == "mdg")
    panel.dispatch("mdptest:inputs")
    assert len(panel.path.options) == 1 and panel._contour.line_count == 1


def test_paper_step_sweep_freezes_current_range_and_reports_counts_per_run(default_panel, monkeypatch):
    fields = default_panel.fields
    fields["gamma_start_deg"].value = 330.
    fields["gamma_end_deg"].value = 30.
    fields["gamma_step_deg"].value = 15.
    panel = _panel(default_panel, monkeypatch)
    assert "冗余角范围 330° → 30°" in panel.preview.content
    panel.mode_ui.value = next(label for label, key in ui.MODES.items() if key == "mdg_paper")
    panel.values.value = "30,15"
    panel.dispatch("mdptest:inputs")
    assert "冗余角范围 330° → 30° · 角度数 5" in panel.baseline.content
    assert "冗余角步长 15°" in panel.baseline.content
    assert "角度数" not in panel.preview.content and "2 组" in panel.preview.content
    seen = []

    def solve(cfg, frames, *, settings, **_):
        seen.append((settings["gamma_start_deg"], settings["gamma_end_deg"], settings["gamma_step_deg"]))
        return dict(success=False, message="无解", diagnostics={}, transitions_checked=False, lines=[],
                    path_length_mm=400., contour_normals_world=[[0, 1, 0]]*len(frames))

    monkeypatch.setattr(mdp_experiments, "plan_line_assignment", solve)
    panel.dispatch("mdptest:start")
    fields["gamma_start_deg"].value = fields["gamma_end_deg"].value = -20.
    panel.worker.join(3.)
    _drain(panel)
    assert seen == [(330., 30., 30.), (330., 30., 15.)]
    assert "固定冗余角 -20°" in panel.preview.content
    assert "角度数 3" in panel.table.content and "角度数 5" in panel.table.content
    assert panel.report["metadata"]["initial_settings"]["gamma_start_deg"] == 330.
    rows = list(csv.DictReader(StringIO(ui.export_csv(panel.report).decode("utf-8-sig"))))
    assert [row["gamma_sample_count"] for row in rows] == ["3", "5"]
    fields["gamma_start_deg"].value = 355.
    panel.dispatch("mdptest:inputs")
    assert panel.start.disabled and "360°" in panel.preview.content


def test_paper_experiment_sweeps_workers_and_shows_actual_counts(default_panel, monkeypatch):
    default_panel.fields["mdg_workers"].value = 4
    panel = _panel(default_panel, monkeypatch)
    label = ui.PAPER_SWEEP_PARAMETERS["mdg_workers"]
    assert label not in panel.parameter.options
    panel.mode_ui.value = next(label for label, key in ui.MODES.items() if key == "mdg_paper")
    panel.dispatch("mdptest:inputs")
    assert "构图进程数 4" in panel.baseline.content and "跳过光路遮挡" in panel.baseline.content
    panel.parameter.value = label
    panel.values.value = "1,8"
    panel.dispatch("mdptest:inputs")
    assert "1 串行" in panel.preview.content and "2 组" in panel.preview.content

    def solve(cfg, frames, *, settings, **_):
        request = settings["mdg_workers"]
        stats = dict(worker_request=request, worker_count=min(request, 4), occlusion_checked=False,
                     verification_s=1., verification_worker_s=float(min(request, 4)))
        return dict(success=False, message="无解", diagnostics=dict(mdg=stats), transitions_checked=False,
                    lines=[], path_length_mm=400., contour_normals_world=[[0, 1, 0]]*len(frames))

    monkeypatch.setattr(mdp_experiments, "plan_line_assignment", solve)
    panel.dispatch("mdptest:start")
    panel.worker.join(3.)
    _drain(panel)
    assert "串行构图" in panel.table.content and "4 进程并行构图（请求 8）" in panel.table.content
    assert "未检查光路遮挡" in panel.table.content and "构型检测（折算）" in panel.table.content
    rows = list(csv.DictReader(StringIO(ui.export_csv(panel.report).decode("utf-8-sig"))))
    assert [(r["worker_request"], r["worker_count"]) for r in rows] == [("1", "1"), ("8", "4")]
    assert rows[1]["verification_worker_s"] == "4.0" and rows[1]["occlusion_checked"] == "False"
    assert default_panel.fields["mdg_workers"].value == 4
