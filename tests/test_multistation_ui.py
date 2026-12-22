import json
import re
import threading
from queue import SimpleQueue
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest
from numpy.testing import assert_allclose

from skin_tracker import multistation_ui as ui
from skin_tracker.interface_language import _markup, english
from skin_tracker.multistation_time import attach_pareto
from tests.test_geometry_workbench import FakeGui, FakeScene, Handle


class Gui(FakeGui):
    def add_dropdown(self, label, options, initial_value=None):
        return Handle(label, options[0] if initial_value is None else initial_value, options=tuple(options))


@pytest.fixture
def default_panel():
    path = dict(id="p1", name="蒙皮边界", target="skin", closed=True, definition="pose",
                points_m=[[0, 0, 0], [.1, 0, 0], [0, .1, 0], [0, 0, 0]],
                rpy_deg=[[0, 0, 45]] * 4)
    paths = [path, {**path, "id": "open", "closed": False},
             {**path, "id": "xyz", "definition": "position"},
             {**path, "id": "other", "target": "fixture"}]
    world = np.diag([2., 1., 1., 1.])
    world[:3, 3] = [1., -.2, .8]
    gui = Gui()
    sim = NS(config=dict(station_names=["S1", "S2"], stations_m=[.8, 2.]),
             server=NS(gui=gui, scene=FakeScene()), events=SimpleQueue(), skin_ui=Handle(value=True),
             geometry=NS(state=dict(paths=paths)), path_manager=NS(world=lambda p: world),
             model=NS(tcp_spec=dict(parent_link="flange", xyz_m=[.01, 0, -.2]),
                      attachment=None, tracker_device=None),
             rail=.7, arm=np.arange(6.), tracker=np.array([2., 1., 3.]), detection=NS(settings={}),
             watch=lambda h, action: h, button=lambda label, action, **kw: gui.add_button(label, **kw))
    return ui.MultiStationPlanner(sim)


@pytest.fixture
def panel(default_panel):
    default_panel.mode_ui.value = "完整工序规划"
    default_panel.dispatch("multi:settings")
    return default_panel


@pytest.fixture
def linked_panel(default_panel):
    """Use the production path manager and geometry handles with a local, offline scene."""
    from skin_tracker.config import ROOT
    from skin_tracker.geometry_ui import GeometryWorkbench
    from skin_tracker.path_manager import PathManager
    from tests.test_path_manager import Gui as ManagerGui

    p = default_panel
    sim = p.sim
    sim.multistation = p
    sim.execution = Mock(playing=False)
    sim.persist_settings = Mock()
    sim.server.get_clients = lambda: {}
    sim.server.gui = ManagerGui()
    sim.model.tcp_reference_link = "flange"
    tcp, sim.model.tcp_spec = sim.model.tcp_spec, None
    target = dict(world_transform=np.eye(4), source_to_local=np.eye(4), handle=Handle())
    target["world_transform"][0, 3] = 1.5
    sim.scene = NS(geometry_targets=lambda: {"skin": target})
    sim.config["geometry_assets"] = {"skin": str(ROOT / "assets/skin_fixture_configured/skin_topology.json")}
    sim.geometry = g = GeometryWorkbench(sim)
    sim.model.tcp_spec = tcp
    common = dict(name="相同轨迹名", target="skin", closed=False, definition="pose",
                  coordinate_frame="source_cad", spacing_m=.05,
                  mesh_sha256=g.topologies["skin"]["source"]["mesh_sha256"])
    # The first segment of the two paths overlaps. The selected ID determines which is drawn.
    g.state["paths"] = [
        dict(common, id="first", points_m=[[0, 0, 0], [.05, 0, 0]], rpy_deg=[[0, 0, 0]] * 2),
        dict(common, id="second", points_m=[[.05, 0, 0], [0, 0, 0], [0, .02, 0]], rpy_deg=[[0, 0, 90]] * 3),
    ]
    g.sync_paths()
    sim.path_manager = PathManager(sim)
    return p


def test_toolpath_event_replaces_overlap_marker_inspector_and_old_plan_without_motion(linked_panel):
    from skin_tracker.app import Simulator

    p = linked_panel
    sim = p.sim
    g, manager = sim.geometry, sim.path_manager
    arm, rail = sim.arm.copy(), sim.rail
    manager.begin = Mock(side_effect=AssertionError("selection must not start IK or a robot move"))
    p.open_mdg(paper=True)
    assert manager.selected == ("first", 0)
    first, second = p.path_choice.options
    manager.select("first", 1)
    g.select_boundary()
    assert g.boundary_line.visible
    old = Handle()
    p._layer_handles.append(old)
    p.signature = p._signature()
    p.result = dict(success=False)
    p.playback.active = True
    p.path_choice.value = second
    Simulator.dispatch(sim, "multi:path", second)
    assert old.removed and not p._layer_handles and not p.playback.active and p.result is None
    assert g.path_choice.value == second and manager.selected == ("second", 0)
    assert g.preview.value == 0. and manager.point_ui.value == 1
    assert manager.pages["second"] == 0 and "second" in manager.expanded
    assert 'aria-pressed="true"' in manager.tree.content and not manager.active
    assert not g.boundary_line.visible and g.path_line.visible
    assert_allclose(g.path_line.points[:, 1], [[0, 0, 0], [0, .02, 0]])
    assert_allclose(g.path_marker.position, [.05, 0, 0])
    assert_allclose(manager.marker.position, [1.55, 0, 0])
    assert "3 个轨迹点" in g.path_status.content and "70.00 mm" in g.path_status.content
    assert "1550.000" in manager.details.content and "P0001" in manager.label.text
    assert "90.000" in manager.details.content
    sim.execution.invalidate.assert_called_once()
    sim.scene.geometry_targets()["skin"]["source_to_local"][0, 0] = 2.
    g.update()
    assert not g.boundary_line.visible
    p.path_choice.value = first
    Simulator.dispatch(sim, "multi:path", first)
    assert g.path_choice.value == first and manager.selected == ("first", 0)
    assert g.path_line.points.shape == (1, 2, 3) and "2 个轨迹点" in g.path_status.content
    assert_allclose(manager.marker.position, [1.5, 0, 0])
    manager.begin.assert_not_called()
    assert_allclose(sim.arm, arm)
    assert sim.rail == rail


def test_toolpath_menu_adopts_current_point_and_refresh_does_not_steal_selection(linked_panel):
    p = linked_panel
    manager = p.sim.path_manager
    manager.select("second", 2)
    p.open_mdg(paper=True)
    first, second = p.path_choice.options
    assert p.path_choice.value == second and manager.selected == ("second", 2)
    manager.select("first", 1)
    p.dispatch("multi:settings")
    p.dispatch("multi:details")
    p.dispatch("multi:path", first)  # Superseded dropdown event.
    p.update(force=True)
    assert p.path_choice.value == second and manager.selected == ("first", 1)
    p.signature = p._signature()
    p.result = dict(success=False)
    p.open_mdg(paper=True)
    assert p.result is not None and p.path_choice.value == second
    assert manager.selected == ("second", 0) and p.sim.geometry.path_choice.value == second


def test_toolpath_orientation_commit_selects_edited_path_without_losing_the_point(linked_panel):
    p = linked_panel
    p.open_mdg(paper=True)
    first, second = p.path_choice.options
    manager = p.sim.path_manager
    manager.select("second", 2)
    p.signature = p._signature()
    p.result = dict(success=False)
    manager.replace_orientation(dict(manager.path("second"), rpy_deg=[[0, 0, 35]] * 3), restored=False)
    assert p.path_choice.value == second and p._paths[second] is manager.path("second")
    assert manager.selected == ("second", 2) and "35.000" in manager.details.content
    assert p.result is None and p.signature is None

    # Editing a different trajectory leaves the job running. Editing its inputs invalidates it.
    p.signature = p._signature()
    p.job, p.cancel_event = "running", threading.Event()
    manager.select("first", 1)
    manager.replace_orientation(dict(manager.path("first"), rpy_deg=[[0, 0, 10]] * 2), restored=False)
    assert p.path_choice.value == second and p.job == "running" and not p.cancel_event.is_set()
    assert p._paths[first] is manager.path("first")
    manager.select("second", 2)
    manager.replace_orientation(dict(manager.path("second"), rpy_deg=[[0, 0, 15]] * 3), restored=False)
    assert p.job is None and p.cancel_event.is_set() and manager.selected == ("second", 2)


def test_assignment_is_default_and_requires_verified_cad_straights(default_panel, monkeypatch):
    p = default_panel
    assert p.assigning and p.start.disabled
    assert p.station_mode_ui.value == "预设站位" and not p.fields["continuous_station_count"].visible
    assert p.lead_folder.visible and not p.fields["max_interruptions"].visible
    assert p.fields["assignment_max_interruptions"].value == 0
    assert p.status.content == ui.NEEDS_LINES
    assert "无法核实" in p.contour_info.content and "整圈" not in p.contour_info.content
    assert p.segment_choice.visible and p.segment_choice.disabled
    p.dispatch("multi:start")
    assert p.worker is None
    p.mode_ui.value = "完整工序规划"
    p.dispatch("multi:settings")
    assert not p.start.disabled and p.lead_folder.visible and not p.segment_choice.visible
    assert "整圈" in p.contour_info.content
    assert p.fields["max_interruptions"].value == 5
    circle = NS(summary="CAD 圆弧", source="cad", line_count=0, operations=((0, "circle"),), line_ranges=())
    monkeypatch.setattr(ui, "classify_contour", lambda *args: circle)
    p.mode_ui.value = "直线站位分配"
    p.dispatch("multi:settings")
    assert p.start.disabled and p.contour_info.content == "所选 CAD 轮廓没有直线边。"


def test_continuous_station_inputs_persistence_and_invalidation(panel, monkeypatch):
    panel.station_mode_ui.value = "导轨连续选站"
    panel.dispatch("multi:settings")
    assert panel.start.disabled and "有效的导轨行程" in panel.station_info.content
    cap = panel.fields["continuous_station_count"]
    assert cap.visible and cap.value == 5 and (cap.min, cap.max) == (1, 16)
    panel.sim.config["rail_limits_m"] = [-.25, 3.6]
    cap.value = 3
    panel.dispatch("multi:settings")
    assert not panel.start.disabled and "-250 ～ 3600 mm" in panel.station_info.content
    assert panel._settings()["station_mode"] == "continuous"
    assert panel._settings()["continuous_station_count"] == 3
    reopened = ui.MultiStationPlanner(panel.sim)
    assert reopened.continuous and reopened.fields["continuous_station_count"].value == 3
    search = dict(mode="continuous", names=["C1"], positions_m=[.42645], rail_limits_m=[-.25, 3.6],
                  max_stations=3, evaluated_positions=13, pilot_points=6, pilot_ik_calls=52)
    planner = Mock(return_value=dict(success=False, message="未覆盖", station_search=search))
    monkeypatch.setattr(ui, "capture_safety", Mock())
    monkeypatch.setattr(ui, "plan_multistation", planner)
    panel.dispatch("multi:start")
    panel.worker.join(2.)
    while not panel.sim.events.empty():
        panel.dispatch(*panel.sim.events.get_nowait())
    assert planner.call_args.kwargs["settings"]["station_mode"] == "continuous"
    assert "426.45 mm" in panel.station_info.content and "试算 13 个导轨位置" in panel.station_info.content
    assert panel.run_metadata["rail_limits_m"] == [-.25, 3.6] and "stations_m" not in panel.run_metadata
    assert panel.run_metadata["continuous_station_count"] == 3 and panel.run_metadata["station_mode"] == "continuous"
    panel.sim.config["stations_m"] = [.7, 1.8]
    panel.update(force=True)
    assert panel.result is not None
    panel.sim.config["rail_limits_m"][1] = 3.5
    panel.update(force=True)
    assert panel.result is None and "426.45 mm" not in panel.station_info.content
    panel.signature = panel._signature()
    panel.station_mode_ui.value = "预设站位"
    panel.dispatch("multi:settings")
    assert panel.signature is None and not cap.visible and "1800 mm" in panel.station_info.content


def test_assignment_worker_draws_only_allocated_lines_and_previews_selected_segment(default_panel, monkeypatch):
    p = default_panel
    policy = NS(source="cad", summary="CAD 2 条直线", line_ranges=(), line_count=2, operations=((0, "line"), (1, "line")))
    monkeypatch.setattr(ui, "classify_contour", lambda path, topology: policy)
    p.sim.geometry.topologies = {"skin": object()}
    monkeypatch.setattr(ui, "capture_safety", lambda sim: object())
    full = Mock(side_effect=AssertionError("unexpected full planner"))
    monkeypatch.setattr(ui, "plan_multistation", full)
    first = dict(line_number=1, kind="line", station_index=0, station_name="S1", start_index=0, end_index=1,
                 gamma_deg=0., length_mm=100., error_mm=.023, points_world=[[0.,0.,0.],[.1,0.,0.]])
    second = dict(first, line_number=2, station_index=1, station_name="S2", start_index=2, end_index=3)
    result = dict(planning_mode="line_assignment", success=True, message="已分配", segments=[first, second],
                  transfers=[], line_count=2, assigned_length_mm=200., extra_interruptions=0,
                  frontier=[.023], worst_error_mm=.023, transitions_checked=False)
    assign = Mock(return_value=result)
    monkeypatch.setattr(ui, "plan_line_assignment", assign)
    p.dispatch("multi:start")
    p.worker.join(2.)
    while not p.sim.events.empty():
        p.dispatch(*p.sim.events.get_nowait())
    assert p.result is result and len(p._layer_handles) == 2
    assert "已分配 200.0 mm" in p.result_table.content and "换站可行性待验证" in p.status.content
    assert p.run_metadata["planning_mode"] == "line_assignment"
    assert p.segment_choice.options[1].endswith("S2")
    p.segment_choice.value = p.segment_choice.options[1]
    p.playback = Mock(active=False, paused=False, status="已结束", progress=0.)
    p.dispatch("multi:play")
    p.playback.start_segment.assert_called_once_with(result, 1)
    p.playback.start.assert_not_called()
    client = Mock()
    p.dispatch("multi:export", client)
    filename, contents = client.send_file_download.call_args.args
    assert filename == "line_station_assignment.json"
    assert json.loads(contents)["schema"] == "line_station_assignment_v1"
    assert not json.loads(contents)["result"]["transitions_checked"]
    assert assign.call_args.kwargs["settings"]["assignment_max_interruptions"] == 0
    full.assert_not_called()
    p.mode_ui.value = "完整工序规划"
    p.dispatch("multi:settings")
    assert p.result is None and p.export.disabled and p.segment_choice.disabled and not p.segment_choice.visible


def test_choices_and_pose_follow_scaled_skin(panel):
    assert list(panel.path_choice.options) == ["蒙皮边界 · p1"]
    assert "800 mm" in panel.station_info.content and "2000 mm" in panel.station_info.content
    path = panel.sim.geometry.state["paths"][0]
    world = panel.sim.path_manager.world(path)
    frames = ui.world_frames(path, world)
    assert_allclose(frames[1, :3, 3], [1.2, -.2, .8])
    assert_allclose(frames[0, :3, 0], np.array([2., 1., 0.]) / np.sqrt(5))
    assert_allclose(frames[0, :3, 2], [0., 0., 1.])
    assert_allclose(frames[-1], frames[0])
    for invalid in panel.sim.geometry.state["paths"][1:]:
        with pytest.raises(ValueError):
            ui.world_frames(invalid, world)
    panel.sim.geometry.state["paths"].remove(path)
    panel.update(force=True)
    assert panel.start.disabled and panel.status.content == ui.NEEDS_PATH
    panel.sim.geometry.state["paths"].append(path)
    panel.update(force=True)
    assert not panel.start.disabled and panel.status.content != ui.NEEDS_PATH


def test_detached_planning_preview_and_invalidation(panel, monkeypatch):
    owner = threading.get_ident()
    safety = object()
    capture = Mock(return_value=safety)
    monkeypatch.setattr(ui, "capture_safety", capture)

    def plan(cfg, frames, *, closed, settings, safety_factory, seams, cancel_event, progress):
        assert closed and safety_factory is safety and not cancel_event.is_set()
        assert seams.source == "unknown" and not seams.line_ranges
        assert owner != threading.get_ident()
        cfg["tool_tcp"]["xyz_m"][0] = 123
        cfg["initial_arm_deg"][0] = 100
        assert settings["min_length_mm"] == 120.
        progress(.75, "已采样")
        points = frames[:, :3, 3].tolist()
        seg = dict(station_index=0, station_name="<S1>", start_index=0, end_index=3,
                   gamma_deg=90., length_mm=300., error_mm=.03, points_world=points)
        return dict(success=True, message="已覆盖完整闭合轮廓", segments=[seg], transfers=[],
                    frontier=[.03], worst_error_mm=.03)

    monkeypatch.setattr(ui, "plan_multistation", plan)
    panel.fields["min_length_mm"].value = 120.
    panel.dispatch("multi:settings")
    panel.dispatch("multi:start")
    assert panel.active
    capture.assert_called_once_with(panel.sim)
    panel.worker.join(timeout=2.)
    assert not panel.worker.is_alive()
    while not panel.sim.events.empty():
        panel.dispatch(*panel.sim.events.get_nowait())
    assert panel.progress.value == 100. and not panel.active and not panel.start.disabled
    assert "最坏预测横向变形 0.0300" in panel.result_table.content
    assert "&lt;S1&gt;" in panel.result_table.content
    assert panel.sim.arm[0] == 0 and panel.sim.model.tcp_spec["xyz_m"][0] == .01
    layer, = panel._layer_handles
    panel.preview.value = False
    panel.dispatch("multi:preview")
    assert not layer.visible
    client = Mock()
    panel.dispatch("multi:export", client)
    filename, contents = client.send_file_download.call_args.args
    assert filename.endswith(".json")
    report = json.loads(contents)
    assert report["inputs"]["tool_tcp"]["xyz_m"][0] == .01
    assert report["inputs"]["path_id"] == "p1" and report["result"]["worst_error_mm"] == .03
    panel.sim.config["stations_m"][1] = 2.1
    panel.update(force=True)
    assert panel.result is None and panel.export.disabled and layer.removed
    assert "2100 mm" in panel.station_info.content


def test_cancel_and_reject_stale_worker_message(panel, monkeypatch):
    started = threading.Event()
    def plan(cfg, frames, *, cancel_event, **kw):
        started.set()
        assert cancel_event.wait(2.)
        return dict(success=True)
    monkeypatch.setattr(ui, "plan_multistation", plan)
    monkeypatch.setattr(ui, "capture_safety", lambda sim: None)
    panel.dispatch("multi:start")
    assert started.wait(2.)
    old_job = panel.job
    panel.dispatch("multi:cancel")
    panel.worker.join(2.)
    panel.dispatch("multi:done", (old_job, {"success": True}))
    assert panel.result is None and not panel.active and panel.progress.value == 0.
    assert panel.export.disabled and "已取消" in panel.status.content


def test_lead_settings_previews_and_report(panel):
    panel.fields["lead_in_mm"].value = 12.
    panel.fields["lead_out_mm"].value = 16.
    panel.dispatch("multi:settings")
    assert panel.sim.config["multistation_planning"]["lead_in_mm"] == 12.
    assert panel.sim.config["multistation_planning"]["lead_out_mm"] == 16.
    points = [[0, 0, .03], [0, 0, 0], [.012, 0, 0]]
    lead = dict(points_world=points, samples=[dict(phase=p) for p in ("approach", "approach", "lead_in")])
    exit_move = dict(points_world=points[::-1],
                     samples=[dict(phase=p) for p in ("lead_out", "lead_out", "retract")])
    cut = dict(kind="circle", station_index=0, station_name="S1", start_index=0, end_index=3,
               gamma_deg=90., length_mm=15., error_mm=.1, points_world=points)
    result = dict(success=True, message="已完成", segments=[cut], entry=lead, exit=exit_move,
                  transfers=[], mandatory_transfers=0, extra_interruptions=0,
                  frontier=[.1], worst_error_mm=.1)
    panel.run_metadata = {"points": 4}
    panel._line = Mock()
    panel._show_result(result)
    assert "圆弧段 1" in panel.result_table.content and "额外中断 0 次" in panel.result_table.content
    assert "已就位并锁光的抬刀位置" in panel.status.content
    assert [args.args[2] for args in panel._line.call_args_list[1:]] == [
        ui.LIFT_COLOR, ui.TANGENT_COLOR, ui.TANGENT_COLOR, ui.LIFT_COLOR]
    client = Mock()
    panel.dispatch("multi:export", client)
    report = json.loads(client.send_file_download.call_args.args[1])
    assert report["schema"] == "multistation_plan_v2" and report["result"]["entry"] == lead


def test_solver_selection_invalidates_front_and_displays_single_result(default_panel):
    panel = default_panel
    panel.signature = panel._signature()
    panel.solver_ui.value = ui.SOLVER_MODES["minimax"]
    panel.dispatch("multi:settings")
    assert panel.sim.config["multistation_planning"]["solver_mode"] == "minimax"
    assert panel.signature is None and not panel.plan_choice.visible
    cut = dict(line_number=1, kind="line", station_index=0, station_name="S1", start_index=0,
               end_index=1, gamma_deg=0., length_mm=100., error_mm=.0123, points_world=[[0.,0.,0.],[.1,0.,0.]])
    panel.run_metadata = {"points": 4}
    panel._show_result(dict(solver_mode="minimax", planning_mode="line_assignment", success=True,
                            segments=[cut], line_count=1, assigned_length_mm=100., extra_interruptions=0,
                            worst_error_mm=.0123, frontier=[.0123], timing={"total_s": 6.}, message="完成"))
    assert not panel.plan_choice.visible and "非支配" not in panel.status.content
    assert "6.00 s（参考）" in panel.result_table.content


def test_requires_tcp_and_valid_retract(panel):
    panel.sim.model.tcp_spec = None
    panel.dispatch("multi:start")
    assert "TCP" in panel.status.content and panel.worker is None
    panel.fields["retract_mm"].value = 0
    panel.dispatch("multi:settings")
    assert "退刀" in panel.status.content and panel.worker is None


def test_coupled_controls_follow_scope_and_persist(default_panel):
    panel = default_panel
    assert not panel.quality_ui.visible and not panel.fields["sequence_max_joint_step_deg"].visible
    panel.solver_ui.value = ui.SOLVER_MODES["coupled"]
    panel.quality_ui.value = ui.COUPLED_QUALITY["stiffness"]
    panel.fields["sequence_max_joint_step_deg"].value = 20.
    panel.dispatch("multi:settings")
    assert panel.quality_ui.visible and panel.fields["sequence_max_joint_speed_deg_s"].visible
    assert panel._settings()["coupled_quality"] == "stiffness"
    opened = ui.MultiStationPlanner(panel.sim)
    assert opened.coupled and opened.fields["sequence_max_joint_step_deg"].value == 20.
    opened.mode_ui.value = "完整工序规划"
    opened.dispatch("multi:settings")
    assert "耦合求解适用于直线" in opened.status.content
    assert ui.SOLVER_MODES["coupled"] not in opened.solver_ui.options and not opened.quality_ui.visible
    assert opened._settings()["solver_mode"] == "pareto"
    opened.mode_ui.value = "直线站位分配"
    opened.dispatch("multi:settings")
    assert ui.SOLVER_MODES["coupled"] in opened.solver_ui.options


def test_mdg_menu_settings_and_selected_switch_export(default_panel):
    from skin_tracker.menu_layout import MenuLayout
    from skin_tracker.compact_layout import MDG_PAGE

    p = default_panel
    p.mode_ui.value = "完整工序规划"
    p.station_mode_ui.value = "导轨连续选站"
    p.fields["lead_in_mm"].value = 21.
    menu = NS(sim=NS(multistation=p), compact=NS(available={MDG_PAGE}, commands={"轨迹": Handle()}),
              settings={}, apply=Mock())
    MenuLayout.dispatch(menu, "menu:command", ("轨迹", MDG_PAGE))
    assert p.mdg and p.assigning and p.start.label == "运行 MDG 求解"
    assert not p.station_mode_ui.visible and not p.fields["lead_in_mm"].visible
    assert p.fields["sequence_max_joint_speed_deg_s"].visible
    settings = p._settings()
    assert settings["coupled_quality"] == "stiffness" and settings["station_mode"] == "preset"
    assert settings["lead_in_mm"] == settings["lead_out_mm"] == 0
    assert p.sim.config["multistation_planning"]["lead_in_mm"] == 21.
    assert menu.settings["compact_page"] == "多站位加工规划"

    cut = dict(line_number=1, station_name="S1", station_index=0, rail_m=.8, start_index=0,
               end_index=1, gamma_deg=10., length_mm=20., error_mm=.01, mean_stiffness_n_mm=1200.,
               source_indices=[0, 1], gamma_sequence_deg=[10., 20.], points_world=[[0, 0, 0], [.02, 0, 0]])
    switched = dict(cut, station_name="S2", station_index=1, rail_m=2., start_index=1, end_index=2,
                    source_indices=[1, 2], gamma_sequence_deg=[70., 80.], points_world=[[.02, 0, 0], [.04, 0, 0]])
    whole = dict(cut, end_index=2, length_mm=40., mean_stiffness_n_mm=900., source_indices=[0, 2])
    stats = dict(layers=3, candidate_nodes=12, candidate_cut_edges=8, switch_layers=1,
                 verified_cut_edges=4, rejected_cut_edges=0, dense_switch_edges=8, sparse_switch_edges=10)
    result = attach_pareto(dict(success=True, solver_mode="mdg", planning_mode="line_assignment", settings=settings,
                                line_count=1, frontier=[], diagnostics={"mdg": stats}),
                           [dict(segments=[whole], extra_interruptions=0),
                            dict(segments=[cut, switched], extra_interruptions=1)], settings)
    p.run_metadata = {"points": 4}
    p._show_result(result)
    change, = result["internal_switches"]
    assert (change["point_index"], change["arrival_gamma_deg"], change["departure_gamma_deg"]) == (1, 20., 70.)
    assert change["switch_s"] == pytest.approx(82.)
    assert "内部换站 · P2" in p.result_table.content and "1200.00 N/mm" in p.plan_choice.value
    p.dispatch("multi:plan", p.plan_choice.options[1])
    assert result["internal_switches"] == [] and "内部换站" not in p.result_table.content
    client = Mock()
    p.dispatch("multi:export", client)
    name, raw = client.send_file_download.call_args.args
    assert name == "mdg_station_assignment.json" and json.loads(raw)["schema"] == "mdg_station_assignment_v1"
    opened = ui.MultiStationPlanner(p.sim)
    opened.solver_ui.value = ui.SOLVER_MODES["coupled"]
    opened.dispatch("multi:settings")
    restored = opened._settings()
    assert restored["station_mode"] == "continuous" and restored["lead_in_mm"] == 21.
    assert restored["coupled_quality"] == "deformation"


def test_paper_menu_preserves_open_path_order_without_cad_and_saves_speeds(panel, monkeypatch):
    from skin_tracker.compact_layout import PAPER_MDG_PAGE
    from skin_tracker.menu_layout import MenuLayout

    menu = NS(sim=NS(multistation=panel), compact=NS(available={PAPER_MDG_PAGE}, commands={"轨迹": Handle()}),
              settings={}, apply=Mock())
    monkeypatch.setattr(ui, "classify_contour", Mock(side_effect=AssertionError("CAD is optional")))
    MenuLayout.dispatch(menu, "menu:command", ("轨迹", PAPER_MDG_PAGE))
    assert panel.paper and panel.assigning and not panel.start.disabled
    assert not panel.mode_ui.visible and not panel.sampling_folder.visible and not panel.operation_folder.visible
    assert not any(h.visible for h in panel.force) and all(h.visible for h in panel.joint_speeds)
    workers = panel.fields["mdg_workers"]
    assert workers.visible and (workers.value, workers.min, workers.max) == (0, 0, 16)
    assert "逐构型检查碰撞" in panel.roll_info.content and "跳过光路遮挡" in panel.roll_info.content
    for key in ("assignment_max_interruptions", "min_length_mm", "sequence_max_joint_step_deg", "boundary_count"):
        assert not panel.fields[key].visible
    assert "+Y" in panel.roll_info.content and "整段加工" not in panel.roll_info.content
    assert panel.path_choice.options == ["蒙皮边界 · p1", "蒙皮边界 · open"]
    panel.path_choice.value = panel.path_choice.options[1]
    panel.joint_speeds[2].value = 24.
    workers.value = 6.
    panel.fields["gamma_start_deg"].value = -20.5
    panel.fields["gamma_end_deg"].value = 30.5
    panel.fields["mdg_switch_overhead_s"].value = 1.5
    panel.dispatch("multi:settings")
    assert "开放" in panel.contour_info.content
    planner = Mock(return_value=dict(success=False, message="无可行分配"))
    monkeypatch.setattr(ui, "plan_line_assignment", planner)
    monkeypatch.setattr(ui, "capture_safety", Mock())
    panel.dispatch("multi:start")
    panel.worker.join(2.)
    while not panel.sim.events.empty():
        panel.dispatch(*panel.sim.events.get_nowait())
    args = planner.call_args
    assert not args.kwargs["closed"] and args.kwargs["seams"] is None
    assert args.kwargs["settings"]["solver_mode"] == "mdg_paper"
    assert args.kwargs["settings"]["mdg_joint_speeds_deg_s"][2] == 24.
    assert args.kwargs["settings"]["gamma_start_deg"] == panel.run_metadata["gamma_start_deg"] == -20.5
    assert args.kwargs["settings"]["gamma_end_deg"] == panel.run_metadata["gamma_end_deg"] == 30.5
    assert args.kwargs["settings"]["mdg_switch_overhead_s"] == 1.5
    assert args.kwargs["settings"]["mdg_workers"] == 6
    assert type(panel.run_metadata["mdg_workers"]) is int
    assert_allclose(args.args[1][1, :3, 3], [1.2, -.2, .8])
    assert panel.run_metadata["path_id"] == "open" and not panel.run_metadata["closed"]
    monkeypatch.undo()
    reopened = ui.MultiStationPlanner(panel.sim)
    assert reopened.paper and reopened.joint_speeds[2].value == 24.
    assert reopened.fields["mdg_workers"].value == 6
    reopened.open_mdg()
    assert not reopened.paper and reopened.path_choice.options == ["蒙皮边界 · p1"]
    assert reopened.start.disabled and reopened.mode_ui.visible
    assert reopened.sampling_folder.visible and not reopened.fields["mdg_switch_overhead_s"].visible
    assert not reopened.fields["mdg_workers"].visible


def test_paper_ignores_ray_margins_but_tracks_physical_changes(default_panel):
    p = default_panel
    p.open_mdg(paper=True)
    before = p._signature()
    p.sim.detection.settings.update(start_margin_mm=3., end_margin_mm=2., optical_windows_transmit=True)
    assert before == p._signature()
    p.sim.tracker[0] += .01
    assert before != p._signature()
    p.open_mdg()
    before = p._signature()
    p.sim.detection.settings["start_margin_mm"] = 0.
    assert before != p._signature()


def test_live_config_copies_head_angles_for_fixed_collision_geometry(default_panel):
    sim = default_panel.sim
    sim.yaw, sim.pitch = np.deg2rad([23., -35.])
    sim.model.attachment = NS(spec={"initial_joint_deg": [1., 2.]})
    sim.model.tracker_device = NS(spec={"initial_joint_deg": [3., 4.]}, angles=np.deg2rad([-5., 14.]))
    snapshot = ui.live_config(sim)
    assert_allclose(snapshot["attached_target"]["initial_joint_deg"], [23., -35.])
    assert_allclose(snapshot["tracker_mechanism"]["initial_joint_deg"], [-5., 14.])
    assert sim.model.attachment.spec["initial_joint_deg"] == [1., 2.]
    assert sim.model.tracker_device.spec["initial_joint_deg"] == [3., 4.]


def test_compact_paper_details_are_presentation_only(default_panel):
    p = default_panel
    p.sim.menu = NS(settings={"mode": "compact"})
    p.open_mdg(paper=True)
    assert p.details.visible and p.details.label == "显示详情"
    assert p.path_summary.visible and "闭合" in p.path_summary.content
    assert "刀位点</span><strong>4" in p.path_summary.content
    assert "候选站位</span><strong>2" in p.path_summary.content
    assert p.paper_method_ui.visible and p.mdg_graph_ui.visible and p.start.label == "开始求解"
    assert p.fields["feed_mm_s"].label == "进给速度 / mm/s"
    assert p.fields["mdg_switch_overhead_s"].visible
    assert not p.playback_folder.visible and not p.progress.visible and not p.export.visible
    hidden = [p.solver_ui, p.open_transfer, p.station_info, p.contour_info, p.roll_info, p.result_table,
              p.fields["mdg_workers"], p.fields["retract_mm"], p.stiffness_folder, p.posture_folder]
    assert not any(h.visible for h in hidden)
    p.dispatch("multi:details")
    assert p.details.label == "收起详情" and not p.path_summary.visible
    assert all(h.visible for h in hidden)
    p.path_choice.value = p.path_choice.options[1]
    p.fields["mdg_workers"].value = 12
    p.fields["gamma_step_deg"].value = 2
    p.mdg_graph_ui.value = ui.MDG_GRAPH_MODES["compare"]
    p.dispatch("multi:settings")
    p.job = "keep"
    p.cancel_event = threading.Event()
    p.signature = signature = p._signature()
    before = p._settings()
    p.dispatch("multi:details")
    p.update(force=True)
    assert p._settings() == before and p.signature == signature == p._signature()
    assert not p.cancel_event.is_set() and p.job == "keep"
    assert p.progress.visible and p.stop.visible
    assert p.start.label == "开始对比" and "开放" in p.path_summary.content
    assert not any(h.visible for h in hidden)
    p.dispatch("multi:error", ("keep", "计算失败"))
    assert p.status.visible and "计算失败" in p.status.content and not p.stop.visible
    p.sim.menu.settings["mode"] = "workbench"
    p.sync_presentation()
    assert not p.details.visible and not p.path_summary.visible and not p.open_transfer.visible
    assert p.solver_ui.visible and p.roll_info.visible and p.fields["mdg_workers"].visible
    assert p.start.label == "运行论文 MDG 图结构对比"
    p.sim.menu.settings["mode"] = "compact"
    p.open_mdg()
    assert not p.details.visible and p.solver_ui.visible and p.open_transfer.visible
    assert p.start.label == "运行 MDG 图结构对比"


def test_roll_grid_preview_persists_and_is_visible_in_both_presentations(default_panel):
    p = default_panel
    p.sim.menu = NS(settings={"mode": "compact"}, folder=p.sim.server.gui.add_folder)
    p.open_mdg(paper=True)
    start, end, step = (p.fields[k] for k in ("gamma_start_deg", "gamma_end_deg", "gamma_step_deg"))
    assert (start.value, end.value, step.value) == (0., 360., 5.)
    assert all(h.min == -360 and h.max == 360 for h in (start, end))
    assert english(start.label) == "Start angle (°)" and english(end.label) == "End angle (°)"
    assert "wraps around" in english(start.hint) and "lock" in english(end.hint)
    for a, b, increment, n in [(0, 360, 5, 72), (330, 30, 10, 7), (10, 21, 5, 3),
                               (-15, -15, 3, 1), (-20, 20, 10, 5)]:
        start.value, end.value, step.value = a, b, increment
        p.dispatch("multi:settings")
        assert start.visible and end.visible and p.roll_summary.visible
        preview = _markup(p.roll_summary.content)
        assert f"Angle count</span> <strong>{n}</strong>" in preview
        assert f"Candidate configurations</span> <strong>{n * 4 * 2}</strong>" in preview
        assert not p.start.disabled
        p.dispatch("multi:details")
    # A missing final seam is sampled once in the closed path solver.
    p.sim.geometry.state["paths"][0]["points_m"].pop()
    p.update(force=True)
    assert "<strong>40</strong>" in p.roll_summary.content
    restored = ui.MultiStationPlanner(p.sim)
    assert restored.fields["gamma_start_deg"].value == -20.
    assert restored.fields["gamma_end_deg"].value == 20.
    assert restored.fields["gamma_step_deg"].value == 10.


def test_bad_roll_range_blocks_jobs_and_recovers_without_overwriting_config(default_panel):
    p = default_panel
    p.open_mdg(paper=True)
    saved = p.sim.config["multistation_planning"].copy()
    for a, b, step, message in ((-20, 360, 5, "differ by at most 360°"),
                              (0, 361, 5, "between −360° and 360°"), (0, 180, 0, "between 1° and 180°")):
        p.fields["gamma_start_deg"].value = a
        p.fields["gamma_end_deg"].value = b
        p.fields["gamma_step_deg"].value = step
        p.dispatch("multi:settings")
        assert message in _markup(p.roll_summary.content)
        assert p.start.disabled and p.precompute.disabled and p.diagnose.disabled
        assert p.sim.config["multistation_planning"] == saved
    p.fields["gamma_step_deg"].value = 5
    p.dispatch("multi:settings")
    assert not p.start.disabled and not p.precompute.disabled and not p.diagnose.disabled
    assert "<strong>37</strong>" in p.roll_summary.content


def test_nonpaper_preview_counts_adaptive_grid_and_marks_estimate(panel):
    panel.fields["gamma_step_deg"].value = 7.
    panel.dispatch("multi:settings")
    # The legacy full-circle grid adds three off-grid quarter turns.
    preview = _markup(panel.roll_summary.content)
    assert "Angle count</span> <strong>55</strong>" in preview
    assert "Estimated configurations</span> <strong>440</strong>" in preview
    panel.fields["gamma_start_deg"].value = -7.
    panel.fields["gamma_end_deg"].value = 7.
    panel.dispatch("multi:settings")
    assert "<strong>3</strong>" in panel.roll_summary.content
    assert "<strong>24</strong>" in panel.roll_summary.content
    panel.sim.config.update(stations_m=[.8], station_names=["S1"])
    panel.update(force=True)
    assert "<strong>12</strong>" in panel.roll_summary.content


def test_experiment_roll_labels_keep_signed_decimals_and_existing_step_translation():
    assert english("冗余角范围 -30.5° → 30° · 角度数 31 · 冗余角 2° · 采样 1 mm") == (
        "Roll range -30.5° → 30° · Angle count 31 · Angle step 2° · Sample spacing 1 mm")
    assert english("角度数 1 · 固定冗余角 -20.25°") == "Angle count 1 · Fixed roll -20.25°"
    assert english("冗余角步长 15° · 全刀位 · 轮廓法向刚度 · 换站抬落刀 5 s。") == (
        "Angle step 15° · Full CL sequence · Normal stiffness · Lift/lower 5 s.")


def test_compact_paper_without_path_keeps_guidance_and_nsga_settings(default_panel):
    p = default_panel
    p.sim.menu = NS(settings={"mode": "compact"})
    p.sim.geometry.state["paths"] = []
    p.open_mdg(paper=True)
    p.paper_method_ui.value = ui.PAPER_METHODS["nsga2"]
    p.dispatch("multi:settings")
    assert p.start.disabled and p.status.visible and p.status.content == ui.PAPER_NEEDS_PATH
    assert "候选构型</span> <strong>—" in p.roll_summary.content
    assert p.path_summary.visible and "未选择" in p.path_summary.content
    assert not p.nsga_folder.visible and not p.mdg_graph_ui.visible
    p.dispatch("multi:details")
    assert p.nsga_folder.visible and not p.mdg_graph_ui.visible
    p.fields["nsga_seed"].value = 71
    p.dispatch("multi:settings")
    p.dispatch("multi:details")
    assert not p.nsga_folder.visible and p._settings()["nsga_seed"] == 71


def test_paper_performance_separates_wall_clock_from_worker_time():
    stats = dict(graph_mode="sparse", front_scope="paper_discrete_graph", graph_build_s=1.25,
                 planning_wall_s=4.5, dp_s=.25, verification_s=3., verification_worker_s=18.,
                 worker_request=0, worker_count=6, collision_checked=True, node_validation="eager",
                 occlusion_checked=False)
    output = ui._mdg_performance(stats)
    assert "6 进程并行构图（自动）" in output and "构型检测（折算） 3.000 s" in output
    assert "未检查光路遮挡" in output and "逐构型检查碰撞" in output
    assert "18.000 s" not in output
    stats.update(worker_request=4, worker_count=1, parallel_fallback="检测器 <example> 无法并行")
    output = ui._mdg_performance(stats)
    assert "串行构图（请求 4）" in output and "检测器 &lt;example&gt; 无法并行" in output


@pytest.mark.parametrize("source,verified", [("memory", True), ("memory", False), ("disk", False), ("disk", True)])
def test_paper_reuse_reaches_worker_progress_and_both_result_layouts(
        default_panel, monkeypatch, tmp_path, source, verified):
    from skin_tracker import multistation_paper

    p = default_panel
    p.sim.menu = NS(settings={"mode": "compact"})
    p.open_mdg(paper=True)
    assert p.cache_ik.label == "保存并复用逆解"
    assert "collision results to disk" in english(p.cache_ik.hint)
    assert english(p.check_diagnostic.label) == "Check collisions" and not p.check_diagnostic.value
    assert "solver always checks collisions" in english(p.check_diagnostic.hint)
    assert "2/12" in p.mdg_graph_ui.hint and "1 次" in p.mdg_graph_ui.hint
    assert "six times" in english(p.mdg_graph_ui.hint) and "run 2 of 12" in english(p.mdg_graph_ui.hint)
    monkeypatch.setattr(ui, "PAPER_IK_CACHE", tmp_path)
    monkeypatch.setattr(ui, "capture_safety", Mock())
    monkeypatch.setattr(ui, "panel_summary", lambda report: "")
    label = "已复用姿态与刚度（内存）" if source == "memory" else "已复用姿态与刚度（磁盘）"
    check_label = "已复用碰撞检测结果（内存）" if source == "memory" else "已复用碰撞检测结果（磁盘）"
    progress_label = (check_label if verified else
                      "论文候选图 · 4 进程 · 构型 5/20 · 正在用已保存的姿态进行碰撞校核…")
    calls = []

    def planner(*args, **kwargs):
        calls.append(kwargs)
        if kwargs["preparation"] == "screen":
            kwargs["posture_cache"]["sample"] = True
            return dict(preparation="screen", context=dict(elapsed_s=.01, ik_success=20, total=20,
                        ik_hits=0, ik_calls=20, ik_cache=dict(enabled=True, saved=20, errors=0)))
        cache = dict(enabled=False)
        if kwargs["ik_cache_dir"]:
            kwargs["progress"](.01, label)
            kwargs["progress"](.02, progress_label)
            cache = dict(enabled=True, hits=20, computed=0, errors=0, postures_reused=True,
                         posture_source=source, verification_reused=verified, collision_source=source,
                         reused_safety_samples=20 if verified else 16, new_safety_samples=0 if verified else 4,
                         collisions_saved=None if verified else True)
        stats = dict(graph_mode="sparse", front_scope="paper_discrete_graph", layers=4,
                     candidate_nodes=15, candidate_cut_edges=18, graph_build_s=.12, planning_wall_s=.3,
                     verification_s=0. if verified else .1, worker_count=1, node_validation="eager",
                     collision_checked=True, ik_cache=cache)
        return dict(success=False, solver_mode="mdg_paper", message="无方案", diagnostics={"mdg": stats})

    monkeypatch.setattr(multistation_paper, "plan_paper_assignment", planner)

    def run(action):
        p.dispatch(action)
        p.worker.join(2.)
        messages = []
        while not p.sim.events.empty():
            event, value = p.sim.events.get_nowait()
            if event == "multi:progress":
                messages.append(value[2])
            p.dispatch(event, value)
        assert not p.active and p.progress.value == 100., p.status.content
        return messages

    run("multi:diagnose")
    messages = run("multi:start")
    assert calls[0]["posture_cache"] is calls[1]["posture_cache"] is p._posture_cache
    assert calls[1]["ik_cache_dir"] == tmp_path and calls[1]["posture_cache"]["sample"]
    assert messages == [label, progress_label]
    assert "Reused posture and stiffness from " + source in english(messages[0])
    if not verified:
        assert english(messages[1]) == ("Graph · 4 workers · Configuration 5/20 · "
                                        "Checking collisions with saved postures…")
    else:
        assert english(messages[1]) == "Reused collision checks from " + source
    assert p.path_summary.visible and not p.result_table.visible
    for output in (p.path_summary.content, p.result_table.content):
        assert label in output and check_label in output
        assert "新计算" not in output and "逐构型检查碰撞" not in output
        assert "Reused posture and stiffness from " + source in _markup(output)
        assert "Reused collision checks from " + source in _markup(output)
        assert ("20 reused · 0 new" if verified else "16 reused · 4 new") in _markup(output)
        assert "对准" not in output
    assert ("碰撞结果已保存到磁盘。" in p.result_table.content) != verified
    assert ("构型检测" in p.result_table.content) != verified
    p.dispatch("multi:details")
    assert p.result_table.visible and check_label in p.result_table.content
    p.cache_ik.value = False
    p.dispatch("multi:cache")
    assert run("multi:start") == []
    assert calls[-1]["posture_cache"] is None and calls[-1]["ik_cache_dir"] is None
    assert "逆解缓存已关闭" in p.result_table.content and label not in p.result_table.content


def test_paper_ik_only_progress_is_distinct_from_posture_reuse():
    stats = dict(worker_count=1, ik_cache=dict(enabled=True, postures_reused=False,
                 posture_source="computed", hits=3000, computed=100, errors=0))
    result = ui.paper_worker_summary(stats)
    assert "逆解缓存命中 3,000 · 新计算 100" in result and "已复用姿态" not in result
    assert "IK cache hits 3,000 · New solves 100" in english(result)
    serial = "论文候选图 · S0 · 刀位 3/7 · 构型 8/20 · 正在用已保存的姿态进行碰撞校核…"
    assert english(serial) == ("Graph · S0 · CL point 3/7 · Configuration 8/20 · "
                               "Checking collisions with saved postures…")
    assert english("正在核对碰撞筛选后的连通性…") == "Checking connectivity after collision screening…"


def test_paper_nsga_settings_persistence_worker_and_invalidation(default_panel, monkeypatch):
    p = default_panel
    assert not p.paper_method_ui.visible and not p.nsga_folder.visible
    p.open_mdg(paper=True)
    assert p.paper_method_ui.visible and p.paper_method == "mdg" and not p.nsga_folder.visible
    assert [p.fields[key].value for key in ui.NSGA_FIELDS] == [80, 100, 42, .9, .3]
    p.mdg_graph_ui.value = ui.MDG_GRAPH_MODES["compare"]
    p.paper_method_ui.value = ui.PAPER_METHODS["nsga2"]
    p.dispatch("multi:settings")
    assert p.nsga_folder.visible and not p.mdg_graph_ui.visible
    assert not p.fields["nsga_initial_extra"].visible and p.fields["nsga_population"].label == "种群规模"
    assert "近似" in p.roll_info.content and "NSGA-II" in p.start.label and "对比" not in p.start.label
    assert p._settings()["mdg_graph_mode"] == "sparse"
    custom = dict(nsga_population=8, nsga_generations=2, nsga_seed=0, nsga_crossover=1., nsga_mutation=0.)
    for key, value in custom.items():
        p.fields[key].value = float(value)
    p.dispatch("multi:settings")
    p = ui.MultiStationPlanner(p.sim)
    assert p.paper_method == "nsga2"
    assert all(p.fields[key].value == value for key, value in custom.items())
    planner = Mock(return_value=dict(success=False, message="无可行分配"))
    monkeypatch.setattr(ui, "capture_safety", Mock())
    monkeypatch.setattr(ui, "plan_line_assignment", planner)
    p.dispatch("multi:start")
    p.worker.join(2.)
    while not p.sim.events.empty():
        p.dispatch(*p.sim.events.get_nowait())
    for inputs in (planner.call_args.kwargs["settings"], p.run_metadata):
        assert inputs["paper_method"] == "nsga2" and inputs["mdg_graph_mode"] == "sparse"
        assert all(inputs[key] == val and type(inputs[key]) is type(val) for key, val in custom.items())
    assert "nsga_initial_extra" not in p.run_metadata
    assert p.result is not None
    p.fields["nsga_seed"].value = 11
    p.dispatch("multi:settings")
    assert p.result is None and p.export.disabled
    p.paper_method_ui.value = ui.PAPER_METHODS["compare_nsga2"]
    p.dispatch("multi:settings")
    assert p.nsga_folder.visible and p.mdg_graph_ui.visible and "对比" in p.start.label
    assert p._settings()["mdg_graph_mode"] == "compare"
    p.mdg_graph_ui.value = ui.MDG_GRAPH_MODES["dense"]
    assert p._settings()["mdg_graph_mode"] == "dense"
    p.fields["nsga_population"].value = 2
    with pytest.raises(ValueError, match="nsga_population"):
        p._settings()
    p.open_mdg()
    assert not p.nsga_folder.visible and not p.paper_method_ui.visible
    assert p._settings()["paper_method"] == "mdg" and p._settings()["nsga_population"] == 8


@pytest.mark.parametrize("method", ["nsga2_baseline", "compare_nsga2_baseline"])
def test_baseline_extra_initial_individuals_only_for_baseline_modes(default_panel, method):
    p = default_panel
    p.open_mdg(paper=True)
    extra = p.fields["nsga_initial_extra"]
    assert not extra.visible and extra.value == 20 and extra.min == 0 and extra.step == 1
    p.paper_method_ui.value = ui.PAPER_METHODS[method]
    p.dispatch("multi:settings")
    assert extra.visible and english(extra.label) == "Extra block seeds"
    assert "Set to 0" in english(extra.hint)
    assert "per generation" in english(p.fields["nsga_population"].label)
    assert "覆盖全段" in p.roll_info.content and "only at initialization" in english(p.roll_info.content)
    extra.value = 6.0
    p.dispatch("multi:settings")
    p = ui.MultiStationPlanner(p.sim)
    extra = p.fields["nsga_initial_extra"]
    assert extra.value == 6 and type(p._settings()["nsga_initial_extra"]) is int
    extra.value = 0.0
    p.dispatch("multi:settings")
    assert "fully random" in english(p.roll_info.content) and p._settings()["nsga_initial_extra"] == 0
    extra.value = -1
    with pytest.raises(ValueError, match="nsga_initial_extra"):
        p._settings()
    p.paper_method_ui.value = ui.PAPER_METHODS["compare_nsga2"]
    p.dispatch("multi:settings")
    assert not extra.visible and p._settings()["paper_method"] == "compare_nsga2"
    assert "分段个体" not in p.roll_info.content


def test_paper_nsga_comparison_keeps_graph_timings_and_handles_empty_front():
    stats = dict(graph_mode="compare", graph_build_s=.3, verification_s=.6, planning_wall_s=1.2,
                 comparison=dict(sparse_dp_s=.003, dense_dp_s=.01, repetitions=6,
                                 sparse_front=[], dense_front=[], all_rounds_same_objectives=True))
    nsga = dict(population_size=12, generations=2, seed=4, evaluations=36, search_s=.016, front=[],
                comparison=dict(mdg_count=0, nsga_count=0, matched_count=0, coverage=None,
                                hv_ratio=None, igd_plus=None))
    output = ui._mdg_performance(stats, nsga)
    assert "稠密图 10.000 ms · 稀疏图 3.000 ms" in output
    assert "NSGA-II 近似前沿" in output and "搜索 16.000 ms" in output and "覆盖率未定义" in output


@pytest.mark.parametrize("method, filename", [("mdg", "mdg_paper_sparse.json"),
                                               ("nsga2", "nsga2_paper.json"),
                                               ("nsga2_baseline", "nsga2_baseline_paper.json"),
                                               ("compare_nsga2_baseline", "mdg_paper_sparse_vs_nsga2_baseline.json"),
                                               ("compare_nsga2", "mdg_paper_sparse_vs_nsga2.json")])
def test_paper_front_changes_selection_and_exports_joint_witnesses(default_panel, method, filename):
    panel = default_panel
    panel.open_mdg(paper=True)
    panel.paper_method_ui.value = ui.PAPER_METHODS[method]
    panel.dispatch("multi:settings")
    settings = panel._settings()
    cut = dict(kind="path", line_number=1, station_name="S1", station_index=0, rail_m=.8, start_index=0,
               end_index=1, length_mm=20., error_mm=.01, mean_stiffness_n_mm=1200.,
               source_indices=[0, 1], gamma_sequence_deg=[10., 20.], points_world=[[0, 0, 0], [.02, 0, 0]],
               arm_sequence_deg=[[0.] * 6] * 2, samples=[{"directional_stiffness_n_mm": 1200.}] * 2)
    switched = dict(cut, station_name="S2", station_index=1, rail_m=2., start_index=1, end_index=2,
                    source_indices=[1, 2], gamma_sequence_deg=[70., 80.], points_world=[[.02, 0, 0], [.04, 0, 0]])
    whole = dict(cut, end_index=2, length_mm=40., mean_stiffness_n_mm=900., source_indices=[0, 2],
                 samples=[{"directional_stiffness_n_mm": 900.}] * 2)
    stats = dict(layers=3, candidate_nodes=12, candidate_cut_edges=8, dense_switch_edges=8, sparse_switch_edges=10)
    diagnostics = {"mdg": stats}
    if method != "mdg":
        stats.update(graph_mode="sparse", graph_build_s=.5, verification_s=1., planning_wall_s=2.,
                     front_scope="nsga2_last_population" if method == "nsga2" else "paper_discrete_graph",
                     worker_count=3)
        nsga = dict(population_size=80, generations=100, seed=42, evaluations=8080, search_s=.314,
                    crossover_probability=.9, mutation_probability=.3,
                    front=[dict(time_s=83.33, mean_stiffness_n_mm=1200., station_count=2)])
        diagnostics["nsga2"] = nsga
        if method in ui.NSGA_BASELINE:
            stats.update(preprocessing_s=1.3, cutting_graph_s=.1)
            nsga.update(variant="baseline", initial_feasible=3, first_feasible_generation=0,
                        feasible_rate=.25, feasible_offspring=2000, offspring_count=8000, min_violations=0)
            if method == "nsga2_baseline":
                stats.update(graph_mode="none", graph_built=False, front_scope="nsga2_baseline_last_population",
                             cutting_graph_s=0., candidate_cut_edges=0)
        if method in ui.NSGA_COMPARISONS:
            stats["dp_s"] = .002
            nsga["comparison"] = dict(coverage=.5, mdg_count=2, matched_count=1, nsga_count=1,
                                      hv_ratio=.9, igd_plus=.015)
    result = attach_pareto(dict(success=True, solver_mode="mdg_paper", planning_mode="line_assignment",
                                settings=settings, diagnostics=diagnostics),
                           [dict(segments=[whole], extra_interruptions=0),
                            dict(segments=[cut, switched], extra_interruptions=1)], settings)
    panel.run_metadata = {"points": 3}
    panel._show_result(result)
    assert "轮廓法向刚度" in panel.plan_choice.label
    assert "2 站" in panel.plan_choice.options[0] and "1 站" in panel.plan_choice.options[1]
    output = panel.result_table.content
    if method == "nsga2":
        assert "近似前沿" in panel.status.content and "近似" in panel.plan_choice.label
        assert "动态规划" not in output and "搜索 314.000 ms" in output
        assert "3 进程并行构图" in output and "构型检测（折算） 1.000 s" in output
        assert "交叉概率 0.9" in output and "变异概率 0.3" in output
    elif method in ui.NSGA_COMPARISONS:
        assert "使用 MDG 方案" in panel.status.content and "MDG" in panel.plan_choice.label
        assert "匹配 MDG 目标点 1/2" in output and "覆盖率 50.0%" in output and "动态规划 2.000 ms" in output
        assert "HV 比值 90.0%" in output and "IGD+ 0.015" in output and "83.330" in output
    if method in ui.NSGA_BASELINE:
        assert "初始可行个体 3/80" in output and "首次可行解在第 0 代" in output
        assert "基线子代可行率 25.00% (2,000/8,000)" in output
        assert "构型预处理 1.300 s" in output
        assert "Baseline feasible offspring 25.00%" in _markup(output)
        if method == "nsga2_baseline":
            assert "切削边" not in output and "构图" not in output and "跨站连接" not in output
        else:
            assert "MDG 切削图构建 0.100 s" in output and "基线找到 1 个非支配方案" in panel.status.content
    assert "换站 · P2" in panel.result_table.content and "使用 2 个站位" in panel.result_table.content
    assert "直线" not in panel.result_table.content and "载荷" not in panel.result_table.content
    panel.dispatch("multi:plan", panel.plan_choice.options[1])
    assert "换站 0 次" in panel.result_table.content and "换站 · P2" not in panel.result_table.content
    assert not panel.full_play.disabled and not panel.play.disabled
    panel.sim.menu = NS(settings={"mode": "compact"})
    panel.sync_presentation()
    assert panel.plan_choice.visible and panel.playback_folder.visible and panel.export.visible
    assert panel.status.visible and "跳过光路遮挡" in panel.status.content
    assert not panel.result_table.visible and not panel.play_speed.visible
    current = panel.result_table.content
    panel.dispatch("multi:details")
    assert panel.result_table.visible and panel.result_table.content == current
    assert panel.result is result and panel.result["selected_plan"] == 1
    assert "轮廓法向刚度" in panel.plan_choice.label
    client = Mock()
    panel.dispatch("multi:export", client)
    name, raw = client.send_file_download.call_args.args
    report = json.loads(raw)
    assert name == filename and report["schema"] == "mdg_paper_v1"
    assert report["result"]["settings"]["paper_method"] == method
    assert report["result"]["paper"]["A"] == [1, 1]
    assert report["result"]["pareto_plans"][0]["paper"]["gamma_plus_deg"] == [10., 70., None]


def test_baseline_no_solution_retains_diagnostics_and_export(default_panel, monkeypatch):
    p = default_panel
    p.open_mdg(paper=True)
    p.sim.menu = NS(settings={"mode": "compact"})
    p.mdg_graph_ui.value = ui.MDG_GRAPH_MODES["compare"]
    p.paper_method_ui.value = ui.PAPER_METHODS["nsga2_baseline"]
    p.dispatch("multi:settings")
    assert p.start.label == "开始求解" and not p.mdg_graph_ui.visible
    assert not p.nsga_folder.visible and p.paper_method == "nsga2_baseline"
    assert not p.fields["nsga_initial_extra"].visible
    stats = dict(graph_mode="none", graph_built=False, planning_wall_s=1.48, worker_count=2,
                 preprocessing_s=1.25, candidate_nodes=120, layers=3)
    run = dict(variant="baseline", population_size=80, generations=100, seed=42, evaluations=8100,
               initial_population_size=100, initial_extra=20, block_initialized=18, block_feasible=0,
               search_s=.215, front=[], initial_feasible=0, first_feasible_generation=None,
               feasible_offspring=0, offspring_count=8000, feasible_rate=0., min_violations=2,
               history=[dict(generation=100, min_violations=2, feasible_count=0, best_invalid_intervals=1,
                             best_speed_violations=1, best_invalid_switches=0, best_station_error=0)])

    def planner(*args, **kwargs):
        kwargs["progress"](.21, "论文候选图 · 2 进程 · 构型 5/20")
        return dict(solver_mode="mdg_paper", settings=kwargs["settings"], planning_mode="line_assignment",
                    success=False, message="NSGA-II 本次运行未找到覆盖全部刀位的可行方案。",
                    diagnostics=dict(mdg=stats, nsga2=run))

    monkeypatch.setattr(ui, "capture_safety", Mock())
    monkeypatch.setattr(ui, "plan_line_assignment", planner)
    p.dispatch("multi:start")
    p.worker.join(2.)
    op, payload = p.sim.events.get_nowait()
    assert op == "multi:progress" and english(payload[2]) == "Preprocessing · 2 workers · Configuration 5/20"
    p.dispatch(op, payload)
    p.dispatch(*p.sim.events.get_nowait())
    assert "基线子代可行率 0.00%" in p.status.content and "最少违规 2" in p.status.content
    assert p.export.visible and not p.export.disabled and p.play.disabled
    assert "候选切削边" not in p.roll_info.content
    p.dispatch("multi:details")
    assert p.result_table.visible and p.nsga_folder.visible and not p.mdg_graph_ui.visible
    assert p.fields["nsga_initial_extra"].visible and p.run_metadata["nsga_initial_extra"] == 20
    assert "初始可行个体 0/100" in p.result_table.content
    assert "额外个体 20 · 完成分段赋值 18 · 其中可行 0" in p.result_table.content
    assert "本次未找到可行解" in p.result_table.content and "构图" not in p.result_table.content
    assert "端点不可行区间 1 · 超速区间 1" in p.result_table.content
    assert not re.search(r"[\u4e00-\u9fff]", _markup(p.result_table.content))
    client = Mock()
    p.dispatch("multi:export", client)
    name, raw = client.send_file_download.call_args.args
    assert name == "nsga2_baseline_paper.json" and json.loads(raw)["result"]["diagnostics"]["nsga2"] == run
    assert json.loads(raw)["inputs"]["nsga_initial_extra"] == 20
    p.paper_method_ui.value = ui.PAPER_METHODS["compare_nsga2_baseline"]
    p.dispatch("multi:settings")
    assert p.result is None and p.export.disabled and p.mdg_graph_ui.visible
    assert p._settings()["mdg_graph_mode"] == "compare"
    p.dispatch("multi:details")
    assert p.start.label == "开始对比"


def test_paper_method_names_help_and_progress_in_english(default_panel):
    p = default_panel
    p.open_mdg(paper=True)
    for method in ("nsga2_baseline", "compare_nsga2_baseline", "nsga2", "compare_nsga2"):
        p.paper_method_ui.value = ui.PAPER_METHODS[method]
        p.dispatch("multi:settings")
        assert ("baseline" if method in ui.NSGA_BASELINE else "graph-based") in english(p.paper_method_ui.value).lower()
        for label in (p.roll_info.content, p.mode_help.content, p.fields["mdg_workers"].label, p.export.label,
                      p.start.label, p.plan_choice.label):
            assert not re.search(r"[\u4e00-\u9fff]", english(label)), english(label)
    progress = "NSGA-II 基线 · 种子 42 · 第 1/100 代 · 可行个体 0/80 · 最少违规 5"
    assert english(progress) == "NSGA-II baseline · Seed 42 · Generation 1/100 · Feasible 0/80 · Min. violations 5"


def test_mdg_graph_choice_persists_and_exports_unsolved_comparison(default_panel):
    p = default_panel
    assert not p.mdg_graph_ui.visible
    p.open_mdg()
    assert p.mdg_graph_ui.visible and p._settings()["mdg_graph_mode"] == "sparse"
    p.mdg_graph_ui.value = ui.MDG_GRAPH_MODES["compare"]
    p.dispatch("multi:settings")
    p = ui.MultiStationPlanner(p.sim)
    assert p._settings()["mdg_graph_mode"] == "compare"
    assert "对比" in p.start.label
    dense_only = [{"time_s": 4.01, "mean_stiffness_n_mm": 3321.0}]
    stats = dict(graph_mode="compare", graph_build_s=.4, verification_s=1.2, planning_wall_s=1.9,
                 layers=2, candidate_nodes=10, candidate_cut_edges=4, comparison=dict(
                     sparse_dp_s=.001, dense_dp_s=.003, repetitions=6,
                     sparse_front=[], dense_front=dense_only, same_objectives=False,
                     same_witnesses=False, all_rounds_same_objectives=False))
    p._show_result(dict(solver_mode="mdg", settings=p._settings(), planning_mode="line_assignment",
                        success=False, message="无方案", diagnostics={"mdg": stats}))
    output = p.result_table.content
    assert "稠密图 3.000 ms · 稀疏图 1.000 ms" in output
    assert "Pareto 目标值有差异" in output and "(3321, 4.01)" in output
    assert "至少一轮" in output and "对比总耗时（含两种图重复求解）" in output
    client = Mock()
    p.dispatch("multi:export", client)
    name, raw = client.send_file_download.call_args.args
    assert name == "mdg_graph_comparison.json"
    assert json.loads(raw)["result"]["diagnostics"]["mdg"]["comparison"]["dense_front"] == dense_only
    # Matching empty fronts do not imply that a trajectory was verified.
    stats["comparison"].update(dense_front=[], same_objectives=True, same_witnesses=True,
                               all_rounds_same_objectives=True)
    assert "均未找到" in ui._mdg_performance(stats) and "序列一致" not in ui._mdg_performance(stats)
    stats.update(graph_mode="dense", dp_s=.003)
    assert "稠密图（逐构型配对）" in ui._mdg_performance(stats)
    p.solver_ui.value = ui.SOLVER_MODES["coupled"]
    p.dispatch("multi:settings")
    assert not p.mdg_graph_ui.visible
    with pytest.raises(ValueError, match="图结构"):
        ui.validate_settings({"mdg_graph_mode": "unsupported"})


@pytest.mark.parametrize("quality", ["deformation", "stiffness"])
def test_coupled_sequence_result_selection_export_and_preview(default_panel, monkeypatch, quality):
    p = default_panel
    p.solver_ui.value = ui.SOLVER_MODES["coupled"]
    p.quality_ui.value = ui.COUPLED_QUALITY[quality]
    p.dispatch("multi:settings")
    settings = p._settings()
    cut = dict(kind="line", line_number=1, station_index=0, station_name="S1", rail_m=.8,
               start_index=2, end_index=0, length_mm=40., error_mm=.007, mean_stiffness_n_mm=9000.,
               source_indices=[2, 3, 0], gamma_sequence_deg=[355., 0., 5.],
               points_world=[[0.,0.,0.],[.02,0.,0.],[.04,0.,0.]])
    faster = dict(cut, station_name="S2", station_index=1, rail_m=2., error_mm=.008,
                  gamma_sequence_deg=[30., 33., 32.], mean_stiffness_n_mm=8000.)
    second = dict(cut, station_name="S2", station_index=1, rail_m=2., line_number=2)
    accurate = dict(segments=[cut, second], extra_interruptions=0)
    fast = dict(segments=[faster, second], extra_interruptions=0)
    result = attach_pareto(dict(success=True, solver_mode="coupled", planning_mode="line_assignment",
                                settings=settings, line_count=2, frontier=[9000. if quality == "stiffness" else .007]),
                           [fast, accurate], settings)
    p.run_metadata = {"points": 4}
    p._show_result(result)
    assert "355.00° ～ 365.00°" in p.result_table.content and "<td>P1</td><td>5.00°" in p.result_table.content
    if quality == "stiffness":
        assert "9000.00 N/mm" in p.plan_choice.value and "平均刚度" in p.plan_choice.label
        assert "额外切分上限与平均载荷刚度" in p.result_table.content and "0 次：9000.00 N/mm" in p.result_table.content
    else:
        assert "0.007000 mm" in p.plan_choice.value and "变形" in p.plan_choice.label
    p.dispatch("multi:plan", p.plan_choice.options[1])
    assert "30.00° ～ 33.00°" in p.result_table.content
    p.playback = Mock(active=False, paused=False, status="待回放", progress=0.)
    p.dispatch("multi:play")
    p.playback.start_segment.assert_called_once_with(result, 0)
    client = Mock()
    p.dispatch("multi:export", client)
    filename, contents = client.send_file_download.call_args.args
    report = json.loads(contents)
    assert filename == "coupled_station_assignment.json" and report["schema"] == "line_station_assignment_v5"
    assert report["result"]["segments"][0]["gamma_sequence_deg"] == [30., 33., 32.]
    prepare = Mock(return_value=dict(segments=result["segments"], transfers=[], entry={}, exit={}))
    monkeypatch.setattr(ui, "prepare_assignment_playback", prepare)
    monkeypatch.setattr(ui, "capture_safety", Mock())
    p.dispatch("multi:full_play")
    p.worker.join(2.)
    assert prepare.call_args.args[1][0]["gamma_sequence_deg"] == [30., 33., 32.]


@pytest.mark.parametrize("assignment", [True, False])
@pytest.mark.parametrize("continuous", [False, True])
def test_select_pareto_witness_for_display_replay_and_export(default_panel, assignment, continuous, monkeypatch):
    p = default_panel
    p.mode_ui.value = "直线站位分配" if assignment else "完整工序规划"
    if continuous:
        p.sim.config["rail_limits_m"] = [-.25, 3.6]
        p.station_mode_ui.value = "导轨连续选站"
    p.fields["feed_mm_s"].value = 20.
    p.fields["rail_speed_mm_s"].value = 10.
    p.fields["lead_in_mm"].value = 15.
    p.dispatch("multi:settings")
    settings = p.sim.config["multistation_planning"]
    assert settings["lead_in_mm"] == 15. and p.lead_folder.visible
    assert settings["feed_mm_s"] == 20. and settings["rail_speed_mm_s"] == 10.
    station_prefix = "C" if continuous else "S"
    cut = dict(kind="line", station_index=0, station_name=station_prefix + "1", rail_m=.0325, line_number=1,
               start_index=0, end_index=1, gamma_deg=0., length_mm=50., error_mm=.01,
               points_world=[[0, 0, 0], [.05, 0, 0]])
    other = dict(cut, start_index=1, end_index=2, rail_m=.1325, station_name=station_prefix + "2", station_index=1)
    whole = dict(cut, end_index=2, length_mm=100., error_mm=.02,
                 points_world=[[0, 0, 0], [.1, 0, 0]])
    accurate = dict(segments=[cut, other], extra_interruptions=1)
    fast = dict(segments=[whole], extra_interruptions=0)
    if not assignment:
        move = dict(mandatory=False, points_world=cut["points_world"])
        accurate.update(transfers=[move], entry=move, exit=move)
        fast.update(entry=move, exit=move)
    result = attach_pareto(dict(success=True, planning_mode=settings["planning_mode"], line_count=1,
                                frontier=[.02, .01]), [fast, accurate], settings)
    if continuous:
        result["station_search"] = dict(mode="continuous", positions_m=[.0325, .1325], names=["C1", "C2"],
                                        rail_limits_m=[-.25, 3.6])
    p.run_metadata = {"points": 4}
    p._show_result(result)
    layers = p._layer_handles.copy()
    assert p.plan_choice.visible and p.plan_choice.value == p.plan_choice.options[0]
    assert "0.010000 mm" in p.plan_choice.value
    assert "站位切换 10.00 s" in p.result_table.content
    assert ("直线工序" if assignment else "整圈工序") in p.result_table.content
    if continuous:
        assert "C2（导轨 132.50 mm）" in p.result_table.content
        if assignment:
            assert p.segment_choice.options[1].endswith("C2（导轨 132.50 mm）")
    p.dispatch("multi:plan", p.plan_choice.options[1])
    assert result["selected_plan"] == 1 and result["segments"] == [whole]
    assert all(layer.removed for layer in layers)
    assert "切削 5.00 s" in p.result_table.content and "进退刀 4.25 s" in p.result_table.content
    assert "估算总工时 9.25 s" in p.result_table.content
    p.playback = Mock(active=False, paused=False, status="待回放", progress=0.)
    p.dispatch("multi:play")
    if assignment:
        assert len(p.segment_choice.options) == 1
        p.playback.start_segment.assert_called_once_with(result, 0)
    else:
        p.playback.start.assert_called_once_with(result)
    client = Mock()
    p.dispatch("multi:export", client)
    report = json.loads(client.send_file_download.call_args.args[1])
    if continuous:
        assert report["schema"] == ("line_station_assignment_v4" if assignment else "multistation_plan_v5")
        assert report["result"]["station_search"]["positions_m"] == [.0325, .1325]
        assert result["segments"][0]["rail_m"] == .0325 and "C2" not in p.result_table.content
        if assignment:
            stopped_move = dict(points_world=[])
            preview_plan = dict(segments=[whole], transfers=[], entry=stopped_move, exit=stopped_move)
            prepare = Mock(return_value=preview_plan)
            monkeypatch.setattr(ui, "capture_safety", Mock())
            monkeypatch.setattr(ui, "prepare_assignment_playback", prepare)
            p.dispatch("multi:full_play")
            p.worker.join(2.)
            while not p.sim.events.empty():
                p.dispatch(*p.sim.events.get_nowait())
            cfg, cuts = prepare.call_args.args[:2]
            assert cfg["stations_m"] == [.0325, .1325] and cfg["station_names"] == ["C1", "C2"]
            assert cuts == [whole]
            p.playback.start.assert_called_once_with(preview_plan)
        assert p.sim.config["stations_m"] == [.8, 2.]
    else:
        assert report["schema"] == ("line_station_assignment_v2" if assignment else "multistation_plan_v3")
    assert report["result"]["selected_plan"] == 1 and report["result"]["timing"]["rail_s"] == 0.
    assert len(report["result"]["pareto_plans"]) == 2
    p.signature = p._signature()
    p.fields["feed_mm_s"].value = 25.
    p.dispatch("multi:settings")
    assert p.result is None and not p.plan_choice.visible


def test_straight_switch_ranges_follow_selected_topology(panel, monkeypatch):
    policy = NS(summary="CAD · 2 条直线、2 条圆弧", line_ranges=((1, 5), (8, 8)))
    classify = Mock(return_value=policy)
    monkeypatch.setattr(ui, "classify_contour", classify)
    topo = {"edges": []}
    panel.sim.geometry.topologies = {"skin": topo}
    panel.update(force=True)
    panel.update(force=True)
    assert classify.call_count == 1 and classify.call_args.args[1] is topo
    assert panel.contour_info.content == policy.summary and panel.seam_info.content == "P2–P6、P9"


def test_play_controls_require_success_and_stop_on_changed_inputs(panel):
    pb = Mock(active=False, paused=False, progress=0., status="待回放")
    panel.playback = pb
    panel.result = {"success": False}
    panel.update(force=True)
    assert panel.play.disabled
    panel.dispatch("multi:play")
    pb.start.assert_not_called()
    assert "整条轮廓" in panel.play_status.content

    result = {"success": True, "segments": []}
    panel.result = result
    panel.signature = panel._signature()
    def start(_result):
        pb.active = True
        pb.progress = .35
        pb.status = "换站"
    pb.start.side_effect = start
    pb.pause.side_effect = lambda: setattr(pb, "paused", True)
    pb.resume.side_effect = lambda: setattr(pb, "paused", False)
    pb.stop.side_effect = lambda *_: setattr(pb, "active", False)
    panel.dispatch("multi:speed", 2.)
    panel.dispatch("multi:play")
    pb.start.assert_called_once_with(result)
    assert pb.speed == 2. and panel.play.disabled and not panel.end_play.disabled
    assert panel.play_status.content == "换站" and panel.play_progress.value == 35.
    panel.dispatch("multi:pause")
    assert panel.pause.label == "继续多站位仿真"
    panel.dispatch("multi:pause")
    pb.resume.assert_called_once()
    panel.dispatch("multi:end_play")
    assert not panel.play.disabled and panel.end_play.disabled
    panel.dispatch("multi:play")
    panel.sim.config["stations_m"][0] += .05
    panel.update(force=True)
    pb.stop.assert_called_with("待回放")
    assert not pb.active and panel.play.disabled and panel.result is None
