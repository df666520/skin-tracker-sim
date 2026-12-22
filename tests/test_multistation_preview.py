from dataclasses import replace
from threading import Event
from unittest.mock import Mock

import numpy as np
import pytest

from skin_tracker.multistation_engine import _Planner, _Rejected, validate_settings
from skin_tracker.multistation_playback import _ordered_phases
from skin_tracker.multistation_preview import prepare_assignment_playback
from skin_tracker import multistation_geometry, multistation_ui, transfer_scene
from skin_tracker.detection import validate_detection
from tests.test_multistation_engine import small_contour
from tests.test_multistation_ui import default_panel


@pytest.fixture
def allocated(small_contour):
    cfg, frames = small_contour
    settings = validate_settings(dict(gamma_step_deg=180., min_length_mm=0., retract_mm=5.))
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(frames[:, :3, 3], axis=0), axis=1))]
    planner = _Planner(cfg, frames, arc, settings, lambda _: lambda *args: None, None, None)
    planner.coarse()
    edges = []
    for mode, start, end in ((0, 0, 1), (2, 2, 3)):
        assert np.isfinite(planner.validate_cut(mode, start, end, require_lap_leads=False))
        edges.append(dict(station_name=cfg["station_names"][mode // 2], kind="line",
                          length_mm=(arc[end] - arc[start]) * 1000.,
                          points_world=frames[start:end+1, :3, 3].tolist(),
                          samples=[s.record() for s in planner.cut_paths[mode, start, end]]))
    return cfg, edges, settings


def test_preview_connects_actual_tool_poses_across_distinct_lines_and_stations(allocated):
    cfg, cuts, settings = allocated
    phases_checked = set()
    def safety(_model):
        def check(a, b, phase):
            phases_checked.add(phase)
        return check
    plan = prepare_assignment_playback(cfg, cuts, settings, safety, Event(), lambda _: None)
    assert plan["segments"] is cuts
    phases = _ordered_phases(plan)
    assert [p.kind for p in phases] == [
        "approach", "lead_in", "cut", "lead_out", "retract", "transfer",
        "approach", "lead_in", "cut", "lead_out", "retract"]
    rail = phases[5].frames[:, 0]
    np.testing.assert_allclose(rail[[0, -1]], cfg["stations_m"])
    assert {"lead", "transfer"} <= phases_checked


def test_preview_rejects_unreachable_leads_with_segment_reason(allocated):
    cfg, cuts, settings = allocated
    with pytest.raises(ValueError, match="第 1 段.*进刀.*断光"):
        prepare_assignment_playback(cfg, cuts, settings, lambda _: lambda *args: "测试断光",
                                    Event(), lambda _: None)


def test_paper_preview_interpolates_between_original_cut_points_and_checks_safety(allocated):
    cfg, cuts, settings = allocated
    settings.update(solver_mode="mdg_paper")
    original = cuts[0]
    rows = [original["samples"][0], original["samples"][-1]]
    cut = dict(original, kind="path", samples=rows, vertex_sample_indices=[0,1])
    plan = prepare_assignment_playback(cfg, [cut], settings, lambda _: lambda *args: None, Event(), lambda _: None)
    checked = plan["segments"][0]
    assert len(checked["samples"]) >= 3 and cut["samples"] == rows
    assert [checked["samples"][i] for i in checked["vertex_sample_indices"]] == rows
    assert any(stage.kind == "cut" for stage in _ordered_phases(plan))

    def safety(model):
        def check(a, b, phase):
            if phase == "cut" and all(np.linalg.norm(model.tcp_transform[:3,3] - r["tcp_world_m"]) > .0005
                                      for r in rows):
                return "中间碰撞"
        return check
    with pytest.raises(ValueError, match="切削插值.*中间碰撞"):
        prepare_assignment_playback(cfg, [cut], settings, safety, Event(), lambda _: None)


def test_paper_preview_uses_collision_only_including_rrt_fallback(allocated, monkeypatch):
    cfg, cuts, settings = allocated
    settings.update(solver_mode="mdg_paper")
    snapshot = multistation_geometry._FrozenGeometry((), (), {}, validate_detection({}))
    progress = []
    move = _Planner.joint_move

    def blocked_direct(self, start, rail, q, phase, **kwargs):
        if phase == "transfer":
            raise _Rejected("直连碰撞")
        return move(self, start, rail, q, phase, **kwargs)

    def no_ray(*args, **kwargs):
        pytest.fail("paper preview should not trace any beam")

    def fallback(config, factory, start, goal, **kwargs):
        assert not factory.check_beam
        return Mock(payloads=(start, goal))

    monkeypatch.setattr(_Planner, "joint_move", blocked_direct)
    monkeypatch.setattr(multistation_geometry, "check_occlusion", no_ray)
    monkeypatch.setattr(transfer_scene, "plan_scene_transfer", fallback)
    plan = prepare_assignment_playback(cfg, cuts, settings, snapshot, Event(), progress.append)
    assert len(plan["transfers"]) == 1 and snapshot.check_beam
    assert any("搜索无碰撞转移" in message for message in progress)
    assert all("光路" not in message and "断光" not in message for message in progress)


def test_tcp_chord_refinement_checks_both_halves_and_keeps_endpoint(small_contour, monkeypatch):
    cfg, frames = small_contour
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(frames[:, :3, 3], axis=0), axis=1))]
    p = _Planner(cfg, frames, arc, validate_settings(dict(gamma_step_deg=180., min_length_mm=0.)),
                 lambda _: lambda *args: None, None, None)
    p.coarse()
    start, end = p.endpoint(0, 0), p.endpoint(0, 1)
    move = p.joint_move

    def curved(state, *args, **kwargs):
        rows = move(state, *args, **kwargs)
        if state is start and kwargs.get("anchor") is end:
            off = start.pose.copy()
            off[2, 3] += .005
            return [replace(start, pose=off), *rows]
        return rows

    monkeypatch.setattr(p, "joint_move", curved)
    with pytest.raises(_Rejected, match="插值超出"):
        p.cartesian_move(start, start.pose, end.pose, "cut", final_q=end.arm, anchor=end)
    rows = p.cartesian_move(start, start.pose, end.pose, "cut", final_q=end.arm, anchor=end, refinements=1)
    assert len(rows) >= 2
    np.testing.assert_allclose(rows[0].pose[:3,3], (start.pose[:3,3] + end.pose[:3,3])/2, atol=.0005)
    np.testing.assert_array_equal(rows[-1].arm, end.arm)
    np.testing.assert_array_equal(rows[-1].sts, end.sts)


def test_complete_display_uses_one_selected_witness_and_ignores_cancelled_worker(default_panel, monkeypatch):
    p = default_panel
    result = dict(success=True, planning_mode="line_assignment", segments=[{"station_name": "A"}])
    p.result = result
    p.signature = p._signature()
    p.playback = Mock(active=False, paused=False, status="待回放", progress=0.)
    p._motion_lines = Mock()
    verified = dict(entry={}, exit={}, transfers=[])
    release = Event()
    def build(cfg, segments, settings, safety, cancel, progress):
        assert segments is result["segments"]
        progress("检查首段进刀")
        release.wait(2.)
        return verified
    monkeypatch.setattr(multistation_ui, "capture_safety", lambda _: object())
    monkeypatch.setattr(multistation_ui, "prepare_assignment_playback", build)
    p.dispatch("multi:full_play")
    previous_token = p.job
    assert p.active and p.play.disabled and p.full_play.disabled
    p.dispatch("multi:cancel")
    release.set()
    p.worker.join(2.)
    p.dispatch("multi:preview_ready", (previous_token, verified))
    assert p.result is result and not p.active and not p.full_play.disabled
    p.playback.start.assert_not_called()
    p.dispatch("multi:full_play")
    p.worker.join(2.)
    while not p.sim.events.empty():
        p.dispatch(*p.sim.events.get_nowait())
    p.playback.start.assert_called_once_with(verified)
    assert p._complete_preview is verified
    p.dispatch("multi:full_play")
    assert p.playback.start.call_count == 2 and not p.active
