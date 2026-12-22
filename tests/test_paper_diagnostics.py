"""Interactive IK reuse and posture scans must preserve the paper graph."""
from threading import Event
from types import SimpleNamespace as NS
from unittest.mock import Mock

import json
import pytest

from skin_tracker import multistation_ui as ui
from skin_tracker.interface_language import _markup, english
from skin_tracker.multistation_engine import plan_multistation
from skin_tracker.multistation_geometry import _FrozenGeometry
from skin_tracker.paper_threshold_report import build_report, panel_summary
from tests.test_multistation_engine import small_contour
from tests.test_multistation_ui import default_panel


def test_dense_comparison_reports_pass_and_interval_without_new_ik(small_contour, monkeypatch):
    from skin_tracker.multistation_engine import _Planner

    cfg, frames = small_contour
    messages = []
    original = _Planner.notice
    monkeypatch.setattr(_Planner, "notice", lambda self, text, **kw: original(self, text, force=True))
    result = plan_multistation(cfg, frames, closed=False, safety_factory=_FrozenGeometry((), (), {}, {}),
                               settings=dict(solver_mode="mdg_paper", gamma_step_deg=180.,
                                             mdg_workers=1, mdg_graph_mode="compare"),
                               progress=lambda fraction, text: messages.append(english(text)))
    steps = [msg for msg in messages if "CL interval" in msg]
    assert steps[0] == "MDG · Sparse · Pass 1/12 · CL interval 1/3"
    assert steps[3] == "MDG · Dense · Pass 2/12 · CL interval 1/3"
    assert steps[-1] == "MDG · Sparse · Pass 12/12 · CL interval 3/3"
    assert result["diagnostics"]["ik_calls"] == 16


def test_diagnostics_reuse_samples_and_only_matching_verification(tmp_path, small_contour):
    cfg, frames = small_contour
    memory = {}
    def run(preparation, geometry=None, workers=1, path=frames, **settings):
        return plan_multistation(cfg, path, closed=False, safety_factory=geometry,
                                 settings=dict(solver_mode="mdg_paper", gamma_step_deg=90.,
                                               mdg_workers=workers, **settings),
                                 preparation=preparation, ik_cache_dir=tmp_path, posture_cache=memory)

    safety = _FrozenGeometry((), (), {}, {})
    first = run("screen", Mock(side_effect=AssertionError("no geometry for screen")), workers=2)
    assert "verified" not in first["context"] and first["context"]["ik_calls"] == 32
    assert first["context"]["safety_samples"] == 0 and first["current"]["connected"]
    assert first["context"]["ik_cache"]["postures_saved"]
    times = first["context"]["timing"]
    assert times["posture_worker_s"] > 0 and times["ik_worker_s"] > 0 and times["scan_s"] > 0
    assert times["model_worker_s"] == times["collision_worker_s"] == 0
    assert "Collisions have not been checked." in _markup(panel_summary(first))
    assert "Path ceiling" in _markup(panel_summary(first))
    json.dumps(first, allow_nan=False)
    memory.clear()
    restored = run("screen", workers=2)
    assert restored["context"]["ik_cache"]["posture_source"] == "disk"
    assert restored["context"]["timing"]["posture_worker_s"] == restored["context"]["ik_calls"] == 0
    assert "Posture metrics loaded from disk." in _markup(panel_summary(restored))
    assert all(first[field] == restored[field] for field in ("current", "metrics", "scans"))
    tighter = run("screen", min_position_isotropy=1.)
    assert tighter["context"]["ik_cache"]["postures_reused"]
    assert tighter["context"]["ik_cache"]["posture_source"] == "memory"
    assert not tighter["current"]["connected"] and tighter["current"]["nodes"] == 0
    assert tighter["context"]["nonsingular"] == first["context"]["nonsingular"]
    assert tighter["metrics"]["min_position_isotropy"]["path_ceiling"] is not None
    assert run("screen", feed_mm_s=1.)["context"]["ik_cache"]["postures_reused"]

    report = run("diagnose", safety, workers=2)
    checked = report["context"]["verified"]
    assert report["context"]["ik_hits"] == 32 and report["context"]["ik_calls"] == 0
    assert report["context"]["ik_cache"]["postures_reused"]
    assert not report["context"]["ik_cache"]["verification_reused"]
    timing = report["context"]["timing"]
    assert timing["ik_worker_s"] == timing["posture_worker_s"] == 0
    assert timing["model_worker_s"] > 0 and timing["collision_worker_s"] > 0 and timing["scan_s"] > 0
    assert "alignment_worker_s" not in timing
    assert report["context"]["ik_cache"]["collisions_saved"]
    assert not report["context"]["alignment_checked"]
    assert "Worker total" in _markup(panel_summary(report))
    assert "Collision checks" in build_report(report, "en")
    assert "碰撞检测" in build_report(report, "zh")
    assert report["current"] == first["current"] and report["metrics"] == first["metrics"]
    solved = run(None, safety)
    graph = solved["diagnostics"]["mdg"]
    assert report["context"]["safety_samples"] == graph["ik_cache"]["reused_safety_samples"] > 0
    assert graph["ik_cache"]["verification_reused"] and solved["diagnostics"]["safety_samples"] == 0
    assert checked["connected"] == solved["success"]
    assert checked["nodes"] == graph["candidate_nodes"]
    assert checked["cut_edges"] == graph["candidate_cut_edges"]
    assert checked["dense_switch_edges"] == graph["dense_switch_edges"]
    assert checked["sparse_switch_edges"] == graph["sparse_switch_edges"]

    blocked = run("diagnose", lambda _: lambda *args: "碰撞：测试")
    assert blocked["current"] == report["current"]
    assert blocked["context"]["verified"]["first_gap"] == 1
    assert blocked["context"]["verified"]["nodes"] == 0
    softer = run("screen", stiffness_nm_rad=[1.e5]*6)
    assert not softer["context"]["ik_cache"]["postures_reused"] and softer["context"]["ik_hits"] == 32
    assert softer["current"]["nodes"] == 0
    changed = frames.copy()
    changed[-1, 0, 3] += .001
    moved = run("screen", path=changed, stiffness_nm_rad=[1.e5]*6)
    assert not moved["context"]["ik_cache"]["postures_reused"]
    assert moved["context"]["ik_calls"] == 8
    assert len(memory) == 1


def test_compare_reuses_grid_and_rebuilds_edges_and_solver_results(tmp_path, small_contour, monkeypatch):
    from skin_tracker import multistation_posture
    from skin_tracker.paper_ik_cache import PaperIKCache

    cfg, frames = small_contour
    memory = {}
    geometry = _FrozenGeometry((), (), {}, {})

    def run(preparation=None, *, cache=tmp_path, factory=geometry, **options):
        params = dict(solver_mode="mdg_paper", gamma_step_deg=90., mdg_workers=1,
                      paper_method="compare_nsga2", nsga_population=8, nsga_generations=3,
                      nsga_seed=42, feed_mm_s=2.)
        params.update(options)
        return plan_multistation(cfg, frames, closed=False, safety_factory=factory, settings=params,
                                 preparation=preparation, ik_cache_dir=cache, posture_cache=memory)

    reference = run(cache=None)
    assert reference["success"] and not memory
    run("screen", paper_method="mdg")
    with monkeypatch.context() as patch:
        # Replacing a node-evaluation method would itself invalidate verification.
        patch.setattr(multistation_posture, "cutting_posture", lambda *a: pytest.fail("recomputed posture and stiffness"))
        patch.setattr(PaperIKCache, "solve", lambda *a: pytest.fail("repeated IK lookup"))
        from_screen = run()
        same_scene = run()
        assert from_screen["diagnostics"]["safety_samples"] == reference["diagnostics"]["safety_samples"] > 0
        assert same_scene["diagnostics"]["safety_samples"] == 0
        memory.clear()
        restarted = run()
        assert restarted["diagnostics"]["mdg"]["ik_cache"]["posture_source"] == "disk"
        cache = restarted["diagnostics"]["mdg"]["ik_cache"]
        assert cache["collision_source"] == "disk"
        assert cache["reused_safety_samples"] == reference["diagnostics"]["safety_samples"]
        assert restarted["diagnostics"]["safety_samples"] == 0
        for result in (from_screen, same_scene, restarted):
            assert result["diagnostics"]["mdg"]["ik_cache"]["postures_reused"]
            assert result["diagnostics"]["failures"] == reference["diagnostics"]["failures"]
            assert result["diagnostics"]["failure_examples"] == reference["diagnostics"]["failure_examples"]
            assert result["pareto_plans"] == reference["pareto_plans"]
            assert result["witness_pool"] == reference["witness_pool"]
            assert result["diagnostics"]["nsga2"]["front"] == reference["diagnostics"]["nsga2"]["front"]
        speed = run(feed_mm_s=3., nsga_seed=77)
        assert speed["diagnostics"]["mdg"]["ik_cache"]["verification_reused"]
        assert speed["diagnostics"]["nsga2"]["seed"] == 77
        changed = run(min_joint_margin_deg=1.)
        assert (changed["diagnostics"]["mdg"]["ik_cache"]["reused_safety_samples"]
                == reference["diagnostics"]["safety_samples"])
        blocked = run(factory=lambda _: lambda *args: "碰撞：夹具", min_joint_margin_deg=1.)
        assert not blocked["success"] and blocked["diagnostics"]["failures"]["碰撞：夹具"] > 0
    assert speed["pareto_plans"] == run(cache=None, feed_mm_s=3., nsga_seed=77)["pareto_plans"]
    no_cache = run(cache=None)
    assert no_cache["diagnostics"]["ik_calls"] > 0 and no_cache["diagnostics"]["safety_samples"] > 0


def test_partial_cancel_resume_and_count_tolerance_failures(tmp_path, small_contour, monkeypatch):
    from skin_tracker.paper_ik_cache import PaperIKCache
    cfg, frames = small_contour
    event = Event()
    solve = PaperIKCache.solve
    def pause_after_first_column(self, i, column, pose, seed):
        if i == 1 and column == 0:
            event.set()
        return solve(self, i, column, pose, seed)

    def prepare():
        return plan_multistation(cfg, frames, closed=False, safety_factory=None,
                                 settings=dict(solver_mode="mdg_paper", gamma_step_deg=90., mdg_workers=1),
                                 preparation="ik", ik_cache_dir=tmp_path, cancel_event=event)["context"]
    with monkeypatch.context() as patch:
        patch.setattr(PaperIKCache, "solve", pause_after_first_column)
        with pytest.raises(RuntimeError, match="已取消"):
            prepare()
    event.clear()
    resumed = prepare()
    assert resumed["ik_hits"] == 4 and resumed["ik_calls"] == 28
    assert resumed["total"] == resumed["ik_success"] + resumed["failures"]["IK 未达容差"]


def test_panel_preparation_export_and_invalidation(default_panel, tmp_path, small_contour, monkeypatch):
    p = default_panel
    cfg, frames = small_contour
    p.sim.menu = NS(settings={"mode": "compact", "language": "en"})
    p.open_mdg(paper=True)
    assert not p.diagnostic_folder.visible
    p.dispatch("multi:details")
    assert p.diagnostic_folder.visible and p.cache_ik.value
    p.fields["gamma_step_deg"].value = 90.
    p.fields["mdg_workers"].value = 1
    p.path_choice.value = p.path_choice.options[1]
    monkeypatch.setattr(ui, "PAPER_IK_CACHE", tmp_path)
    monkeypatch.setattr(ui, "live_config", lambda _: cfg)
    monkeypatch.setattr(ui, "world_frames", lambda *args, **kwargs: frames)
    capture = Mock(return_value=_FrozenGeometry((), (), {}, {}))
    monkeypatch.setattr(ui, "capture_safety", capture)
    def wait_for(action):
        p.dispatch(action)
        p.worker.join(30)
        assert not p.worker.is_alive()
        while not p.sim.events.empty():
            p.dispatch(*p.sim.events.get_nowait())
        assert not p.active and p.progress.value == 100., p.status.content

    wait_for("multi:ik")
    assert "IK precomputation" in english(p.status.content) and not p.download_diagnostic.visible
    wait_for("multi:diagnose")
    capture.assert_not_called()
    assert p.diagnostic["context"]["ik_hits"] == 32 and p.download_diagnostic.visible
    client = Mock()
    p.dispatch("multi:diagnostic_export", client)
    filename, content = client.send_file_download.call_args.args
    assert filename.endswith(".html") and "Kinematic screen only" in content.decode("utf8")
    p.fields["min_position_isotropy"].value = 1.
    p.dispatch("multi:settings")
    assert not p.diagnostic and not p.download_diagnostic.visible and not p.diagnostic_summary.content
    wait_for("multi:diagnose")
    assert "Reused posture" in english(p.status.content)
    p.fields["min_position_isotropy"].value = .18
    p.dispatch("multi:settings")
    p.check_diagnostic.value = True
    wait_for("multi:diagnose")
    capture.assert_called_once()
    assert "verified" in p.diagnostic["context"]
    previous = p.diagnostic
    wait_for("multi:start")
    assert p.diagnostic is previous and p.download_diagnostic.visible
    assert p.result["diagnostics"]["mdg"]["ik_cache"]["verification_reused"]
    assert p.result["diagnostics"]["ik_calls"] == p.result["diagnostics"]["safety_samples"] == 0
    p.cache_ik.value = False
    p.dispatch("multi:cache")
    assert p.precompute.disabled and not p.diagnose.disabled
    wait_for("multi:diagnose")
    assert p.diagnostic["context"]["ik_calls"] == 32
