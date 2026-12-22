from threading import Event

import pytest

from skin_tracker.multistation_engine import plan_multistation, validate_settings
from skin_tracker.multistation_geometry import _FrozenGeometry
from skin_tracker.multistation_graph import rotate_local_z
from skin_tracker.multistation_paper_pool import _batches, worker_count
from tests.test_multistation_engine import small_contour


@pytest.mark.parametrize("invalid", [-1, 17, False, 1.5, "2"])
def test_worker_count_validates_before_start(invalid):
    with pytest.raises(ValueError, match="进程数"):
        validate_settings(dict(solver_mode="mdg_paper", mdg_workers=invalid))


def test_assignment_partitions_whole_angle_chains_and_caps_auto_workers():
    batches = _batches(5, 180, 1562, 8)
    assert sorted((s, j) for s, cols in batches for j in cols) == [
        (s, j) for s in range(5) for j in range(180)]
    assert max(len(cols) * 1562 for s, cols in batches) <= 4096
    settings = validate_settings(dict(solver_mode="mdg_paper", gamma_step_deg=2.))
    assert 1 <= worker_count(settings, 1562, 5, None)[0] <= 8
    assert worker_count(dict(settings, gamma_step_deg=180.), 4, 2, None) == (1, "")
    assert worker_count(dict(settings, mdg_workers=16, gamma_step_deg=180.), 4, 2, None) == (4, "")


def test_serial_and_spawned_workers_preserve_cross_batch_edges_and_full_front(small_contour):
    cfg, poses = small_contour
    frames = poses.copy()
    # Keeping the same physical TCP orientation now requires crossing a
    # partition. Forming edges inside each worker would disconnect this cut.
    frames[1] = rotate_local_z(frames[1], 90.)
    snapshot = _FrozenGeometry((), (), {}, {})
    settings = dict(solver_mode="mdg_paper", gamma_step_deg=90., mdg_exact_station_count=2,
                    mdg_graph_mode="compare")
    serial, parallel = [
        plan_multistation(cfg, frames, closed=True, safety_factory=snapshot,
                          settings=dict(settings, mdg_workers=n))
        for n in (1, 2)]
    assert snapshot.check_beam
    assert serial["success"] and parallel["success"]
    assert parallel["witness_pool"] == serial["witness_pool"]
    assert parallel["pareto_plans"] == serial["pareto_plans"]
    assert any(s["gamma_sequence_deg"][0] != s["gamma_sequence_deg"][1] for s in parallel["segments"])
    a, b = [r["diagnostics"] for r in (serial, parallel)]
    assert a["ik_calls"] == b["ik_calls"] == 40
    assert a["failure_examples"] == b["failure_examples"]
    for key in ("candidate_nodes", "checked_candidate_nodes", "candidate_cut_edges", "sparse_switch_edges",
                "rejected_cut_edges", "feasible_candidates_by_point"):
        assert a["mdg"][key] == b["mdg"][key]
    m = b["mdg"]
    assert m["worker_count"] == 2 and not m["parallel_fallback"]
    assert m["verification_worker_s"] == pytest.approx(2*m["verification_s"])
    assert m["comparison"]["same_objectives"] and m["comparison"]["same_witnesses"]
    assert m["node_validation"] == "eager" and m["collision_checked"] and not m["occlusion_checked"]


def test_local_checker_falls_back_without_dropping_collision_checks(small_contour):
    cfg, frames = small_contour
    calls = []

    def collision(model):
        def check(*args):
            calls.append(args[-1])
            return "碰撞：测试夹具"
        return check

    result = plan_multistation(cfg, frames, closed=False, safety_factory=collision,
                               settings=dict(solver_mode="mdg_paper", gamma_step_deg=180., mdg_workers=2))
    d = result["diagnostics"]
    assert not result["success"] and "碰撞：测试夹具" in result["message"]
    assert calls and len(calls) == d["safety_samples"] == d["failures"]["碰撞：测试夹具"]
    assert d["mdg"]["worker_count"] == 1 and d["mdg"]["parallel_fallback"]


def test_cancel_parallel_job_discards_partial_graph(small_contour):
    cfg, frames = small_contour
    cancel = Event()

    def notify(fraction, message):
        if "进程 · 构型" in message:
            cancel.set()

    with pytest.raises(RuntimeError, match="已取消"):
        plan_multistation(cfg, frames, closed=False, safety_factory=_FrozenGeometry((), (), {}, {}),
                          cancel_event=cancel, progress=notify,
                          settings=dict(solver_mode="mdg_paper", gamma_step_deg=10., mdg_workers=2))
    assert cancel.is_set()
