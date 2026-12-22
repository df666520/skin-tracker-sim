"""Physical checks are independent of other samples, limits, and optical aiming."""
from dataclasses import replace
from threading import Event

import numpy as np
import pytest
import trimesh

from skin_tracker import multistation_engine as engine, multistation_geometry as geometry, transfer_scene
from skin_tracker.collision import CollisionObject
from skin_tracker.multistation_preview import prepare_assignment_playback
from skin_tracker.multistation_playback import _ordered_phases
from tests.test_multistation_engine import small_contour


def _scene(block=False):
    if not block:
        return geometry._FrozenGeometry((), (), {}, {})
    box = trimesh.creation.box()
    a = CollisionObject("a", "A", box)
    b = CollisionObject("b", "B", box.copy())
    return geometry._FrozenGeometry((a, b), (), {}, {})


def _run(inputs, directory, safety, mode="diagnose", **settings):
    cfg, frames = inputs
    params = dict(solver_mode="mdg_paper", gamma_step_deg=90., mdg_workers=1, min_stiffness_n_mm=0.,
                  min_joint_margin_deg=0., min_position_isotropy=0., retract_mm=5.)
    return engine.plan_multistation(cfg, frames, closed=False, safety_factory=safety,
                                    settings={**params, **settings}, preparation=mode, ik_cache_dir=directory)


def test_disk_caches_rejected_contacts_too_and_invalidates_moved_fixture(small_contour, tmp_path):
    scene = _scene(True)
    before = _run(small_contour, tmp_path, scene, mdg_workers=2)["context"]
    assert before["safety_samples"] > 0 and before["ik_cache"]["collisions_saved"]
    assert before["verified"]["nodes"] == 0
    after = _run(small_contour, tmp_path, scene, mode=None)["diagnostics"]
    assert after["safety_samples"] == 0
    assert after["mdg"]["ik_cache"]["collision_source"] == "disk"
    assert after["failures"] == before["failures"]
    assert after["failures"]["碰撞：A / B"] == before["safety_samples"]
    scene.objects[-1].transform[0, 3] = 3.
    moved = _run(small_contour, tmp_path, scene)["context"]
    assert moved["ik_cache"]["postures_reused"]
    assert moved["safety_samples"] == moved["verified"]["nodes"] == before["safety_samples"]
    assert "碰撞：A / B" not in moved["failures"]
    # A damaged collision file can never convert a check into a pass.
    path = tmp_path / "paper_collisions_v1.bin"
    path.write_bytes(path.read_bytes()[:-5])
    rebuilt = _run(small_contour, tmp_path, scene)["context"]
    assert rebuilt["safety_samples"] == moved["safety_samples"]
    assert rebuilt["ik_cache"]["collisions_saved"]


def test_only_newly_eligible_nodes_need_checks_even_after_restart(small_contour, tmp_path):
    scene = _scene()
    screen = _run(small_contour, tmp_path, None, mode="screen")
    limit = screen["metrics"]["min_stiffness_n_mm"]["p50"]
    tight = _run(small_contour, tmp_path, scene, min_stiffness_n_mm=limit)["context"]
    all_nodes = screen["current"]["nodes"]
    assert 0 < tight["safety_samples"] < all_nodes
    relaxed = _run(small_contour, tmp_path, scene, mdg_workers=2)["context"]
    assert relaxed["ik_cache"]["collision_source"] == "disk"
    assert relaxed["ik_cache"]["reused_safety_samples"] == tight["safety_samples"]
    assert relaxed["safety_samples"] == all_nodes - tight["safety_samples"]
    assert relaxed["verified"] == screen["current"]
    again = _run(small_contour, tmp_path, scene, min_stiffness_n_mm=limit)["context"]
    assert again["safety_samples"] == 0 and again["verified"] == tight["verified"]
    assert again["ik_cache"]["reused_safety_samples"] == tight["safety_samples"]
    assert not again["alignment_checked"]


def test_paper_fixed_heads_and_transfer_do_not_use_optical_constraints(small_contour, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("paper planning must never align optical axes or check a ray")

    for module in (engine, transfer_scene):
        monkeypatch.setattr(module, "_nearby_aim", forbidden)
        monkeypatch.setattr(module, "aim_tracking_pair", forbidden)
    monkeypatch.setattr(geometry, "check_occlusion", forbidden)
    scene = _scene()
    result = _run(small_contour, None, scene, mode=None, mdg_exact_station_count=2)
    assert result["success"] and not result["diagnostics"]["mdg"]["alignment_checked"]
    assert result["diagnostics"]["mdg"]["collision_checked"]
    cfg, _ = small_contour
    for field in ("sts_rad", "tracker_rad"):
        assert len({tuple(r[field]) for cut in result["segments"] for r in cut["samples"]}) == 1
    replay = prepare_assignment_playback(cfg, result["segments"], result["settings"], scene, Event(), lambda _: None)
    assert _ordered_phases(replay)
    rows = replay["transfers"][0]["samples"]
    physical = transfer_scene.TransferScene(cfg, geometry.paper_collision_factory(scene), rows[0], rows[-1],
                                            collision_only=True)
    mid, failed = physical.validate_state((physical.start+physical.goal)/2, rows[0])
    assert not failed and mid["sts_rad"] == rows[0]["sts_rad"]
    # A missing receiver and tracker cannot make a physically valid paper grid fail.
    no_heads = dict(cfg, attached_target=None, tracker_mechanism=None)
    data = _run((no_heads, small_contour[1]), None, scene)
    assert data["context"]["safety_samples"] > 0
