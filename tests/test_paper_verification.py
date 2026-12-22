"""Only physical collision inputs affect the reusable raw-grid contact key."""
from dataclasses import replace
import os
import subprocess
import sys

import numpy as np
import pytest
import trimesh

from skin_tracker import collision, cutting_contact
from skin_tracker.collision import CollisionChecker, CollisionObject
from skin_tracker.config import ROOT, load_config
from skin_tracker.multistation_engine import _Planner, validate_settings
from skin_tracker.multistation_geometry import _FrozenGeometry, paper_collision_factory
from skin_tracker.paper_ik_cache import posture_key
from skin_tracker.paper_verification import verification_key


def _coordinator(cfg=None, **settings):
    if cfg is None:
        cfg = load_config(ROOT / "configs/kl4000_scene.json")
    frames = np.repeat(np.eye(4)[None], 2, axis=0)
    frames[1, 0, 3] = .01
    params = validate_settings(dict(solver_mode="mdg_paper", **settings))
    return _Planner(cfg, frames, np.array([0., .01]), params, None, None, None,
                    coordinator_only=True)


@pytest.fixture(scope="module")
def planner():
    return _coordinator()


def _snapshot():
    tool = CollisionObject("robot:tool_assembly", "Tool", trimesh.creation.box(),
                           link="robot:tool_assembly")
    sheet = CollisionObject("workpiece:0", "Panel", trimesh.creation.box(), category="environment")
    return paper_collision_factory(_FrozenGeometry((tool, sheet), (), {tool.id: np.eye(4)}, {}))


@pytest.fixture
def factory():
    return _snapshot()


def _key(planner, factory):
    key = verification_key(planner, factory, b"ordered grid")
    assert isinstance(key, bytes) and len(key) == 32
    return key


def test_equivalent_coordinator_and_mesh_copies_can_compare_algorithms(planner, factory):
    other = _coordinator(paper_method="compare_nsga2", nsga_seed=77, nsga_population=60,
                         nsga_generations=50, mdg_workers=2, mdg_graph_mode="dense",
                         mdg_joint_speeds_deg_s=[10.] * 6, feed_mm_s=20., force_n=[4., 8., 12.])
    copied = replace(factory, objects=tuple(replace(o, mesh=o.mesh.copy()) for o in factory.objects))
    key = _key(planner, factory)
    assert _key(other, copied) == key
    assert verification_key(planner, factory, b"other grid") != key
    assert verification_key(planner, factory, None) is None


def test_same_key_after_process_restart_with_different_hash_seed(planner, factory):
    # Use a fresh interpreter to include imports, model resolution and native
    # backend selection. A fork would inherit hash state and loaded modules.
    script = """
from runpy import run_path
t = run_path('tests/test_paper_verification.py')
p = t['_coordinator']()
print(t['verification_key'](p, t['_snapshot'](), t['posture_key'](p)).hex())
"""
    result = subprocess.run([sys.executable, "-B", "-X", "utf8", "-c", script], check=True,
                            cwd=ROOT, capture_output=True, text=True, encoding="utf-8", timeout=60,
                            env={**os.environ, "PYTHONHASHSEED": "7181"})
    assert result.stdout.strip().splitlines()[-1] == verification_key(planner, factory, posture_key(planner)).hex()


def test_thresholds_labels_and_optical_settings_do_not_change_physical_contacts(planner, factory, monkeypatch):
    key = _key(planner, factory)
    for field in ("min_joint_margin_deg", "min_position_isotropy", "min_stiffness_n_mm"):
        monkeypatch.setitem(planner.settings, field, planner.settings[field] + .01)
    monkeypatch.setattr(planner, "names", ["renamed"] * len(planner.names))
    monkeypatch.setattr(planner.model, "optics", None)
    monkeypatch.setattr(planner.model.tracker_device, "optics", None)
    monkeypatch.setitem(planner.config["attached_target"]["optical"], "receiver_axis", None)
    modified = replace(factory, settings={"optical_windows_transmit": False, "occlusion": True})
    assert _key(planner, modified) == key


@pytest.mark.parametrize("sts, tracker", [(False, False), (False, True), (True, False)])
def test_physical_heads_are_optional_even_without_optics(planner, factory, sts, tracker):
    cfg = load_config(ROOT / "configs/kl4000_scene.json")
    if not tracker:
        cfg.pop("tracker_mechanism")
    if not sts:
        cfg.pop("attached_target")
    else:
        cfg["attached_target"].pop("optical")
    other = _coordinator(cfg)
    assert tuple(map(len, other.optical_seed)) == (2*sts, 2*tracker)
    assert _key(other, factory) != _key(planner, factory)


def test_library_version_changes_invalidate_disk_results(planner, factory, monkeypatch):
    key = _key(planner, factory)
    monkeypatch.setattr(collision.fcl, "__version__", "other")
    assert _key(planner, factory) != key


@pytest.mark.parametrize("key", ["attached_target", "tracker_mechanism"])
def test_worker_initial_angles_change_the_physical_key(planner, factory, key, monkeypatch):
    previous = _key(planner, factory)
    spec = planner.config[key]
    first, second = spec["initial_joint_deg"]
    monkeypatch.setitem(spec, "initial_joint_deg", [first + 1., second])
    assert _key(planner, factory) != previous


def test_actual_collision_inputs_and_tool_rule_are_part_of_the_key(planner, factory, monkeypatch):
    key = _key(planner, factory)
    tool, sheet = factory.objects
    assert _key(planner, replace(factory, exclusions=((tool.id, sheet.id),))) != key
    assert _key(planner, replace(factory, objects=(sheet, tool))) != key
    assert _key(planner, replace(factory, workpiece_clearance_mm=1.)) != key
    assert _key(planner, replace(factory, objects=(tool, replace(sheet, enabled=False)))) != key
    assert _key(planner, replace(factory, objects=(replace(tool, link="robot:flange"), sheet))) != key
    for array, index in ((factory.offsets[tool.id], (0, 3)), (sheet.transform, (0, 3)),
                         (tool.mesh.vertices, (0, 0)), (sheet.mesh.vertices, (0, 0))):
        value = array[index]
        array[index] = value + 1.e-12
        assert _key(planner, factory) != key
        array[index] = value
    sheet.mesh.faces[0] = sheet.mesh.faces[0, ::-1]
    assert _key(planner, factory) != key
    sheet.mesh.faces[0] = sheet.mesh.faces[0, ::-1]
    assert _key(planner, factory) == key
    monkeypatch.setattr(cutting_contact, "_KR300_TOOL", "different tool")
    assert _key(planner, factory) != key


def test_resolved_inputs_matter_even_with_identical_paths_and_raw_key(planner, factory):
    cell = planner.model
    device = cell.tracker_device
    key = _key(planner, factory)
    for array in (cell._tcp_local, planner.optical_seed[0], planner.optical_seed[1],
                  cell.attachment._mount_transform, device._position,
                  device.mechanism.urdf.robot.joints[-1].origin,
                  cell.attachment.urdf.robot.joints[-1].axis,
                  cell.urdf.robot.joints[-1].origin):
        before = array.flat[0]
        try:
            array.flat[0] = before + .001
            assert _key(planner, factory) != key
        finally:
            array.flat[0] = before
    assert _key(planner, factory) == key


def test_custom_callbacks_and_unfrozen_scenes_never_reuse(planner, factory, monkeypatch):
    class CustomFactory(_FrozenGeometry):
        pass

    def custom(*args):
        pytest.fail("computing the key must not invoke a callback")

    for scene in (custom, None, CustomFactory(**vars(factory)), replace(factory, check_beam=True)):
        assert verification_key(planner, scene, b"raw") is None
    for owner, name in ((planner, "safety"), (planner, "sample"), (planner, "paper_sample"),
                        (planner, "cached_cut_jacobian"), (CollisionChecker, "check"),
                        (collision.fcl, "collide"), (trimesh.Trimesh, "contains")):
        with monkeypatch.context() as patch:
            if isinstance(owner, type):
                patch.setattr(owner, name, custom)
            else:
                patch.setitem(vars(owner), name, custom)
            assert verification_key(planner, factory, b"raw") is None
        assert _key(planner, factory)
