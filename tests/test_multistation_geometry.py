from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh

from skin_tracker import multistation_geometry as planning_geometry
from skin_tracker.collision import CollisionChecker, CollisionObject
from skin_tracker.config import ROOT, load_config
from skin_tracker.detection import validate_detection
from skin_tracker.model import WorkcellModel
from skin_tracker.scene_geometry import SceneGeometry, translation


class SlideModel:
    """One linear link, sufficient to move original triangle meshes through a laser ray."""
    def __init__(self, x):
        self.x = x

    def transform(self, name):
        assert name == "slide"
        return translation([self.x, 0., 0.])


def test_disconnected_single_triangles_keep_surface_and_containment(monkeypatch):
    # Some imported slide meshes contain over 100,000 single-face components.
    # They keep both their triangles and their containment representatives.
    def no_single_submesh(*args, **kwargs):
        pytest.fail("single triangles do not need separate mesh objects")

    monkeypatch.setattr(trimesh.Trimesh, "submesh", no_single_submesh)
    vertices = [[0., 0., 0.], [.3, 0., 0.], [0., .3, 0.],
                [8., 0., 0.], [8.3, 0., 0.], [8., .3, 0.], [18., 0., 0.]]
    mesh = trimesh.Trimesh(vertices=vertices, faces=[[0, 1, 2], [3, 4, 5], [6, 6, 6]],
                           process=False)
    faces = CollisionObject("faces", "独立三角面", mesh)
    box = CollisionObject("box", "探针", trimesh.creation.box(extents=[1., 1., 1.]))
    checker = CollisionChecker([faces, box])
    enclosed = checker.check({"box": translation([8., 0., 0.])})
    assert [c.kind for c in enclosed.contacts] == ["containment"]
    np.testing.assert_allclose(enclosed.contacts[0].point_world, [8.1, .1, 0.])
    assert any("3 个开放分量" in warning for warning in enclosed.warnings)
    crossing = checker.check({"box": translation([.6, 0., 0.])})
    assert [c.kind for c in crossing.contacts] == ["surface"]
    assert not checker.check({"box": translation([4., 0., 0.])}).colliding


def test_worker_motion_uses_frozen_meshes_and_its_own_fk_even_when_display_checks_disabled(monkeypatch):
    live = SlideModel(7.)
    movable = CollisionObject("robot:slide", "滑台", trimesh.creation.box(extents=[.2]*3),
                              translation([7.4, 0, 0]), "robot", "robot:slide")
    fixed = CollisionObject("fixture", "夹具", trimesh.creation.box(extents=[.16]*3),
                            translation([10., 0, 0]))
    inventory = SimpleNamespace(objects=[movable, fixed], exclude_pairs=[])
    monkeypatch.setattr(planning_geometry, "SceneGeometry", lambda sim: inventory)
    snapshot = planning_geometry.capture_safety(SimpleNamespace(
        model=live, detection=SimpleNamespace(settings={"collision": False, "occlusion": False})
    ))
    # Simulate the user editing the scene after capture. The worker needs both the
    # original local mesh and its nonzero transform relative to its owning link.
    live.x = 28.
    movable.mesh.apply_translation([0., 18., 0.])
    fixed.transform = translation([50., 0., 0.])
    worker_model = SlideModel(1.)
    check = snapshot(worker_model)
    assert check([1.4, -1., 0.], [1.4, 1., 0.], "cut") == "光路遮挡：滑台"
    assert check([3., -1., 0.], [3., 1., 0.], "cut") is None
    worker_model.x = 9.5
    assert check([3., -1., 0.], [3., 1., 0.], "transfer") == "碰撞：滑台 / 夹具"
    assert live.x == 28.
    np.testing.assert_array_equal(movable.transform, translation([7.4, 0, 0]))


def test_paper_snapshot_skips_only_the_beam_and_keeps_clearance_and_collisions(monkeypatch):
    sts = CollisionObject("sts:body", "主动靶标", trimesh.creation.box(extents=[.01]*3))
    skin = CollisionObject("workpiece:0", "蒙皮", trimesh.creation.box(extents=[.01]*3),
                           translation([.014, 0., 0.]), "environment")
    normal = planning_geometry._FrozenGeometry((sts, skin), (), {}, validate_detection({}), 5.)
    ray = ([0., -.1, 0.], [0., .1, 0.])
    paper = planning_geometry.paper_collision_factory(normal)
    assert normal(None)(*ray, "cut") == "光路遮挡：主动靶标"
    assert paper is not normal

    def unexpected(*args, **kwargs):
        pytest.fail("paper MDG should never build ray obstacles or test occlusion")

    monkeypatch.setattr(planning_geometry, "optical_obstacles", unexpected)
    monkeypatch.setattr(planning_geometry, "check_occlusion", unexpected)
    check = paper(None)
    assert check(*ray, "cut") is None
    assert check(*ray, "lead") is None
    assert "工件安全距离不足" in check(*ray, "transfer")
    check.objects[1].transform = translation([.009, 0., 0.])
    for phase in ("cut", "lead", "transfer"):
        assert check(*ray, phase) == "碰撞：主动靶标 / 蒙皮"


@pytest.fixture(scope="module")
def spindle_mesh():
    # Load through the actual robot URDF + inventory so that an asset or coordinate
    # convention change cannot accidentally inherit the installed cutter's allowance.
    config = load_config(ROOT / "configs/kl4000_scene.json")
    for key in ["attached_target", "tracker_mechanism", "workpiece_setup"]:
        config.pop(key, None)
    model = WorkcellModel(config)
    scene = SimpleNamespace(workpiece_assembly=None, external_meshes={}, physical_meshes={})
    inventory = SceneGeometry(SimpleNamespace(config=config, model=model, scene=scene))
    return next(obj.mesh for obj in inventory.objects if obj.id == "robot:tool_assembly")


def check_pair(mesh, obstacle_id, position):
    tool = CollisionObject("robot:tool_assembly", "刀具", mesh, np.eye(4), "robot")
    probe = CollisionObject(obstacle_id, "工装", trimesh.creation.box(extents=[.0002]*3),
                            translation(position))
    return planning_geometry._FrozenGeometry((tool, probe), (), {}, validate_detection({}))(None)


def test_worker_tool_probes_follow_real_rail_model_and_do_not_repose_live_robot():
    config = load_config(ROOT / "configs/kl4000_scene.json")
    for key in ["attached_target", "tracker_mechanism", "workpiece_setup"]:
        config.pop(key, None)
    live, worker = WorkcellModel(config), WorkcellModel(config)
    scene = SimpleNamespace(workpiece_assembly=None, external_meshes={}, physical_meshes={})
    snapshot = planning_geometry.capture_safety(SimpleNamespace(
        config=config, model=live, scene=scene, detection=SimpleNamespace(settings={})
    ))
    # Isolate this single mesh from the captured inventory; other fixtures could
    # legitimately intersect the old beam even after the cutter moves away.
    tool = next(obj for obj in snapshot.objects if obj.id == "robot:tool_assembly")
    check = replace(snapshot, objects=(tool,), exclusions=())(worker)
    live_pose = live.transform("tool_assembly").copy()
    local = tool.mesh.triangles_center[np.argmax(tool.mesh.triangles_center[:, 2])]

    def beam(model):
        pose = model.transform("tool_assembly")
        contact = pose[:3, :3] @ local + pose[:3, 3]
        return [contact - .01*pose[:3, 2], contact + .01*pose[:3, 2]]

    original_ray = beam(live)
    assert check(*original_ray, "transfer").startswith("光路遮挡")
    worker.update(config["initial_rail_m"] + 1.25, config["initial_arm_deg"])
    assert check(*original_ray, "transfer") is None
    assert check(*beam(worker), "transfer").startswith("光路遮挡")
    np.testing.assert_array_equal(live.transform("tool_assembly"), live_pose)


def test_installed_tip_skin_contact_is_limited_to_cut_and_lead(spindle_mesh):
    # A 0.2 mm skin patch crossing the lowest actual cutter face.
    centre = spindle_mesh.triangles_center[np.argmin(spindle_mesh.triangles_center[:, 2])]
    check = check_pair(spindle_mesh, "workpiece:0", centre)
    beam = ([1., 1., 1.], [2., 1., 1.])
    assert check(*beam, "cut") is None
    assert check(*beam, "lead") is None
    assert check(*beam, "transfer") == "碰撞：刀具 / 工装"
    # Permitting tool/skin contact cannot make the cutter optically transparent.
    assert check(centre - [0., 0., .02], centre + [0., 0., .02], "cut").startswith("光路遮挡")


def test_noncutting_spindle_and_unrelated_fixture_collisions_remain_forbidden(spindle_mesh):
    beam = ([1., 1., 1.], [2., 1., 1.])
    centres = spindle_mesh.triangles_center
    housing = check_pair(spindle_mesh, "workpiece:0", centres[np.argmax(centres[:, 2])])
    assert housing(*beam, "cut") == "碰撞：刀具 / 工装"
    fixture = check_pair(spindle_mesh, "workpiece:1", centres[np.argmin(centres[:, 2])])
    assert fixture(*beam, "lead") == "碰撞：刀具 / 工装"
    # Another tool with the same URDF link name must not acquire the exemption.
    replacement = trimesh.creation.box(extents=[.1]*3)
    unknown = check_pair(replacement, "workpiece:0", replacement.triangles_center[0])
    assert unknown(*beam, "cut") == "碰撞：刀具 / 工装"
