"""Real triangle intersections, closed-volume containment, and exclusions."""
from pathlib import Path

import numpy as np
import pytest
import trimesh
from numpy.testing import assert_allclose
from scipy.spatial.transform import Rotation

import skin_tracker.collision as collision_module
from skin_tracker.collision import CollisionChecker, CollisionObject


ROOT = Path(__file__).resolve().parents[1]


def transform(xyz=(0, 0, 0), rpy=(0, 0, 0)):
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_euler("xyz", rpy).as_matrix()
    matrix[:3, 3] = xyz
    return matrix


def obj(name, mesh=None, xyz=(0, 0, 0), **kwargs):
    return CollisionObject(name, name, trimesh.creation.box() if mesh is None else mesh,
                           transform(xyz), **kwargs)


def pair(a, b, tolerance=0):
    return CollisionChecker([a, b], touch_tolerance_m=tolerance).check()


def test_aabb_overlap_is_not_a_collision_for_disjoint_coplanar_triangles():
    first = trimesh.Trimesh(vertices=[[0, 0, 0], [2, 0, 0], [0, 2, 0]], faces=[[0, 1, 2]], process=False)
    second = trimesh.Trimesh(vertices=[[2, 2, 0], [2, .9, 0], [.9, 2, 0]], faces=[[0, 1, 2]], process=False)
    report = pair(obj("first", first), obj("second", second))
    assert report.checked_pairs == report.broadphase_pairs == 1
    assert not report.colliding
    assert report.contacts == []
    assert len(report.warnings) == 2  # Surface-only meshes are explicit.
    assert report.approximate is False


@pytest.mark.parametrize("vertices", [
    [[.2, .2, -1], [.2, .2, 1], [1.5, .2, 0]],
    [[.2, .2, 0], [1.2, .2, 0], [.2, 1.2, 0]],
])
def test_open_triangle_crossing_and_coplanar_intersection_are_detected(vertices):
    first = trimesh.Trimesh(vertices=[[0, 0, 0], [2, 0, 0], [0, 2, 0]], faces=[[0, 1, 2]], process=False)
    second = trimesh.Trimesh(vertices=vertices, faces=[[0, 1, 2]], process=False)
    report = pair(obj("first", first), obj("second", second))
    assert report.colliding and len(report.contacts) == 1
    assert report.contacts[0].kind == "surface"
    assert report.contacts[0].distance_m == 0


def test_rotated_meshes_and_transform_overrides_do_not_mutate_objects():
    mesh = trimesh.creation.box(extents=[2, .3, .3])
    first, second = obj("a", mesh), obj("b", mesh, xyz=[0, 2, 0])
    checker = CollisionChecker([first, second])
    assert not checker.check().colliding
    original = second.transform.copy()
    moved = transform([0, 0, 0], [0, 0, np.pi/2])
    report = checker.check({"b": moved})
    assert report.colliding and report.contacts[0].kind == "surface"
    assert_allclose(second.transform, original, atol=0, rtol=0)
    assert not checker.check().colliding
    second.transform = moved
    assert checker.check().colliding


def test_surface_contact_and_positive_separation_margin_are_distinguished():
    first, second = obj("a"), obj("b", xyz=[1, 0, 0])
    report = pair(first, second)
    assert report.colliding and report.contacts[0].kind == "surface"
    second.transform = transform([1.0002, 0, 0])
    assert not pair(first, second, .0001).colliding
    report = pair(first, second, .0003)
    assert report.colliding
    contact = report.contacts[0]
    assert contact.kind == "touch"
    assert contact.distance_m == pytest.approx(.0002, abs=1e-12)
    assert np.isfinite(contact.point_world).all()
    assert not pair(first, second).colliding


def test_fully_contained_mesh_is_detected_in_both_object_orders():
    outer = obj("outer", trimesh.creation.box(extents=[4, 4, 4]))
    inner = obj("inner", trimesh.creation.icosphere(subdivisions=1, radius=.1), xyz=[.5, .4, .3])
    for a, b in ((outer, inner), (inner, outer)):
        report = pair(a, b)
        assert report.colliding
        contact = report.contacts[0]
        assert contact.kind == "containment"
        assert contact.distance_m == 0  # No fabricated penetration depth.
        assert np.isfinite(contact.point_world).all()
        assert set(contact.pair) == {"outer", "inner"}


def test_every_disconnected_source_component_is_checked_for_containment():
    outside = trimesh.creation.box(extents=[.2, .2, .2])
    outside.apply_translation([5, 0, 0])
    inside = trimesh.creation.box(extents=[.2, .2, .2])
    source = trimesh.util.concatenate([outside, inside])
    report = pair(obj("parts", source), obj("container", trimesh.creation.box(extents=[2, 2, 2])))
    assert report.colliding and report.contacts[0].kind == "containment"


def test_torus_hole_does_not_use_convex_hull_or_aabb_as_occupied_volume():
    torus = trimesh.creation.torus(major_radius=1., minor_radius=.2, major_sections=32, minor_sections=16)
    small = trimesh.creation.box(extents=[.1, .1, .1])
    report = pair(obj("torus", torus), obj("in_hole", small))
    assert report.broadphase_pairs == 1
    assert not report.colliding
    report = pair(obj("torus", torus), obj("in_ring", small, xyz=[1, 0, 0]))
    assert report.colliding and report.contacts[0].kind == "containment"


def test_nested_cavity_and_overlapping_closed_components_have_correct_occupancy():
    outer = trimesh.creation.box(extents=[4, 4, 4])
    cavity = trimesh.creation.box(extents=[2, 2, 2])
    cavity.invert()
    hollow = trimesh.util.concatenate([outer, cavity])
    probe = trimesh.creation.box(extents=[.1, .1, .1])
    assert not pair(obj("hollow", hollow), obj("cavity_probe", probe)).colliding
    assert pair(obj("hollow", hollow), obj("wall_probe", probe, xyz=[1.5, 0, 0])).colliding
    left = trimesh.creation.box(extents=[2, 2, 2])
    right = left.copy()
    left.apply_translation([-.5, 0, 0])
    right.apply_translation([.5, 0, 0])
    overlapping = trimesh.util.concatenate([left, right])
    report = pair(obj("overlap", overlapping), obj("inside_both", probe))
    assert report.colliding and report.contacts[0].kind == "containment"


def test_open_surface_inside_closed_volume_and_partial_closed_components():
    triangle = trimesh.Trimesh(vertices=[[0, 0, 0], [.1, 0, 0], [0, .1, 0]], faces=[[0, 1, 2]], process=False)
    closed = trimesh.creation.box(extents=[2, 2, 2])
    report = pair(obj("open", triangle), obj("closed", closed))
    assert report.colliding and report.contacts[0].kind == "containment"
    assert len(report.warnings) == 1
    triangle.apply_translation([5, 0, 0])
    partial = trimesh.util.concatenate([closed, triangle])
    report = pair(obj("partial", partial), obj("small", trimesh.creation.box(extents=[.2, .2, .2])))
    assert report.colliding and report.contacts[0].kind == "containment"
    assert len(report.warnings) == 1


def test_duplicate_stl_vertices_recover_connectivity_without_changing_source():
    box = trimesh.creation.box(extents=[2, 2, 2])
    raw = trimesh.Trimesh(vertices=box.triangles.reshape(-1, 3),
        faces=np.arange(len(box.faces)*3).reshape(-1, 3), process=False)
    assert not raw.is_watertight
    before_vertices, before_faces = raw.vertices.copy(), raw.faces.copy()
    report = pair(obj("raw_stl", raw), obj("inner", trimesh.creation.box(extents=[.1, .1, .1])))
    assert report.colliding and report.contacts[0].kind == "containment"
    assert report.warnings == []
    assert_allclose(raw.vertices, before_vertices, atol=0, rtol=0)
    assert_allclose(raw.faces, before_faces, atol=0, rtol=0)


def test_closed_double_sided_sheet_has_no_invented_volume():
    sheet = trimesh.Trimesh(vertices=[[0, 0, 0], [1, 0, 0], [0, 1, 0]],
                            faces=[[0, 1, 2], [0, 2, 1]], process=False)
    assert sheet.is_watertight
    checker = CollisionChecker([obj("sheet", sheet), obj("far", xyz=[0, 0, 2])])
    report = checker.check()
    assert not report.colliding
    assert len(report.warnings) == 1
    assert "1 个零体积分量" in report.warnings[0]


def test_exclusions_are_unordered_and_categories_do_not_silently_filter_pairs():
    objects = [obj("a", category="robot", link="joint_a"),
               obj("b", xyz=[.4, 0, 0], category="robot", link="joint_b"),
               obj("c", xyz=[0, .4, 0], category="environment")]
    checker = CollisionChecker(objects, exclude_pairs=[("b", "a")])
    report = checker.check()
    assert {frozenset(contact.pair) for contact in report.contacts} == {frozenset(("a", "c")), frozenset(("b", "c"))}
    assert report.checked_pairs == 2
    checker.set_exclusions([])
    assert len(checker.check().contacts) == 3
    objects[2].enabled = False
    assert [contact.pair for contact in checker.check().contacts] == [("a", "b")]


def test_invalid_input_and_transform_updates_are_atomic():
    a, b = obj("a"), obj("b", xyz=[3, 0, 0])
    checker = CollisionChecker([a, b])
    with pytest.raises(ValueError):
        checker.check({"a": transform([3, 0, 0]), "b": np.full((4, 4), np.nan)})
    assert not checker.check().colliding
    with pytest.raises(ValueError):
        checker.check({"unknown": np.eye(4)})
    with pytest.raises(ValueError):
        CollisionChecker([a, a])
    with pytest.raises(ValueError):
        checker.set_exclusions([("a", "missing")])
    with pytest.raises(ValueError):
        CollisionChecker([a, b], touch_tolerance_m=-1)
    with pytest.raises(ValueError):
        CollisionObject("bad", "bad", trimesh.creation.box(), np.diag([2, 1, 1, 1]))
    with pytest.raises(ValueError):
        CollisionObject("empty", "empty", trimesh.Trimesh())


def test_missing_fcl_fails_explicitly_instead_of_using_bounding_boxes(monkeypatch):
    monkeypatch.setattr(collision_module, "fcl", None)
    with pytest.raises(RuntimeError, match="python-fcl"):
        CollisionChecker([obj("a")])


def test_actual_tool_original_triangles_detect_local_surface_crossing():
    mesh = trimesh.load(ROOT / "assets/kr300_r2700_2/meshes/tool_asm2.stl", force="mesh")
    before_vertices, before_faces = mesh.vertices.copy(), mesh.faces.copy()
    centre = mesh.triangles_center[100]
    report = pair(obj("actual_tool", mesh), obj("probe", trimesh.creation.box(extents=[.002]*3), xyz=centre))
    assert report.colliding and report.contacts[0].kind == "surface"
    assert report.approximate is False
    assert_allclose(mesh.vertices, before_vertices, atol=0, rtol=0)
    assert_allclose(mesh.faces, before_faces, atol=0, rtol=0)
