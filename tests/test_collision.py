"""Real triangle intersections, closed-volume containment, and exclusions."""
from itertools import combinations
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


def test_many_open_parts_preserve_nested_cavity_and_last_component_containment():
    # 8,193 representatives × 2 closed shells exercises the bounded-memory path.
    count = 8193
    triangles = np.tile([[0., 0., 0.], [.001, 0., 0.], [0., .001, 0.]], (count, 1, 1))
    triangles[:-1, :, 0] += 10. + .002 * np.arange(count-1)[:, None]
    parts = trimesh.Trimesh(vertices=triangles.reshape(-1, 3), faces=np.arange(3*count).reshape(-1, 3),
                            process=False)
    cavity = trimesh.creation.box(extents=[2.]*3)
    cavity.invert()
    shell = trimesh.util.concatenate([trimesh.creation.box(extents=[4.]*3), cavity])
    checker = CollisionChecker([obj("shell", shell), obj("parts", parts)])
    assert not checker.check().colliding
    report = checker.check({"parts": transform((1.5, 0, 0))})
    assert report.contacts[0].kind == "containment"
    assert_allclose(report.contacts[0].point_world, [1.5+.001/3, .001/3, 0.])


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


def test_pair_filters_follow_enabled_exclusions_and_per_query_clearance():
    a, b, c, d = [obj(name, xyz=(x, 0, 0)) for name, x in
                  zip("abcd", [0., 1.05, 2.075, 3.125])]
    checker = CollisionChecker([a, b, c, d], touch_tolerance_m=.03, clearance_m=.06,
                               clearance_pairs=[("b", "a"), ("c", "b")])

    def verify(count, expected, **options):
        report = checker.check(**options)
        assert report.checked_pairs == count
        assert report.broadphase_pairs == len(expected)
        assert [(contact.pair, contact.kind) for contact in report.contacts] == expected

    # AB and CD both have a 50 mm gap, but only AB has a clearance requirement.
    ab, bc = (("a", "b"), "clearance"), (("b", "c"), "touch")
    verify(6, [ab, bc])
    verify(6, [bc], check_clearance=False)
    verify(6, [ab, bc])
    checker.set_exclusions([("b", "a")])
    verify(5, [bc])
    checker.set_exclusions([("c", "b")])  # Same count, different mask.
    verify(5, [ab])
    b.enabled = False
    verify(3, [])
    b.enabled, c.enabled = np.bool_(True), False
    verify(3, [ab])
    c.enabled = True
    checker.set_exclusions([])
    checker.clearance_m = .01  # Never shrink the ordinary touch tolerance.
    verify(6, [bc])
    b.enabled = 1  # Equal to True, but cannot bypass type validation on a cached pair list.
    with pytest.raises(ValueError, match="enabled"):
        checker.check()
    b.enabled = c.enabled = d.enabled = False
    verify(0, [])
    a.enabled = False
    verify(0, [])
    assert CollisionChecker([]).check().checked_pairs == 0


@pytest.mark.parametrize("extra, expected", [(0., True), (5e-13, True), (3e-12, False), (.001, False)])
def test_diagonal_clearance_uses_euclidean_gap_including_boundary_slack(extra, expected):
    # Both axis gaps are under 50 mm even when their Euclidean norm exceeds it.
    checker = CollisionChecker([obj("a"), obj("far", xyz=(8, 0, 0)),
                                obj("b", xyz=(1.03, 1.04+extra, 0))],
                               clearance_pairs=[("b", "a")], clearance_m=.05)
    report = checker.check()
    assert report.checked_pairs == 3
    assert report.broadphase_pairs == int(expected)
    assert report.colliding is expected
    if expected:
        assert report.contacts[0].kind == "clearance"
        assert report.contacts[0].distance_m == pytest.approx(np.hypot(.03, .04+extra), abs=1e-14)


def test_containment_representatives_and_lazy_mesh_poses_refresh_on_every_snapshot():
    shell = trimesh.creation.box(extents=[2, 2, 2])
    probe = obj("probe", trimesh.creation.box(extents=[.1]*3), xyz=(10, 0, 0))
    checker = CollisionChecker([obj("left", shell), probe, obj("right", shell, xyz=(5, 0, 0))])
    assert checker.check().broadphase_pairs == 0
    for x, expected, kind in [(0., ("left", "probe"), "containment"),
                              (6., ("probe", "right"), "surface"),
                              (5., ("probe", "right"), "containment")]:
        report = checker.check({"probe": transform((x, 0, 0), (.1, .2, .3))})
        assert report.broadphase_pairs == len(report.contacts) == 1
        contact = report.contacts[0]
        assert (contact.pair, contact.kind) == (expected, kind)
        assert abs(contact.point_world[0] - x) < .1
        assert checker.check().broadphase_pairs == 0


def test_random_batched_bounds_and_contacts_match_scalar_boxes_and_pairwise_checks():
    rng = np.random.default_rng(601)
    mesh = trimesh.creation.box(extents=[1.5, .45, .7])
    mesh.apply_translation((.2, -.1, .35))
    objects = [obj(name, mesh) for name in "abcde"]
    clearance = {("a", "b"), ("c", "e"), ("a", "e")}
    checker = CollisionChecker(objects, touch_tolerance_m=.03, clearance_m=.25,
                               clearance_pairs=clearance)
    pairs = list(combinations(objects, 2))
    individual = {}
    for a, b in pairs:
        ids = a.id, b.id
        individual[ids] = CollisionChecker([a, b], touch_tolerance_m=.03, clearance_m=.25,
                                           clearance_pairs=clearance & {ids})
    for i in range(12):
        poses = {o.id: transform(rng.uniform(-1., 1., 3), rng.uniform(-3., 3., 3)) for o in objects}
        # Alternate ordinary transform edits with per-query overrides.
        objects[0].transform = poses["a"]
        report = checker.check({k: v for k, v in poses.items() if k != "a"}, check_clearance=i % 2 == 0)
        bounds = {}
        for name, matrix in poses.items():
            corners = trimesh.transform_points(mesh.vertices, matrix)
            bounds[name] = corners.min(axis=0), corners.max(axis=0)
        expected, narrowed = [], 0
        for (a, b), single in individual.items():
            lo_a, hi_a = bounds[a]
            lo_b, hi_b = bounds[b]
            gap = np.linalg.norm(np.maximum(0., np.maximum(lo_a-hi_b, lo_b-hi_a)))
            limit = .25 if i % 2 == 0 and (a, b) in clearance else .03
            narrowed += int(gap <= limit + 1e-12)
            expected.extend(single.check({a: poses[a], b: poses[b]}, check_clearance=i % 2 == 0).contacts)
        assert report.checked_pairs == len(pairs)
        assert report.broadphase_pairs == narrowed
        assert report.contacts == expected


@pytest.mark.parametrize("bad", [
    np.diag([-1., 1., 1., 1.]),  # orthogonal, but a reflection
    np.diag([1., 1.00000006, 1., 1.]),  # orthogonality exceeds tolerance
    np.diag([1., 1., 1., 1.+2e-10]),
    np.full((4, 4), np.inf),
    np.eye(3),
])
def test_invalid_last_pose_even_if_disabled_does_not_partially_update_fcl(bad):
    a, b, c = obj("a"), obj("b", xyz=(.4, 0, 0)), obj("c", enabled=False)
    checker = CollisionChecker([a, b, c])
    assert checker.check().colliding
    before = checker._fcl["a"].getTranslation().copy()
    with pytest.raises(ValueError):
        checker.check({"a": transform((.3, 0, 0)), "c": bad})
    np.testing.assert_array_equal(checker._fcl["a"].getTranslation(), before)
    assert checker.check().colliding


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
