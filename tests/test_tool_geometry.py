"""Tool picks and feature constructions retain physical parent coordinates."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh
from numpy.testing import assert_allclose
from scipy.spatial.transform import Rotation

from skin_tracker.tool_geometry import (
    circle_from_points, feature_axis, frame_from_features, line_from_points,
    line_intersection, normalize_line, parent_to_world, parent_to_world_direction,
    point_feature, ray_mesh_hit, tcp_transform, validate_features, validate_tcp,
    world_to_parent, world_to_parent_direction,
)


def pose(xyz, rotation):
    result = np.eye(4)
    result[:3, :3] = rotation
    result[:3, 3] = xyz
    return result


def line(point, direction):
    return {"kind": "line", "point_m": point, "direction": direction}


def test_ray_selects_nearest_exact_surface_and_original_triangle_index():
    vertices = np.array([[0, 0, 2], [2, 0, 2], [0, 2, 2],
                         [0, 0, 1], [2, 0, 1], [0, 2, 1], [0, 0, 0]])
    faces = np.array([[0, 1, 2], [6, 6, 6], [3, 4, 5]])
    hit = ray_mesh_hit(vertices, faces, [.4, .7, 0], [0, 0, 19])
    assert hit.triangle_index == 2
    assert hit.distance == pytest.approx(1)
    assert_allclose(hit.point, [.4, .7, 1])
    assert_allclose(hit.normal, [0, 0, 1])
    assert_allclose(hit.barycentric, [.45, .2, .35])
    assert ray_mesh_hit(vertices, faces, [.4, .7, 0], [0, 0, -1]) is None
    assert ray_mesh_hit(vertices, faces, [.4, .7, 0], [0, 0, 1], max_distance=.99) is None
    assert ray_mesh_hit(vertices, faces, [3, 3, 0], [0, 0, 1]) is None
    assert ray_mesh_hit(vertices, faces, [.4, .7, 0], [0, 0, 1], backface_culling=True) is None
    front = ray_mesh_hit(vertices, faces, [.4, .7, 3], [0, 0, -1], backface_culling=True)
    assert front.triangle_index == 0


def test_ray_edges_small_geometry_empty_and_invalid_inputs():
    vertices = np.array([[0, 0, 0], [1e-6, 0, 0], [0, 1e-6, 0]])
    faces = np.array([[0, 1, 2]])
    hit = ray_mesh_hit(vertices, faces, [5e-7, 5e-7, 1], [0, 0, -1])
    assert_allclose(hit.point, [5e-7, 5e-7, 0], atol=1e-16)
    assert ray_mesh_hit(np.empty((0, 3)), np.empty((0, 3), dtype=int), [0, 0, 0], [1, 0, 0]) is None
    for bad_direction in ([0, 0, 0], [0, np.nan, 1]):
        with pytest.raises(ValueError):
            ray_mesh_hit(vertices, faces, [0, 0, 1], bad_direction)
    for bad_faces in ([[0, 1, 9]], [[0.5, 1, 2]], [[-1, 1, 2]]):
        with pytest.raises(ValueError):
            ray_mesh_hit(vertices, bad_faces, [0, 0, 1], [0, 0, -1])


def test_actual_tool_mesh_pick_returns_spindle_surface_in_flange_coordinates():
    path = Path(__file__).resolve().parents[1] / "assets/kr300_r2700_2/meshes/tool_asm2.stl"
    mesh = trimesh.load_mesh(path, process=False)
    # The authoritative tool visual uses this CAD-to-flange translation.
    vertices = np.asarray(mesh.vertices) - [1.79, 0, 1.91]
    hit = ray_mesh_hit(vertices, mesh.faces, [.264, 0, 1], [0, 0, -1])
    assert hit is not None
    assert_allclose(hit.point, [.264, 0, .291], atol=3e-8)
    assert_allclose(hit.normal, [0, 0, 1], atol=1e-10)
    assert_allclose(hit.point, hit.barycentric @ vertices[mesh.faces[hit.triangle_index]], atol=1e-15)


def test_world_pick_freezes_in_flange_and_follows_a_different_robot_pose():
    rng = np.random.default_rng(871)
    local_vertices = np.array([[.1, -.2, .04], [.5, -.2, .04], [.1, .2, .04]])
    local_pick = [.2, -.1, .04]
    for _ in range(20):
        first = pose(rng.normal(size=3), Rotation.random(random_state=rng).as_matrix())
        second = pose(rng.normal(size=3), Rotation.random(random_state=rng).as_matrix())
        world_vertices = local_vertices @ first[:3, :3].T + first[:3, 3]
        point_world = first[:3, :3] @ local_pick + first[:3, 3]
        normal_world = first[:3, 2]
        hit = ray_mesh_hit(world_vertices, [[0, 1, 2]], point_world+.6*normal_world, -normal_world)
        stored_point = world_to_parent(first, hit.point)
        stored_normal = world_to_parent_direction(first, hit.normal)
        assert_allclose(stored_point, local_pick, atol=1e-14)
        assert_allclose(stored_normal, [0, 0, 1], atol=1e-14)
        spec = {"parent_link": "flange", "xyz_m": stored_point.tolist(), "rpy_deg": [10, -20, 30]}
        before = copy.deepcopy(spec)
        world_tcp = second @ tcp_transform(spec)
        assert_allclose(world_tcp[:3, 3], second[:3, :3] @ local_pick+second[:3, 3], atol=1e-14)
        assert_allclose(parent_to_world(second, stored_point), world_tcp[:3, 3])
        assert_allclose(parent_to_world_direction(second, stored_normal), second[:3, 2])
        assert spec == before
    invalid = np.eye(4)
    invalid[0, 0] = 2
    with pytest.raises(ValueError, match="刚体"):
        world_to_parent(invalid, [0, 0, 0])


def test_three_point_circle_recovers_rotated_centres_radii_and_signed_axis():
    rng = np.random.default_rng(56)
    for _ in range(35):
        rotation = Rotation.random(random_state=rng).as_matrix()
        centre = rng.normal(size=3)
        radius = rng.uniform(.003, .25)
        angles = np.deg2rad([10, 115, 250])
        points = centre + radius*np.column_stack((np.cos(angles), np.sin(angles), np.zeros(3))) @ rotation.T
        circle = circle_from_points(*points)
        assert_allclose(circle["point_m"], centre, atol=2e-14)
        assert circle["radius_m"] == pytest.approx(radius, abs=2e-14)
        assert_allclose(circle["direction"], rotation[:, 2], atol=2e-13)
        reverse = circle_from_points(points[0], points[2], points[1])
        assert_allclose(reverse["point_m"], centre, atol=2e-14)
        assert_allclose(reverse["direction"], -rotation[:, 2], atol=2e-13)
        assert_allclose(point_feature(circle)["point_m"], centre, atol=2e-14)


@pytest.mark.parametrize("points", [([0, 0, 0], [0, 0, 0], [1, 0, 0]),
                                   ([0, 0, 0], [1, 0, 0], [2, 0, 0]),
                                   ([0, 0, 0], [1, 0, 0], [2, 1e-11, 0])])
def test_circle_rejects_coincident_collinear_and_near_collinear_points(points):
    with pytest.raises(ValueError):
        circle_from_points(*points)


def test_line_intersection_is_unique_and_skew_midpoints_are_never_accepted():
    first = line_from_points([.3, -.2, 1], [.3, .6, 1])
    second = line_from_points([-.5, .1, 1], [.7, .1, 1])
    assert_allclose(line_intersection(first, second)["point_m"], [.3, .1, 1], atol=1e-14)
    for second, message in ((line([0, 0, 0], [0, 1, 0]), "平行"),
                            (line([.3, 2, 1], [0, -1, 0]), "重合"),
                            (line([0, .1, 1.0002], [1, 0, 0]), "异面"),
                            (line([0, 0, 0], [1e-10, 1, 0]), "平行")):
        with pytest.raises(ValueError, match=message):
            line_intersection(first, second)
    with pytest.raises(ValueError):
        line_from_points([0, 0, 0], [0, 0, 0])
    with pytest.raises(ValueError):
        line_intersection(first, first, tolerance_m=0)


def test_frame_projects_x_preserves_signed_z_and_stays_right_handed():
    z_line, x_line = line([9, 0, 0], [0, 0, 5]), line([0, 7, 0], [1, 1, 4])
    for rz in (False, True):
        for rx in (False, True):
            frame = frame_from_features(point_feature([.4, .2, -.1]), z_line, x_line, rz, rx)
            rotation = Rotation.from_euler("xyz", frame["rpy_deg"], degrees=True).as_matrix()
            assert_allclose(rotation.T @ rotation, np.eye(3), atol=1e-14)
            assert np.linalg.det(rotation) == pytest.approx(1)
            assert_allclose(rotation[:, 2], [0, 0, -1 if rz else 1], atol=1e-14)
            assert_allclose(rotation[:, 0], np.array([1, 1, 0])/np.sqrt(2)*(-1 if rx else 1), atol=1e-14)
            assert_allclose(feature_axis(frame, "-Z")["direction"], -rotation[:, 2])
    with pytest.raises(ValueError, match="平行"):
        frame_from_features([0, 0, 0], z_line, line([0, 0, 0], [1e-12, 0, 1]))


def test_feature_json_round_trip_preserves_names_provenance_and_independent_storage():
    point = dict(point_feature([.1, .2, .3]), id="p_1", name="刀尖候选")
    axis = dict(line_from_points(point, [.1, .2, .4]), id="axis_1", name="主轴方向")
    frame = dict(frame_from_features(point, axis, line([0, 0, 0], [1, 0, 0])), id="tcp_frame", name="刀具坐标系")
    axis["direction"] = [0, 0, 8]
    features = [point, axis, frame]
    before = copy.deepcopy(features)
    result = validate_features(features)
    assert features == before
    assert result[1]["direction"] == [0, 0, 1]
    assert json.loads(json.dumps(result, ensure_ascii=False)) == result
    result[2]["source"]["origin_feature_id"] = "changed"
    assert features == before
    for bad in ([point, point], [dict(point, id="../bad")], [dict(axis, direction=[0, 0, 0])],
                [dict(frame, rpy_deg=[0, np.nan, 0])], [dict(point, source={"bad": float("inf")})]):
        with pytest.raises(ValueError):
            validate_features(bad)


def test_tcp_validation_checks_optional_links_and_does_not_mutate_specs():
    spec = {"parent_link": "flange", "xyz_m": [.264, 0, -.384], "rpy_deg": [90, 15, -40],
            "source": {"feature_name": "刀尖", "feature_id": "tcp_frame"}}
    model = SimpleNamespace(urdf=SimpleNamespace(link_map={"flange": object()}))
    before = copy.deepcopy(spec)
    normalized = validate_tcp(spec, model)
    assert normalized == spec == before
    assert normalized is not spec and normalized["source"] is not spec["source"]
    assert validate_tcp(spec, {"flange"}) == spec
    assert validate_tcp(spec, allowed_links=["flange"]) == spec
    matrix = tcp_transform(spec)
    assert_allclose(matrix[:3, 3], spec["xyz_m"])
    assert_allclose(matrix[:3, :3], Rotation.from_euler("xyz", spec["rpy_deg"], degrees=True).as_matrix())
    for bad in (dict(spec, parent_link=""), dict(spec, xyz_m=[0, 1]),
                dict(spec, rpy_deg=[0, 0, float("inf")])):
        with pytest.raises(ValueError):
            validate_tcp(bad)
    with pytest.raises(ValueError, match="不存在"):
        validate_tcp(dict(spec, parent_link="missing"), model)
    with pytest.raises(ValueError, match="允许"):
        validate_tcp(spec, allowed_links={"robot_base"})
    assert_allclose(normalize_line(line([0, 0, 0], [1e200, 0, 0]))["direction"], [1, 0, 0])
