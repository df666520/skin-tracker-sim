"""Actual triangle obstructions on a finite, rigidly transformed laser beam."""
from dataclasses import dataclass

import numpy as np
from numpy.testing import assert_allclose
import pytest
from scipy.spatial.transform import Rotation
import trimesh

from skin_tracker import visibility
from skin_tracker.visibility import check_occlusion


@dataclass
class Object:
    id: str
    label: str
    mesh: trimesh.Trimesh
    transform: np.ndarray
    category: str = "robot"
    link: str | None = None


def box(xyz, size=(1., 1., 1.), *, name="obstacle", category="robot"):
    transform = np.eye(4)
    transform[:3, 3] = xyz
    return Object(name, "障碍 " + name, trimesh.creation.box(extents=size), transform, category, "body")


def test_clear_segment_and_obstacle_outside_finite_segment():
    for objects in ([], [box([0, 2, 0])], [box([3, 0, 0])], [box([-3, 0, 0])]):
        result = check_occlusion([-1, 0, 0], [1, 0, 0], objects)
        assert not result.blocked
        assert result.object_id is None and result.point_world is None and result.distance_m is None


def test_nearest_actual_surface_independent_of_input_order_and_facing():
    near, far = box([0, 0, 0], name="near"), box([1.5, 0, 0], name="far")
    for objects in ([near, far], [far, near]):
        result = check_occlusion([-2, 0, 0], [3, 0, 0], objects)
        assert result.blocked and result.object_id == "near" and result.label == "障碍 near"
        assert result.category == "robot" and result.link == "body"
        assert result.distance_m == pytest.approx(1.5)
        assert_allclose(result.point_world, [-.5, 0, 0])
        assert not result.inside and result.triangle_index is not None
    reverse = check_occlusion([3, 0, 0], [-2, 0, 0], [near, far])
    assert reverse.object_id == "far"
    assert_allclose(reverse.point_world, [2, 0, 0])


def test_rigid_transform_gives_world_hit_and_does_not_mutate_mesh():
    obstacle = box([1., -2., 3.])
    rotation = Rotation.from_euler("xyz", [21, -37, 63], degrees=True).as_matrix()
    obstacle.transform[:3, :3] = rotation
    original = obstacle.mesh.vertices.copy()
    start = rotation @ [-2., .13, .21] + obstacle.transform[:3, 3]
    end = rotation @ [2., .13, .21] + obstacle.transform[:3, 3]
    result = check_occlusion(start, end, [obstacle])
    assert result.distance_m == pytest.approx(1.5)
    assert_allclose(result.point_world, rotation @ [-.5, .13, .21] + obstacle.transform[:3, 3], atol=1e-13)
    assert_allclose(obstacle.mesh.vertices, original)
    obstacle.transform[2, 3] += 10.
    assert not check_occlusion(start, end, [obstacle]).blocked


def test_endpoint_margins_only_exclude_local_distance_not_entire_assembly():
    emitter = box([0, 0, 0], size=(.002, .002, .002), name="window", category="tracker")
    receiver = box([1, 0, 0], size=(.002, .002, .002), name="receiver", category="sts")
    objects = [emitter, receiver]
    assert check_occlusion([0, 0, 0], [1, 0, 0], objects).inside
    assert not check_occlusion([0, 0, 0], [1, 0, 0], objects,
                               start_margin_m=.002, end_margin_m=.002).blocked
    sts_body = box([.8, 0, 0], size=(.02, .02, .02), name="sts_body", category="sts")
    result = check_occlusion([0, 0, 0], [1, 0, 0], [*objects, sts_body],
                             start_margin_m=.002, end_margin_m=.002)
    assert result.object_id == "sts_body"
    assert result.distance_m == pytest.approx(.79)
    # A margin ending exactly on a surface still includes the surface.
    result = check_occlusion([0, 0, 0], [1, 0, 0], [emitter], start_margin_m=.001)
    assert result.blocked and result.distance_m == pytest.approx(.001)


def test_inside_volume_detected_even_without_any_surface_in_segment():
    obstacle = box([0, 0, 0], size=(2, 2, 2))
    result = check_occlusion([0, 0, 0], [.2, .1, .3], [obstacle], start_margin_m=.01)
    assert result.blocked and result.inside and result.triangle_index is None
    assert result.distance_m == pytest.approx(.01)
    direction = np.array([.2, .1, .3]) / np.linalg.norm([.2, .1, .3])
    assert_allclose(result.point_world, direction * .01)
    assert not check_occlusion([0, 0, 0], [.2, .1, .3], [obstacle], check_inside=False).blocked


def test_stl_triangle_soup_is_welded_only_privately_for_inside_test():
    obstacle = box([0, 0, 0])
    triangles = obstacle.mesh.triangles.copy()
    obstacle.mesh = trimesh.Trimesh(vertices=triangles.reshape(-1, 3),
        faces=np.arange(len(triangles) * 3).reshape(-1, 3), process=False)
    assert not obstacle.mesh.is_watertight
    result = check_occlusion([0, 0, 0], [.1, 0, 0], [obstacle])
    assert result.inside
    assert not obstacle.mesh.is_watertight and len(obstacle.mesh.vertices) == 36
    obstacle.mesh.vertices += [0, 5, 0]
    assert not check_occlusion([0, 0, 0], [.1, 0, 0], [obstacle]).blocked


def test_closed_shell_cavity_is_clear_until_beam_reaches_its_actual_wall():
    outer = trimesh.creation.box(extents=[2., 2., 2.])
    cavity = trimesh.creation.box(extents=[1., 1., 1.])
    cavity.invert()
    mesh = trimesh.util.concatenate([outer, cavity])
    obstacle = Object("shell", "空心外壳", mesh, np.eye(4))
    assert mesh.is_watertight
    assert not check_occlusion([-.1, .1, .2], [.1, .1, .2], [obstacle]).blocked
    result = check_occlusion([-.1, .1, .2], [.7, .1, .2], [obstacle])
    assert result.blocked and not result.inside
    assert result.distance_m == pytest.approx(.6)
    assert_allclose(result.point_world, [.5, .1, .2])


def test_open_mesh_blocks_surface_without_inventing_solid_volume():
    mesh = trimesh.Trimesh(vertices=[[0, -1, -1], [0, 1, -1], [0, 0, 1]],
                           faces=[[0, 1, 2]], process=False)
    obj = {"id": "sheet", "label": "薄片", "mesh": mesh, "transform": np.eye(4)}
    for start, end in (([-1, 0, 0], [1, 0, 0]), ([1, 0, 0], [-1, 0, 0])):
        result = check_occlusion(start, end, [obj])
        assert result.blocked and not result.inside
        assert result.distance_m == pytest.approx(1.)
        assert_allclose(result.point_world, [0, 0, 0])
    assert not check_occlusion([-1, 0, 0], [-.2, 0, 0], [obj]).blocked


def test_no_rtree_fallback_detects_surfaces_and_closed_interiors(monkeypatch):
    monkeypatch.setattr(visibility, "_rtree", None)
    obstacle = box([0, 0, 0])
    result = check_occlusion([-1, .1, .2], [1, .1, .2], [obstacle])
    assert result.distance_m == pytest.approx(.5)
    assert_allclose(result.point_world, [-.5, .1, .2])
    assert check_occlusion([0, 0, 0], [.1, .1, .1], [obstacle]).inside
    assert not check_occlusion([0, 1, 0], [.1, 1, .1], [obstacle]).blocked


@pytest.mark.parametrize("start,end,kwargs", [
    ([0, 0, 0], [0, 0, 0], {}),
    ([0, 0, np.nan], [1, 0, 0], {}),
    ([0, 0, 0], [np.inf, 0, 0], {}),
    ([0, 0], [1, 0, 0], {}),
    ([0, 0, 0], [1, 0, 0], {"start_margin_m": -1}),
    ([0, 0, 0], [1, 0, 0], {"end_margin_m": np.nan}),
    ([0, 0, 0], [1, 0, 0], {"start_margin_m": True}),
    ([0, 0, 0], [1, 0, 0], {"start_margin_m": .4, "end_margin_m": .6}),
])
def test_invalid_beam_never_returns_false_clear(start, end, kwargs):
    with pytest.raises(ValueError):
        check_occlusion(start, end, [], **kwargs)


@pytest.mark.parametrize("kind", ["scale", "reflection", "nan", "projective"])
def test_nonrigid_object_transforms_rejected(kind):
    obstacle = box([0, 0, 0])
    if kind == "scale":
        obstacle.transform[0, 0] = 2.
    elif kind == "reflection":
        obstacle.transform[0, 0] = -1.
    elif kind == "nan":
        obstacle.transform[0, 3] = np.nan
    else:
        obstacle.transform[3, 0] = .1
    with pytest.raises(ValueError, match="刚体"):
        check_occlusion([-1, 0, 0], [1, 0, 0], [obstacle])


def test_empty_mesh_and_invalid_mesh_are_distinguished():
    obstacle = box([0, 0, 0])
    obstacle.mesh = trimesh.Trimesh(vertices=np.empty((0, 3)), faces=np.empty((0, 3), int))
    assert not check_occlusion([-1, 0, 0], [1, 0, 0], [obstacle]).blocked
    obstacle.mesh = trimesh.Trimesh(vertices=[[0, 0, np.nan], [1, 0, 0], [0, 1, 0]],
                                  faces=[[0, 1, 2]], process=False)
    with pytest.raises(ValueError, match="有限"):
        check_occlusion([-1, 0, 0], [1, 0, 0], [obstacle])
