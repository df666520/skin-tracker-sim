from types import SimpleNamespace

import numpy as np
import pytest
import trimesh

from skin_tracker.collision import CollisionObject
from skin_tracker.detection import validate_detection
from skin_tracker.multistation_geometry import _FrozenGeometry, validate_workpiece_clearance_mm


FREE_BEAM = ([0., 1., 1.], [1., 1., 1.])
MODEL = SimpleNamespace(config={"rail_joint": "rail"},
                        _ancestors=lambda link: set() if link == "floor_link" else {"rail"},
                        transform=lambda link: np.eye(4))


def box(identifier, x=0., *, robot=False, link=None):
    transform = np.eye(4)
    transform[0, 3] = x
    return CollisionObject(identifier, identifier, trimesh.creation.box(extents=[.01] * 3),
                           transform, "robot" if robot else "environment", link)


def make_check(objects, clearance_mm):
    offsets = {obj.id: obj.transform.copy() for obj in objects if obj.link}
    return _FrozenGeometry(tuple(objects), (), offsets, validate_detection({}), clearance_mm)(MODEL)


@pytest.mark.parametrize("workpiece", ["workpiece:0", "external:workpiece", "/assets/workpiece/demo/panel"])
def test_rejects_only_selected_skin_clearance_and_reports_real_distance(workpiece):
    arm = box("arm", robot=True, link="robot:arm")
    objects = [arm, box(workpiece, .014)]
    assert make_check(objects, 3.)(*FREE_BEAM, "transfer") is None
    limit = make_check(objects, 4.)
    msg = limit(*FREE_BEAM, "transfer")
    assert "工件安全距离不足" in msg and "4.00 mm" in msg and "大于 4 mm" in msg
    assert limit(*FREE_BEAM, "cut") is None
    assert make_check(objects, 0.)(*FREE_BEAM, "transfer") is None


def test_uses_mesh_distance_despite_overlapping_bounding_boxes():
    arm, skin = box("arm", robot=True), box("workpiece:0")
    arm.mesh = trimesh.Trimesh(vertices=[[0, 0, 0], [.02, 0, 0], [0, .02, 0]], faces=[[0, 1, 2]])
    skin.mesh = trimesh.Trimesh(vertices=[[.02, .02, 0], [.02, .009, 0], [.009, .02, 0]], faces=[[0, 1, 2]])
    assert make_check([arm, skin], 6.)(*FREE_BEAM, "transfer") is None
    assert "6.36 mm" in make_check([arm, skin], 7.)(*FREE_BEAM, "transfer")


def test_independent_of_fixture_support_self_collision_and_beam():
    skin = box("workpiece:0", .050)
    arm = box("arm", robot=True, link="robot:arm")
    near_fixture = box("workpiece:1", -.013)
    fixed_base = box("fixed_base", .064, robot=True, link="robot:floor_link")
    check = make_check([arm, near_fixture, skin, fixed_base], 10.)
    assert check(*FREE_BEAM, "transfer") is None
    # The ray lies 2 mm above the real skin and inside its 10 mm margin.
    assert check([.05, -.02, .007], [.05, .02, .007], "transfer") is None
    assert "光路遮挡" in check([.05, -.02, 0.], [.05, .02, 0.], "transfer")
    assert "碰撞" in make_check([arm, box("workpiece:1", .005), skin], 10.)(*FREE_BEAM, "transfer")
    assert "碰撞" in make_check([arm, box("arm2", .005, robot=True), skin], 10.)(*FREE_BEAM, "transfer")
    assert "碰撞" in make_check([arm, box("workpiece:0", .005)], 10.)(*FREE_BEAM, "transfer")


def test_missing_panel_fails_with_positive_clearance():
    objects = [box("arm", robot=True), box("/assets/workpiece/demo/support0", 3.)]
    with pytest.raises(ValueError, match="缺少工件网格"):
        make_check(objects, 1.)
    assert make_check(objects, 0.)(*FREE_BEAM, "transfer") is None


@pytest.mark.parametrize("value", [-1., float("inf"), float("nan"), True, "3"])
def test_invalid_clearance(value):
    with pytest.raises(ValueError, match="工件安全距离"):
        validate_workpiece_clearance_mm(value)
