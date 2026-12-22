"""Per-sample reuse must preserve optical alignment and every collision frame."""
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh

from skin_tracker import attachment, optics as optics_module
from skin_tracker.collision import CollisionObject
from skin_tracker.config import ROOT, load_config
from skin_tracker.model import WorkcellModel
from skin_tracker.multistation_engine import _nearby_aim
from skin_tracker.multistation_geometry import _FrozenGeometry, _frame
from skin_tracker.scene_geometry import translation
from skin_tracker.tracker import aim_tracking_pair


@pytest.fixture
def model():
    return WorkcellModel(load_config(ROOT / "configs/kl4000_scene.json"))


def _parent_checks(monkeypatch):
    original = attachment._pose
    calls = []

    def validate(matrix, label):
        if label == "parent_T":
            calls.append(matrix)
        return original(matrix, label)

    monkeypatch.setattr(attachment, "_pose", validate)
    monkeypatch.setattr(optics_module, "_pose", validate)
    return calls


def test_nearby_aim_reuses_parents_without_changing_custom_fk_or_angles(model, monkeypatch):
    sts, tracker = model.attachment, model.tracker_device
    tracker.auto_aim = True
    optics = model.optics, tracker.optics
    parents = model.transform(sts.parent_link), tracker.parent_transform
    axes = tuple(o.axis_vector for o in optics)
    limits = np.array([m.joint_limits(i) for m in (sts, tracker.mechanism) for i in range(2)]).T
    a, b = aim_tracking_pair(model.optics, parents[0], tracker, np.deg2rad(sts.spec["initial_joint_deg"]))
    prior = SimpleNamespace(sts=np.array([a.yaw, a.pitch]) + .003,
                            tracker=np.array([b.yaw, b.pitch]) - .004)
    original = sts.cfg, tracker.angles
    checks = _parent_checks(monkeypatch)
    # A public pose callback always validates each finite-difference evaluation.
    custom = tuple(SimpleNamespace(pose=lambda p, q, o=o: o.pose(p, q)) for o in optics)
    expected = _nearby_aim(custom, parents, axes, limits, prior)
    assert expected is not None and len(checks) > 2
    checks.clear()
    result = _nearby_aim(optics, parents, axes, limits, prior)
    assert len(checks) == 2
    np.testing.assert_array_equal(result, expected)
    np.testing.assert_array_equal((sts.cfg, tracker.angles), original)

    invalid = parents[0].copy()
    invalid[3, 3] = 2.
    with pytest.raises(ValueError, match="parent_T"):
        _nearby_aim(optics, (invalid, parents[1]), axes, limits, prior)


def test_safety_refreshes_all_link_poses_once_per_sample(model, monkeypatch):
    sts, tracker = model.attachment, model.tracker_device
    links = [f"{kind}:{name}" for kind, mech in (("sts", sts), ("tracker", tracker.mechanism))
             for name in mech.urdf.link_map]
    objects = tuple(CollisionObject(link, link, trimesh.creation.box(extents=[.001]*3),
                                    np.eye(4), "robot", link) for link in links)
    offsets = {link: translation([.1*i, .02, -.03]) for i, link in enumerate(links)}
    check = _FrozenGeometry(objects, (), offsets, {}, check_beam=False)(model)
    checks = _parent_checks(monkeypatch)
    for delta in (0., .1):
        model.update(model.config["initial_rail_m"] + delta, model.config["initial_arm_deg"])
        sts.update([delta, -delta])
        tracker.set_position(tracker.position + [delta, 0., 0.])
        tracker.update([-delta, delta])
        expected = [_frame(model, link) @ offsets[link] for link in links]
        checks.clear()
        check(None, None, "cut")
        assert len(checks) == 2
        np.testing.assert_array_equal([obj.transform for obj in check.objects], expected)


def test_custom_world_transform_keeps_its_link_callback():
    calls = []

    def transform(parent, name):
        calls.append(name)
        return parent @ translation([len(calls), 0., 0.])

    mechanism = SimpleNamespace(parent_link="base", world_transform=transform)
    model = SimpleNamespace(attachment=mechanism, transform=lambda name: np.eye(4))
    roots = {}
    for i, name in enumerate(("fixed", "head"), 1):
        pose = _frame(model, f"sts:{name}", roots)
        assert pose[0, 3] == i
    assert calls == ["fixed", "head"]
