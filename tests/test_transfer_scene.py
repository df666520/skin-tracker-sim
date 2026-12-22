from types import SimpleNamespace

import numpy as np
import pytest
import trimesh

from skin_tracker import transfer_scene
from skin_tracker.collision import CollisionObject
from skin_tracker.config import ROOT, load_config
from skin_tracker.detection import validate_detection
from skin_tracker.model import WorkcellModel
from skin_tracker.multistation_geometry import _FrozenGeometry, paper_collision_factory
from skin_tracker.tracker import aim_tracking_pair


@pytest.fixture(scope="module")
def poses():
    cfg = load_config(ROOT / "configs/kl4000_scene.json")
    model = WorkcellModel(cfg)
    sim = SimpleNamespace(config=cfg, model=model, rail=cfg["initial_rail_m"],
                          arm=np.array(cfg["initial_arm_deg"]), tracker=np.array(cfg["tracker_position_m"]),
                          detection=SimpleNamespace(settings=validate_detection({})))
    angles = np.deg2rad(cfg["attached_target"]["initial_joint_deg"])
    records = []
    for rail_increment, arm_increment in [(0., 0.), (.021, 1.4)]:
        sim.rail += rail_increment
        sim.arm[0] += arm_increment
        model.update(sim.rail, sim.arm)
        a, b = aim_tracking_pair(model.optics, model.transform(model.attachment.parent_link),
                                 model.tracker_device, angles)
        assert a.reachable and b.reachable
        sim.yaw, sim.pitch = angles = [a.yaw, a.pitch]
        records.append(transfer_scene.capture_endpoint(sim))
    return sim, records


def test_real_tracking_solution_continues_from_each_parent_and_matches_goal_capture(poses):
    sim, (start, goal) = poses
    observed = []

    def factory(model):
        def check(emit, recv, phase):
            assert phase == "transfer"
            np.testing.assert_allclose(emit, model.tracker_device.optical_center)
            observed.append((emit.copy(), recv.copy()))
        return check

    scene = transfer_scene.TransferScene(sim.config, factory, start, goal)
    qmid = (scene.start + scene.goal) / 2
    first, error = scene.validate_state(scene.start, None)
    assert error is None
    mid, error = scene.validate_state(qmid, first)
    assert error is None
    last, error = scene.validate_state(scene.goal, mid)
    assert error is None
    for key in ("sts_rad", "tracker_rad", "tcp_world_m"):
        np.testing.assert_allclose(last[key], goal[key])
    assert len(observed) == 3
    assert not np.allclose(observed[0][1], observed[-1][1])
    qmid[0] = scene.upper[0] + .1
    assert "超出" in scene.validate_state(qmid, first)[1]


def test_wrong_optical_axis_and_discontinuous_head_are_rejected(poses):
    sim, (start, goal) = poses
    wrong = {**goal, "sts_rad": (np.array(goal["sts_rad"]) + .05).tolist()}
    scene = transfer_scene.TransferScene(sim.config, lambda _: lambda *args: None, start, wrong)
    assert "未对准" in scene.validate_state(scene.goal, None)[1]
    prior = {**start, "sts_rad": (np.array(start["sts_rad"]) + np.pi).tolist()}
    assert "不连续" in scene.validate_state(scene.start, prior)[1]
    with pytest.raises(ValueError, match="光学关节不同"):
        transfer_scene.TransferScene(sim.config, lambda _: None, start, prior)


def test_blocker_near_emitter_is_checked_despite_disabled_display_and_trim(poses, monkeypatch):
    sim, (start, goal) = poses
    model = sim.model
    emitter = model.tracker_device.optical_center
    receiver = model.optics.pose(model.transform(model.attachment.parent_link))[:3, 3]
    beam = receiver - emitter
    obstacle = trimesh.creation.box(extents=[.0002] * 3)
    obstacle.apply_translation(emitter + .0008 * beam / np.linalg.norm(beam))
    obj = CollisionObject("block", "窗口外障碍", obstacle)
    snapshot = _FrozenGeometry((obj,), (), {}, validate_detection({
        "collision": False, "occlusion": False, "start_margin_mm": 80., "end_margin_mm": 80.
    }))
    monkeypatch.setattr(transfer_scene, "capture_safety", lambda _: snapshot)
    cfg, frozen = transfer_scene.capture_transfer_scene(sim)
    scene = transfer_scene.TransferScene(cfg, frozen, start, goal)
    assert scene.validate_state(scene.goal, None) == (None, "光路遮挡：窗口外障碍")
    paper_scene = transfer_scene.TransferScene(cfg, paper_collision_factory(frozen), start, goal)
    record, reason = paper_scene.validate_state(paper_scene.goal, None)
    assert reason is None and record["sts_rad"] == goal["sts_rad"]
    assert scene.validate_state(scene.goal, None) == (None, "光路遮挡：窗口外障碍")
    assert snapshot.settings["start_margin_mm"] == 80.


def test_workpiece_clearance_is_frozen_for_each_plan(poses, monkeypatch):
    sim, _ = poses
    snapshot = _FrozenGeometry((), (), {}, validate_detection({}))
    monkeypatch.setattr(transfer_scene, "capture_safety", lambda _: snapshot)
    monkeypatch.setitem(sim.config, transfer_scene.WORKPIECE_CLEARANCE_KEY, 15.5)
    _, first = transfer_scene.capture_transfer_scene(sim)
    monkeypatch.setitem(sim.config, transfer_scene.WORKPIECE_CLEARANCE_KEY, 0.)
    _, second = transfer_scene.capture_transfer_scene(sim)
    assert first.workpiece_clearance_mm == 15.5
    assert second.workpiece_clearance_mm == snapshot.workpiece_clearance_mm == 0.
