from types import SimpleNamespace as NS

import numpy as np
import pytest

from skin_tracker.multistation_playback import MultiStationPlayback


class Tracker:
    def __init__(self):
        self.angles = np.zeros(2)
        self.auto_aim = True

    def update(self, angles):
        self.angles = angles.copy()


@pytest.fixture
def player():
    sim = NS(model=NS(attachment=object(), tracker_device=Tracker()), playing=False, entry=None,
             transfer=None, execution=NS(active=False, paused=False), tcp_drag=NS(enabled=False),
             path_manager=NS(active=False), calibration=NS(active=False), multistation=NS(active=False),
             closed_loop=NS(comparison=NS(active=False)), rail=0., arm=np.zeros(6), yaw=0., pitch=0.,
             auto=True, dirty=False, phase="手动")
    return MultiStationPlayback(sim)


def record(i, phase=None):
    fields = dict(rail_m=i*.01, arm_deg=[i]*6, sts_rad=[i*.02, -i*.02],
                  tracker_rad=[i*.03, -i*.03], tcp_world_m=[i*.001, 0., 0.])
    if phase:
        fields["phase"] = phase
    return fields


def plan():
    return dict(success=True, segments=[
        dict(station_name="S1", samples=[record(0), record(1)]),
        dict(station_name="S3", samples=[record(5), record(6)])],
        transfers=[dict(samples=[record(1, "retract"), record(2, "retract"), record(3, "transfer"),
                                 record(4, "approach"), record(5, "approach")])])


def test_replays_only_recorded_poses_and_renders_all_stages_even_at_fast_speed(player):
    data = plan()
    player.speed = 8
    player.start(data)
    data["segments"][0]["samples"][1]["arm_deg"][0] = 800  # replay owns its timeline
    sim = player.sim
    seen = []
    for _ in range(30):
        if not player.tick(.1):
            break
        i = int(sim.arm[0])
        seen.append((i, player.sample_phase))
        assert sim.rail == pytest.approx(i*.01)
        np.testing.assert_array_equal(sim.arm, [i]*6)
        np.testing.assert_allclose([sim.yaw, sim.pitch], [i*.02, -i*.02])
        np.testing.assert_allclose(sim.model.tracker_device.angles, [i*.03, -i*.03])
        assert player.use_recorded_angles and sim.auto and sim.model.tracker_device.auto_aim
    assert seen == [(0,"cut"), (1,"cut"), (1,"retract"), (2,"retract"), (3,"transfer"),
                    (4,"approach"), (5,"approach"), (5,"cut"), (6,"cut")]
    assert not player.active and not player.use_recorded_angles and player.progress == 1.
    assert player.sample_phase is None and "完成" in sim.phase


def test_pause_resume_and_manual_stop_keep_robot_and_release_old_motion_token(player):
    player.start(plan())
    token = player.motion_token
    player.tick(.05)
    player.tick(.05)
    player.pause("检测到碰撞")
    assert player.paused and player.active and player.use_recorded_angles
    assert "碰撞" in player.status and player.motion_token is None
    original = player.sim.arm.copy()
    assert player.tick(2.)
    np.testing.assert_array_equal(player.sim.arm, original)
    player.resume()
    assert not player.paused and player.motion_token is not token
    player.stop("已切换到手动操作")
    np.testing.assert_array_equal(player.sim.arm, original)
    assert not player.tick(1.) and not player.active and player.progress == 0.
    assert player.motion_token is None and player.sample_phase is None


def assignment():
    cuts = [dict(kind="line", station_name=f"S{station}", rail_m=rail,
                 samples=[{**record(point, "cut"), "rail_m": rail} for point in points])
            for station, rail, points in [(0, .1, [1, 2]), (1, .9, [3, 4, 5])]]
    return dict(success=True, planning_mode="line_assignment", transitions_checked=False,
                segments=cuts, transfers=[])


def test_assignment_replays_only_selected_cut_at_its_station(player):
    data = assignment()
    player.start_segment(data, 1)
    assert player.sim.arm[0] == 3 and player.sim.rail == .9
    seen = []
    while player.active:
        player.tick(1 / 30)
        i = player.sim.arm[0]
        assert player.sample_phase == "cut" and player.sim.rail == .9
        np.testing.assert_allclose([player.sim.yaw, player.sim.pitch], [i*.02, -i*.02])
        np.testing.assert_allclose(player.sim.model.tracker_device.angles, [i*.03, -i*.03])
        seen.append(i)
    assert seen == [3, 4, 5] and player.progress == 1.
    assert "单段回放完成" in player.sim.phase


def test_paper_segment_plays_discrete_locations(player):
    data = assignment()
    data["solver_mode"] = "mdg_paper"
    data["segments"][1]["kind"] = "path"
    player.start_segment(data, 1)
    assert "离散刀位" in player.status and player.sim.rail == .9


def test_assignment_rejects_full_playback_invalid_selection_and_traverse(player):
    data = assignment()
    data["segments"] = data["segments"][:1]
    # Even a one-segment assignment has no checked entry or exit motion.
    with pytest.raises(ValueError, match="单段"):
        player.start(data)
    with pytest.raises(ValueError, match="选择"):
        player.start_segment(data, -1)
    data["segments"][0]["samples"][1]["phase"] = "transfer"
    with pytest.raises(ValueError, match="切削样点"):
        player.start_segment(data, 0)
    data["segments"][0]["samples"][1].update(phase="cut", rail_m=1.)
    with pytest.raises(ValueError, match="同一站位"):
        player.start_segment(data, 0)
    assert not player.sim.dirty and not player.active


def test_independent_operations_replay_first_entry_same_station_transfer_and_final_exit(player):
    data = plan()
    data["segments"][1]["station_name"] = "S1"
    def move(items):
        return dict(samples=[record(i, kind) for i, kind in items])
    data["entry"] = move([(-2, "approach"), (-1, "approach"), (0, "lead_in")])
    data["transfers"] = [move([(1, "lead_out"), (2, "retract"), (3, "transfer"),
                               (4, "approach"), (5, "lead_in")])]
    data["exit"] = move([(6, "lead_out"), (7, "lead_out"), (8, "retract")])
    player.speed = 8
    player.start(data)
    assert player.sim.arm[0] == -2 and player.sample_phase == "approach"
    seen = []
    while player.active:
        player.tick(.1)
        if not seen or seen[-1] != player.sample_phase:
            seen.append(player.sample_phase)
    assert seen == ["approach", "lead_in", "cut", "lead_out", "retract", "transfer",
                    "approach", "lead_in", "cut", "lead_out", "retract"]
    assert player.sim.arm[0] == 8 and "末段已抬刀" in player.status
    data["entry"]["samples"][-1]["tracker_rad"] = [1, 1]
    with pytest.raises(ValueError, match="不连续"):
        player.start(data)
    assert player.sim.arm[0] == 8


def test_rejects_concurrent_motion_invalid_samples_and_unjoined_paths_before_moving(player):
    data = plan()
    player.sim.calibration.active = True
    with pytest.raises(ValueError, match="结束"):
        player.start(data)
    player.sim.calibration.active = False
    data["transfers"][0]["samples"][-1]["sts_rad"][0] += .1
    with pytest.raises(ValueError, match="不连续"):
        player.start(data)
    data = plan()
    data["segments"][-1]["samples"][-1]["arm_deg"][2] = np.nan
    with pytest.raises(ValueError, match="数据无效"):
        player.start(data)
    assert not player.active and not player.sim.dirty


def test_resume_rejects_stale_pose_and_legacy_transfer_without_subphases(player):
    data = plan()
    for sample in data["transfers"][0]["samples"]:
        del sample["phase"]
    player.start(data)
    for _ in range(3):
        player.tick(.1)
    assert player.sample_phase == "transfer" and "站间转移" in player.status
    player.pause()
    player.sim.rail += .1
    with pytest.raises(ValueError, match="位姿已改变"):
        player.resume()
    assert not player.active and not player.tick(.5)


def test_two_station_urdf_replay_keeps_both_optical_axes_on_beam(player):
    from skin_tracker.config import ROOT, load_config
    from skin_tracker.model import WorkcellModel
    from skin_tracker.multistation_engine import _Planner, validate_settings
    from skin_tracker.multistation_graph import prepare_contour

    cfg = load_config(ROOT / "configs/kl4000_scene.json")
    rail = cfg["initial_rail_m"]
    cfg.update(stations_m=[rail, rail+.01], station_names=["S1", "S2"])
    sim = player.sim
    sim.model = WorkcellModel(cfg)
    target = sim.model.tcp_transform.copy()
    poses = np.repeat(target[None], 4, axis=0)
    for p, offset in zip(poses, [(0,0), (.003,0), (.003,.003), (0,.003)]):
        p[:3,3] += target[:3,:2] @ offset
    poses, arc = prepare_contour(poses, closed=True)
    settings = validate_settings(dict(gamma_step_deg=180., retract_mm=5., min_length_mm=0.))
    planner = _Planner(cfg, poses, arc, settings, lambda _:lambda *args:None, None, None)
    planner.coarse()
    assert np.isfinite(planner.validate_cut(0,0,1)) and np.isfinite(planner.validate_cut(2,1,4))
    assert planner.transition(1,0,2)
    first, last = planner.cut_paths[0,0,1], planner.cut_paths[2,1,4]
    move = planner.transfers[1,0,2]
    entry = planner.lead_path(0, 0, "start")
    exit_move = planner.lead_path(2, 4, "end")
    plan = dict(success=True, segments=[dict(station_name=station, samples=[s.record() for s in cut])
                                        for station, cut in zip(("S1", "S2"), (first, last))],
                entry=planner.motion_record(entry), exit=planner.motion_record(exit_move),
                transfers=[planner.motion_record(move)])
    player.start(plan)
    reached = set()
    for state in [*entry, *first, *move, *last, *exit_move]:
        assert player.tick(1/30)
        sim.model.update(sim.rail, sim.arm)
        sim.model.attachment.update([sim.yaw, sim.pitch])
        np.testing.assert_allclose(sim.model.tcp_transform, state.pose, atol=1e-12)
        sts, tracker = sim.model.optics, sim.model.tracker_device
        parent = sim.model.transform(sim.model.attachment.parent_link)
        beam = sts.pose(parent)[:3,3] - tracker.optical_center
        beam /= np.linalg.norm(beam)
        np.testing.assert_allclose(tracker.optics.direction(tracker.parent_transform), beam, atol=1e-8)
        np.testing.assert_allclose(sts.direction(parent), -beam, atol=1e-8)
        reached.add(player.sample_phase)
    assert reached == {"cut", "retract", "transfer", "approach", "lead_in", "lead_out"}
    assert player.progress == 1. and not player.active
