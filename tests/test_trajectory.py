"""Numerical checks of the actual URDF, bounded IK and sampled execution paths."""
import copy
from threading import Event

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest
from scipy.spatial.transform import Rotation

from skin_tracker.config import DEFAULT_CONFIG, KR300_CONFIG, load_config
from skin_tracker.model import WorkcellModel
from skin_tracker.trajectory import RobotKinematics, plan_path


def make_model(path=KR300_CONFIG):
    config = load_config(path)
    config.pop("attached_target", None)
    config.pop("tracker_mechanism", None)
    config["tool_tcp"] = {"parent_link": "flange", "xyz_m": [.264, -.032, -.384],
                          "rpy_deg": [172., 13., -24.]}
    return WorkcellModel(config)


@pytest.fixture(scope="module")
def robot():
    return make_model()


def test_fk_matches_real_urdf_random_rail_arm_and_tcp_without_mutating_model(robot):
    kin = RobotKinematics(robot)
    rng = np.random.default_rng(571)
    for _ in range(18):
        q = np.rad2deg(rng.uniform(kin.lower_rad + .05, kin.upper_rad - .05))
        rail = rng.uniform(*kin.rail_limits_m)
        robot.update(rail, q)
        before = robot.urdf.cfg.copy()
        assert_allclose(kin.pose(rail, q), robot.tcp_transform, atol=3e-13)
        kin.pose(rail, q + .01)
        assert_array_equal(robot.urdf.cfg, before)
    snapshot = kin.pose(rail, q)
    original = robot.tcp_spec
    robot.set_tcp({"parent_link": "flange", "xyz_m": [0, 0, 0], "rpy_deg": [0, 0, 0]})
    assert_array_equal(kin.pose(rail, q), snapshot)
    robot.set_tcp(original)


def test_world_geometric_and_rotation_log_jacobians_match_finite_differences(robot):
    # Arbitrary nonzero TCP rotation tests full orientation, not just a tool axis.
    from skin_tracker.trajectory import _inverse_left_jacobian
    kin = RobotKinematics(robot)
    q = np.array([-70., -63., 45., 32., 27., -47.])
    actual = kin.pose(1.4, q)
    target = Rotation.from_euler("xyz", [100, -65, 35], degrees=True).as_matrix()
    rv = Rotation.from_matrix(actual[:3, :3] @ target.T).as_rotvec()
    jac = kin.jacobian(1.4, q)
    eps = 1e-6
    for index in range(6):
        step = np.zeros(6)
        step[index] = np.rad2deg(eps)
        plus, minus = kin.pose(1.4, q + step), kin.pose(1.4, q - step)
        dp = (plus[:3, 3] - minus[:3, 3]) / (2 * eps)
        dw = Rotation.from_matrix(plus[:3, :3] @ minus[:3, :3].T).as_rotvec() / (2 * eps)
        dr = (Rotation.from_matrix(plus[:3, :3] @ target.T).as_rotvec()
              - Rotation.from_matrix(minus[:3, :3] @ target.T).as_rotvec()) / (2 * eps)
        assert_allclose(jac[:3, index], dp, atol=8e-9)
        assert_allclose(jac[3:, index], dw, atol=8e-9)
        assert_allclose((_inverse_left_jacobian(rv) @ jac[3:])[:, index], dr, atol=8e-9)


def test_ik_solves_full_pose_within_limits_and_reports_unreachable_residual(robot):
    kin = RobotKinematics(robot)
    q = np.array([-90., -72., 66., 10., 15., 5.])
    before = robot.urdf.cfg.copy()
    target = kin.pose(3.3, q)
    solution = kin.solve(target, 3.3, q + [3, 2, -3, 5, -4, 2])
    assert solution.success
    assert solution.position_error_m < .0002
    assert solution.orientation_error_deg < .2
    assert_allclose(kin.pose(3.3, solution.arm_deg), target, atol=1e-8)
    bad = target.copy()
    bad[:3, 3] = [100., 100., 100.]
    failure = kin.solve(bad, 3.3, q, max_nfev=30)
    assert not failure.success
    assert failure.position_error_m > 100
    assert np.isfinite(failure.orientation_error_deg)
    assert np.all(np.deg2rad(failure.arm_deg) >= kin.lower_rad)
    assert np.all(np.deg2rad(failure.arm_deg) <= kin.upper_rad)
    assert_array_equal(robot.urdf.cfg, before)


def test_ik_handles_active_limit_and_continuous_axis_without_angle_wrap(robot):
    kin = RobotKinematics(robot)
    q = np.array([-90., -72., 66., 10., 15., 5.])
    q[1] = np.rad2deg(kin.upper_rad[1])
    result = kin.solve(kin.pose(2., q), 2., q - [0, .5, 0, 0, 0, 0])
    assert result.success
    assert result.arm_deg[1] <= q[1] + 1e-10
    demo = make_model(DEFAULT_CONFIG)
    name = demo.config["arm_joints"][0]
    demo.urdf.joint_map[name].type = "continuous"
    continuous = RobotKinematics(demo)
    base = np.array([539., -30., 35., 15., 20., 30.])
    target_q = base.copy()
    target_q[0] += 2
    result = continuous.solve(continuous.pose(1.5, target_q), 1.5, base)
    assert result.success
    assert abs(result.arm_deg[0] - base[0]) < 3
    assert result.arm_deg[0] > 540


def test_coarse_cartesian_path_is_refined_and_joint_interpolation_passes_dense_check(robot):
    kin = RobotKinematics(robot)
    start = np.array([-90., -72., 66., 10., 15., 5.])
    end = start + [4, 3, -3, 4, -2, 3]
    a, b = kin.pose(3.3, start), kin.pose(3.3, end)
    progress = []
    plan = plan_path(kin, [a[:3, 3], b[:3, 3]], [a[:3, :3], b[:3, :3]],
                     3.3, start, progress_callback=lambda done, total: progress.append((done, total)))
    assert plan.success, plan.message
    assert len(plan.arm_deg) > 2
    assert progress == [(0, 2), (1, 2), (2, 2)]
    assert_allclose(plan.source_indices[[0, -1]], [0, 1])
    assert np.all(np.diff(plan.source_indices) > 0)
    assert_allclose(plan.distance_m[-1], np.linalg.norm(a[:3, 3] - b[:3, 3]), atol=1e-12)
    for index in range(len(plan.arm_deg) - 1):
        r0, r1 = plan.rotations_world[index:index + 2]
        rv = Rotation.from_matrix(r0.T @ r1).as_rotvec()
        for f in np.linspace(0, 1, 11):
            actual = kin.pose(3.3, (1 - f) * plan.arm_deg[index] + f * plan.arm_deg[index + 1])
            point = (1 - f) * plan.points_world[index] + f * plan.points_world[index + 1]
            rotation = r0 @ Rotation.from_rotvec(f * rv).as_matrix()
            assert np.linalg.norm(actual[:3, 3] - point) <= .0002
            assert np.rad2deg(Rotation.from_matrix(actual[:3, :3] @ rotation.T).magnitude()) <= .2
    assert np.max(np.abs(np.diff(plan.arm_deg, axis=0))) <= 15


def test_no_unsafe_jump_or_partial_plan_is_reported_as_success(robot):
    kin = RobotKinematics(robot)
    q = np.array([-90., -72., 66., 10., 15., 5.])
    a = kin.pose(3.3, q)
    b = kin.pose(3.3, q + [20, 0, 0, 0, 0, 0])
    before = robot.urdf.cfg.copy()
    plan = plan_path(kin, [a[:3, 3], b[:3, 3]], [a[:3, :3], b[:3, :3]],
                     3.3, q, max_joint_step_deg=.01, max_refinement_depth=0)
    assert not plan.success
    assert plan.failed_index == 1
    assert len(plan.arm_deg) == 1
    assert_array_equal(robot.urdf.cfg, before)
    bad = a.copy()
    bad[:3, 3] = [100, 100, 100]
    failed = plan_path(kin, [bad[:3, 3]], bad[:3, :3], 3.3, q,
                       first_point_multi_seed=False, max_nfev=20)
    assert not failed.success and failed.failed_index == 0
    assert failed.arm_deg.shape == (0, 6)


def test_thousand_point_continuous_path_is_complete_and_planner_does_not_update_live_state(robot):
    kin = RobotKinematics(robot)
    start = np.array([-90., -72., 66., 10., 15., 5.])
    q = start + np.linspace(0, 1, 1000)[:, None] * np.array([3, 2, -3, 2, -1, 3])
    targets = np.array([kin.pose(3.3, values) for values in q])
    before, spec = robot.urdf.cfg.copy(), copy.deepcopy(robot.tcp_spec)
    plan = plan_path(kin, targets[:, :3, 3], targets[:, :3, :3], 3.3, start)
    assert plan.success, plan.message
    assert len(plan.arm_deg) == 1000
    assert_array_equal(plan.source_indices, np.arange(1000))
    assert plan.max_position_error_m < .0002
    assert plan.max_orientation_error_deg < .2
    assert_array_equal(robot.urdf.cfg, before)
    assert robot.tcp_spec == spec


def test_cancellation_is_explicit_before_and_during_planning(robot):
    kin = RobotKinematics(robot)
    q = np.array([-90., -72., 66., 10., 15., 5.])
    target = kin.pose(3.3, q)
    event = Event()
    event.set()
    result = kin.solve(target, 3.3, q, cancel_event=event)
    assert result.cancelled and not result.success
    plan = plan_path(kin, [target[:3, 3]], target[:3, :3], 3.3, q, cancel_event=event)
    assert plan.cancelled and not plan.success and len(plan.arm_deg) == 0
    event.clear()
    targets = [kin.pose(3.3, q + step) for step in (0, .1, .2)]
    plan = plan_path(kin, np.array(targets)[:, :3, 3], np.array(targets)[:, :3, :3], 3.3, q,
                     cancel_event=event, progress_callback=lambda done, total: event.set() if done == 1 else None)
    assert plan.cancelled and not plan.success
    assert len(plan.arm_deg) == 1


def test_bad_inputs_and_missing_tcp_are_rejected(robot):
    kin = RobotKinematics(robot)
    q = [-90., -72., 66., 10., 15., 5.]
    with pytest.raises(ValueError, match="导轨"):
        kin.pose(100, q)
    with pytest.raises(ValueError, match="限位"):
        kin.pose(1, [9000, *q[1:]])
    with pytest.raises(ValueError, match="右手"):
        kin.solve(np.diag([-1, 1, 1, 1]), 1., q)
    with pytest.raises(ValueError, match="至少一个"):
        plan_path(kin, [], np.eye(3), 1., q)
    with pytest.raises(ValueError, match="max_points"):
        plan_path(kin, [[1, 2, 3], [2, 3, 4]], np.eye(3), 1., q, max_points=1)
    spec = robot.tcp_spec
    robot.set_tcp(None)
    try:
        with pytest.raises(ValueError, match="先设置"):
            RobotKinematics(robot)
    finally:
        robot.set_tcp(spec)


def test_position_and_normal_modes_leave_unconstrained_rotation_free(robot):
    kin = RobotKinematics(robot)
    q = np.array([-90., -72., 66., 10., 15., 5.])
    actual = kin.pose(3.3, q)
    target = actual.copy()
    target[:3, :3] = actual[:3, :3] @ Rotation.from_euler("xyz", [90, 40, 120], degrees=True).as_matrix()
    position = kin.solve(target, 3.3, q, constraint="position")
    assert position.success and position.orientation_error_deg == 0
    assert_allclose(position.arm_deg, q, atol=1e-10)
    target[:3, :3] = actual[:3, :3] @ Rotation.from_euler("z", 135, degrees=True).as_matrix()
    normal = kin.solve(target, 3.3, q, constraint="normal")
    assert normal.success and normal.orientation_error_deg < 1e-10
    assert_allclose(normal.arm_deg, q, atol=1e-10)
    # Full-pose mode must not accept that same 135-degree roll discrepancy.
    pose = kin.solve(target, 3.3, q, constraint="pose", max_nfev=1)
    assert not pose.success and pose.orientation_error_deg > 130


def test_normal_mode_never_accepts_antiparallel_axes_and_can_escape_that_pole(robot):
    kin = RobotKinematics(robot)
    q = np.array([-90., -72., 66., 10., 15., 5.])
    target = kin.pose(3.3, q)
    opposite = -target[:3, 2]
    failure = kin.solve(target, 3.3, q, constraint="normal", normal_world=opposite, max_nfev=1)
    assert not failure.success
    assert_allclose(failure.orientation_error_deg, 180, atol=1e-9)
    result = kin.solve(target, 3.3, q, constraint="normal", normal_world=opposite)
    assert result.success, result.message
    pose = kin.pose(3.3, result.arm_deg)
    assert_allclose(pose[:3, 3], target[:3, 3], atol=.0002)
    assert_allclose(pose[:3, 2], opposite, atol=np.deg2rad(.2))


def test_normal_sphere_log_analytic_derivative_matches_numerical_tangent_derivative():
    from skin_tracker.trajectory import _normal_log
    rng = np.random.default_rng(423)
    for _ in range(20):
        actual, target = rng.normal(size=(2, 3))
        actual /= np.linalg.norm(actual)
        target /= np.linalg.norm(target)
        _, derivative = _normal_log(actual, target)
        omega = rng.normal(size=3)
        eps = 1e-6
        plus = Rotation.from_rotvec(eps * omega).apply(actual)
        minus = Rotation.from_rotvec(-eps * omega).apply(actual)
        numerical = (_normal_log(plus, target)[0] - _normal_log(minus, target)[0]) / (2 * eps)
        assert_allclose(derivative @ np.cross(omega, actual), numerical, atol=5e-8)


@pytest.mark.parametrize("mode", ["position", "normal"])
def test_underconstrained_paths_remain_continuous_and_use_only_requested_constraints(robot, mode):
    kin = RobotKinematics(robot)
    q = np.array([-90., -72., 66., 10., 15., 5.])
    qs = q + np.linspace(0, 1, 50)[:, None] * [3, 2, -3, 2, -1, 3]
    targets = np.array([kin.pose(3.3, values) for values in qs])
    kwargs = {"normals_world": targets[:, :3, 2]} if mode == "normal" else {}
    plan = plan_path(kin, targets[:, :3, 3], None, 3.3, q, constraint=mode, **kwargs)
    assert plan.success, plan.message
    assert np.max(np.abs(np.diff(plan.arm_deg, axis=0))) < 2
    for i, values in enumerate(plan.arm_deg):
        actual = kin.pose(3.3, values)
        assert_allclose(actual[:3, 3], plan.points_world[i], atol=.0002)
        if mode == "normal":
            assert_allclose(actual[:3, 2], plan.rotations_world[i, :, 2], atol=np.deg2rad(.2))
    if mode == "position":
        assert plan.max_orientation_error_deg == 0
