from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh

from skin_tracker.collision import CollisionObject
from skin_tracker.detection import validate_detection
from skin_tracker.multistation_geometry import _FrozenGeometry

from skin_tracker.transfer_rrt import (
    TransferCancelled,
    TransferOptions,
    TransferPlanningError,
    plan_transfer,
    _informed_sample,
)


def bounds():
    return np.array([[0., 1.], [-100., 100.], *([[0., 0.]] * 5)])


def test_buffered_workpiece_forces_detour_between_two_clear_endpoints():
    # A 40 mm moving tool clears the top of the skin by 20 mm all along the
    # direct path. The extra 50 mm buffer must therefore change the path.
    tool = CollisionObject("robot:tool", "刀具", trimesh.creation.box(extents=[.04]*3),
                           link="robot:tool")
    skin = CollisionObject("workpiece:0", "蒙皮", trimesh.creation.box(extents=[.2]*3),
                           category="environment")
    skin.transform[0, 3] = .5
    pose = np.eye(4)
    model = SimpleNamespace(config={"rail_joint": "rail", "arm_joints": []},
                            _ancestors=lambda link: {"rail"}, transform=lambda name: pose)
    geometry = _FrozenGeometry((tool, skin), (), {tool.id: np.eye(4)}, validate_detection({}))
    start, goal = np.zeros(7), np.zeros(7)
    start[0], goal[0] = .1, .9
    limits = np.array([[0., 1.], [0., 100.], *([[0., 0.]]*5)])
    options = TransferOptions(rail_step_m=.025, joint_step_deg=3., max_iterations=120, seed=17)

    def solve(clearance_mm):
        collision_and_beam = replace(geometry, workpiece_clearance_mm=clearance_mm)(model)

        def validate(q, prior):
            pose[:3, 3] = [q[0], 0., .14 + q[1] / 100.]
            reason = collision_and_beam([0, 2, 0], [1, 2, 0], "transfer")
            return (True, None) if reason is None else (None, reason)

        return plan_transfer(start, goal, limits, validate, options=options)

    assert solve(0.).iterations == 0
    detour = solve(50.)
    assert detour.iterations > 0
    np.testing.assert_array_equal(detour.states[[0, -1]], [start, goal])
    # Independent analytic Euclidean distance between the two axis-aligned
    # boxes, including the skin's corners.
    dx = np.maximum(0., np.abs(detour.states[:, 0] - .5) - .12)
    dz = .02 + detour.states[:, 1] / 100.
    assert np.min(np.hypot(dx, dz)) >= .05 - 1e-10


def test_informed_samples_obey_travel_bounds_and_length_lower_bound():
    lower, upper = bounds().T
    scale = np.where(upper > lower, upper - lower, 1)
    start = np.array([.2, 52., 0., 0., 0., 0., 0.])
    goal = np.array([.7, -33., 0., 0., 0., 0., 0.])
    best = 1.2 * np.linalg.norm((goal - start) / scale)
    rng = np.random.default_rng(345)
    for _ in range(70):
        q = _informed_sample(rng, start, goal, lower, upper, best)
        assert np.all(lower <= q) and np.all(q <= upper)
        assert np.linalg.norm((q - start) / scale) + np.linalg.norm((q - goal) / scale) <= best + 1e-12


def test_free_direct_route_carries_actual_previous_payload_and_respects_both_resolutions():
    first = np.zeros(7)
    last = np.array([1., 21., 0., 0., 0., 0., 0.])
    options = TransferOptions(rail_step_m=.09, joint_step_deg=1.)
    def checked(q, prior):
        return (q.copy(), (None if prior is None else prior[0])), None

    result = plan_transfer(first, last, bounds(), checked, options=options)
    assert result.iterations == 0 and len(result.states) == 22
    np.testing.assert_array_equal(result.states[0], first)
    np.testing.assert_array_equal(result.states[-1], last)
    assert np.max(np.abs(np.diff(result.states[:, 0]))) <= .09
    for i in range(1, len(result.states)):
        np.testing.assert_array_equal(result.payloads[i][1], result.states[i-1])


def test_blocked_direct_route_detours_and_rewired_payloads_remain_continuous():
    start = np.array([.10, 0., 0., 0., 0., 0., 0.])
    goal = np.array([.91, 0., 0., 0., 0., 0., 0.])
    def check(q, prior):
        if .44 <= q[0] <= .56 and abs(q[1]) < 23.:
            return None, "光路被遮挡"
        # Path-dependent resource: encode the cumulative change of joint 1.
        travel = 0. if prior is None else prior[1] + abs(q[1] - prior[0])
        return (q[1], travel), None

    options = TransferOptions(rail_step_m=.015, joint_step_deg=2., seed=8)
    result = plan_transfer(start, goal, bounds(), check, options=options)
    assert result.iterations > 0 and len(result.states) == len(result.payloads)
    np.testing.assert_array_equal(result.states[[0, -1]], [start, goal])
    accumulated = np.r_[0., np.cumsum(np.abs(np.diff(result.states[:, 1])))]
    np.testing.assert_allclose(accumulated, [p[1] for p in result.payloads])
    for q in result.states:
        assert check(q, None)[1] is None
    assert np.abs(np.diff(result.states[:, 0])).max() <= .015 + 1e-12
    assert np.abs(np.diff(result.states[:, 1])).max() <= 2. + 1e-12
    repeat = plan_transfer(start, goal, bounds(), check, options=options)
    np.testing.assert_array_equal(result.states, repeat.states)


def test_short_blocked_transfer_explores_nearby_before_expensive_full_arm_moves():
    # Only 40 mm of an eight-metre rail need to be crossed. A few degrees of
    # arm motion suffice to regain visibility at the midpoint.
    limits = np.array([[0., 8.], *([[-180., 180.]] * 6)])
    start = np.array([3.98, 0., 0., 0., 0., 0., 0.])
    goal = np.array([4.02, 0., 0., 0., 0., 0., 0.])
    calls = []
    def validate(q, previous):
        calls.append(q.copy())
        if abs(q[0] - 4.) < .006 and np.max(np.abs(q[1:])) < .6:
            return None, "中部遮挡"
        return True, None

    result = plan_transfer(start, goal, limits, validate,
                           options=TransferOptions(max_iterations=2, rail_step_m=.003,
                                                   joint_step_deg=.5, seed=17))
    assert len(calls) < 110
    assert np.max(np.abs(result.states[:, 1:])) < 10
    np.testing.assert_array_equal(result.states[[0, -1]], [start, goal])


def test_rejects_invalid_endpoints_and_reports_search_failure_with_reason():
    start = np.zeros(7)
    goal = np.array([1., 0., 0., 0., 0., 0., 0.])
    for x, name in [(0., "起点"), (1., "终点")]:
        def blocked(q, _):
            return (None, "越界") if q[0] == x else (True, None)
        with pytest.raises(TransferPlanningError, match=name + "不可用：越界"):
            plan_transfer(start, goal, bounds(), blocked)
    with pytest.raises(TransferPlanningError, match="搜索预算.*碰撞"):
        plan_transfer(start, goal, bounds(),
                      lambda q, _: (None, "碰撞") if .45 < q[0] < .55 else (True, None),
                      options=TransferOptions(max_iterations=10))
    with pytest.raises(TransferPlanningError, match="终点超出"):
        plan_transfer(start, goal + 1., bounds(), lambda *_: (True, None))


def test_same_pose_checked_once_and_cancellation_interrupts_dense_edge():
    q = np.zeros(7)
    checked = []
    def check(p, previous):
        checked.append(p.copy())
        return 123, None

    result = plan_transfer(q, q, bounds(), check)
    assert len(result.states) == 1 and len(checked) == 1 and result.payloads == (123,)
    with pytest.raises(TransferCancelled):
        plan_transfer(q, np.array([1., *([0.] * 6)]), bounds(), check, cancelled=lambda: len(checked) >= 3)
    assert len(checked) == 3
