"""Snapshot robot kinematics and Cartesian paths for simulation playback.

Lengths are metres, public joint values are degrees, and rotations map TCP
coordinates into world coordinates. Planning never updates a live URDF/model.
The interpolation checks are sampled geometric checks, not collision checking,
dynamic feasibility, or a command interface for a physical robot.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .tool_geometry import tcp_transform


def _array(value, shape, name):
    result = np.asarray(value, dtype=float)
    if result.shape != shape or not np.all(np.isfinite(result)):
        raise ValueError(f"{name} 必须是形状 {shape} 的有限数值")
    return result.copy()


def _rotation(value):
    result = _array(value, (3, 3), "旋转矩阵")
    if not np.allclose(result.T @ result, np.eye(3), atol=1e-8, rtol=0) or not np.isclose(np.linalg.det(result), 1, atol=1e-8):
        raise ValueError("旋转矩阵必须正交且右手")
    return result


def _transform(value):
    result = _array(value, (4, 4), "TCP 位姿")
    _rotation(result[:3, :3])
    if not np.allclose(result[3], [0, 0, 0, 1], atol=1e-10, rtol=0):
        raise ValueError("TCP 位姿最后一行必须为 [0,0,0,1]")
    return result


def _positive(value, name):
    if isinstance(value, (bool, str)) or not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} 必须为有限正数")
    return float(value)


def _skew(v):
    return np.array([[0., -v[2], v[1]], [v[2], 0., -v[0]], [-v[1], v[0], 0.]])


def _rotation_error(actual, target):
    return Rotation.from_matrix(actual @ target.T).as_rotvec()


def _inverse_left_jacobian(v):
    theta = float(np.linalg.norm(v))
    k = _skew(v)
    coefficient = (1 / 12 + theta * theta / 720) if theta < 1e-4 else (1 - .5 * theta / math.tan(.5 * theta)) / (theta * theta)
    return np.eye(3) - .5 * k + coefficient * (k @ k)


def _constraint(value):
    if value not in {"position", "normal", "pose"}:
        raise ValueError("constraint 必须为 position、normal 或 pose")
    return value


def _normal_log(actual, target):
    """Sphere logarithm in the target tangent plane, plus derivative w.r.t. u.

    Unlike a cross-product residual, opposite normals have error pi, not zero.
    At the antipodal singularity a deterministic tangent supplies an escape
    direction; the final acceptance always uses the actual full [0, pi] angle.
    """
    dot = float(np.clip(actual @ target, -1., 1.))
    projector = np.eye(3) - np.outer(target, target)
    tangent = actual - dot * target
    sine = float(np.linalg.norm(tangent))
    theta = math.atan2(sine, dot)
    if sine < 1e-7:
        if dot >= 0:
            return tangent, projector
        reference = np.eye(3)[np.argmin(np.abs(target))]
        direction = projector @ reference
        direction /= np.linalg.norm(direction)
        return np.pi * direction, -projector
    scale = theta / sine
    derivative = scale * projector + np.outer(tangent, ((dot * sine - theta) / sine**3) * tangent - target)
    return scale * tangent, derivative


def _orientation_error(actual, target, constraint):
    if constraint == "position":
        return 0.
    if constraint == "normal":
        a, b = actual[:, 2], target[:, 2]
        return math.degrees(math.atan2(float(np.linalg.norm(np.cross(a, b))), float(a @ b)))
    return float(np.rad2deg(np.linalg.norm(_rotation_error(actual, target))))


def _normal_frame(normal, reference=None):
    normal = _array(normal, (3,), "目标法向")
    scale = float(np.max(np.abs(normal)))
    if scale == 0:
        raise ValueError("目标法向不能为零")
    z = normal / scale
    z /= np.linalg.norm(z)
    x = np.eye(3)[np.argmin(np.abs(z))] if reference is None else reference[:, 0]
    x = x - z * float(x @ z)
    if np.linalg.norm(x) < 1e-8:
        x = np.eye(3)[np.argmin(np.abs(z))]
        x -= z * float(x @ z)
    x /= np.linalg.norm(x)
    return np.column_stack((x, np.cross(z, x), z))


@dataclass(frozen=True)
class IKResult:
    success: bool
    arm_deg: np.ndarray
    position_error_m: float
    orientation_error_deg: float
    message: str
    nfev: int = 0
    cancelled: bool = False


@dataclass(frozen=True)
class TrajectoryPlan:
    success: bool
    arm_deg: np.ndarray
    points_world: np.ndarray
    rotations_world: np.ndarray
    distance_m: np.ndarray
    source_indices: np.ndarray
    rail_m: float
    max_position_error_m: float
    max_orientation_error_deg: float
    failed_index: int | None
    message: str
    cancelled: bool = False


class _Cancelled(Exception):
    pass


class RobotKinematics:
    """Detached, mesh-free snapshot of the rail → six joints → configured TCP.

    Construct on the simulation thread before starting a planning worker. The
    resulting instance retains no live model/URDF references. Rebuild it when
    the robot or TCP definition changes. ``arm_joints`` order is authoritative.
    """

    def __init__(self, model, *, nominal=True):
        spec = model.tcp_spec
        if spec is None:
            raise ValueError("请先设置刀具 TCP，再规划轨迹")
        spec = model.validate_tcp_spec(spec)
        self.joint_names = tuple(model.config["arm_joints"])
        self.rail_joint = model.config["rail_joint"]
        self.rail_limits_m = tuple(float(v) for v in model.config["rail_limits_m"])
        limits = [model.joint_limits(name) for name in self.joint_names]
        self.lower_rad = np.array([-np.inf if lo is None else lo for lo, _ in limits])
        self.upper_rad = np.array([np.inf if hi is None else hi for _, hi in limits])
        self._continuous = np.array([model.urdf.joint_map[name].type == "continuous" for name in self.joint_names])
        parents = {joint.child: joint for joint in model.urdf.robot.joints}
        chain, seen, link = [], set(), spec["parent_link"]
        while link in parents:
            if link in seen:
                raise ValueError("URDF TCP 运动链包含循环")
            seen.add(link)
            joint = parents[link]
            chain.append(joint)
            link = joint.parent
        pending = np.eye(4)
        self._chain = []
        encountered = set()
        for joint in reversed(chain):
            origin = (model.nominal_joint_origin(joint.name)
                      if nominal and hasattr(model,"nominal_joint_origin") else
                      np.eye(4) if joint.origin is None else _transform(joint.origin))
            pending = pending @ origin
            if joint.type == "fixed":
                continue
            if joint.mimic is not None:
                raise ValueError(f"TCP 运动链暂不支持 mimic 关节: {joint.name}")
            if joint.name == self.rail_joint and joint.type == "prismatic":
                index = -1
            elif joint.name in self.joint_names and joint.type in {"revolute", "continuous"}:
                index = self.joint_names.index(joint.name)
            else:
                raise ValueError(f"TCP 链存在未配置的可动关节: {joint.name}")
            axis = _array(joint.axis, (3,), f"{joint.name} axis")
            if np.linalg.norm(axis) < 1e-12:
                raise ValueError(f"关节 {joint.name} 轴不能为零")
            axis /= np.linalg.norm(axis)
            k = _skew(axis)
            self._chain.append((pending.copy(), index, axis, k, k @ k))
            pending = np.eye(4)
            encountered.add(joint.name)
        if encountered != {self.rail_joint, *self.joint_names}:
            raise ValueError("TCP 运动链必须包含配置的导轨和六个机械臂关节")
        self._tip = pending @ tcp_transform(spec)

    def _rail(self, value):
        value = float(value)
        if not np.isfinite(value) or not self.rail_limits_m[0] - 1e-10 <= value <= self.rail_limits_m[1] + 1e-10:
            raise ValueError("规划导轨位置超出场景限位")
        return value

    def _angles(self, degrees):
        q = np.deg2rad(_array(degrees, (6,), "机械臂关节角"))
        if np.any(q < self.lower_rad - 1e-10) or np.any(q > self.upper_rad + 1e-10):
            raise ValueError("机械臂关节角超出 URDF 限位")
        return np.clip(q, self.lower_rad, self.upper_rad)

    def _fk(self, rail, q, jacobian=False):
        transform = np.eye(4)
        if jacobian:
            axes, origins = np.empty((6, 3)), np.empty((6, 3))
        for origin, index, axis, k, k2 in self._chain:
            transform = transform @ origin
            if index < 0:
                transform[:3, 3] += transform[:3, :3] @ (axis * rail)
            else:
                if jacobian:
                    axes[index] = transform[:3, :3] @ axis
                    origins[index] = transform[:3, 3]
                angle = q[index]
                rotation = np.eye(3) + math.sin(angle) * k + (1 - math.cos(angle)) * k2
                transform[:3, :3] = transform[:3, :3] @ rotation
        transform = transform @ self._tip
        if not jacobian:
            return transform
        jac = np.empty((6, 6))
        jac[:3] = np.cross(axes, transform[:3, 3] - origins).T
        jac[3:] = axes.T
        return transform, jac

    def pose(self, rail_m, arm_deg):
        return self._fk(self._rail(rail_m), self._angles(arm_deg))

    def jacobian(self, rail_m, arm_deg):
        """World geometric Jacobian: metres/radian above radians/radian."""
        return self._fk(self._rail(rail_m), self._angles(arm_deg), True)[1]

    def solve(self, target_T, rail_m, seed_deg, *, position_tolerance_m=.0002,
              orientation_tolerance_deg=.2, multi_seed=False, max_nfev=100,
              cancel_event=None, constraint="pose", normal_world=None):
        """Bounded six-axis IK; failure returns the best residual and joint pose.

        Multi-start is deterministic and intended for the first path point.
        Continuous joints are unwrapped near the supplied seed. Finite joint
        limits are honored directly, including multi-turn finite revolute axes.
        Position mode uses three residuals. Normal mode uses position and the
        sphere logarithm of TCP +Z, so roll is free. Both use a local seeded
        least-squares solution; no global closest-joint-solution claim is made.
        """
        constraint = _constraint(constraint)
        target = _transform(target_T)
        if normal_world is not None:
            if constraint != "normal":
                raise ValueError("normal_world 仅用于 normal 约束")
            target[:3, :3] = _normal_frame(normal_world, target[:3, :3])
        rail, seed = self._rail(rail_m), self._angles(seed_deg)
        pos_tol = _positive(position_tolerance_m, "position_tolerance_m")
        rot_tol = _positive(orientation_tolerance_deg, "orientation_tolerance_deg")
        if isinstance(max_nfev, bool) or int(max_nfev) != max_nfev or max_nfev < 1:
            raise ValueError("max_nfev 必须为正整数")
        active = self.upper_rad - self.lower_rad > 1e-12
        weight = .35
        seeds = [seed]
        if multi_seed:
            rng = np.random.default_rng(713)
            lo = np.maximum(self.lower_rad, seed - np.pi)
            hi = np.minimum(self.upper_rad, seed + np.pi)
            seeds.extend(np.clip(seed + np.deg2rad(offset), self.lower_rad, self.upper_rad)
                         for offset in ([0, -25, 50, 0, -25, 0], [0, 25, -50, 0, 25, 0],
                                        [0, 0, 0, 150, 0, -150]))
            seeds.extend(rng.uniform(lo, hi) for _ in range(5))
        best = None
        evaluations = 0
        for starting in seeds:
            cache_q = cache_data = None

            def evaluate(values):
                nonlocal cache_q, cache_data, evaluations
                if cancel_event is not None and cancel_event.is_set():
                    raise _Cancelled
                if cache_q is not None and np.array_equal(values, cache_q):
                    return cache_data
                q = starting.copy()
                q[active] = values
                actual, jac = self._fk(rail, q, True)
                position = actual[:3, 3] - target[:3, 3]
                if constraint == "position":
                    residual, jac = position, jac[:3]
                elif constraint == "normal":
                    rv, derivative = _normal_log(actual[:3, 2], target[:3, 2])
                    residual = np.r_[position, weight * rv]
                    jac[3:] = weight * derivative @ (-_skew(actual[:3, 2])) @ jac[3:]
                else:
                    rv = _rotation_error(actual[:3, :3], target[:3, :3])
                    residual = np.r_[position, weight * rv]
                    jac[3:] = weight * _inverse_left_jacobian(rv) @ jac[3:]
                cache_q = values.copy()
                cache_data = residual, jac[:, active]
                evaluations += 1
                return cache_data

            try:
                if np.any(active):
                    result = least_squares(lambda x: evaluate(x)[0], starting[active],
                                           jac=lambda x: evaluate(x)[1],
                                           bounds=(self.lower_rad[active], self.upper_rad[active]),
                                           max_nfev=int(max_nfev), ftol=1e-10, xtol=1e-10, gtol=1e-10)
                    q = starting.copy()
                    q[active] = result.x
                else:
                    evaluate(np.empty(0))
                    q = starting.copy()
            except _Cancelled:
                if best is None:
                    actual = self._fk(rail, seed)
                    best = IKResult(False, np.rad2deg(seed), float(np.linalg.norm(actual[:3, 3] - target[:3, 3])),
                                    _orientation_error(actual[:3, :3], target[:3, :3], constraint), "规划已取消")
                return IKResult(False, best.arm_deg, best.position_error_m, best.orientation_error_deg,
                                "规划已取消", evaluations, True)
            q[self._continuous] = seed[self._continuous] + (q[self._continuous] - seed[self._continuous] + np.pi) % (2 * np.pi) - np.pi
            actual = self._fk(rail, q)
            pos_error = float(np.linalg.norm(actual[:3, 3] - target[:3, 3]))
            rot_error = _orientation_error(actual[:3, :3], target[:3, :3], constraint)
            success = pos_error <= pos_tol and rot_error <= rot_tol
            candidate = IKResult(success, np.rad2deg(q), pos_error, rot_error,
                                 "IK 收敛" if success else f"IK 未达到容差：位置 {pos_error * 1000:.3f} mm，姿态 {rot_error:.3f}°", evaluations)
            if best is None or max(pos_error / pos_tol, rot_error / rot_tol) < max(best.position_error_m / pos_tol, best.orientation_error_deg / rot_tol):
                best = candidate
            if success:
                return candidate
        return best


def plan_path(model_or_kinematics, points_world, rotations_world, rail_m, seed_deg, *,
              progress_callback=None, cancel_event=None, max_joint_step_deg=15.,
              position_tolerance_m=.0002, orientation_tolerance_deg=.2,
              max_segment_length_m=.01, max_refinement_depth=10, max_points=20000,
              first_point_multi_seed=True, max_nfev=100, constraint="pose", normals_world=None):
    """Solve and refine a fixed-rail Cartesian polyline with shortest-arc rotation.

    ``rotations_world`` accepts one constant 3×3 matrix or one matrix per point.
    Position mode permits None and ignores orientation. Normal mode constrains
    only TCP +Z, leaving roll free; ``normals_world`` optionally supplies N×3
    normals or one constant normal instead of rotation matrices. Normal-mode
    interpolation follows the shortest normal arc, independent of input roll.
    Progress callbacks receive ``(completed_original_points, total_points)``.
    A successful result contains every requested point plus adaptive insertions.
    Linear joint interpolation is checked at 1/4, 1/2 and 3/4 of every returned
    segment. Distances follow the requested polyline; source_indices identify
    the original segment and fractional progress. An unsuccessful/cancelled
    result may contain a completed prefix and must not be played as a full path.

    The initial transition from seed to the first Cartesian point is deliberately
    excluded; it requires a separate approach motion planned by the caller.
    """
    kin = model_or_kinematics if isinstance(model_or_kinematics, RobotKinematics) else RobotKinematics(model_or_kinematics)
    constraint = _constraint(constraint)
    points = np.asarray(points_world, dtype=float)
    if points.ndim != 2 or points.shape[1:] != (3,) or len(points) == 0 or not np.all(np.isfinite(points)):
        raise ValueError("轨迹必须包含至少一个有限世界坐标点 (N,3)")
    points = points.copy()
    if rotations_world is None:
        if constraint == "pose" or (constraint == "normal" and normals_world is None):
            raise ValueError("当前约束需要目标姿态或目标法向")
        rotations_world = kin.pose(rail_m, seed_deg)[:3, :3]
    rotations = np.asarray(rotations_world, dtype=float)
    if rotations.shape == (3, 3):
        rotations = np.repeat(rotations[None], len(points), axis=0)
    if rotations.shape != (len(points), 3, 3):
        raise ValueError("TCP 姿态必须为单个 3×3 矩阵或 N×3×3 矩阵")
    rotations = np.array([_rotation(r) for r in rotations])
    if normals_world is not None:
        if constraint != "normal":
            raise ValueError("normals_world 仅用于 normal 约束")
        normals = np.asarray(normals_world, dtype=float)
        if normals.shape == (3,):
            normals = np.repeat(normals[None], len(points), axis=0)
        if normals.shape != (len(points), 3):
            raise ValueError("目标法向必须为单个三维向量或 N×3 向量")
        rotations = np.array([_normal_frame(n, r) for n, r in zip(normals, rotations)])
    rail, seed = kin._rail(rail_m), np.rad2deg(kin._angles(seed_deg))
    pos_tol = _positive(position_tolerance_m, "position_tolerance_m")
    rot_tol = _positive(orientation_tolerance_deg, "orientation_tolerance_deg")
    max_jump = _positive(max_joint_step_deg, "max_joint_step_deg")
    max_length = _positive(max_segment_length_m, "max_segment_length_m")
    if isinstance(max_refinement_depth, bool) or int(max_refinement_depth) != max_refinement_depth or max_refinement_depth < 0:
        raise ValueError("max_refinement_depth 必须为非负整数")
    if isinstance(max_points, bool) or int(max_points) != max_points or max_points < len(points):
        raise ValueError("max_points 必须为至少等于输入点数的正整数")
    targets = np.repeat(np.eye(4)[None], len(points), axis=0)
    targets[:, :3, 3], targets[:, :3, :3] = points, rotations
    joints, poses, indices = [], [], []
    maximum_pos = maximum_rot = 0.
    failure = ""
    cancelled = False

    def check_cancel():
        if cancel_event is not None and cancel_event.is_set():
            raise _Cancelled

    def solve(target, q, first=False):
        check_cancel()
        result = kin.solve(target, rail, q, position_tolerance_m=pos_tol * .1,
                           orientation_tolerance_deg=rot_tol * .1,
                           multi_seed=first and first_point_multi_seed, max_nfev=max_nfev,
                           cancel_event=cancel_event, constraint=constraint)
        if result.cancelled:
            raise _Cancelled
        return result

    def interpolate(a, b, fraction, rv):
        target = np.eye(4)
        target[:3, 3] = a[:3, 3] * (1 - fraction) + b[:3, 3] * fraction
        if constraint == "normal":
            target[:3, :3] = Rotation.from_rotvec(rv * fraction).as_matrix() @ a[:3, :3]
        else:
            target[:3, :3] = a[:3, :3] @ Rotation.from_rotvec(rv * fraction).as_matrix()
        return target

    def append(target, q, source_index, pos_error, rot_error):
        nonlocal maximum_pos, maximum_rot, failure
        if len(joints) >= max_points:
            failure = f"轨迹加密超过 {max_points} 点上限"
            return False
        joints.append(q.copy())
        poses.append(target.copy())
        indices.append(source_index)
        maximum_pos, maximum_rot = max(maximum_pos, pos_error), max(maximum_rot, rot_error)
        return True

    def segment(a, qa, ia, b, ib, depth):
        nonlocal failure
        check_cancel()
        result = solve(b, qa)
        if constraint == "normal":
            normal_a, normal_b = a[:3, 2], b[:3, 2]
            axis = np.cross(normal_a, normal_b)
            sine, cosine = np.linalg.norm(axis), float(normal_a @ normal_b)
            if sine < 1e-10:
                rv = a[:3, 0] * np.pi if cosine < 0 else np.zeros(3)
            else:
                rv = axis * math.atan2(sine, cosine) / sine
        else:
            rv = Rotation.from_matrix(a[:3, :3].T @ b[:3, :3]).as_rotvec()
        pos_error, rot_error = result.position_error_m, result.orientation_error_deg
        acceptable = result.success and np.max(np.abs(result.arm_deg - qa)) <= max_jump and np.linalg.norm(b[:3, 3] - a[:3, 3]) <= max_length
        if acceptable:
            for fraction in (.25, .5, .75):
                target = interpolate(a, b, fraction, rv)
                actual = kin._fk(rail, np.deg2rad(qa * (1 - fraction) + result.arm_deg * fraction))
                pos_error = max(pos_error, float(np.linalg.norm(actual[:3, 3] - target[:3, 3])))
                rot_error = max(rot_error, _orientation_error(actual[:3, :3], target[:3, :3], constraint))
            acceptable = pos_error <= pos_tol and rot_error <= rot_tol
        if acceptable:
            return append(b, result.arm_deg, ib, pos_error, rot_error)
        if depth >= max_refinement_depth:
            failure = (result.message if not result.success else
                       f"轨迹不连续或插值超差：关节步长 {np.max(np.abs(result.arm_deg - qa)):.3f}°，位置 {pos_error * 1000:.3f} mm，姿态 {rot_error:.3f}°")
            return False
        mid = interpolate(a, b, .5, rv)
        im = .5 * (ia + ib)
        if not segment(a, qa, ia, mid, im, depth + 1):
            return False
        return segment(mid, joints[-1], im, b, ib, depth + 1)

    failed_index = None
    try:
        if progress_callback is not None:
            progress_callback(0, len(points))
        first = solve(targets[0], seed, True)
        if not first.success:
            failure, failed_index = first.message, 0
        else:
            append(targets[0], first.arm_deg, 0., first.position_error_m, first.orientation_error_deg)
            if progress_callback is not None:
                progress_callback(1, len(points))
            for index in range(1, len(points)):
                failed_index = index
                if not segment(targets[index - 1], joints[-1], float(index - 1), targets[index], float(index), 0):
                    break
                failed_index = None
                if progress_callback is not None:
                    progress_callback(index + 1, len(points))
            check_cancel()
    except _Cancelled:
        cancelled, failure = True, "规划已取消"
    output = np.array(poses).reshape(-1, 4, 4)
    distance = np.r_[0., np.cumsum(np.linalg.norm(np.diff(output[:, :3, 3], axis=0), axis=1))] if len(output) else np.empty(0)
    return TrajectoryPlan(not failure and not cancelled, np.array(joints).reshape(-1, 6),
                          output[:, :3, 3], output[:, :3, :3], distance, np.array(indices), rail,
                          maximum_pos, maximum_rot, failed_index, failure or "轨迹规划完成", cancelled)
