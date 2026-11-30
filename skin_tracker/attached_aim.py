"""Point an exported two-axis mechanism using its actual optical-frame FK.

No ideal gimbal axis is substituted and no URDF state is modified. The optical
centre is recomputed for every trial angle, including offsets between the
exported axes. A bounded numerical search can report an attainable residual;
it is not a proof of collision freedom, visibility, or motor-rate feasibility.
"""
from __future__ import annotations

import itertools
import math

import numpy as np
from scipy.optimize import least_squares

from .attachment import _pose, _vector
from .kinematics import AimSolution


_TAU = 2 * math.pi
_REACHABLE_RAD = 1e-8
_EQUIVALENT_ERROR_RAD = 1e-10


def _bounds(attachment):
    lower, upper = np.empty(2), np.empty(2)
    for i in range(2):
        lo, hi = attachment.joint_limits(i)
        if lo is None and hi is None:
            lower[i], upper[i] = -np.inf, np.inf
        elif lo is None or hi is None or not np.isfinite([lo, hi]).all() or lo > hi:
            raise ValueError("附加机构的转动关节限位无效")
        else:
            lower[i], upper[i] = lo, hi
    return lower, upper


def _nearest_equivalent(angles, reference, lower, upper):
    """Choose legal winding numbers nearest the previous commanded angles."""
    result = np.array(angles, dtype=float, copy=True)
    for i in range(2):
        winding = round(float((reference[i] - result[i]) / _TAU))
        if np.isfinite(lower[i]):
            first = math.ceil(float((lower[i] - result[i]) / _TAU) - 1e-12)
            last = math.floor(float((upper[i] - result[i]) / _TAU) + 1e-12)
            if first <= last:
                winding = min(max(winding, first), last)
            else:
                winding = 0
        result[i] = np.clip(result[i] + _TAU * winding, lower[i], upper[i])
    return result


class _Objective:
    def __init__(self, optics, parent_T, tracker):
        self.optics = optics
        self.parent = _pose(parent_T, "parent_T")
        self.tracker = _vector(tracker, 3, "tracker")
        # The signed optical-frame axis is explicit. In particular, +Y and -Y
        # are different aims; a cross-product-only residual would lose this.
        self.axis = _vector(optics.axis_vector, 3, "光学轴")
        length = float(np.linalg.norm(self.axis))
        if length <= 1e-12:
            raise ValueError("必须先选择有效的有向光学轴")
        self.axis /= length
        self.last_q = None
        self.last_values = None

    def values(self, q):
        if self.last_q is not None and np.array_equal(q, self.last_q):
            return self.last_values
        transform = self.optics.pose(self.parent, q)
        actual = np.asarray(transform[:3, :3] @ self.axis, dtype=float)
        difference = self.tracker - transform[:3, 3]
        distance = float(np.linalg.norm(difference))
        norm = float(np.linalg.norm(actual))
        if not math.isfinite(distance) or distance <= 1e-12:
            raise ValueError("激光跟踪仪与当前光心重合，无法定义对准方向")
        if not math.isfinite(norm) or norm <= 1e-12:
            raise ValueError("光学参考产生了无效方向")
        actual = actual / norm
        desired = difference / distance
        residual = actual - desired
        error = math.atan2(float(np.linalg.norm(np.cross(actual, desired))),
                           float(np.clip(np.dot(actual, desired), -1, 1)))
        self.last_q = np.array(q, dtype=float, copy=True)
        self.last_values = (residual, error, actual)
        return self.last_values

    def residual(self, q):
        return self.values(q)[0]

    def solution(self, q):
        _, error, direction = self.values(q)
        return AimSolution(float(q[0]), float(q[1]), math.degrees(error),
                           error <= _REACHABLE_RAD, direction.copy())


def evaluate_attached_aim(optics, parent_T, tracker, angles) -> AimSolution:
    """Measure the actual signed pointing error at a legal configuration."""
    q = _vector(angles, 2, "附加机构关节角")
    lower, upper = _bounds(optics.attachment)
    if np.any(q < lower - 1e-9) or np.any(q > upper + 1e-9):
        raise ValueError("附加机构角度超出 URDF 关节限位")
    return _Objective(optics, parent_T, tracker).solution(np.clip(q, lower, upper))


def solve_attached_aim(optics, parent_T, tracker, previous_angles) -> AimSolution:
    """Aim with original joint limits, favouring a nearby equivalent solution.

    Angles are radians in ``attachment.joint_names`` order. ``yaw`` and
    ``pitch`` in the shared result are simply joint 0 and joint 1: the exported
    axes need not be Z/Y, intersect, or have any particular zero orientation.

    Smooth reachable motion uses one warm-start solve. Unsuccessful or large
    changes trigger a coarse, diverse multi-start search to escape antipodal
    stationary points, poles, and competing solution branches. If the limits
    prevent exact pointing, the best sampled/refined feasible solution is
    returned with its measured error; no global optimum is claimed for an
    arbitrary exported mechanism.
    """
    previous = _vector(previous_angles, 2, "previous_angles")
    lower, upper = _bounds(optics.attachment)
    reference = np.clip(previous, lower, upper)
    objective = _Objective(optics, parent_T, tracker)
    # Check the current physical centre explicitly before any numerical trials.
    objective.values(reference)

    # Every rotary FK is 2*pi-periodic. Cover one full legal period while
    # keeping the numerical domain near the current winding number.
    search_lower, search_upper = lower.copy(), upper.copy()
    for i in range(2):
        if not np.isfinite(lower[i]):
            search_lower[i], search_upper[i] = reference[i] - math.pi, reference[i] + math.pi
        elif upper[i] - lower[i] > _TAU:
            search_lower[i] = np.clip(reference[i] - math.pi, lower[i], upper[i] - _TAU)
            search_upper[i] = search_lower[i] + _TAU
    candidates = []

    def record(q):
        q = _nearest_equivalent(q, reference, lower, upper)
        _, error, _ = objective.values(q)
        candidates.append((error, float(np.linalg.norm(q - reference)), q.copy()))
        return q, error

    def optimize(seed, fixed=None):
        q = np.clip(np.asarray(seed, dtype=float), search_lower, search_upper)
        active = search_upper > search_lower
        if fixed:
            for index, value in fixed.items():
                q[index] = value
                active[index] = False
        if np.any(active):
            def residual(x):
                trial = q.copy()
                trial[active] = x
                return objective.residual(trial)

            result = least_squares(residual, q[active],
                                   bounds=(search_lower[active], search_upper[active]),
                                   ftol=1e-12, xtol=1e-12, gtol=1e-13,
                                   max_nfev=70)
            q[active] = result.x
        return record(q)

    def refine(seed):
        q, error = optimize(seed)
        # Bounded least squares approaches an inclusive endpoint from inside;
        # explicitly refine such endpoints to avoid false "unreachable" at a
        # valid exact limit. This is especially relevant at +/-pi.
        near = {}
        for i in range(2):
            if np.isfinite(lower[i]):
                for bound in (lower[i], upper[i]):
                    if abs(q[i] - bound) < 2e-5:
                        near[i] = bound
        for index, bound in near.items():
            optimize(q, {index: bound})
        if len(near) == 2:
            record(np.array([near[0], near[1]]))
        return q, error

    record(reference)
    if candidates[0][0] <= _REACHABLE_RAD:
        return objective.solution(reference)
    try:
        warm_q, _ = refine(reference)
    except ValueError:
        # A trial can move an offset optical centre exactly onto the tracker.
        # That trial is undefined; keep the valid reference and try other seeds.
        warm_q = reference
    best = min(candidates, key=lambda item: item[0])
    if best[0] <= _REACHABLE_RAD and np.linalg.norm(best[2] - reference) < 0.65:
        return objective.solution(best[2])

    # Sample a compact 2-D grid and retain geometrically diverse promising
    # seeds. Include the warm solution and local +/-pi/2 displacements to
    # leave stationary antipodal configurations even when their gradient is 0.
    values = []
    for i in range(2):
        values.append(np.unique(np.clip(np.r_[np.linspace(search_lower[i], search_upper[i], 5),
                                             reference[i], reference[i] - math.pi / 2,
                                             reference[i] + math.pi / 2], search_lower[i], search_upper[i])))
    ranked = []
    for seed in itertools.product(*values):
        try:
            q, error = record(seed)
            ranked.append((error, float(np.linalg.norm(q - reference)), q))
        except ValueError:
            continue
    ranked.sort(key=lambda item: (item[0], item[1]))
    seeds = [warm_q]
    for _, _, q in ranked:
        # Wrapped distances identify duplicate periodic endpoints.
        if all(np.linalg.norm((q - prior + math.pi) % _TAU - math.pi) > 0.7 for prior in seeds):
            seeds.append(q)
        if len(seeds) >= 10:
            break
    for seed in seeds:
        try:
            refine(seed)
        except ValueError:
            continue
    minimum_error = min(candidate[0] for candidate in candidates)
    error_ceiling = (_REACHABLE_RAD if minimum_error <= _REACHABLE_RAD
                     else minimum_error + _EQUIVALENT_ERROR_RAD)
    equivalent = [candidate for candidate in candidates if candidate[0] <= error_ceiling]
    chosen = min(equivalent, key=lambda item: (item[1], item[0]))
    return objective.solution(chosen[2])
