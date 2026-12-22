"""Goal-biased RRT* over a parked/transportable arm's bounded 7-axis joint space."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from numbers import Integral
from time import monotonic

import numpy as np


class TransferPlanningError(ValueError):
    """No verified transfer is available."""


class TransferCancelled(TransferPlanningError):
    pass


class _Deadline(Exception):
    pass


@dataclass(frozen=True)
class TransferOptions:
    max_iterations: int = 500
    time_limit_s: float = 90.0
    rail_step_m: float = .01
    joint_step_deg: float = 1.0
    seed: int = 17

    def __post_init__(self):
        if not isinstance(self.max_iterations, Integral) or self.max_iterations < 1:
            raise ValueError("最大迭代次数应为正整数")
        if not isinstance(self.seed, Integral) or self.seed < 0:
            raise ValueError("随机种子应为非负整数")
        values = [self.time_limit_s, self.rail_step_m, self.joint_step_deg]
        if not np.all(np.isfinite(values)) or np.min(values) <= 0:
            raise ValueError("搜索时长和路径检查步长应为有限正数")


@dataclass(frozen=True)
class TransferPath:
    states: np.ndarray
    payloads: tuple
    cost: float  # Length in joint space, with each axis scaled by its available travel.
    iterations: int


@dataclass(frozen=True)
class _Edge:
    # The first sample is excluded: it already belongs to the preceding edge.
    states: np.ndarray
    payloads: tuple


@dataclass
class _Node:
    parent: int
    cost: float
    edge: _Edge

    @property
    def q(self):
        return self.edge.states[-1]


def _informed_sample(rng, start, goal, lower, upper, best_cost):
    """Draw from the path-length informed ellipsoid in travel-normalized coordinates."""
    movable = upper > lower
    span = (upper - lower)[movable]
    delta = (goal - start)[movable] / span
    minimum = np.linalg.norm(delta)
    if minimum == 0:
        return None
    dimension = len(delta)
    # A Householder reflection maps the first axis to the line between the foci.
    reflector = -delta / minimum
    reflector[0] += 1
    norm_squared = reflector @ reflector
    radii = np.full(dimension, .5 * np.sqrt(max(0., best_cost**2 - minimum**2)))
    radii[0] = .5 * best_cost
    for _ in range(8):
        sample = rng.normal(size=dimension)
        sample *= rng.random() ** (1 / dimension) / np.linalg.norm(sample)
        offset = sample * radii
        if norm_squared > 1e-14:
            offset -= 2 * (offset @ reflector / norm_squared) * reflector
        q = .5 * (start + goal)
        q[movable] += offset * span
        if np.all(q >= lower) and np.all(q <= upper):
            return q
    return None


def plan_transfer(start, goal, limits, validate_state, *, options=None, cancelled=None, progress=None):
    """Plan in (rail metres, six joint degrees). Every output row has a validated payload.

    validate_state(q, previous_payload) returns (payload, None) or (None, reason).
    A payload can include the optical joints: their feasible state may depend on the
    direction of approach. The validator must leave previously returned payloads intact.
    """
    options = options if options is not None else TransferOptions()
    bounds = np.asarray(limits, dtype=float)
    if bounds.shape != (7, 2) or not np.isfinite(bounds).all() or np.any(bounds[:, 1] < bounds[:, 0]):
        raise TransferPlanningError("导轨与六个关节的行程范围无效")
    start, goal = (np.asarray(value, dtype=float).copy() for value in (start, goal))
    for label, q in (("起点", start), ("终点", goal)):
        if q.shape != (7,) or not np.isfinite(q).all():
            raise TransferPlanningError(label + "缺少有效的导轨位置或六轴关节角")
        if np.any(q < bounds[:, 0]) or np.any(q > bounds[:, 1]):
            raise TransferPlanningError(label + "超出导轨或关节行程")
    deadline = monotonic() + options.time_limit_s
    rng = np.random.default_rng(options.seed)
    lower, upper = bounds.T
    span = upper - lower
    scale = np.where(span > 0, span, 1.)
    resolution = np.array([options.rail_step_m] + [options.joint_step_deg] * 6)
    direct_length = np.linalg.norm((goal - start) / scale)
    narrow_width = np.minimum(.13 * span, np.maximum(1.5 * resolution, .22 * direct_length * span))
    local_step = min(.14, max(.7 * direct_length, 4 * np.linalg.norm(narrow_width / scale)))
    reasons = Counter()

    def check():
        if cancelled is not None and cancelled():
            raise TransferCancelled("已取消转移规划")
        if monotonic() >= deadline:
            raise _Deadline

    def distance(a, b):
        return float(np.linalg.norm((b - a) / scale))

    def connect(source, target, payload):
        """Interpolate the whole directed edge, carrying the tracking state forward."""
        check()
        n = max(1, int(np.ceil(np.max(np.abs(target - source) / resolution))))
        frames = []
        states = []
        for i in range(1, n + 1):
            check()
            q = target if i == n else source + (target - source) * (i / n)
            payload, reason = validate_state(q, payload)
            if reason is not None:
                reasons[str(reason)] += 1
                return None
            frames.append(payload)
            states.append(q)
        return _Edge(np.asarray(states), tuple(frames))

    def route(index):
        edges = []
        while index != -1:
            node = nodes[index]
            edges.append(node.edge)
            index = node.parent
        return tuple(reversed(edges))

    def rewire(index, new_parent, cost):
        # A new parent may lead to a different optical branch at the same arm pose.
        # Revalidate the entire affected subtree in forward order before committing.
        parent = nodes[new_parent]
        changes = {}
        queue = [(index, new_parent, cost, parent.edge)]
        while queue:
            child, pred, child_cost, pred_edge = queue.pop()
            child_q = nodes[child].q
            edge = connect(pred_edge.states[-1], child_q, pred_edge.payloads[-1])
            if edge is None:
                return ()
            changes[child] = _Node(pred, child_cost, edge)
            for nxt in children[child]:
                queue.append((nxt, child, child_cost + distance(child_q, nodes[nxt].q), edge))
        children[nodes[index].parent].remove(index)
        children[new_parent].add(index)
        for child, replacement in changes.items():
            nodes[child] = replacement
        return changes.keys()

    def try_goal(index):
        nonlocal best, best_cost, optimize_until, deadline
        node = nodes[index]
        remaining = distance(node.q, goal)
        if node.cost + remaining >= best_cost or blocked_goal.get(index) is node.edge:
            return
        tail = connect(node.q, goal, node.edge.payloads[-1]) if remaining else None
        if remaining == 0 or tail is not None:
            terminal_nodes.add(index)
            if best is None:
                deadline = min(deadline, monotonic() + min(5., options.time_limit_s * .15))
            best = route(index) + ((tail,) if tail is not None else ())
            best_cost = node.cost + remaining
            # Continue improving the first solution for a bounded number of iterations.
            optimize_until = min(optimize_until, iterations + 32)
        else:
            blocked_goal[index] = node.edge

    iterations = 0
    best = None
    best_cost = np.inf
    direct_reason = None
    try:
        check()
        initial, reason = validate_state(start, None)
        if reason is not None:
            raise TransferPlanningError(f"起点不可用：{reason}")
        root = _Edge(start[None, :], (initial,))
        if np.array_equal(start, goal):
            return TransferPath(root.states, root.payloads, 0., 0)
        check()
        _, reason = validate_state(goal, None)
        if reason is not None:
            raise TransferPlanningError(f"终点不可用：{reason}")
        direct = connect(start, goal, initial)
        if direct is not None:
            best, best_cost = (root, direct), distance(start, goal)
        else:
            direct_reason = reasons.most_common(1)[0][0]

        nodes = [_Node(-1, 0., root)]
        children = [set()]
        points = [start]
        terminal_nodes = set()
        blocked_goal = {0: root} if direct is None else {}
        # Steer a bounded distance, periodically attempting a full bridge to the goal.
        step = .14
        optimize_until = options.max_iterations if best is None else 0
        for iteration in range(1, options.max_iterations + 1):
            if iteration > optimize_until:
                break
            check()
            iterations = iteration
            if progress is not None:
                progress(iteration, len(nodes), best is not None)
            # First try small local deviations. A full-span sample can be many
            # hundreds of expensive validation steps for a short transfer.
            choice = rng.random() if iteration > 2 else (.30 if iteration == 1 else .60)
            steering_limit = step
            if best is not None and choice < .8:
                target = _informed_sample(rng, start, goal, lower, upper, best_cost)
                if target is None:
                    continue
            elif choice < .14:
                target = goal
            elif choice < .83:
                center = start + (goal - start) * rng.random()
                if choice < .53:
                    width, steering_limit = narrow_width, local_step
                elif choice < .74:
                    width, steering_limit = np.minimum(3 * narrow_width, .15 * span), min(step, 3 * local_step)
                else:
                    width = .12 * span
                target = np.clip(center + rng.normal(size=7) * width, lower, upper)
            else:
                target = rng.uniform(lower, upper)

            coords = np.asarray(points)
            dist = np.linalg.norm((coords - target) / scale, axis=1)
            nearest = int(np.argmin(dist))
            if dist[nearest] <= 1e-12:
                continue
            q = target
            if dist[nearest] > steering_limit:
                q = points[nearest] + (target - points[nearest]) * (steering_limit / dist[nearest])
            dist = np.linalg.norm((coords - q) / scale, axis=1)
            if np.min(dist) <= 1e-12:
                continue
            # k-nearest RRT*: candidate count grows with the sampled tree.
            count = min(len(nodes), max(5, int(np.ceil(4 * np.log(len(nodes) + 1)))))
            near = np.argsort(dist)[:count]
            near = near[dist[near] <= 2 * step]
            parents = sorted(near, key=lambda idx: nodes[idx].cost + dist[idx])
            edge = None
            for parent in parents:
                cost = nodes[parent].cost + dist[parent]
                if cost + distance(q, goal) >= best_cost:
                    break
                if q is goal and blocked_goal.get(parent) is nodes[parent].edge:
                    continue
                edge = connect(points[parent], q, nodes[parent].edge.payloads[-1])
                if edge is not None:
                    break
                if q is goal:
                    blocked_goal[parent] = nodes[parent].edge
            if edge is None:
                continue
            idx = len(nodes)
            points.append(q)
            nodes.append(_Node(int(parent), float(cost), edge))
            children.append(set())
            children[parent].add(idx)
            if distance(q, goal) < 2 * step or iteration % 4 == 0:
                try_goal(idx)
            for neighbor in near:
                new_cost = cost + dist[neighbor]
                if new_cost + 1e-12 < nodes[neighbor].cost:
                    affected = rewire(int(neighbor), idx, float(new_cost))
                    for end in terminal_nodes.intersection(affected):
                        try_goal(end)

        if best is not None:
            # Try deleting interior turns. Re-solve the suffix, since a shortcut
            # can change the STS/tracker joint state all the way to the goal.
            i = 1
            while i + 1 < len(best):
                chain = list(best[:i])
                for old in best[i + 1:]:
                    pred = chain[-1]
                    edge = connect(pred.states[-1], old.states[-1], pred.payloads[-1])
                    if edge is None:
                        break
                    chain.append(edge)
                else:
                    best = tuple(chain)
                    continue
                i += 1
    except _Deadline:
        pass

    if cancelled is not None and cancelled():
        raise TransferCancelled("已取消转移规划")
    if best is None:
        detail = f"；直连受阻：{direct_reason}" if direct_reason else ""
        if reasons:
            common = reasons.most_common(1)[0][0]
            if common != direct_reason:
                detail += f"；搜索受阻：{common}"
        raise TransferPlanningError(f"在给定搜索预算内未找到有效路径（{iterations} 次迭代）{detail}")
    states = np.concatenate([edge.states for edge in best])
    frames = tuple(frame for edge in best for frame in edge.payloads)
    cost = sum(distance(a.states[-1], b.states[-1]) for a, b in zip(best, best[1:]))
    return TransferPath(states, frames, float(cost), iterations)
