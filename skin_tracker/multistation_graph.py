"""Closed-contour segmentation with validated transfers and a bottleneck error objective."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from numbers import Integral

import numpy as np


def _validate_frames(frames):
    frames = np.asarray(frames, dtype=float)
    if frames.ndim not in (2, 3) or frames.shape[-2:] != (4, 4):
        raise ValueError("加工轨迹需要完整的 4×4 位姿矩阵")
    if not np.all(np.isfinite(frames)) or not np.allclose(
        frames[..., 3, :], [0, 0, 0, 1], atol=1e-8, rtol=0
    ):
        raise ValueError("轨迹坐标系含无效的齐次矩阵")
    rotation = frames[..., :3, :3]
    if not np.allclose(rotation.swapaxes(-1, -2) @ rotation, np.eye(3), atol=1e-6, rtol=0
                       ) or not np.allclose(np.linalg.det(rotation), 1., atol=1e-6, rtol=0):
        raise ValueError("路径点坐标系的旋转矩阵必须正交且右手")
    return frames


def prepare_contour(frames, *, closed: bool):
    """Append the input seam once and return world frames and cumulative arc length (m).

    A closed edge may be stored with or without a duplicate endpoint. Its given
    first point is the physical start of a single lap, not a periodic robot state.
    """
    if not closed:
        raise ValueError("多站位加工规划需要封闭边缘轮廓")
    frames = _validate_frames(frames)
    if frames.ndim != 3 or len(frames) < 3:
        raise ValueError("封闭轮廓至少需要三个不同的路径点")
    seam_distance = np.linalg.norm(frames[-1, :3, 3] - frames[0, :3, 3])
    if seam_distance <= 1e-9:
        if not np.allclose(frames[0, :3, :3], frames[-1, :3, :3], atol=1e-6, rtol=0):
            raise ValueError("重复的轮廓首尾点坐标系不一致，请修正闭合处姿态")
        frames = frames.copy()
        frames[-1] = frames[0]
    else:
        frames = np.concatenate((frames, frames[:1]))
    steps = np.linalg.norm(np.diff(frames[:, :3, 3], axis=0), axis=1)
    if len(steps) < 3 or len(np.unique(frames[:-1, :3, 3], axis=0)) < 3 or np.any(steps <= 1e-9):
        raise ValueError("封闭轮廓至少需要三个不同的点且相邻切削区间长度必须为正")
    return frames, np.r_[0., np.cumsum(steps)]


def rotate_local_z(frames, degrees):
    """Apply a roll about the path frame's own Z axis; the TCP and tool axis stay fixed."""
    frames = _validate_frames(frames)
    degrees = float(degrees)
    if not np.isfinite(degrees):
        raise ValueError("冗余角必须是有限角度")
    angle = np.deg2rad(degrees % 360.)
    c, s = np.cos(angle), np.sin(angle)
    local = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])
    out = frames.copy()
    out[..., :3, :3] = frames[..., :3, :3] @ local
    return out


def candidate_boundaries(arc_m, max_intervals=32):
    """Allow at most max_intervals intervals; keep all samples for scoring each one."""
    arc = np.asarray(arc_m, dtype=float)
    if not isinstance(max_intervals, Integral) or max_intervals < 1:
        raise ValueError("切缝区间数应为正整数")
    if len(arc) <= max_intervals + 1:
        return np.arange(len(arc))
    targets = np.linspace(arc[0], arc[-1], max_intervals + 1)
    upper = np.searchsorted(arc, targets).clip(1, len(arc) - 1)
    nearer = np.where(arc[upper] - targets < targets - arc[upper - 1], upper, upper - 1)
    return np.unique(nearer)


@dataclass(frozen=True)
class Segment:
    mode: int
    start: int  # inclusive index in the input samples
    end: int    # inclusive; shared with the next segment
    error: float


@dataclass(frozen=True)
class GraphResult:
    segments: tuple[Segment, ...]
    curve: tuple[float, ...]  # entry k: best worst error with at most k interruptions
    boundaries: tuple[int, ...]
    segments_by_budget: tuple[tuple[Segment, ...], ...] = ()

    @property
    def error(self):
        return self.curve[-1]


def _block_costs(errors, edge_valid, bounds):
    # A coarse seam grid is not a decimation of the physical cut or the error data.
    blocks = np.empty((len(bounds) - 1, len(errors)))
    for block, (first, last) in enumerate(zip(bounds[:-1], bounds[1:])):
        blocks[block] = np.max(errors[:, first:last + 1], axis=1)
        if edge_valid is not None:
            blocks[block, ~np.all(edge_valid[:, first:last], axis=1)] = np.inf
    return blocks


def _segment_costs(arc, blocks, bounds, min_length, required, cad_operations):
    """Bottleneck costs for all admissible [start,end] runs in each mode."""
    n_bounds = len(bounds)
    costs = np.full((n_bounds, n_bounds, blocks.shape[1]), np.inf)
    for left, right in zip(required[:-1], required[1:]):
        for first in range(left, right):
            ends = np.arange(first + 1, right + 1)
            costs[first, ends] = np.maximum.accumulate(blocks[first:right], axis=0)
            short = arc[bounds[ends]] - arc[bounds[first]] < min_length - 1e-12
            # A complete CAD primitive may be shorter than the anti-fragmentation
            # threshold. Every optional subdivision still meets that threshold.
            if cad_operations and first == left:
                short[-1] = False
            costs[first, ends[short]] = np.inf
    return costs


def _relaxed_plans(costs, blocked, n_changes, check_cancel, seam_mode=None):
    """Optimize on currently known edges. Unknown transfers are optimistically allowed."""
    size, _, modes = costs.shape
    best = costs[0].copy()  # no interruptions: one run from start to current endpoint
    if seam_mode is not None:
        best[:, np.arange(modes) != seam_mode] = np.inf
    parents = []
    solutions = []
    for changes in range(n_changes + 1):
        check_cancel()
        if changes:
            via = np.full((size, modes), np.inf)
            prev_mode = np.full((size, modes), -1, dtype=int)
            for seam in range(1, size - 1):
                # Endpoints and mode identify one full robot/STS state. Prefer the
                # predecessor with smallest bottleneck among still-permitted edges.
                order = np.argsort(best[seam], kind="stable")
                allowed = ~blocked[seam][order]
                row = np.argmax(allowed, axis=0)
                dest = np.flatnonzero(allowed[row, np.arange(modes)])
                via[seam, dest] = best[seam, order[row[dest]]]
                prev_mode[seam, dest] = order[row[dest]]

            best = np.full((size, modes), np.inf)
            prev_seam = np.full((size, modes), -1, dtype=int)
            for end in range(changes + 1, size):
                value = np.maximum(via[1:end], costs[1:end, end])
                choice = np.argmin(value, axis=0)
                best[end] = value[choice, np.arange(modes)]
                prev_seam[end] = choice + 1
            parents.append((prev_seam, prev_mode))

        mode = int(np.argmin(best[-1])) if seam_mode is None else seam_mode
        value = best[-1, mode]
        # Prefer fewer interruptions at an equal bottleneck. Each solution now
        # represents "at most changes", even though DP layers use exact counts.
        if solutions and solutions[-1][0] <= value:
            solutions.append(solutions[-1])
        elif not np.isfinite(value):
            solutions.append((np.inf, ()))
        else:
            end = size - 1
            runs = []
            for start_at, predecessor in reversed(parents):
                first = int(start_at[end, mode])
                runs.append((first, end, mode))
                end, mode = first, int(predecessor[first, mode])
            runs.append((0, end, mode))
            solutions.append((float(value), tuple(reversed(runs))))
    return solutions


def solve_segments(arc_m, errors, *, min_length_m, max_interruptions, transition_ok,
                   boundaries=None, edge_valid=None, validate_cut=None, cancelled=None,
                   same_mode_at_ends=False, mandatory_seams=None):
    """Minimize the worst cutting error on one ordered contour.

    errors[mode, point] is a nonnegative error or +inf for an invalid pose.
    edge_valid[mode, i] (if supplied) tests the cut between i and i+1.
    A mode denotes a particular continuous station/gamma/IK/optical branch.
    Each change of mode models one withdrawal and entry. Subdividing a run in
    the same mode cannot improve its physical error and is not an interruption.
    transition_ok(point, previous_mode, next_mode) checks the full connector.
    mandatory_seams identifies CAD process boundaries in original sample indices.
    Always end the cut and verify its connector there, even in the same mode.
    Their number is independent of the budget for optional interior splits.
    An explicitly empty sequence describes one full CAD operation; None retains
    the generic continuous-contour minimum-length rule.
    Optional validate_cut(mode, first_point, last_point) evaluates one elementary
    block between seam candidates, including interiors. Return its worst error,
    or +inf for a rejected cut. It must keep the same endpoint states as those
    used by transfer planning. The coarse costs must be lower bounds. Refinement
    may raise, never lower, the cost already established by sampled errors.
    Only connectors in a current candidate optimum are queried. A rejected
    connector removes an edge from the candidate graph, not from physical space.
    """
    arc = np.asarray(arc_m, dtype=float)
    errors = np.asarray(errors, dtype=float)
    if arc.ndim != 1 or len(arc) < 2 or not np.all(np.isfinite(arc)) or np.any(np.diff(arc) <= 0):
        raise ValueError("轮廓弧长必须有限且严格递增")
    if errors.ndim != 2 or errors.shape[1] != len(arc) or not len(errors):
        raise ValueError("候选模式误差表的列数应等于轮廓样点数")
    if np.any(np.isnan(errors)) or np.any(errors < 0):
        raise ValueError("预测误差必须非负，不可用位姿用正无穷表示")
    if not np.isfinite(min_length_m) or min_length_m < 0:
        raise ValueError("最短连续切削长度应为非负有限值")
    if not isinstance(max_interruptions, Integral) or not 0 <= max_interruptions <= 1000:
        raise ValueError("允许中断次数应为 0 到 1000 的整数")
    bounds = candidate_boundaries(arc) if boundaries is None else np.asarray(boundaries)
    if (bounds.ndim != 1 or len(bounds) < 2 or not np.issubdtype(bounds.dtype, np.integer)
            or bounds[0] != 0 or bounds[-1] != len(arc) - 1 or np.any(np.diff(bounds.astype(int)) <= 0)):
        raise ValueError("切缝索引须严格递增并包含轮廓首尾")
    cad_operations = mandatory_seams is not None
    mandatory = tuple(mandatory_seams) if cad_operations else ()
    if (any(not isinstance(i, Integral) for i in mandatory)
            or not set(mandatory).issubset(bounds[1:-1])):
        raise ValueError("固定工艺交界须位于已有内部切缝候选点")
    required = np.r_[0, np.searchsorted(bounds, sorted(set(mandatory))).astype(int), len(bounds) - 1]
    n_required = len(required) - 2
    if edge_valid is not None:
        edge_valid = np.asarray(edge_valid)
        if edge_valid.shape != (len(errors), len(arc) - 1) or edge_valid.dtype != bool:
            raise ValueError("切削区间的可行性表须为模式数 × (点数−1) 的布尔数组")

    def check_cancel():
        if cancelled is not None and cancelled():
            raise RuntimeError("多站位规划已取消")

    check_cancel()
    blocks = _block_costs(errors, edge_valid, bounds)
    validated_blocks = np.zeros(blocks.shape, dtype=bool)
    # Adjacent same-mode segments are one physical cut; their combined run
    # already appears in costs. This eliminates artificial zero-benefit splits.
    blocked = np.broadcast_to(np.eye(len(errors), dtype=bool), (len(bounds), len(errors), len(errors))).copy()
    blocked[required[1:-1]] = False
    check_transition = lru_cache(maxsize=None)(transition_ok)
    n_changes = min(n_required + max_interruptions, len(bounds) - 2)
    while True:
        costs = _segment_costs(arc, blocks, bounds, min_length_m, required, cad_operations)
        if same_mode_at_ends and n_changes:
            # If the lap starts halfway through a protected arc, the first and
            # last cuts are on the same physical arc. Their station/roll must
            # agree. Keep candidate start modes alive separately in the DP.
            solutions = [(np.inf, ())] * (n_changes + 1)
            modes = np.flatnonzero(np.isfinite(blocks[0]) & np.isfinite(blocks[-1]))
            for mode in modes:
                candidate = _relaxed_plans(costs, blocked, n_changes, check_cancel, int(mode))
                solutions = [min(old, new, key=lambda pair: (pair[0], len(pair[1])))
                             for old, new in zip(solutions, candidate)]
        else:
            solutions = _relaxed_plans(costs, blocked, n_changes, check_cancel)
        if validate_cut is not None:
            raised = False
            for _, runs in solutions:
                for begin, end, mode in runs:
                    for block in range(begin, end):
                        if validated_blocks[block, mode]:
                            continue
                        check_cancel()
                        score = float(validate_cut(mode, int(bounds[block]), int(bounds[block + 1])))
                        if np.isnan(score) or score < 0:
                            raise ValueError("加工区间验证须返回非负预测误差或正无穷")
                        validated_blocks[block, mode] = True
                        if score > blocks[block, mode]:
                            blocks[block, mode] = score
                            raised = True
            if raised:
                continue  # Refine cuts before evaluating connectors of this plan.
        rejected = False
        for _, runs in solutions:
            for former, latter in zip(runs[:-1], runs[1:]):
                seam, old, new = latter[0], former[2], latter[2]
                check_cancel()
                if not check_transition(int(bounds[seam]), old, new):
                    blocked[seam, old, new] = True
                    rejected = True
        if not rejected:
            break
    solutions = solutions[n_required:]
    curve = tuple(value for value, _ in solutions)
    plans = tuple(tuple(Segment(mode, int(bounds[a]), int(bounds[b]), float(costs[a, b, mode]))
                        for a, b, mode in runs) for _, runs in solutions)
    padding = max_interruptions + 1 - len(curve)
    return GraphResult(plans[-1], curve + (curve[-1],) * padding, tuple(int(i) for i in bounds),
                       plans + (plans[-1],) * padding)
