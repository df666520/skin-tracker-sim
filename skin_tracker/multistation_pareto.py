"""Pareto segmentation of an ordered path on its finite station/roll/seam grid."""
from dataclasses import dataclass
from fractions import Fraction
from math import lcm
from numbers import Integral

import numpy as np

from .multistation_graph import Segment, _block_costs, _segment_costs, candidate_boundaries


@dataclass(frozen=True)
class ParetoPlan:
    segments: tuple[Segment, ...]
    error: float
    overhead_s: float  # leads plus between-cut rail travel; cutting time is constant


@dataclass(frozen=True)
class ParetoResult:
    plans: tuple[ParetoPlan, ...]
    curve: tuple[float, ...]  # minimum worst error with at most k extra splits


def _keep(front, error, seconds, runs):
    """Keep one witness per nondominated (maximum error, accumulated time)."""
    if any(e <= error and t <= seconds for e, t, _ in front):
        return
    front[:] = [p for p in front if p[0] < error or p[1] < seconds]
    front.append((error, seconds, runs))


def _time_ticks(rail, rail_speed_mm_s, lead_time_s):
    """Compare decimal input times exactly, including equivalent rail itineraries."""
    speed = Fraction(str(float(rail_speed_mm_s)))
    station_times = [1000 * Fraction(str(float(position))) / speed for position in rail]
    lead = Fraction(str(float(lead_time_s)))
    ticks_per_second = lcm(lead.denominator, *(x.denominator for x in station_times))
    positions = [int(x * ticks_per_second) for x in station_times]
    # Splitting a monotone rail trip at an intermediate station has precisely
    # the same rail cost. Adding rounded seconds per move can introduce a false
    # Pareto tradeoff between paths differing only at machine precision.
    moves = [[abs(x - y) for y in positions] for x in positions]
    return moves, int(lead * ticks_per_second), ticks_per_second


def _operation_costs(arc, blocks, bounds, min_length, required, cad_operations):
    # A cutting run never crosses a mandatory CAD boundary. Allocate costs
    # only within each operation, even for files containing many short edges.
    rows = []
    for first, last in zip(required, required[1:]):
        count = last - first
        costs = _segment_costs(arc, blocks[first:last], bounds[first:last + 1], min_length,
                               (0, count), cad_operations)
        rows.extend(costs[i, i + 1:] for i in range(count))
    return rows


def _search(costs, required, extra_limit, rail_times, lead_time, blocked, match_ends, check):
    # Labels can only dominate at the same boundary, split count and mode.
    # The first mode also affects future feasibility for a wrapped protected arc.
    size = len(costs) + 1
    feasible_ends = [[(i + 1 + np.flatnonzero(np.isfinite(column))).tolist()
                      for column in row.T] for i, row in enumerate(costs)]
    arrived = [{} for _ in range(size)]
    for start in range(size - 1):
        check()
        for mode, ends in enumerate(feasible_ends[start]):
            if not ends:
                continue
            # Before cutting, merge eligible incoming labels for this mode.
            incoming = {}
            if start == 0:
                incoming[(0, mode if match_ends else None)] = [(0., lead_time, ())]
            for (used, old, first), labels in arrived[start].items():
                extra = used + (start not in required)
                if (extra > extra_limit or (mode == old and start not in required)
                        or (start, old, mode) in blocked):
                    continue
                front = incoming.setdefault((extra, first), [])
                move_time = rail_times[old][mode] + lead_time
                for error, seconds, runs in labels:
                    _keep(front, error, seconds + move_time, runs)
            for (used, first), labels in incoming.items():
                for end in ends:
                    if match_ends and end == size - 1 and first != mode:
                        continue
                    segment_error = costs[start][end - start - 1, mode]
                    destination = arrived[end].setdefault((used, mode, first), [])
                    for error, seconds, runs in labels:
                        _keep(destination, max(error, segment_error), seconds,
                              (*runs, (mode, start, end)))
        arrived[start].clear()

    # A solution can be dominated by a higher-split solution in the overall
    # front while still determining the minimax curve at a smaller split cap.
    # Keep those witnesses too until physical validation has finished.
    per_count = [[] for _ in range(extra_limit + 1)]
    for (used, _, _), labels in arrived[-1].items():
        per_count[used].extend(labels)
    front, per_budget = [], []
    best = None
    for choices in per_count:
        for candidate in choices:
            _keep(front, *candidate)
            if best is None or candidate[:2] < best[:2]:
                best = candidate
        per_budget.append(best)
    return sorted(front, key=lambda p: p[:2]), per_budget


def solve_pareto_segments(arc_m, errors=None, *, block_errors=None, min_length_m,
                          max_interruptions, boundaries=None, mandatory_seams=None,
                          station_positions_m, rail_speed_mm_s, lead_time_s,
                          validate_cut=None, transition_ok=None, same_mode_at_ends=False,
                          cancelled=None):
    """Find all distinct nondominated objective pairs and one plan for each.

    Supply per-mode point errors or a table of elementary block lower bounds
    (rows between successive boundaries, columns station/roll modes). The
    latter allows concatenated CAD lines to keep separate endpoint IK checks.
    All callback indices and output Segment indices refer to arc_m. Rail
    motion is charged once between adjacent cuts and each cut incurs its own
    complete set of lead motions, including the first and last cuts.
    """
    arc = np.asarray(arc_m, dtype=float)
    if arc.ndim != 1 or len(arc) < 2 or not np.isfinite(arc).all() or np.any(np.diff(arc) <= 0):
        raise ValueError("轮廓弧长必须有限且严格递增")
    bounds = candidate_boundaries(arc) if boundaries is None else np.asarray(boundaries)
    if (bounds.ndim != 1 or len(bounds) < 2 or not np.issubdtype(bounds.dtype, np.integer)
            or bounds[0] != 0 or bounds[-1] != len(arc) - 1 or np.any(np.diff(bounds.astype(int)) <= 0)):
        raise ValueError("切缝索引须严格递增并包含轮廓首尾")
    if not isinstance(max_interruptions, Integral) or not 0 <= max_interruptions <= 1000:
        raise ValueError("额外切分上限必须为 0 到 1000 的整数")
    if not np.isfinite(min_length_m) or min_length_m < 0:
        raise ValueError("最短切削长度必须非负且有限")
    rail = np.asarray(station_positions_m, dtype=float)
    if rail.ndim != 1 or not len(rail) or not np.isfinite(rail).all():
        raise ValueError("每个候选模式需要一个有限的站位坐标")
    if not np.isfinite(rail_speed_mm_s) or rail_speed_mm_s <= 0 or not np.isfinite(lead_time_s) or lead_time_s < 0:
        raise ValueError("导轨速度须为有限正数，进退刀时间须为有限非负数")
    if (errors is None) == (block_errors is None):
        raise ValueError("请提供点误差或加工区间误差表")
    if block_errors is None:
        errors = np.asarray(errors, dtype=float)
        if errors.shape != (len(rail), len(arc)) or np.any(errors < 0) or np.isnan(errors).any():
            raise ValueError("点误差表须包含每个模式在各点的非负预测误差")
        blocks = _block_costs(errors, None, bounds)
    else:
        blocks = np.array(block_errors, dtype=float, copy=True)
        if (blocks.shape != (len(bounds) - 1, len(rail)) or np.any(blocks < 0)
                or np.isnan(blocks).any()):
            raise ValueError("区间误差表须包含每个区间、各候选模式的非负预测误差")
    mandatory = tuple(mandatory_seams) if mandatory_seams is not None else ()
    if any(not isinstance(i, Integral) for i in mandatory) or not set(mandatory).issubset(bounds[1:-1]):
        raise ValueError("固定工艺交界须位于内部切缝候选点")
    required = np.r_[0, np.searchsorted(bounds, sorted(set(mandatory))).astype(int), len(bounds) - 1]
    extra_limit = min(max_interruptions, len(bounds) - len(required))
    rail_ticks, lead_ticks, ticks_per_second = _time_ticks(rail, rail_speed_mm_s, lead_time_s)
    verified_blocks, valid_moves, blocked = set(), set(), set()

    def check():
        if cancelled is not None and cancelled():
            raise RuntimeError("多站位规划已取消")

    # Relax every unchecked edge. Once every nondominated witness (and each
    # budget minimum) passes, validating a dominated alternative cannot make
    # it overtake the front: verification only raises costs or excludes edges.
    while True:
        check()
        costs = _operation_costs(arc, blocks, bounds, min_length_m, required, mandatory_seams is not None)
        front, minima = _search(costs, set(required[1:-1]), extra_limit, rail_ticks, lead_ticks,
                                blocked, same_mode_at_ends, check)
        witnesses = dict.fromkeys(row[2] for row in (*front, *minima) if row is not None)
        changed = False
        if validate_cut is not None:
            for runs in witnesses:
                for mode, left, right in runs:
                    for block in range(left, right):
                        key = mode, block
                        if key in verified_blocks:
                            continue
                        check()
                        score = float(validate_cut(mode, int(bounds[block]), int(bounds[block + 1])))
                        if np.isnan(score) or score < 0:
                            raise ValueError("加工区间验证须返回非负预测误差或正无穷")
                        verified_blocks.add(key)
                        if score > blocks[block, mode]:
                            blocks[block, mode] = score
                            changed = True
            if changed:
                continue
        if transition_ok is not None:
            for runs in witnesses:
                for (old, _, seam), (new, _, _) in zip(runs, runs[1:]):
                    key = seam, old, new
                    if key in valid_moves or key in blocked:
                        continue
                    check()
                    if transition_ok(int(bounds[seam]), old, new):
                        valid_moves.add(key)
                    else:
                        blocked.add(key)
                        changed = True
        if not changed:
            break
    plans = tuple(ParetoPlan(tuple(Segment(m, int(bounds[a]), int(bounds[b]), float(costs[a][b - a - 1, m]))
                                   for m, a, b in runs), float(error), ticks / ticks_per_second)
                  for error, ticks, runs in front)
    curve = tuple(np.inf if row is None else float(row[0]) for row in minima)
    return ParetoResult(plans, curve + (curve[-1],) * (max_interruptions - extra_limit))
