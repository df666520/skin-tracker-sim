"""Joint straight-cut allocation with a station-specific sequence of tool rolls."""
from collections import Counter
from dataclasses import dataclass
from math import isfinite

from .multistation_assignment import _line_planner
from .multistation_contour import rebase_operations
from .multistation_engine import planning_stations, validate_settings
from .multistation_graph import prepare_contour
from .multistation_pareto import _keep, _time_ticks
from .multistation_time import finish_plan_report, lead_distance_mm


@dataclass(frozen=True)
class _Cut:
    line: int
    station: int
    # Original local indices supplied to the sequence oracle.
    a: int
    b: int
    # Boundaries on the concatenated graph of ordered straight operations.
    start: int
    end: int
    length_mm: float


def _legal_cuts(planner, line, offset, station_count, settings):
    bounds = planner.indices[planner.boundaries]
    last = len(bounds) - 1
    for left in range(last):
        for right in range(left + 1, last + 1):
            minimum_splits = int(left > 0) + int(right < last)
            if minimum_splits > settings["assignment_max_interruptions"]:
                continue
            a, b = int(bounds[left]), int(bounds[right])
            length = float((planner.arc[b] - planner.arc[a]) * 1000.)
            if minimum_splits and length < settings["min_length_mm"] - 1.e-8:
                continue
            for station in range(station_count):
                yield _Cut(line, station, a, b, offset + left, offset + right, length)


def _allocate(scores, line_ends, budget, move_times, lead_ticks, stiffness, check):
    """Exact Pareto labels on the supplied interval graph for the chosen metric.

    Future cost depends on the last rail station and remaining split allowance.
    Independent cuts do not carry arm/optical endpoint state across boundaries.
    """
    size = line_ends[-1] + 1
    operations = {0, *line_ends}
    outgoing = [[] for _ in range(size)]
    for cut, score in scores.items():
        if score is not None:
            outgoing[cut.start].append((cut, score))
    arrived = [{} for _ in range(size)]
    arrived[0][(0, None)] = [(0., 0, ())]
    for start in range(size - 1):
        check()
        for (used, old), labels in arrived[start].items():
            split_count = used + (start not in operations)
            if split_count > budget:
                continue
            for cut, score in outgoing[start]:
                duration = lead_ticks + (move_times[old][cut.station] if old is not None else 0)
                dest = arrived[cut.end].setdefault((split_count, cut.station), [])
                for previous, ticks, path in labels:
                    cost = (previous - score * cut.length_mm if stiffness else max(previous, score))
                    _keep(dest, cost, ticks + duration, (*path, cut))
        arrived[start].clear()

    front = []
    best_exact = [None] * (budget + 1)
    for (used, _station), labels in arrived[-1].items():
        for label in labels:
            _keep(front, *label)
            best = best_exact[used]
            if best is None or label[:2] < best[:2]:
                best_exact[used] = label
    best = None
    best_by_budget = []
    for label in best_exact:
        if label is not None and (best is None or label[:2] < best[:2]):
            best = label
        best_by_budget.append(best)
    return sorted(front, key=lambda row: row[:2]), best_by_budget


def _verified_allocation(initial, line_ends, settings, rail, validate, check):
    """Use pilot values to nominate witnesses, replace them with checked costs.

    Pilot scores can err in either direction. Only validated cuts participate in
    the final reported front. Other coarse candidates may hide better solutions.
    """
    score_key = "mean_stiffness_n_mm" if settings["coupled_quality"] == "stiffness" else "error_mm"
    stiffness = score_key == "mean_stiffness_n_mm"
    moves, leads, _ = _time_ticks(rail, settings["rail_speed_mm_s"],
                                  lead_distance_mm(settings) / settings["feed_mm_s"])
    args = (line_ends, settings["assignment_max_interruptions"], moves, leads, stiffness, check)
    scores = dict(initial)
    records = {}
    rounds = 0
    while True:
        check()
        front, best = _allocate(scores, *args)
        cuts = dict.fromkeys(c for label in (*front, *best) if label is not None for c in label[2])
        pending = [cut for cut in cuts if cut not in records]
        if not pending:
            break
        rounds += 1
        for cut in pending:
            check()
            record = validate(cut)
            records[cut] = record
            score = None if record is None else float(record[score_key])
            if score is not None and (not isfinite(score) or score < 0.):
                raise ValueError("切削段质量验证返回了无效的目标值")
            scores[cut] = score
    verified = {c: scores[c] for c, record in records.items() if record is not None}
    front, best = _allocate(verified, *args)
    plans = [dict(segments=[records[c] for c in path],
                  extra_interruptions=len(path) - len(line_ends)) for _, _, path in front]
    curve = []
    for label in best:
        if label is None:
            curve.append(None)
        elif stiffness:
            curve.append(-label[0] / sum(c.length_mm for c in label[2]))
        else:
            curve.append(label[0])
    return plans, curve, dict(verification_rounds=rounds, validated_intervals=len(records),
                              feasible_intervals=len(verified))


def plan_coupled_assignment(config, frames_world, *, closed, settings=None, safety_factory, seams=None,
                            cancel_event=None, progress=None):
    """Allocate all CAD straights jointly; an independent cut can vary its roll."""
    from .multistation_sequence import SequenceOracle

    params = validate_settings({**(settings or {}), "planning_mode": "line_assignment",
                                "solver_mode": "coupled"})
    if seams is None or seams.source != "cad" or not any(k == "line" for _, k in seams.operations):
        raise ValueError("耦合分配需要从蒙皮 CAD 边界生成、且包含直线的闭合轨迹")
    frames, arc = prepare_contour(frames_world, closed=closed)
    frames, arc, seams, ids = rebase_operations(frames, arc, seams)
    ends = [j for j, _ in seams.operations[1:]] + [len(arc) - 1]
    edges = [(a, b) for (a, kind), b in zip(seams.operations, ends) if kind == "line"]
    config, station_search, progress = planning_stations(
        config, frames, edges, params, feed_reference=seams.feed_reference,
        cancel_event=cancel_event, progress=progress)

    def check():
        if cancel_event is not None and cancel_event.is_set():
            raise RuntimeError("多站位耦合规划已取消")

    cuts = seams.boundaries(arc, params["boundary_count"]) if params["assignment_max_interruptions"] else ()
    rail = config["stations_m"]
    shared = None
    planners, oracles, lines, line_ends, candidates = [], [], [], [], []
    offset = 0
    for i, (a, b) in enumerate(edges):
        check()
        if progress:
            progress(.02, f"准备第 {i+1}/{len(edges)} 条直线的站位与冗余角序列")
        intervals = 1 + sum(a < point < b for point in cuts)
        p = _line_planner(config, frames[a:b+1], arc[a:b+1] - arc[a], ids[a:b+1],
                          params, intervals, seams.feed_reference, safety_factory, cancel_event, None, shared)
        shared = p.model, p.kin, p.safety
        oracles.append(SequenceOracle(p, i+1))
        planners.append(p)
        lines.append(dict(line_number=i+1, start_index=int(ids[a]), end_index=int(ids[b]),
                          length_mm=float((arc[b] - arc[a]) * 1000.)))
        candidates.extend(_legal_cuts(p, i, offset, len(rail), params))
        offset += len(p.boundaries) - 1
        line_ends.append(offset)

    scores = {}
    fraction = .05

    def detail_progress(_planner_fraction, text):
        progress(fraction, text)

    if progress:
        for planner in planners:
            planner.progress = detail_progress
    for i, cut in enumerate(candidates):
        check()
        if progress:
            fraction = .05 + .4 * i / len(candidates)
            progress(fraction, f"耦合搜索 · 预估区间 {i+1}/{len(candidates)} · 直线 {cut.line+1}")
        score = oracles[cut.line].estimate(cut.station, cut.a, cut.b)
        if score is not None and isfinite(score):
            scores[cut] = float(score)
    trials = 0

    def validate(cut):
        nonlocal trials, fraction
        trials += 1
        if progress:
            fraction = .45 + .5 * trials / len(scores)
            progress(fraction, f"验证耦合方案 · 直线 {cut.line+1} · {station_search['names'][cut.station]}"
                     f" · 已试 {trials} 个区间")
        return oracles[cut.line].validate(cut.station, cut.a, cut.b)

    plans, curve, stats = _verified_allocation(scores, line_ends, params, rail, validate, check)
    failures = Counter()
    examples = []
    for i, (line, p) in enumerate(zip(lines, planners)):
        failures.update(p.rejected)
        line["failures"] = dict(p.rejected.most_common())
        examples.extend(dict(line_number=i+1, **example) for example in p.failure_examples.values())
    message = ""
    if not plans:
        reasons = "、".join(k for k, _ in failures.most_common(3))
        message = "当前站位、切分预算和冗余角候选下未找到能覆盖全部直线的连续关节序列。"
        if reasons:
            message += f"主要淘汰原因：{reasons}。"
    stats.update(candidate_intervals=len(candidates), estimated_intervals=len(scores),
                 front_scope="validated_cut_sequences", interval_selection="pilot_pareto_then_validation",
                 per_line=[o.diagnostics for o in oracles])
    report = dict(planning_mode="line_assignment", station_search=station_search,
                  success=bool(plans), message=message, transitions_checked=False, segments=[], transfers=[],
                  settings=params, line_count=len(lines), lines=lines, extra_interruptions=None,
                  assigned_length_mm=0., straight_length_mm=sum(l["length_mm"] for l in lines),
                  worst_error_mm=None, frontier=curve, frontier_metric=(
                      "mean_stiffness_n_mm" if params["coupled_quality"] == "stiffness" else "worst_error_mm"),
                  diagnostics=dict(sequence_search=stats, failures=dict(failures.most_common()),
                                   failure_examples=examples, transfer_trials=0,
                                   ik_calls=sum(p.ik_calls for p in planners),
                                   safety_samples=sum(p.checks for p in planners)))
    return finish_plan_report(report, plans, params)
