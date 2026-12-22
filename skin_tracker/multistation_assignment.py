"""Assign CAD straight edges to machining stations using only cutting constraints."""
from collections import Counter
from functools import lru_cache

import numpy as np

from .multistation_contour import ContourPolicy, rebase_operations
from .multistation_engine import _Planner, planning_stations, validate_settings
from .multistation_graph import Segment, _block_costs, prepare_contour, solve_segments
from .multistation_pareto import solve_pareto_segments
from .multistation_roll import roll_search_report
from .multistation_posture import posture_minima
from .multistation_time import finish_plan_report, lead_distance_mm


def _allocate_budget(line_plans, budget):
    """Minimize the largest line error with one shared allowance of extra cuts.

    Each option is already the optimum for *at most* its local split budget.
    On an equal bottleneck prefer fewer actual interruptions.
    """
    previous = [(0., 0, ()) for _ in range(budget + 1)]
    for options in line_plans:
        current = []
        for limit in range(budget + 1):
            choices = [current[-1]] if current else []
            for local in range(limit + 1):
                segments = options[local]
                error, splits, allocation = previous[limit - local]
                if segments and np.isfinite(error):
                    local_error = max(segment["error_mm"] for segment in segments)
                    choices.append((max(error, local_error), splits + len(segments) - 1,
                                    (*allocation, local)))
            current.append(min(choices, default=(np.inf, 0, ())))
        previous = current
    return previous


def _cut_record(planner, seg, line_number):
    start, end = planner.indices[[seg.start, seg.end]]
    bounds = planner.boundaries
    inside = bounds[(bounds >= seg.start) & (bounds <= seg.end)]
    states = []
    for a, b in zip(inside[:-1], inside[1:]):
        block = planner.cut_paths[seg.mode, a, b]
        states.extend(block[1:] if states else block)
    station, gamma = planner.modes[seg.mode]
    return dict(kind="line", line_number=line_number, station_index=station,
                station_name=planner.names[station], gamma_deg=gamma, rail_m=planner.rail(seg.mode),
                start_index=int(planner.source_indices[start]), end_index=int(planner.source_indices[end]),
                length_mm=float((planner.arc[end] - planner.arc[start]) * 1000.),
                error_mm=seg.error, points_world=planner.frames[start:end+1, :3, 3].tolist(),
                samples=[state.record() for state in states], posture_minima=posture_minima(states))


def _line_planner(config, frames, arc, source_ids, settings, num_intervals, feed_reference,
                  safety_factory, cancel_event, progress, shared_workcell):
    """Each line keeps its own IK branches; the worker shares one physical scene."""
    n = len(frames)
    intervals = ((1, n - 2),) if num_intervals > 1 and n > 2 else ()
    policy = ContourPolicy(n, intervals, False, source="cad", line_count=1,
                           operations=((0, "line"),), feed_reference=feed_reference)
    # Allocate the optional seam grid over all straight edges by world length.
    # Within this isolated edge, only its allocated number of seams is needed.
    planner = _Planner(config, frames, arc, {**settings, "boundary_count": num_intervals},
                       safety_factory, cancel_event, progress, policy,
                       shared_workcell=shared_workcell)
    planner.source_indices = source_ids
    return planner


def _line_options(planner, settings, cancel_event):
    """Keep all modes for the joint search and the single-line coverage diagnostics."""
    coarse_errors = planner.coarse()
    planner.fraction = .5
    block_costs = _block_costs(coarse_errors, None, planner.boundaries)
    block_index = {a: i for i, a in enumerate(planner.boundaries[:-1])}

    @lru_cache(maxsize=None)
    def validate(mode, a, b):
        error = planner.validate_cut(mode, a, b, require_lap_leads=False)
        block = block_index[a]
        block_costs[block, mode] = max(block_costs[block, mode], error)
        return error

    result = solve_segments(
        planner.arc[planner.indices], coarse_errors, min_length_m=settings["min_length_mm"] / 1000.,
        max_interruptions=settings["assignment_max_interruptions"], boundaries=planner.boundaries,
        mandatory_seams=(), transition_ok=lambda *_: True, validate_cut=validate,
        cancelled=cancel_event.is_set if cancel_event is not None else None,
    )
    options = [[dict(error_mm=s.error, segment=s) for s in cuts] for cuts in result.segments_by_budget]
    return options, block_costs, validate


def _joint_plans(planners, block_tables, validators, settings, cancel_event):
    """Join only along the process-order axis; each CAD line retains its own endpoints."""
    sizes = [len(table) for table in block_tables]
    offsets = np.r_[0, np.cumsum(sizes)]
    line_for_block = np.repeat(np.arange(len(planners)), sizes)
    lengths = np.concatenate([np.diff(p.arc[p.indices[p.boundaries]]) for p in planners])
    arc = np.r_[0., np.cumsum(lengths)]
    # Each line refines different angular basins. Give each (station, roll)
    # one identity in the joint graph, with absent local candidates infeasible.
    modes = sorted(set().union(*(p.modes for p in planners)))
    global_id = {mode: i for i, mode in enumerate(modes)}
    local_ids = []
    blocks = np.full((len(arc) - 1, len(modes)), np.inf)
    for line, (p, table) in enumerate(zip(planners, block_tables)):
        columns = [global_id[mode] for mode in p.modes]
        local_ids.append({col: i for i, col in enumerate(columns)})
        blocks[offsets[line]:offsets[line + 1], columns] = table

    def local_bounds(a, b):
        line = int(line_for_block[a])
        bounds = planners[line].boundaries
        return line, int(bounds[a - offsets[line]]), int(bounds[b - offsets[line]])

    def validate(mode, a, b):
        line, first, last = local_bounds(a, b)
        return validators[line](local_ids[line][mode], first, last)

    planner = planners[0]
    graph = solve_pareto_segments(
        arc, block_errors=blocks, boundaries=np.arange(len(arc)),
        mandatory_seams=offsets[1:-1], min_length_m=settings["min_length_mm"] / 1000.,
        max_interruptions=settings["assignment_max_interruptions"],
        station_positions_m=[planner.config["stations_m"][station] for station, _ in modes],
        rail_speed_mm_s=settings["rail_speed_mm_s"],
        lead_time_s=lead_distance_mm(settings) / settings["feed_mm_s"],
        validate_cut=validate, cancelled=cancel_event.is_set if cancel_event is not None else None,
    )

    @lru_cache(maxsize=None)
    def record(s):
        line, first, last = local_bounds(s.start, s.end)
        local = Segment(local_ids[line][s.mode], first, last, s.error)
        return _cut_record(planners[line], local, line + 1)

    return [dict(segments=[record(s) for s in plan.segments],
                 extra_interruptions=len(plan.segments) - len(planners)) for plan in graph.plans]


def plan_line_assignment(config, frames_world, *, closed, settings=None, safety_factory, seams=None,
                         cancel_event=None, progress=None, ik_cache_dir=None, preparation=None, posture_cache=None):
    """Plan only the cutting portions of verified CAD straight edges in contour order.

    No IK, optical pose, clearance test or continuity condition couples distinct
    assigned cuts. Witness samples belong only to their own segment.
    """
    params = validate_settings(settings)
    params["planning_mode"] = "line_assignment"
    if params["solver_mode"] == "mdg_paper":
        from .multistation_paper import plan_paper_assignment
        return plan_paper_assignment(config, frames_world, closed=closed, settings=params,
                                     safety_factory=safety_factory, cancel_event=cancel_event, progress=progress,
                                     ik_cache_dir=ik_cache_dir, preparation=preparation, posture_cache=posture_cache)
    if preparation is not None:
        raise ValueError("逆解预计算和约束分析仅适用于论文求解模式")
    if params["solver_mode"] == "mdg":
        from .multistation_mdg import plan_mdg_assignment
        return plan_mdg_assignment(config, frames_world, closed=closed, settings=params, safety_factory=safety_factory,
                                   seams=seams, cancel_event=cancel_event, progress=progress)
    if params["solver_mode"] == "coupled":
        from .multistation_coupled import plan_coupled_assignment
        return plan_coupled_assignment(config, frames_world, closed=closed, settings=params, safety_factory=safety_factory,
                                       seams=seams, cancel_event=cancel_event, progress=progress)
    if seams is None or seams.source != "cad" or not any(k == "line" for _, k in seams.operations):
        raise ValueError("直线分配需要至少一条可核实的 CAD 直线，请选择从蒙皮 CAD 边界生成的轨迹")
    frames, arc = prepare_contour(frames_world, closed=closed)
    frames, arc, seams, source_ids = rebase_operations(frames, arc, seams)
    ends = [start for start, _ in seams.operations[1:]] + [len(arc) - 1]
    edges = [(start, end) for (start, kind), end in zip(seams.operations, ends) if kind == "line"]
    config, search, progress = planning_stations(
        config, frames, edges, params, feed_reference=seams.feed_reference,
        cancel_event=cancel_event, progress=progress)
    budget = params["assignment_max_interruptions"]
    cuts = seams.boundaries(arc, params["boundary_count"]) if budget else np.array([], dtype=int)
    planners, lines = [], []
    shared_workcell = None
    for line_number, (start, end) in enumerate(edges, 1):
        if cancel_event is not None and cancel_event.is_set():
            raise RuntimeError("直线分配已取消")
        def line_progress(fraction, text, line=line_number):
            progress(.5 * (line - 1 + fraction) / len(edges), f"直线 {line}/{len(edges)} · {text}")

        ids = source_ids[start:end+1]
        planner = _line_planner(
            config, frames[start:end+1], arc[start:end+1] - arc[start], ids, params,
            1 + int(np.count_nonzero((cuts > start) & (cuts < end))), seams.feed_reference,
            safety_factory, cancel_event, line_progress if progress else None, shared_workcell)
        shared_workcell = (planner.model, planner.kin, planner.safety)
        planners.append(planner)
        lines.append(dict(line_number=line_number, start_index=int(ids[0]), end_index=int(ids[-1]),
                          length_mm=float((arc[end] - arc[start]) * 1000.)))

    local_options, block_tables, validators = [], [], []
    for line, planner in zip(lines, planners):
        options, table, validate = _line_options(planner, params, cancel_event)
        line["minimum_splits"] = next((k for k, option in enumerate(options) if option), None)
        local_options.append(options)
        block_tables.append(table)
        validators.append(validate)

    # The per-budget minimax curve remains useful as a deformation-only report.
    # Its witness station choices do not restrict the time/deformation search.
    optimum = _allocate_budget(local_options, budget)
    alternatives = []
    if np.isfinite(optimum[-1][0]) and params["solver_mode"] == "minimax":
        _, splits, allocation = optimum[-1]
        segments = [_cut_record(planner, item["segment"], i)
                    for i, (planner, options, k) in enumerate(zip(planners, local_options, allocation), 1)
                    for item in options[k]]
        alternatives = [dict(segments=segments, extra_interruptions=splits)]
    elif np.isfinite(optimum[-1][0]):
        if progress:
            def joint_progress(_, text):
                progress(.55, "联合搜索变形与工时 · " + text)
            for planner in planners:
                planner.progress = joint_progress
            joint_progress(0, "正在比较直线段及相邻站位")
        alternatives = _joint_plans(planners, block_tables, validators, params, cancel_event)

    counts, failures, examples = Counter(), Counter(), []
    for line, planner in zip(lines, planners):
        counts.update(dict(ik_calls=planner.ik_calls, coarse_points=len(planner.indices),
                           safety_samples=planner.checks, cut_blocks=planner.blocks))
        line["failures"] = dict(planner.rejected.most_common())
        failures.update(planner.rejected)
        examples.extend(dict(line_number=line["line_number"], **note)
                        for note in planner.failure_examples.values())

    message = ""
    if not alternatives:
        unassigned = []
        for line in lines:
            if line["minimum_splits"] is None:
                reasons = "、".join(list(line["failures"])[:3]) or "候选无法连续覆盖"
                unassigned.append(f"直线 {line['line_number']}（P{line['start_index']+1}–"
                                  f"P{line['end_index']+1}，{reasons}）")
        if unassigned:
            message = "当前站位、冗余角与切分预算下未能覆盖" + "、".join(unassigned) + "。"
        else:
            minimum = sum(line["minimum_splits"] for line in lines)
            message = f"覆盖全部直线至少需要 {minimum} 次额外切分，当前总上限为 {budget} 次。"
    report = dict(planning_mode="line_assignment", station_search=search, success=bool(alternatives), message=message,
                  transitions_checked=False, transfers=[], segments=[], settings=params,
                  line_count=len(lines), lines=lines, extra_interruptions=None,
                  assigned_length_mm=0., straight_length_mm=sum(line["length_mm"] for line in lines),
                  worst_error_mm=None,
                  frontier=[value if np.isfinite(value) else None for value, _, _ in optimum],
                  diagnostics=dict(**counts, transfer_trials=0, roll_search=roll_search_report(planners),
                                   failures=dict(failures), failure_examples=examples))
    return finish_plan_report(report, alternatives, params)
