"""Build the machining MDG from the scene, then check its selected cutting edges."""
from collections import Counter
from functools import lru_cache
from itertools import chain
from math import isclose
from statistics import median
from time import perf_counter

import numpy as np

from .multistation_assignment import _line_planner
from .multistation_contour import rebase_operations
from .multistation_engine import NSGA_COMPARISONS, _Rejected, planning_stations, validate_settings
from .multistation_graph import prepare_contour
from .multistation_mdg_graph import MDGLine, solve_mdg, switch_edge_counts
from .multistation_sequence import SequenceOracle
from .multistation_time import finish_plan_report, lead_distance_mm


class _SceneLine:
    """One retained IK/optical branch per MDG node, shared by adjoining cut edges."""

    def __init__(self, planner, line_number):
        self.oracle = SequenceOracle(planner, line_number)
        self.anchors = {}
        self.checked_edges = {}

    def build(self):
        oracle = self.oracle
        layers = [set() for _ in oracle.layer_mm]
        edges = [{} for _ in layers[1:]]
        for station in range(len(oracle.p.names)):
            table = oracle._lattice(station)
            for h, quality in enumerate(table.quality):
                oracle.p.check_cancel()
                layers[h].update((station, int(k)) for k in np.flatnonzero(np.isfinite(quality)))
                if h == 0:
                    continue
                dt = (oracle.layer_mm[h] - oracle.layer_mm[h-1]) / oracle.feed
                change = np.max(np.abs(table.arm[h-1, :, None] - table.arm[h, None, :]), axis=2)
                connected = change <= min(oracle.max_step, oracle.max_speed * dt) + 1.e-9
                for old, new in zip(*np.nonzero(connected)):
                    pair = (station, int(old)), (station, int(new))
                    edges[h-1][pair] = float(.5 * (table.quality[h-1, old] + quality[new]))
        return MDGLine(oracle.layer_mm, layers, edges, set(map(int, oracle.p.boundaries[1:-1])))

    def _anchor(self, h, node):
        # Choose one deterministic optical winding per node. Graph edges can
        # then be composed without silently resetting the target or tracker.
        key = h, node
        if key not in self.anchors:
            station, col = node
            p = self.oracle.p
            q = self.oracle.lattices[station].arm[h, col]
            try:
                self.anchors[key] = p.sample(p.config["stations_m"][station], q, None, "cut")
            except _Rejected as exc:
                self.anchors[key] = (str(exc), exc.details)
        anchor = self.anchors[key]
        if isinstance(anchor, tuple):
            raise _Rejected(anchor[0], details=anchor[1])
        return anchor

    def check_edge(self, layer, left, right):
        """Check exactly the arm endpoints and roll interpolation chosen in the MDG."""
        oracle = self.oracle
        p = oracle.p
        station, old = left
        new = right[1]
        i, j = map(int, p.indices[layer:layer+2])
        table = oracle.lattices[station]
        try:
            start = self._anchor(layer, left)
            end = self._anchor(layer + 1, right)
            states, angles, distances, offsets = oracle._edge(station, layer + 1, old, new, start)
            # Check the incoming step against the canonical winding of BOTH
            # devices. The next MDG edge starts at this very same state.
            prior = states[-2] if len(states) > 1 else start
            states[-1] = p.sample(end.rail, end.arm, prior, "cut", anchor=end)
            record = oracle._record(station, i, j, [start, *states],
                                    [float(table.angles[old]), *angles],
                                    [oracle.arc_mm[i], *distances],
                                    [0, *(index + 1 for index in offsets)])
        except _Rejected as exc:
            oracle._note(station, j, table.angles[new], exc, "MDG 切削边加密验证")
            return None
        self.checked_edges[layer, left, right] = record
        return record["mean_stiffness_n_mm"]

    def record_cut(self, cut):
        """Join edge witnesses, counting each internal CAD vertex exactly once."""
        pieces = [self.checked_edges[h, left, right] for h, (left, right) in
                  enumerate(zip(cut.nodes, cut.nodes[1:]), cut.start)]
        first, last = pieces[0], pieces[-1]
        samples = list(first["samples"])
        indices = list(first["vertex_sample_indices"])
        source_ids = list(first["source_indices"])
        points = list(first["points_world"])
        length = first["length_mm"]
        for part in pieces[1:]:
            offset = len(samples) - 1
            samples.extend(dict(row, distance_mm=length + row["distance_mm"])
                           for row in part["samples"][1:])
            indices.extend(offset + i for i in part["vertex_sample_indices"][1:])
            source_ids.extend(part["source_indices"][1:])
            points.extend(part["points_world"][1:])
            length += part["length_mm"]
        return dict(first, end_index=last["end_index"], length_mm=length, samples=samples,
                    vertex_sample_indices=indices, source_indices=source_ids, points_world=points,
                    gamma_sequence_deg=[samples[i]["gamma_deg"] for i in indices],
                    arm_sequence_deg=[samples[i]["arm_deg"] for i in indices],
                    error_mm=max(part["error_mm"] for part in pieces),
                    mean_stiffness_n_mm=sum(part["mean_stiffness_n_mm"] * part["length_mm"]
                                            for part in pieces) / length,
                    posture_minima={key: min((item["posture_minima"][key] for item in pieces
                                              if item["posture_minima"][key] is not None), default=None)
                                    for key in first["posture_minima"]})


def _same_objectives(sparse, dense):
    # A non-dominated front has one objective pair per distinct time.
    left = sorted(sparse, key=lambda p: p.time_s)
    right = sorted(dense, key=lambda p: p.time_s)
    return len(left) == len(right) and all(
        isclose(a.time_s, b.time_s, rel_tol=0., abs_tol=1.e-9)
        and isclose(a.mean_stiffness_n_mm, b.mean_stiffness_n_mm, rel_tol=0., abs_tol=1.e-7)
        for a, b in zip(left, right))


def _validate_front(scenes, graphs, move_s, settings, check, progress, stats):
    # The paper graph has fixed endpoint costs and checked configurations.
    # The older line planner refines provisional edge costs on each front.
    paper = settings.get("solver_mode") == "mdg_paper"
    rounds = rejected = 0
    mode = settings["mdg_graph_mode"]
    modes = ("sparse", "dense") if mode == "compare" else (mode,)
    repetitions = 6 if mode == "compare" else 1
    dp_times = {name: [0.] * repetitions for name in modes}
    solver_args = dict(feed_mm_s=settings["feed_mm_s"],
                       lead_s=0. if paper else lead_distance_mm(settings) / settings["feed_mm_s"],
                       max_splits=None if paper else settings["assignment_max_interruptions"],
                       exact_station_count=settings.get("mdg_exact_station_count") or None,
                       min_length_mm=0. if paper else settings["min_length_mm"], check=check)
    verification_s = stats.get("verification_s", 0.)
    all_rounds_same = True
    while True:
        fronts = {}
        for repeat in range(repetitions):
            # Alternate order within each identical graph snapshot. A timing
            # replicate sums one DP solve for every geometry-refinement round.
            for index, name in enumerate(modes if repeat % 2 == 0 else reversed(modes)):
                check()
                if paper and progress:
                    # The manuscript uses a single ordered line. Report the
                    # actual pass and CL interval even during a long dense pass.
                    ordinal = repeat * len(modes) + index
                    total = repetitions * len(modes)
                    span = .01 if settings.get("paper_method") in NSGA_COMPARISONS else .09
                    scope = "稀疏图" if name == "sparse" else "稠密图"
                    planner = scenes[0].p

                    def report_interval(i, n):
                        planner.fraction = .90 + span * (ordinal + i/n) / total
                        planner.notice(f"MDG · {scope} · 求解 {ordinal+1}/{total} · 刀位区间 {i+1}/{n}")

                    solver_args["layer_progress"] = report_interval
                start = perf_counter()
                front = solve_mdg(graphs, move_s, graph_mode=name, **solver_args)
                dp_times[name][repeat] += perf_counter() - start
                fronts[name] = front
        if mode == "compare":
            all_rounds_same &= _same_objectives(fronts["sparse"], fronts["dense"])
        if paper:
            break
        pending = {}
        # Tied objectives can have different witnesses. Check the union so
        # neither variant can publish a path the geometry checker has not seen.
        for plan in chain.from_iterable(fronts.values()):
            for cut in plan.cuts:
                for h, (left, right) in enumerate(zip(cut.nodes, cut.nodes[1:]), cut.start):
                    if (h, left, right) not in scenes[cut.line].checked_edges:
                        pending[cut.line, h, left, right] = None
        if not pending:
            break
        rounds += 1
        start = perf_counter()
        for k, (line, h, left, right) in enumerate(pending, 1):
            check()
            if progress:
                progress(.7, f"MDG 第 {rounds} 轮 · 验证所选切削边 {k}/{len(pending)}")
            weight = scenes[line].check_edge(h, left, right)
            if weight is None:
                rejected += 1
                del graphs[line].edges[h][left, right]
            else:
                graphs[line].edges[h][left, right] = weight
        verification_s += perf_counter() - start

    stats["verification_s"] = verification_s
    def objectives(plans):
        return [dict(time_s=p.time_s, mean_stiffness_n_mm=p.mean_stiffness_n_mm,
                     station_count=len({cut.nodes[0][0] for cut in p.cuts})) for p in plans]

    if mode == "compare":
        sparse, dense = fronts["sparse"], fronts["dense"]
        same = _same_objectives(sparse, dense)
        stats["comparison"] = dict(
            repetitions=repetitions, paired_walls_s=dp_times,
            sparse_dp_s=median(dp_times["sparse"]), dense_dp_s=median(dp_times["dense"]),
            sparse_front=objectives(sparse), dense_front=objectives(dense),
            same_objectives=same, all_rounds_same_objectives=all_rounds_same,
            same_witnesses=same and {p.cuts for p in sparse} == {p.cuts for p in dense},
            time_tolerance_s=1.e-9, stiffness_tolerance_n_mm=1.e-7)
    else:
        stats["dp_s"] = dp_times[mode][0]
    if paper and settings.get("paper_method") in NSGA_COMPARISONS:
        stats["dp_s"] = median(dp_times[modes[0]])
        stats["reference_front"] = objectives(fronts[modes[0]])
    return _record_plans(scenes, fronts[modes[0]]), rounds, rejected


def _record_plans(scenes, front):
    """Materialize only the selected paths, sharing identical cut records."""
    @lru_cache(maxsize=None)
    def record(cut):
        return scenes[cut.line].record_cut(cut)

    return [dict(segments=[record(cut) for cut in plan.cuts],
                 extra_interruptions=len(plan.cuts)-len(scenes)) for plan in front]


def plan_mdg_assignment(config, frames_world, *, closed, settings=None, safety_factory, seams=None,
                        cancel_event=None, progress=None):
    """Solve ordered CAD straights with a sparse, dense or paired MDG search."""
    planning_start = perf_counter()
    params = validate_settings({**(settings or {}), "planning_mode": "line_assignment", "solver_mode": "mdg"})
    if seams is None or seams.source != "cad" or not any(kind == "line" for _, kind in seams.operations):
        raise ValueError("MDG 求解需要从蒙皮 CAD 边界生成的、含直线的闭合位姿轨迹")
    frames, arc = prepare_contour(frames_world, closed=closed)
    frames, arc, seams, ids = rebase_operations(frames, arc, seams)
    ends = [start for start, _ in seams.operations[1:]] + [len(arc)-1]
    lines = [(a, b) for (a, kind), b in zip(seams.operations, ends) if kind == "line"]
    config, search, progress = planning_stations(config, frames, lines, params, feed_reference=seams.feed_reference,
                                                cancel_event=cancel_event, progress=progress)
    cuts = seams.boundaries(arc, params["boundary_count"]) if params["assignment_max_interruptions"] else ()
    shared = None
    scenes, summaries = [], []
    for index, (a, b) in enumerate(lines, 1):
        p = _line_planner(config, frames[a:b+1], arc[a:b+1] - arc[a], ids[a:b+1], params,
                          1 + sum(a < cut < b for cut in cuts), seams.feed_reference,
                          safety_factory, cancel_event, progress, shared)
        scenes.append(_SceneLine(p, index))
        shared = p.model, p.kin, p.safety
        summaries.append(dict(line_number=index, start_index=int(ids[a]), end_index=int(ids[b]),
                              length_mm=float(1000. * (arc[b]-arc[a]))))
    graphs = []
    for k, scene in enumerate(scenes):
        scene.oracle.p.fraction = .05 + .60*k/len(scenes)
        scene.oracle.p.notice(f"MDG 构建直线 {k+1}/{len(scenes)} 的加工构型图", force=True)
        graphs.append(scene.build())
    stations = np.asarray(config["stations_m"], dtype=float)
    moves = np.abs(stations[:, None] - stations[None, :]) * 1000. / params["rail_speed_mm_s"]
    stats = dict(graph_mode=params["mdg_graph_mode"], graph_build_s=perf_counter()-planning_start,
                 layers=sum(len(g.layers) for g in graphs),
                 candidate_nodes=sum(len(nodes) for g in graphs for nodes in g.layers),
                 candidate_cut_edges=sum(len(edges) for g in graphs for edges in g.edges),
                 switch_layers=sum(len(g.switch_layers) for g in graphs),
                 angle_counts=[s.oracle.diagnostics["station_angle_counts"] for s in scenes],
                 front_scope="sampled_graph_with_verified_front_edges",
                 transfers_checked=False)
    dense, sparse = switch_edge_counts(graphs)
    stats.update(dense_switch_edges=dense, sparse_switch_edges=sparse)
    for scene in scenes:
        scene.oracle.p.fraction = .7
    plans, rounds, rejected = _validate_front(scenes, graphs, moves, params, scenes[0].oracle.p.check_cancel,
                                               progress, stats)
    stats.update(verification_rounds=rounds, verified_cut_edges=sum(len(s.checked_edges) for s in scenes),
                 rejected_cut_edges=rejected)
    failures, examples = Counter(), []
    for scene, summary in zip(scenes, summaries):
        p = scene.oracle.p
        failures.update(p.rejected)
        summary["failures"] = dict(p.rejected.most_common())
        examples.extend(dict(line_number=summary["line_number"], **e) for e in p.failure_examples.values())
    message = "" if plans else "MDG 在当前站位、采样构型、切分及运动约束下未找到覆盖全部直线的方案。"
    if not plans and params.get("mdg_exact_station_count"):
        message += f"本次要求恰好使用 {params['mdg_exact_station_count']} 个不同加工站位。"
    if not plans and failures:
        message += "采样淘汰原因：" + "、".join(key for key, _ in failures.most_common(3)) + "。"
    report = dict(planning_mode="line_assignment", station_search=search, settings=params,
                  success=bool(plans), message=message, segments=[], transfers=[], transitions_checked=False,
                  lines=summaries, line_count=len(lines), extra_interruptions=None, assigned_length_mm=0.,
                  straight_length_mm=sum(row["length_mm"] for row in summaries), worst_error_mm=None,
                  frontier=[], frontier_metric="mean_stiffness_n_mm",
                  diagnostics=dict(mdg=stats, failures=dict(failures.most_common()), failure_examples=examples,
                                   transfer_trials=0, ik_calls=sum(s.oracle.p.ik_calls for s in scenes),
                                   safety_samples=sum(s.oracle.p.checks for s in scenes)))
    result = finish_plan_report(report, plans, params)
    stats["planning_wall_s"] = perf_counter() - planning_start
    return result
