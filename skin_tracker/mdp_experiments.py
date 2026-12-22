"""Independent parameter sweeps of the verified MDG cutting front."""
from __future__ import annotations

import csv
from copy import deepcopy
from io import StringIO
import json
from math import isfinite
import re
from time import perf_counter

import numpy as np

from .multistation_assignment import plan_line_assignment
from .multistation_engine import DEFAULTS, validate_settings
from .multistation_graph import prepare_contour
from .multistation_roll import sampled_rolls
from .stations import station_names


SWEEP_PARAMETERS = {
    "gamma_step_deg": "冗余角步长 (°)",
    "sample_mm": "路径采样间距 (mm)",
    "assignment_max_interruptions": "直线额外切分上限",
    "boundary_count": "候选切缝数量",
    "min_length_mm": "最短切削段 (mm)",
    "candidate_station_count": "候选站位数量",
    "feed_mm_s": "进给速度 (mm/s)",
    "rail_speed_mm_s": "导轨速度 (mm/s)",
    "retract_mm": "抬刀距离 (mm)",
    "min_joint_margin_deg": "关节限位裕度 (°)",
    "min_position_isotropy": "位置各向同性下限",
    "min_stiffness_n_mm": "最弱方向刚度下限 (N/mm)",
    "sequence_max_joint_step_deg": "相邻切削点关节角差上限 (°)",
    "sequence_max_joint_speed_deg_s": "切削关节平均速度上限 (°/s)",
    "mdg_graph_mode": "MDG 图结构",
}

PAPER_SWEEP_PARAMETERS = {
    key: SWEEP_PARAMETERS[key] for key in (
        "gamma_step_deg", "candidate_station_count", "feed_mm_s", "rail_speed_mm_s", "mdg_graph_mode")
}
PAPER_SWEEP_PARAMETERS["mdg_switch_overhead_s"] = "每次换站抬落刀总时间 (s)"
PAPER_SWEEP_PARAMETERS["mdg_workers"] = "构图进程数"


def saved_roll_range(config):
    """Use scene endpoints independently, preserving an explicitly saved zero."""
    if not isinstance(config, dict):
        raise ValueError("场景 JSON 须为对象")
    saved = config.get("multistation_planning") or {}
    if not isinstance(saved, dict):
        raise ValueError("多站位规划参数无效")
    return {key: saved.get(key, DEFAULTS[key]) for key in ("gamma_start_deg", "gamma_end_deg")}


def roll_fields(settings):
    """Export angular bounds with each run, including infeasible cases."""
    data = {key: settings.get(key, DEFAULTS[key])
            for key in ("gamma_start_deg", "gamma_end_deg", "gamma_step_deg")}
    # The legacy solver can adapt its angular sampling by station.
    if settings.get("solver_mode") == "mdg_paper":
        data["gamma_sample_count"] = len(sampled_rolls(data))
    return data


def _tokens(values):
    if values is None:
        return []
    if isinstance(values, str):
        return [v for v in re.split(r"[\s,，;；、]+", values.strip()) if v]
    if np.isscalar(values):
        return [values]
    return list(values)


def _number(value, label, *, integer=False):
    try:
        number = float(value)
        if isinstance(value, (bool, np.bool_)) or not isfinite(number):
            raise ValueError
        if integer and not number.is_integer():
            raise ValueError
    except (ValueError, TypeError, OverflowError):
        kind = "整数" if integer else "有限数值"
        raise ValueError(f"{label}须为{kind}，收到 {value!r}") from None
    return int(number) if integer else number


def _stations(cfg):
    positions = [_number(p, "站位位置") for p in cfg["stations_m"]]
    names = station_names(cfg)
    if not positions or any(a >= b for a, b in zip(positions, positions[1:])):
        raise ValueError("候选站位的导轨坐标须严格递增，且至少包含一个站位")
    if len(names) != len(positions) or len(set(names)) != len(names):
        raise ValueError("站位名称须与位置一一对应")
    return [dict(source_index=i, name=name, rail_m=p) for i, (name, p) in enumerate(zip(names, positions))]


def _subset(stations, count):
    """Evenly spaced table indices, including both ends. One station uses the rail midpoint."""
    n = len(stations)
    if not 1 <= count <= n:
        raise ValueError(f"候选站位数量须在 1～{n} 范围内")
    if count == 1:
        midpoint = (stations[0]["rail_m"] + stations[-1]["rail_m"]) / 2.
        return [min(stations, key=lambda station: abs(station["rail_m"] - midpoint))]
    return [stations[(2*i*(n-1) + count-1) // (2*(count-1))] for i in range(count)]


def prepare_cases(cfg, settings, sweep_parameter="gamma_step_deg", sweep_values="", station_counts=""):
    """Validate every requested setting before solving; K=0 means unrestricted.

    Candidate pool size and distinct cutting stations are independent. Structurally
    impossible (pool, K) combinations are retained as infeasible experimental results.
    """
    paper = (settings or {}).get("solver_mode") == "mdg_paper"
    parameters = PAPER_SWEEP_PARAMETERS if paper else SWEEP_PARAMETERS
    if sweep_parameter not in parameters:
        raise ValueError(f"未支持的测试参数 {sweep_parameter!r}")
    baseline = validate_settings({**saved_roll_range(cfg), **(settings or {}), "planning_mode": "line_assignment",
                                  "solver_mode": "mdg_paper" if paper else "mdg", "paper_method": "mdg"})
    stations = _stations(cfg)
    pool_sweep = sweep_parameter == "candidate_station_count"
    default = len(stations) if pool_sweep else baseline[sweep_parameter]
    label = parameters[sweep_parameter]
    parsed = []
    for raw in _tokens(sweep_values) or [default]:
        if sweep_parameter == "mdg_graph_mode":
            value = str(raw).strip().lower()
        else:
            value = _number(raw, label, integer=isinstance(default, int))
        if value not in parsed:
            parsed.append(value)
    counts = []
    for raw in _tokens(station_counts) or [0]:
        k = _number(raw, "实际使用站位数量", integer=True)
        if k < 0:
            raise ValueError("实际使用站位数量须为非负整数，0 表示不限")
        if k not in counts:
            counts.append(k)
    cases = []
    for v in parsed:
        candidates = _subset(stations, v) if pool_sweep else stations
        edits = {} if pool_sweep else {sweep_parameter: v}
        for k in counts:
            params = validate_settings({**baseline, **edits, "mdg_exact_station_count": k})
            shown = str(v) if isinstance(v, str) else f"{v:g}"
            label_k = f"恰用 {k} 站" if k else "站数不限"
            cases.append(dict(index=len(cases)+1, label=f"{label}={shown} · {label_k}",
                              parameter=sweep_parameter, value=v, exact_station_count=k,
                              candidate_stations=candidates, settings=params))
    return cases


def _front(result, candidates):
    # Preserve the assignment, original CAD point IDs and roll at every vertex.
    # The solver's dense playback poses are shared separately in its regular report.
    fields = ("line_number", "station_index", "station_name", "rail_m", "start_index", "end_index",
              "source_indices", "gamma_sequence_deg", "length_mm", "mean_stiffness_n_mm", "error_mm",
              "posture_minima")
    pool = []
    for original in result["witness_pool"]["segments"]:
        cut = {field: original[field] for field in fields}
        cut["source_station_index"] = candidates[cut["station_index"]]["source_index"]
        pool.append(cut)
    front = []
    for i, solution in enumerate(result["pareto_plans"], 1):
        segments = [pool[j] for j in solution["segment_ids"]]
        ids = dict.fromkeys(s["station_index"] for s in segments)
        timing = solution["timing"]
        front.append(dict(solution_index=i, time_s=timing["total_s"], timing=timing,
                          mean_stiffness_n_mm=solution["mean_stiffness_n_mm"],
                          worst_error_mm=solution["worst_error_mm"], segments=segments,
                          extra_interruptions=solution["extra_interruptions"],
                          used_station_count=len(ids), used_stations=[candidates[j]["name"] for j in ids],
                          used_station_indices=[candidates[j]["source_index"] for j in ids]))
        if "paper" in solution:
            front[-1]["paper"] = solution["paper"]
    return front


def run_experiments(cfg, frames, *, settings, closed=True, seams=None, safety_factory=None,
                    sweep_parameter="gamma_step_deg", sweep_values="", station_counts="",
                    cancel_event=None, progress=None, on_case=None):
    """Solve each parameter × exact-count case independently, preserving partial batches."""
    snapshot = deepcopy(cfg)
    frames = np.array(frames, dtype=float, copy=True)
    cases = prepare_cases(snapshot, settings, sweep_parameter, sweep_values, station_counts)
    mode = cases[0]["settings"]["solver_mode"]
    paper = mode == "mdg_paper"
    if not callable(safety_factory):
        raise ValueError("论文 MDG 测试需要当前场景的碰撞检查器" if paper else "MDP 测试需要当前场景的碰撞和光路检查器")
    line_count = (sum(kind == "line" for _, kind in seams.operations)
                  if not paper and seams is not None and seams.source == "cad" else 0)
    intervals = None
    if paper:
        path = prepare_contour(frames, closed=True)[0] if closed else frames
        intervals = len(path) - 1
        if intervals < 1:
            raise ValueError("论文 MDG 测试至少需要两个刀位点")
    report = dict(schema="mdp_experiments_v1", total_cases=len(cases), cancelled=False, runs=[],
                  solver_mode=mode, closed=closed)
    def stopped():
        return cancel_event is not None and cancel_event.is_set()

    for case in cases:
        if stopped():
            report["cancelled"] = True
            break
        run = deepcopy(case)
        candidates = run["candidate_stations"]
        max_cuts = intervals
        if line_count:
            max_cuts = line_count + run["settings"]["assignment_max_interruptions"]
        run.update(front=[], diagnostics={}, message="", line_count=line_count or None,
                   max_cut_segments=max_cuts, precheck_reason=None)
        i = run["index"]
        last_fraction = 0.
        def notice(fraction, message):
            nonlocal last_fraction
            last_fraction = max(last_fraction, min(1., float(fraction)))
            if progress:
                progress((i-1 + last_fraction)/len(cases), f"[{i}/{len(cases)}] {run['label']} · {message}")

        notice(0., "开始")
        start = perf_counter()
        try:
            if run["exact_station_count"] > len(candidates):
                run.update(status="infeasible", precheck_reason="candidate_station_limit",
                           message=f"要求恰用 {run['exact_station_count']} 个不同加工站位，"
                           f"候选站位只有 {len(candidates)} 个。")
            elif max_cuts is not None and run["exact_station_count"] > max_cuts:
                # Every cut uses one station; each extra split can add at most one cut.
                limit = (f"{max_cuts} 个刀位区间" if paper else
                         f"{line_count} 条直线加 {run['settings']['assignment_max_interruptions']} 次额外切分")
                run.update(status="infeasible", precheck_reason="cut_segment_limit",
                           message=f"{limit}至多可用 {max_cuts} 个不同加工站位，无法恰用 {run['exact_station_count']} 站。")
            else:
                config = deepcopy(snapshot)
                config.update(stations_m=[s["rail_m"] for s in candidates],
                              station_names=[s["name"] for s in candidates])
                result = plan_line_assignment(config, frames, settings=deepcopy(run["settings"]), closed=closed,
                                              seams=None if paper else seams, safety_factory=safety_factory,
                                              cancel_event=cancel_event, progress=notice if progress else None)
                front = _front(result, candidates) if result["success"] else []
                if run["exact_station_count"] and any(s["used_station_count"] != run["exact_station_count"]
                                                      for s in front):
                    raise ValueError("求解结果的实际使用站位数量与指定值不一致")
                run.update(status="success" if front else "infeasible", front=front, message=result["message"],
                           diagnostics=result["diagnostics"], transitions_checked=result["transitions_checked"],
                           lines=result["lines"])
                if paper:
                    run["path_length_mm"] = result["path_length_mm"]
                    report.setdefault("contour_normals_world", result["contour_normals_world"])
                else:
                    run["straight_length_mm"] = result["straight_length_mm"]
        except Exception as exc:
            run.update(status="cancelled" if stopped() else "error", message=str(exc) or type(exc).__name__)
        run["elapsed_s"] = perf_counter() - start
        report["runs"].append(run)
        if on_case:
            on_case(run)
        if run["status"] == "cancelled":
            report["cancelled"] = True
            break
        notice(1., run["message"])
    return report


def export_csv(report):
    """One row per Pareto solution; unsuccessful attempts retain one status-only row."""
    stream = StringIO(newline="")
    phase_keys = ("cutting_s", "lead_s", "rail_s", "cutting_mm", "lead_mm", "rail_mm")
    stat_keys = ("planning_wall_s", "graph_build_s", "dp_s", "verification_s", "layers", "switch_layers",
                 "dense_switch_edges", "sparse_switch_edges", "candidate_nodes", "candidate_cut_edges",
                 "verified_cut_edges", "rejected_cut_edges", "verification_rounds", "front_scope")
    if report.get("solver_mode") == "mdg_paper":
        stat_keys += ("worker_request", "worker_count", "parallel_fallback", "verification_worker_s",
                      "checked_candidate_nodes", "node_validation", "collision_checked", "occlusion_checked")
    paired_keys = ("sparse_dp_s", "dense_dp_s", "same_objectives", "all_rounds_same_objectives",
                   "same_witnesses", "repetitions")
    provenance_keys = ("path_id", "path_name", "world_frames_sha256", "started_utc")
    keys = [*provenance_keys, "batch_total_cases", "batch_cancelled", "solver_mode", "closed",
            "stiffness_metric", "run_index", "label",
            "parameter", "value", "exact_station_count", "candidate_station_count",
            "gamma_start_deg", "gamma_end_deg", "gamma_step_deg", "gamma_sample_count",
            "line_count", "max_cut_segments", "precheck_reason", "status", "message", "elapsed_s", "front_size",
            "solution_index", "used_station_count", "used_stations", "used_station_indices",
            "mean_stiffness_n_mm", "time_s", "worst_error_mm", "extra_interruptions",
            *phase_keys, *stat_keys, *paired_keys, "ik_calls", "safety_samples", "transitions_checked",
            "candidate_stations_json", "settings_json", "segments_json", "switch_count", "switch_s", "paper_json"]
    writer = csv.DictWriter(stream, fieldnames=keys)
    writer.writeheader()
    def encode(obj):
        return json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":"))

    for r in report["runs"]:
        row = {k: r[k] for k in ("label", "parameter", "value", "exact_station_count", "status", "message",
                                 "elapsed_s")}
        row.update({k: report.get("metadata", {}).get(k) for k in provenance_keys})
        row.update(batch_total_cases=report["total_cases"], batch_cancelled=report["cancelled"])
        row.update(roll_fields(r["settings"]))
        mode = r["settings"]["solver_mode"]
        row.update(solver_mode=mode, closed=report.get("closed", True),
                   stiffness_metric="contour_normal" if mode == "mdg_paper" else "load_equivalent")
        mdg = r["diagnostics"].get("mdg", {})
        row.update({k: r.get(k) for k in ("line_count", "max_cut_segments", "precheck_reason")})
        row.update({k: mdg.get(k) for k in stat_keys})
        if "worker_request" in row and row["worker_request"] is None:
            row["worker_request"] = r["settings"].get("mdg_workers")
        row.update({k: mdg.get("comparison", {}).get(k) for k in paired_keys})
        row.update({k: r["diagnostics"].get(k) for k in ("ik_calls", "safety_samples")})
        row.update(run_index=r["index"], front_size=len(r["front"]), transitions_checked=r.get("transitions_checked"),
                   candidate_station_count=len(r["candidate_stations"]),
                   candidate_stations_json=encode(r["candidate_stations"]), settings_json=encode(r["settings"]))
        if not r["front"]:
            writer.writerow(row)
        for sol in r["front"]:
            row.update({k: sol[k] for k in ("solution_index", "used_station_count", "time_s", "worst_error_mm",
                                           "extra_interruptions", "mean_stiffness_n_mm")})
            row.update({k: sol["timing"][k] for k in phase_keys})
            row.update(used_stations=encode(sol["used_stations"]), used_station_indices=encode(sol["used_station_indices"]),
                       segments_json=encode(sol["segments"]))
            if "paper" in sol:
                row.update(switch_count=sol["paper"]["switch_count"], switch_s=sol["timing"]["switch_s"],
                           paper_json=encode(sol["paper"]))
            writer.writerow(row)
    return stream.getvalue().encode("utf-8-sig")
