"""Compare MDG and independent NSGA-II runs on one saved machining scene."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
from statistics import mean, stdev
from time import monotonic

import numpy as np

from .config import ROOT, atomic_json
from .mdp_experiments import roll_fields, saved_roll_range
from .multistation_engine import DEFAULTS, validate_settings
from .multistation_paper import plan_paper_assignment


_FEASIBILITY = ("initial_population_size", "initial_extra", "block_initialized", "block_feasible",
                "initial_feasible", "feasible_offspring", "offspring_count", "feasible_rate",
                "final_feasible", "first_feasible_generation", "min_violations")
_VARIANTS = {"graph": "compare_nsga2", "baseline": "compare_nsga2_baseline"}


def _snapshot(scene, path_id):
    from .app import Simulator
    from .multistation_ui import live_config, world_frames

    # The OS assigns an ephemeral port. Release the temporary viewer before
    # creating workers and keep the user's running simulation independent.
    with ExitStack() as cleanup:
        sim = Simulator(scene, host="127.0.0.1", port=0)
        cleanup.callback(sim.server.stop)
        cleanup.callback(sim.detection.close)
        cleanup.callback(sim.execution.cancel_planning)
        for panel in (sim.calibration, sim.path_manager, sim.mdp_tests,
                      sim.multistation, sim.transfer_planning):
            cleanup.callback(panel.close)
        path = next((p for p in sim.geometry.state["paths"] if p["id"] == path_id), None)
        if path is None:
            raise ValueError(f"场景内找不到轨迹 {path_id}")
        config = live_config(sim)
        frames = world_frames(path, sim.path_manager.world(path), allow_open=True)
        geometry = sim.multistation._safety_snapshot(config)
        return config, frames, bool(path.get("closed")), geometry


def _indices(source, path_id, count, closed):
    if source is None:
        return list(range(count))
    data = json.loads(source.read_text(encoding="utf-8-sig"))
    inputs = data.get("inputs") if isinstance(data, dict) else None
    if not isinstance(inputs, dict):
        raise ValueError("采样文件缺少 inputs")
    for key, expected in (("path_id", path_id), ("original_point_count", count),
                          ("closed", closed), ("original_index_base", 0)):
        if key in inputs and inputs[key] != expected:
            raise ValueError(f"采样文件中 inputs.{key} 应为 {expected}")
    indices = inputs.get("original_indices")
    if (not isinstance(indices, list) or len(indices) < 2
            or any(type(i) is not int or not 0 <= i < count for i in indices)
            or any(i >= j for i, j in zip(indices, indices[1:]))):
        raise ValueError("inputs.original_indices 须包含至少两个严格递增且未越界的零基整数索引")
    return indices


def _compact(result, inputs):
    """Keep all objective pairs, with no geometric witnesses or cut chains."""
    diagnostics = result["diagnostics"]
    mdg = diagnostics["mdg"]
    variant = inputs.get("nsga_variant", "graph")
    # Use the very same objective pairs as compare_fronts, before display rounding.
    runs = [dict(method="MDG-sparse", search_s=mdg["dp_s"], front=mdg["reference_front"])]
    pair = mdg.get("comparison")
    if pair:
        runs.append(dict(method="MDG-dense", search_s=pair["dense_dp_s"],
                         front=pair["dense_front"]))
    trials = diagnostics["nsga2_runs"]
    for run in trials:
        points = [{key: point[key] for key in ("time_s", "mean_stiffness_n_mm", "station_count")}
                  for point in run["front"]]
        runs.append(dict(method="NSGA-II", variant=variant, success=bool(points),
                         seed=run["seed"], population_size=run["population_size"],
                         generations=run["generations"], evaluations=run["evaluations"],
                         search_s=run["search_s"], front=points, comparison=run["comparison"],
                         history=run.get("history", []),
                         **{key: run[key] for key in _FEASIBILITY if key in run}))
    successes = sum(bool(run["front"]) for run in trials)
    totals = dict(variant=variant, attempted_runs=len(trials), successful_runs=successes,
                  failed_runs=len(trials)-successes, success_rate=successes / len(trials) if trials else None)
    graph = {k: v for k, v in mdg.items() if k not in ("comparison", "reference_front")}
    if pair:
        graph["comparison"] = {k: v for k, v in pair.items()
                               if k not in ("sparse_front", "dense_front")}
    return dict(inputs=inputs, settings=result["settings"], path_length_mm=result["path_length_mm"],
                graph=graph, runs=runs, nsga2_summary=totals)


def _write_csv(path, rows):
    columns = dict.fromkeys(key for row in rows for key in row)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(columns))
        writer.writeheader()
        writer.writerows(rows)


def _statistics(summary):
    runs = [row for row in summary if row["method"] == "NSGA-II"]
    keys = ["solution_count", "search_s", "coverage", "hv_ratio", "igd_plus"]
    keys.extend(key for key in _FEASIBILITY if any(key in row for row in runs))
    for key in keys:
        values = [row[key] for row in runs if row.get(key) is not None]
        yield dict(metric=key, n=len(values), mean=mean(values) if values else None,
                   sample_std=stdev(values) if len(values) > 1 else None,
                   min=min(values, default=None), max=max(values, default=None))


def _export(output, report):
    fronts, summary = [], []
    graph = report["graph"]
    totals = report["nsga2_summary"]
    suffix = "_baseline" if totals["variant"] == "baseline" else ""
    angles = roll_fields(report["settings"])
    for run in report["runs"]:
        identity = dict(method=run["method"], variant=run.get("variant"), seed=run.get("seed"), **angles)
        for i, p in enumerate(run["front"], start=1):
            fronts.append(dict(**identity, plan_id=i, time_s=p["time_s"], time_min=p["time_s"]/60.,
                               mean_stiffness_n_mm=p["mean_stiffness_n_mm"],
                               station_count=p["station_count"]))
        # Baseline variation never consults the cutting graph. Charge only its
        # input preparation, even though MDG also ran in the same process.
        baseline = run.get("variant") == "baseline"
        build = graph["preprocessing_s"] if baseline else graph["shared_build_s"]
        summary.append(dict(**identity, solution_count=len(run["front"]),
                            success=bool(run["front"]),
                            population_size=run.get("population_size"), generations=run.get("generations"),
                            preprocessing_s=graph.get("preprocessing_s"),
                            cutting_graph_s=0. if baseline else graph.get("cutting_graph_s"),
                            evaluations=run.get("evaluations"), shared_build_s=build,
                            search_s=run["search_s"], build_plus_search_s=build + run["search_s"],
                            **{key: run[key] for key in _FEASIBILITY if key in run},
                            **run.get("comparison", {})))
    atomic_json(report, output / f"comparison{suffix}.json")
    _write_csv(output / f"fronts{suffix}.csv", fronts)
    _write_csv(output / f"summary{suffix}.csv", summary)
    _write_csv(output / f"statistics{suffix}.csv", [{**row, **totals} for row in _statistics(summary)])


def _run(args):
    if len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 0:
        raise ValueError("--seeds 应为互不重复的非负整数")
    scene = args.scene.resolve(strict=True)
    source = scene.read_bytes()
    digest = hashlib.sha256(source).hexdigest()
    # Resolve and validate the interval before initializing the viewer or workers.
    saved_scene = json.loads(source)
    bounds = saved_roll_range(saved_scene)
    # Match the active physics of the saved paper problem. Solver options,
    # population budgets and angular resolution are set separately below.
    saved = saved_scene.get("multistation_planning") or {}
    physics = {key: saved[key] for key in (
        "feed_mm_s", "rail_speed_mm_s", "mdg_switch_overhead_s", "mdg_joint_speeds_deg_s",
        "min_joint_margin_deg", "min_position_isotropy", "min_stiffness_n_mm", "stiffness_nm_rad",
        "force_n") if key in saved}
    for option in ("gamma_start", "gamma_end"):
        if (angle := getattr(args, option, None)) is not None:
            bounds[f"{option}_deg"] = angle
    extra = args.initial_extra
    if extra is None:
        extra = saved.get("nsga_initial_extra", DEFAULTS["nsga_initial_extra"])
    settings = validate_settings(dict(
        solver_mode="mdg_paper", paper_method=_VARIANTS[args.nsga_variant],
        mdg_graph_mode="compare" if args.both_graphs else "sparse",
        mdg_workers=args.workers, mdg_exact_station_count=args.station_count,
        **physics, **bounds, gamma_step_deg=args.gamma_step, nsga_population=args.population,
        nsga_initial_extra=extra if args.nsga_variant == "baseline" else 0,
        nsga_generations=args.generations, nsga_seed=args.seeds[0],
        nsga_crossover=args.crossover, nsga_mutation=args.mutation))
    config, frames, closed, geometry = _snapshot(scene, args.path_id)
    indices = _indices(args.indices_json, args.path_id, len(frames), closed)
    inputs = dict(scene=str(scene), scene_sha256=digest, path_id=args.path_id, closed=closed,
                  original_indices=indices, original_index_base=0, original_point_count=len(frames),
                  points=len(indices), station_positions_m=config["stations_m"], seeds=args.seeds,
                  nsga_variant=args.nsga_variant,
                  started_utc=datetime.now(timezone.utc).isoformat(), python=platform.python_version(),
                  numpy=np.__version__, platform=platform.platform())
    args.output.mkdir(parents=True, exist_ok=True)
    print(f"{args.path_id} · {len(indices)}/{len(frames)} 个刀位点 · "
          f"冗余角 {settings['gamma_start_deg']:g}° → {settings['gamma_end_deg']:g}° · "
          f"步长 {settings['gamma_step_deg']:g}° · 角度数 {roll_fields(settings)['gamma_sample_count']} · "
          f"NSGA-II {args.nsga_variant} · 种子 {args.seeds}", flush=True)
    last = -float("inf")

    def progress(fraction, message):
        nonlocal last
        now = monotonic()
        if now - last >= 10 or fraction >= 1:
            print(f"{fraction:6.1%} {message}", flush=True)
            last = now

    result = plan_paper_assignment(config, frames[indices], closed=closed, settings=settings,
                                   safety_factory=geometry, progress=progress, comparison_seeds=args.seeds)
    if not result["success"] and args.nsga_variant != "baseline":
        raise ValueError(result["message"])
    if not result["success"]:
        print(result["message"], flush=True)
    report = _compact(result, inputs)
    _export(args.output, report)
    for run in report["runs"]:
        seed = f" seed={run['seed']}" if "seed" in run else ""
        count = f"{len(run['front'])} 个解" if run["front"] else "未找到可行解"
        print(f"{run['method']}{seed} · {count} · 搜索耗时 {run['search_s']:.4f} s")
    totals = report["nsga2_summary"]
    print(f"NSGA-II {totals['variant']} · 找到可行解的运行次数 "
          f"{totals['successful_runs']}/{totals['attempted_runs']}")
    print(f"结果已写入 {args.output.resolve()}")


def main(argv=None):
    parser = argparse.ArgumentParser(description="用同一组候选构型批量对比论文 MDG 与 NSGA-II",
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--scene", type=Path, default=ROOT / "configs/saved_kl4000_scene.json", help="场景 JSON")
    parser.add_argument("--path-id", default="p_83d909ee", help="刀位轨迹 ID")
    parser.add_argument("--indices-json", type=Path, help="按 inputs.original_indices 取样，省略则使用全部刀位点")
    parser.add_argument("--gamma-start", type=float, default=argparse.SUPPRESS,
                        help="冗余角起点（°），省略时沿用场景值，未保存则为 0°")
    parser.add_argument("--gamma-end", type=float, default=argparse.SUPPRESS,
                        help="冗余角终点（°），省略时沿用场景值，未保存则为 360°。起止相同为固定角，起点大于终点时正向跨周期")
    parser.add_argument("--gamma-step", type=float, default=3., help="冗余角采样步长（度）")
    parser.add_argument("--workers", type=int, default=0, help="构图进程数，0 自动，1 串行")
    parser.add_argument("--station-count", type=int, default=0, help="恰用不同站位数，0 不限")
    parser.add_argument("--both-graphs", action="store_true", help="同时计算稀疏与稠密 MDG")
    parser.add_argument("--nsga-variant", choices=tuple(_VARIANTS), default="graph",
                        help="graph 用切削图引导搜索，baseline 在交叉和变异后校核约束，输出文件名含 _baseline")
    parser.add_argument("--population", type=int, default=DEFAULTS["nsga_population"], help="NSGA-II 种群大小")
    parser.add_argument("--initial-extra", type=int, help="基线额外分段初始个体数，默认沿用场景或 20，0 为全随机")
    parser.add_argument("--generations", type=int, default=DEFAULTS["nsga_generations"], help="NSGA-II 迭代代数")
    parser.add_argument("--crossover", type=float, default=DEFAULTS["nsga_crossover"], help="交叉概率")
    parser.add_argument("--mutation", type=float, default=DEFAULTS["nsga_mutation"], help="变异概率")
    parser.add_argument("--seeds", type=int, nargs="+", default=[DEFAULTS["nsga_seed"]], help="独立随机种子")
    parser.add_argument("--output", type=Path, required=True, help="JSON 与 CSV 结果目录")
    try:
        _run(parser.parse_args(argv))
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
