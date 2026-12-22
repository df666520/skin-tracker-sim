"""Spawn-safe, process-local evaluation of independent MDG angle histories."""
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from math import ceil
import multiprocessing as mp
import os
import pickle
import sys

from .multistation_engine import _Planner
from .multistation_geometry import _FrozenGeometry
from .multistation_roll import sampled_rolls


def worker_count(settings, layers, stations, factory):
    columns = stations * len(sampled_rolls(settings))
    requested = settings["mdg_workers"]
    if not requested:
        # Avoid duplicating the mesh inventory for tiny jobs. Allow one
        # processor for the viewer and limit the number of independent BVHs.
        cpus = getattr(os, "process_cpu_count", os.cpu_count)() or 1
        requested = max(1, min(8, cpus - 1, columns * layers // 160))
    workers = min(columns, requested)
    if workers <= 1:
        return 1, ""
    if mp.current_process().daemon:
        return 1, "当前进程无法创建子进程，已使用串行构图"
    entry = getattr(sys.modules.get("__main__"), "__file__", None)
    if entry and str(entry).startswith("<"):
        return 1, "当前交互入口无法由子进程加载，已使用串行构图"
    if not isinstance(factory, _FrozenGeometry):
        # Embedders may supply local callbacks. Never replace a geometry
        # checker with a no-op just because it cannot cross a process boundary.
        try:
            pickle.dumps(factory)
        except (TypeError, AttributeError, pickle.PicklingError):
            return 1, "自定义碰撞检测器无法传给子进程，已使用串行构图"
    return workers, ""


def _batches(stations, angles, layers, workers):
    # Stride through the angular grid to balance expensive versus unreachable
    # orientations. Limit each returned batch to about 4096 states when possible.
    per_batch = max(1, 4096 // layers)
    stripes = min(angles, max(ceil(4 * workers / stations), ceil(angles / per_batch)))
    return [(station, range(i, angles, stripes))
            for i in range(stripes) for station in range(stations)]


_worker = None


def _initialize(config, frames, arc, settings, factory, stop, counts, ik_cache_dir, preparation):
    global _worker
    # Construct the model, optical heads, meshes and FCL acceleration structures
    # once inside each process. No live Viser object crosses this boundary.
    planner = _Planner(config, frames, arc, settings, factory, stop, None,
                       coordinator_only=preparation in ("ik", "screen"))
    _worker = planner, counts, ik_cache_dir, preparation


def _evaluate(index, station, columns, batch):
    from .multistation_paper import _PaperScene

    planner, counts, ik_cache_dir, preparation = _worker
    planner.check_cancel()
    planner.ik_calls = planner.checks = 0
    planner.collision_s = 0.
    planner.failure_examples = {}
    planner.rejected = Counter()
    scene = _PaperScene(planner, ik_cache_dir, preparation)

    def advance(value):
        # A single writer owns each slot. Only the UI estimate reads in flight.
        counts[2*index] = value
        counts[2*index+1] = value - planner.ik_calls

    measured = scene.evaluate_columns(station, columns, advance, batch=batch)
    return (scene.candidates, scene.verification_s, planner.ik_calls,
            planner.checks, planner.rejected, planner.failure_examples, scene.cache_stats, measured,
            scene.ik_s, scene.posture_s, planner.collision_s)


def _order(example):
    return example["station_index"], example["point_index"], example["gamma_deg"]


def _merge(scene, result):
    (layers, seconds, ik_calls, checks, failures, examples, cache_stats, measured,
     ik_s, posture_s, collision_s) = result
    p = scene.p
    for target, partial in zip(scene.candidates, layers):
        target.update(partial)
    if measured is not None:
        scene.merge_batch(*measured)
    scene.cache_stats.update(cache_stats)
    scene.verification_s += seconds
    scene.ik_s += ik_s
    scene.posture_s += posture_s
    p.collision_s += collision_s
    p.ik_calls += ik_calls
    p.checks += checks
    p.rejected.update(failures)
    for reason, row in examples.items():
        if reason not in p.failure_examples or _order(row) < _order(p.failure_examples[reason]):
            p.failure_examples[reason] = row


def build_parallel(scene, factory, workers):
    p = scene.p
    tasks = _batches(len(p.names), len(scene.angles), len(p.frames), workers)
    total = len(p.names) * len(scene.angles) * len(p.frames)
    ctx = mp.get_context("spawn")
    stop = ctx.Event()
    counts = ctx.RawArray("q", 2*len(tasks))
    p.notice(f"正在启动 {workers} 个逆解进程…" if scene.preparation in ("ik", "screen") else
             f"论文候选图 · 正在启动 {workers} 个进程并建立碰撞检测数据…", force=True)
    args = (p.config, p.frames, p.arc, p.settings, factory, stop, counts,
            scene.ik_cache_dir, scene.preparation)
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx, initializer=_initialize,
                             initargs=args) as pool:
        pending = set()
        try:
            for index, (station, columns) in enumerate(tasks):
                p.check_cancel()
                pending.add(pool.submit(_evaluate, index, station, columns, scene.batch(station, columns)))
            while pending:
                p.check_cancel()
                done, pending = wait(pending, timeout=.2, return_when=FIRST_COMPLETED)
                for job in done:
                    _merge(scene, job.result())
                completed = sum(counts[::2])
                p.fraction = .02 + .85 * completed / total
                message = f"论文候选图 · {workers} 进程 · 构型 {completed}/{total}"
                if scene.source != "computed":
                    message += " · 正在用已保存的姿态进行碰撞校核…"
                elif scene.ik_cache_dir is not None:
                    hits = min(completed, sum(counts[1::2]))
                    message += f" · 逆解缓存命中 {hits:,} · 新计算 {completed-hits:,}"
                p.notice(message)
        except BrokenProcessPool as exc:
            raise RuntimeError("论文 MDG 子进程异常退出。请检查可用内存，或减少进程数后重试。") from exc
        finally:
            # Small warm-cache jobs can finish before the last worker has
            # initialized. Signalling cancellation on success breaks its init.
            if pending:
                stop.set()
                for job in pending:
                    job.cancel()
    if p.ik_calls + scene.cache_stats["hits"] != total:
        raise RuntimeError("并行构图未完整检查全部站位与冗余角组合")
    # Match the serial traversal when displaying tied failure counts/examples.
    p.failure_examples = dict(sorted(p.failure_examples.items(), key=lambda item: _order(item[1])))
    p.rejected = Counter({key: p.rejected[key] for key in p.failure_examples})
