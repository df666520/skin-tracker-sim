"""Discrete station/interval/roll optimization, manuscript of 2026-12-14, Eqs. (1)–(22).

Each cutter location has one retained IK solution per station and sampled
angle. The graph stores next-location machining edges only. The shared MDG
search represents identity and switching edges implicitly at each location.
"""
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from time import perf_counter

import numpy as np

from .multistation_engine import (NSGA_BASELINE, NSGA_COMPARISONS, NSGA_STANDALONE,
                                  _Planner, _Rejected, _State, contour_error_mm,
                                  planning_stations, validate_settings)
from .multistation_geometry import paper_collision_factory
from .multistation_graph import _validate_frames, prepare_contour, rotate_local_z
from .multistation_mdg import _record_plans, _validate_front
from .multistation_mdg_graph import MDGLine, switch_edge_counts
from .multistation_nsga import solve_nsga2
from .multistation_nsga_baseline import solve_nsga2_baseline
from .multistation_paper_pool import build_parallel, worker_count
from .multistation_posture import posture_minima
from .multistation_roll import sampled_rolls
from .multistation_time import finish_plan_report
from .nsga_metrics import compare_fronts
from .paper_samples import (BAD_COMPLIANCE, IK_FAILED, SINGULAR, VALID, WIDTH, CheckedNodes,
                            CollisionBatch, Samples, packed_layers, posture_from)
from .paper_thresholds import candidate_pairs


def _ordered_path(frames, closed):
    if closed:
        return prepare_contour(frames, closed=True)
    frames = _validate_frames(frames)
    if frames.ndim != 3 or len(frames) < 2:
        raise ValueError("论文 MDG 需要至少两个有序刀位点")
    lengths = np.linalg.norm(np.diff(frames[:, :3, 3], axis=0), axis=1)
    if np.any(lengths <= 1e-9):
        raise ValueError("相邻刀位点的间距必须为正")
    return frames.copy(), np.r_[0., np.cumsum(lengths)]


def directional_stiffness(jacobian, joint_stiffness, direction):
    """Eqs. (11)–(12), with Jv in m/rad and the result in N/mm.

    The supplied unit direction and the TCP Jacobian must use the same
    orthonormal basis. Their scalar projection is invariant to a common
    rotation, so the workcell can evaluate both in the world frame.
    """
    projected = jacobian[:3].T @ direction
    compliance = float((projected / joint_stiffness) @ projected)
    if not np.isfinite(compliance) or compliance <= 0.:
        raise _Rejected("刀位点轮廓法向柔度无效")
    return .001 / compliance


def _switch_times(stations_m, settings):
    # Make equal cumulative distances result in identical integer time ticks
    # in the DP, even when the velocity gives a recurring decimal (Eq. 9).
    locations = [Fraction(str(x)) * 1000 for x in stations_m]
    speed = Fraction(str(settings["rail_speed_mm_s"]))
    t0 = Fraction(str(settings["mdg_switch_overhead_s"]))
    return [[0 if i == j else t0 + abs(a - b) / speed for j, b in enumerate(locations)]
            for i, a in enumerate(locations)]


@dataclass(slots=True)
class _Candidate:
    state: _State
    stiffness: float
    error_mm: float


def _connect(previous, current, allowed_deg):
    """Station-local transitions satisfying *all six* inequalities of Eq. (15)."""
    if not previous or not current:
        return {}
    left, right = list(previous), list(current)
    start = np.asarray([c.state.arm for c in previous.values()])
    end = np.asarray([c.state.arm for c in current.values()])
    bounds = allowed_deg + 1e-9
    dest, source, delta = candidate_pairs(start, end, bounds)
    valid = np.all(delta <= bounds, axis=1)
    source, dest = source[valid], dest[valid]
    # Keep the original station/roll traversal, including tied DP witnesses
    # and deterministic NSGA-II sampling. Edge weights use Eq. (17).
    order = np.lexsort((dest, source))
    return {(left[i], right[j]): .5 * (previous[left[i]].stiffness + current[right[j]].stiffness)
            for i, j in zip(source[order].tolist(), dest[order].tolist())}


def _empty_interval_reason(scene, i):
    """Find the least demanding pair at the first disconnected interval (15)."""
    left, right = scene.candidates[i:i+2]
    limits = np.asarray(scene.p.settings["mdg_joint_speeds_deg_s"])
    distance = float(scene.arc_mm[i+1] - scene.arc_mm[i])
    best = None
    for (station, _), start in left.items():
        for (dest, _), end in right.items():
            if station != dest:
                continue
            seconds = np.abs(end.state.arm - start.state.arm) / limits
            axis = int(np.argmax(seconds))
            choice = float(seconds[axis]), station, axis
            if best is None or choice < best:
                best = choice
    prefix = f"P{i+1} → P{i+2}（{distance:.3f} mm）"
    if best is None:
        return prefix + "两端没有共同可用的站位。"
    required, station, axis = best
    available = distance / scene.p.settings["feed_mm_s"]
    return (f"{prefix}没有满足六轴速度约束的切削边。该区间分配了 {available:.4g} s，"
            f"当前候选构型最快需要 {required:.4g} s（{scene.p.names[station]}，J{axis+1} 限制）。")


class _PaperScene:
    def __init__(self, planner, ik_cache_dir=None, preparation=None):
        self.p = planner
        self.ik_cache_dir = ik_cache_dir
        self.preparation = preparation
        self.cache_stats = Counter()
        self.samples = None
        self.stored_columns = None
        self.source = "computed"
        self.checked = None
        self.collision_source = "computed"
        self.collisions_saved = None
        self.saved = None
        self.angles = sampled_rolls(planner.settings)
        self.arc_mm = planner.arc * 1000.
        self.candidates = [{} for _ in planner.frames]
        self.switch_layers = range(1, len(planner.frames)-1)
        self.verification_s = 0.
        self.ik_s = self.posture_s = 0.
        self.speed_rejections = 0

    def _measure(self, point, rail, arm, row):
        """Store raw metrics before applying any adjustable posture limits."""
        p = self.p
        jac, posture = p.cached_cut_jacobian(float(rail), tuple(arm))
        row[1:7] = arm
        row[7:10] = posture.joint_margin_deg, posture.position_isotropy, posture.stiffness_n_mm
        if np.linalg.matrix_rank(jac) < 6:
            row[0] = SINGULAR
            return posture
        # Reference tool Y is fixed before applying the roll (paper Eq. 1).
        basis = p.frames[point, :3, :3]
        try:
            row[10] = directional_stiffness(jac, p.stiffness, basis[:, 1])
        except _Rejected:
            row[0] = BAD_COMPLIANCE
            return posture
        row[11] = contour_error_mm(jac, basis, p.force, p.stiffness)
        row[0] = VALID
        return posture

    def _error(self, point, rail, row, same_force):
        if same_force:
            return float(row[11])
        # Load does not affect posture or either stiffness. Recompute only
        # deflection when a new force is applied to a saved configuration.
        p = self.p
        jac = p.kin.jacobian(rail, row[1:7])
        return contour_error_mm(jac, p.frames[point, :3, :3], p.force, p.stiffness)

    def _candidate(self, point, rail, row, posture, same_force, collisions, index):
        p = self.p
        p.check_cut_posture(posture)
        if row[0] == SINGULAR:
            raise _Rejected("机械臂雅可比矩阵奇异")
        if row[0] == BAD_COMPLIANCE:
            raise _Rejected("刀位点轮廓法向柔度无效")
        status = 0 if collisions is None else collisions.states[index]
        if status:
            self.cache_stats["collision_hits"] += 1
            if status != 1:
                raise _Rejected(collisions.reasons[status - 2])
            if self.preparation == "diagnose":
                return None
            state = _State(rail, row[1:7], *p.fixed_heads, collisions.poses[index], posture=posture)
        else:
            started = perf_counter()
            try:
                state = p.sample(rail, row[1:7], None, "cut", cut_posture=posture)
            except _Rejected as exc:
                if collisions is not None:
                    collisions.reject(index, str(exc))
                raise
            finally:
                self.verification_s += perf_counter() - started
            if collisions is not None:
                collisions.states[index] = 1
                collisions.poses[index] = state.pose
            if self.preparation == "diagnose":
                return None
        return _Candidate(state, float(row[10]), self._error(point, rail, row, same_force))

    def batch(self, station, columns):
        """Pass each worker only its own angle histories, never the whole grid."""
        record = self.samples is not None and self.source == "computed"
        # Contiguous views avoid duplicating a whole station during serial replay.
        subset = slice(columns.start, columns.stop) if isinstance(columns, range) and columns.step == 1 else columns
        if self.stored_columns is not None:
            subset = self.stored_columns[subset]
        rows = self.samples.grid[station, subset] if self.source != "computed" else None
        same_force = rows is None or np.array_equal(self.p.force, self.samples.force)
        checks = self.checked.batch(station, subset) if self.checked is not None else None
        return rows, record, same_force, self.checked is not None, checks

    def evaluate_columns(self, station, columns, counter=None, *, batch=None):
        """Run whole angle histories, preserving each independent IK seed."""
        rows, record, same_force, cache_checks, collisions = self.batch(station, columns) if batch is None else batch
        checks_before = self.p.checks
        if cache_checks and collisions is None:
            collisions = CollisionBatch.empty((len(columns), len(self.p.frames)))
        replay = rows is not None
        if record:
            rows = np.zeros((len(columns), len(self.p.frames), WIDTH))
        cache = None
        if self.ik_cache_dir is not None and not replay:
            from .paper_ik_cache import PaperIKCache
            cache = PaperIKCache(self.ik_cache_dir, self.p, self.p.config["stations_m"][station],
                                 {k: float(self.angles[k]) for k in columns})
        try:
            self._evaluate(station, columns, counter, cache, rows, replay, same_force, collisions)
        finally:
            if cache is not None:
                cache.flush()
                self.cache_stats.update(hits=cache.hits, saved=cache.saved, errors=cache.errors)
        if replay:
            self.cache_stats["hits"] += len(columns) * len(self.p.frames)
        fresh = collisions if self.p.checks > checks_before else None
        if record or fresh is not None:
            data = station, columns, rows if record else None, fresh
            if batch is not None:
                return data
            self.merge_batch(*data)

    def merge_batch(self, station, columns, rows, collisions):
        if rows is not None:
            self.samples.grid[station, columns] = rows
        if collisions is not None:
            if self.stored_columns is not None:
                columns = self.stored_columns[columns]
            self.checked.merge(station, columns, collisions)

    def _evaluate(self, station, columns, counter, cache, rows, replay, same_force, collisions):
        p = self.p
        rail = p.config["stations_m"][station]
        seeds = {k: p.seed for k in columns}
        total = len(p.names) * len(self.angles) * len(p.frames)
        completed = p.ik_calls + self.cache_stats["hits"]
        block = max(1, 8192 // max(1, len(columns)))
        scratch = np.empty(WIDTH)
        for i in range(len(p.frames)):
            p.check_cancel()
            if not replay and i % block == 0:
                started = perf_counter()
                frames = p.frames[i:i+block]
                poses = {k: rotate_local_z(frames, self.angles[k]) for k in columns}
                if self.preparation:
                    self.ik_s += perf_counter() - started
            current = {}
            for j, column in enumerate(columns):
                gamma = self.angles[column]
                if counter is None:
                    p.fraction = .02 + .85 * completed / total
                    message = f"论文候选图 · {p.names[station]} · 刀位 {i+1}/{len(p.frames)} · 构型 {completed+1}/{total}"
                    if replay and p.safety is not None:
                        message += " · 正在用已保存的姿态进行碰撞校核…"
                    elif cache is not None:
                        message += f" · 逆解缓存命中 {completed-p.ik_calls:,} · 新计算 {p.ik_calls:,}"
                    p.notice(message)
                try:
                    row = rows[j, i] if rows is not None else scratch
                    if replay:
                        if row[0] == IK_FAILED:
                            raise _Rejected("IK 未达容差")
                        posture = posture_from(row)
                    else:
                        if self.preparation:
                            started = perf_counter()
                        try:
                            pose = poses[column][i % block]
                            arm = (p.solve_ik(pose, rail, seeds[column]) if cache is None
                                   else cache.solve(i, column, pose, seeds[column]))
                        finally:
                            if self.preparation:
                                self.ik_s += perf_counter() - started
                        # Later posture or collision rejection never resets the seed.
                        seeds[column] = arm
                        if self.preparation != "ik":
                            started = perf_counter()
                            posture = self._measure(i, rail, arm, row)
                            self.posture_s += perf_counter() - started
                    if self.preparation not in ("ik", "screen"):
                        current[station, column] = self._candidate(i, rail, row, posture, same_force,
                                                                   collisions, (j, i))
                except _Rejected as exc:
                    p.rejected[str(exc)] += 1
                    p.failure_examples.setdefault(str(exc), dict(
                        reason=str(exc), phase="刀位构型筛选", point_index=i, station_index=station,
                        station_name=p.names[station], gamma_deg=float(gamma), **exc.details))
                completed += 1
                if counter is not None:
                    counter(completed)
            self.candidates[i].update(current)

    def cache_summary(self):
        return dict(enabled=self.ik_cache_dir is not None, hits=self.cache_stats["hits"],
                    saved=self.cache_stats["saved"], errors=self.cache_stats["errors"],
                    computed=self.p.ik_calls, postures_reused=self.source != "computed",
                    posture_source=self.source, postures_saved=self.saved,
                    collision_source=self.collision_source, collisions_saved=self.collisions_saved,
                    verification_reused=bool(self.cache_stats["collision_hits"] and not self.p.checks),
                    reused_safety_samples=self.cache_stats["collision_hits"], new_safety_samples=self.p.checks)

    def prepare(self, workers, factory, memory):
        """Posture thresholds and speeds may change without invalidating physical contacts."""
        p = self.p
        key = verification = None
        shape = len(p.names), len(self.angles), len(p.frames), WIDTH
        physical = self.preparation not in ("screen", "ik")
        if self.ik_cache_dir is not None and self.preparation != "ik":
            from .paper_ik_cache import index_angles
            try:
                self.samples, self.source, folder, key, self.stored_columns = Samples.find_grid(
                    self.ik_cache_dir, memory, p, self.angles, shape)
            except (OSError, TypeError, ValueError, AttributeError):
                pass  # A nonstandard kinematic model can still be evaluated directly.
        if key is not None and physical:
            from .paper_verification import verification_key
            verification = verification_key(p, factory, key)
        if self.samples is not None:
            p.notice("已复用姿态与刚度（内存）" if self.source == "memory" else
                     "已复用姿态与刚度（磁盘）", force=True)
        elif key is not None or self.preparation in ("screen", "diagnose"):
            self.samples = Samples(np.zeros(shape), p.force.copy())

        covered = False
        columns = slice(None) if self.stored_columns is None else self.stored_columns
        if verification is not None:
            checked = self.samples.checked
            if checked is not None and checked.key == verification:
                self.checked, self.collision_source = checked, "memory"
            else:
                self.checked, self.collision_source = CheckedNodes.load(
                    folder, verification, self.samples.grid.shape[:3], p.check_cancel)
            if self.source != "computed" and self.collision_source != "computed":
                covered = self.checked.covers(self.samples.grid, p.settings, p.check_cancel, columns)
        if self.preparation == "screen" and self.source != "computed":
            workers = 1
            self.cache_stats["hits"] = int(np.prod(shape[:3]))
            failed = int(np.count_nonzero(self.samples.grid[:, columns, :, 0] == IK_FAILED))
            if failed:
                p.rejected["IK 未达容差"] = failed
        else:
            if covered:
                workers = 1
                p.notice("已复用碰撞检测结果（内存）" if self.collision_source == "memory" else
                         "已复用碰撞检测结果（磁盘）", force=True)
            elif self.source != "computed":
                p.notice("正在用已保存的姿态进行碰撞校核…", force=True)
            if workers == 1 and physical and not covered:
                p.setup_safety(factory)
            self.evaluate_nodes(workers, factory)
        p.check_cancel()
        if key is not None:
            if self.checked is not None:
                self.samples.checked = self.checked
            self.saved = self.samples.publish(folder, memory, key, p.check_cancel,
                                              write=self.source == "computed")
            if self.saved:
                index_angles(folder, self.angles)
            if self.checked is not None and p.checks:
                # Commit before graph construction and the potentially long benchmark.
                self.collisions_saved = self.checked.publish(folder, p.check_cancel)
        return workers

    def evaluate_nodes(self, workers=1, factory=None):
        p = self.p
        if workers > 1:
            build_parallel(self, factory, workers)
        else:
            for station in range(len(p.names)):
                self.evaluate_columns(station, range(len(self.angles)))
        p.check_cancel()

    def build(self, workers):
        p = self.p
        # Form cutting edges only after merging all columns. Partition boundaries
        # must never constrain angle changes. Use the same tie order in both modes.
        n = len(p.frames)
        edges = [{} for _ in range(n - 1)]
        dt = np.diff(self.arc_mm) / p.settings["feed_mm_s"]
        allowed = dt[:, None] * np.asarray(p.settings["mdg_joint_speeds_deg_s"])
        previous = None
        for i, layer in enumerate(self.candidates):
            p.fraction = .87 + .02 * (i+1) / n
            p.notice(f"论文候选图 · 正在连接刀位 {i+1}/{n}")
            current = [{} for _ in p.names]
            if workers > 1:
                layer = self.candidates[i] = dict(sorted(layer.items()))
            for node, candidate in layer.items():
                current[node[0]][node] = candidate
            if i:
                for left, right in zip(previous, current):
                    block = _connect(left, right, allowed[i-1])
                    self.speed_rejections += len(left) * len(right) - len(block)
                    edges[i-1].update(block)
            previous = current
        return MDGLine(self.arc_mm, [layer.keys() for layer in self.candidates],
                       edges, set(self.switch_layers))

    def record_cut(self, cut):
        p = self.p
        station = cut.nodes[0][0]
        points = range(cut.start, cut.end + 1)
        candidates = [self.candidates[i][node] for i, node in zip(points, cut.nodes)]
        samples = []
        for i, (_, column), candidate in zip(points, cut.nodes, candidates):
            record = candidate.state.record()
            record.update(gamma_deg=float(self.angles[column]),
                          distance_mm=float(self.arc_mm[i]-self.arc_mm[cut.start]),
                          directional_stiffness_n_mm=candidate.stiffness)
            samples.append(record)
        span = slice(cut.start, cut.end+1)
        k = np.array([c.stiffness for c in candidates])
        length = samples[-1]["distance_mm"]
        mean = float(np.diff(self.arc_mm[span]) @ ((k[:-1]+k[1:])*.5) / length)
        return dict(kind="path", line_number=1, station_index=station, station_name=p.names[station],
                    rail_m=float(p.config["stations_m"][station]), start_index=cut.start, end_index=cut.end,
                    length_mm=length, mean_stiffness_n_mm=mean, error_mm=max(c.error_mm for c in candidates),
                    gamma_deg=samples[0]["gamma_deg"], gamma_sequence_deg=[s["gamma_deg"] for s in samples],
                    arm_sequence_deg=[s["arm_deg"] for s in samples], source_indices=list(points),
                    vertex_sample_indices=list(range(len(samples))), samples=samples,
                    points_world=p.frames[span, :3, 3].tolist(), posture_minima=posture_minima(
                        [c.state for c in candidates]))


def _front_point(plan, angles, *, decisions):
    point = dict(time_s=plan.time_s, mean_stiffness_n_mm=plan.mean_stiffness_n_mm,
                 station_count=len({cut.nodes[0][0] for cut in plan.cuts}),
                 switch_count=len(plan.cuts)-1)
    if decisions:
        # Compact witness for the secondary method. Both adjacent cuts include
        # the interface CL so the two different angles at a switch are retained.
        point["cuts"] = [dict(start_cl=cut.start+1, end_cl=cut.end+1, station=cut.nodes[0][0]+1,
                              gamma_deg=[float(angles[j]) for _, j in cut.nodes]) for cut in plan.cuts]
    return point


def _search(scene, graph, moves, params, stats, seeds, progress):
    planner = scene.p
    method = params["paper_method"]
    plans, runs = [], []
    if method not in NSGA_STANDALONE:
        planner.fraction = .90
        planner.notice("论文 MDG · 正在传播非支配标签并回溯方案", force=True)
        plans, _, _ = _validate_front([scene], [graph], moves, params, planner.check_cancel, progress, stats)
    if method != "mdg":
        for index, seed in enumerate(seeds):
            def notice(fraction, text):
                planner.fraction = .91 + .08 * (index + fraction) / len(seeds)
                planner.notice(text, force=fraction in (0., 1.))

            trial = dict(params, nsga_seed=seed)
            if method in NSGA_BASELINE:
                front, run = solve_nsga2_baseline(
                    scene.candidates, scene.arc_mm, moves, trial, angle_count=len(scene.angles),
                    switch_layers=scene.switch_layers, check=planner.check_cancel, progress=notice)
            else:
                front, run = solve_nsga2(graph, moves, trial, check=planner.check_cancel, progress=notice)
                run.update(variant="graph", graph_used=True)
            run["front"] = [_front_point(p, scene.angles, decisions=method in NSGA_COMPARISONS and len(seeds) == 1)
                            for p in front]
            if method in NSGA_STANDALONE:
                plans = _record_plans([scene], front)
            else:
                run["comparison"] = compare_fronts(stats["reference_front"], run["front"])
            runs.append(run)
    return plans, runs


def _preparation_report(scene, started, workers):
    """Use raw samples for threshold sweeps and only the current scene for verified connectivity."""
    p = scene.p
    cache = scene.cache_summary()
    total = p.ik_calls + cache["hits"]
    context = dict(points=len(p.frames), stations=list(p.names), stations_m=list(p.config["stations_m"]),
                   settings=p.settings, gamma_step_deg=p.settings["gamma_step_deg"], total=total,
                   gamma_start_deg=p.settings["gamma_start_deg"], gamma_end_deg=p.settings["gamma_end_deg"],
                   sampled_angles_deg=scene.angles.tolist(),
                   ik_success=total-p.rejected["IK 未达容差"], ik_calls=p.ik_calls,
                   ik_hits=cache["hits"], ik_cache=cache, workers=workers,
                   failures=dict(p.rejected), safety_samples=p.checks, alignment_checked=False,
                   collision_checked=scene.preparation == "diagnose")
    report = {}
    timing = dict(ik_worker_s=scene.ik_s, posture_worker_s=scene.posture_s,
                  model_worker_s=max(0., scene.verification_s - p.collision_s),
                  collision_worker_s=p.collision_s, scan_s=0.)
    if scene.preparation in ("screen", "diagnose"):
        from .paper_thresholds import analyze_thresholds
        p.fraction = .88
        p.notice("正在分析姿态、刚度与速度阈值…", force=True)
        scan_started = perf_counter()
        columns = slice(None) if scene.stored_columns is None else scene.stored_columns
        layers = packed_layers(scene.samples.grid, p.check_cancel, columns=columns)
        context["nonsingular"] = sum(map(len, layers))
        report = analyze_thresholds(layers, scene.arc_mm, p.settings, p.check_cancel)
        if scene.preparation == "diagnose":
            p.fraction = .96
            p.notice("正在核对碰撞筛选后的连通性…", force=True)
            verified = packed_layers(scene.samples.grid, p.check_cancel, scene.candidates, columns)
            context["verified"] = analyze_thresholds(verified, scene.arc_mm, p.settings,
                                                    p.check_cancel, sweep=False)["current"]
        timing["scan_s"] = perf_counter() - scan_started
    context["timing"] = timing
    context["elapsed_s"] = perf_counter()-started
    return dict(report, context=context, preparation=scene.preparation)


def plan_paper_assignment(config, frames_world, *, closed, settings, safety_factory,
                          cancel_event=None, progress=None, comparison_seeds=None,
                          ik_cache_dir=None, preparation=None, posture_cache=None):
    """Opt into persistent IK reuse explicitly so timed experiments stay cold by default."""
    started = perf_counter()
    if preparation not in (None, "ik", "screen", "diagnose"):
        raise ValueError("未知的论文规划准备步骤")
    if preparation == "ik" and ik_cache_dir is None:
        raise ValueError("预计算需要启用逆解缓存。")
    params = validate_settings({**settings, "solver_mode": "mdg_paper", "planning_mode": "line_assignment"})
    method = params["paper_method"]
    seeds = [params["nsga_seed"]]
    if comparison_seeds is not None:
        seeds = list(comparison_seeds)
        if (method not in NSGA_COMPARISONS or not seeds or any(type(s) is not int or s < 0 for s in seeds)
                or len(set(seeds)) != len(seeds)):
            raise ValueError("批量种子仅用于同图对比，须为互不重复的非负整数")
        params["nsga_seed"] = seeds[0]
    frames, arc = _ordered_path(frames_world, closed)
    if len(config["stations_m"]) == 0:
        raise ValueError("论文 MDG 需要至少一个预设站位")
    config, search, _ = planning_stations(config, frames, (), params, feed_reference=False,
                                         cancel_event=cancel_event, progress=progress)
    kinematic_only = preparation in ("ik", "screen")
    safety_factory = None if kinematic_only else paper_collision_factory(safety_factory)
    workers, fallback = worker_count(params, len(frames), len(config["stations_m"]), safety_factory)
    # In parallel mode each process owns a complete collision checker. The
    # coordinator only merges their already verified states and builds edges.
    planner = _Planner(config, frames, arc, params, None, cancel_event, progress, coordinator_only=True)
    scene = _PaperScene(planner, ik_cache_dir, preparation)
    workers = scene.prepare(workers, safety_factory, posture_cache)
    if preparation:
        return _preparation_report(scene, started, workers)
    cache = scene.cache_summary()
    moves = _switch_times(config["stations_m"], params)
    preprocessed = perf_counter()
    graph = None if method == "nsga2_baseline" else scene.build(workers)
    graph_seconds = 0. if graph is None else perf_counter() - preprocessed
    dense, sparse = switch_edge_counts([graph]) if graph is not None else (0, 0)
    nodes = sum(map(len, scene.candidates))
    cuts = sum(map(len, graph.edges)) if graph is not None else 0
    # The sum of concurrent node-check durations is worker time, not wall time.
    verification = scene.verification_s / workers
    stats = dict(graph_mode=params["mdg_graph_mode"] if graph is not None else "none",
                 preprocessing_s=preprocessed-started, cutting_graph_s=graph_seconds,
                 graph_built=graph is not None, layers=len(frames), candidate_nodes=nodes, ik_cache=cache,
                 worker_request=params["mdg_workers"], worker_count=workers, parallel_fallback=fallback,
                 occlusion_checked=False, alignment_checked=False, collision_checked=True, node_validation="eager",
                 switch_layers=len(scene.switch_layers), candidate_cut_edges=cuts,
                 dense_switch_edges=dense, sparse_switch_edges=sparse,
                 angle_counts=[dict.fromkeys(planner.names, len(scene.angles))],
                 graph_build_s=perf_counter()-started-verification if graph is not None else 0.,
                 verification_worker_s=scene.verification_s,
                 verification_s=verification, verified_cut_edges=cuts,
                 rejected_cut_edges=scene.speed_rejections, verification_rounds=0,
                 front_scope="paper_discrete_graph", transfers_checked=False,
                 checked_candidate_nodes=planner.checks + cache["reused_safety_samples"], cut_interiors_checked=False,
                 ik_branch_policy="one_seed_chain_per_station_and_roll",
                 sampled_angles_deg=scene.angles.tolist(), closed=bool(closed),
                 feasible_candidates_by_point=[len(layer) for layer in scene.candidates],
                 normal_source="reference_tool_y_before_roll",
                 source_and_sink_cost_s=0., station_pair_time_s=[[float(x) for x in row] for row in moves])
    stats["shared_build_s"] = perf_counter() - started
    plans, runs = _search(scene, graph, moves, params, stats, seeds, progress)
    if method == "nsga2_baseline":
        stats["front_scope"] = "nsga2_baseline_last_population"
    elif method == "nsga2":
        stats["front_scope"] = "nsga2_last_population"
    length = float(scene.arc_mm[-1])
    message = ""
    if not plans:
        point = next((i for i, layer in enumerate(scene.candidates) if not layer), None)
        gap = None if graph is None else next((i for i, block in enumerate(graph.edges) if not block), None)
        message = ("NSGA-II 本次运行未找到覆盖全部刀位的可行方案。" if method in NSGA_STANDALONE
                   else "论文 MDG 未找到覆盖全部刀位的可行方案。")
        if point is not None:
            message += f"P{point+1} 没有可行构型。"
        elif gap is not None:
            message += _empty_interval_reason(scene, gap)
        if params["mdg_exact_station_count"]:
            message += f"要求恰用 {params['mdg_exact_station_count']} 个不同加工站位。"
        if planner.rejected:
            message += "构型淘汰原因：" + "、".join(f"{s}（{n}）" for s, n in planner.rejected.most_common(3)) + "。"
    summary = dict(line_number=1, start_index=0, end_index=len(frames)-1, length_mm=length,
                   kind="path", failures=dict(planner.rejected))
    report = dict(planning_mode="line_assignment", station_search=search, settings=params,
                  success=bool(plans), message=message, segments=[], transfers=[], transitions_checked=False,
                  lines=[summary], line_count=1, extra_interruptions=None, assigned_length_mm=0.,
                  path_length_mm=length, worst_error_mm=None, frontier=[],
                  frontier_metric="directional_stiffness_n_mm", contour_normals_world=frames[:, :3, 1].tolist(),
                  diagnostics=dict(mdg=stats, failures=dict(planner.rejected),
                                   failure_examples=list(planner.failure_examples.values()),
                                   transfer_trials=0, ik_calls=planner.ik_calls, safety_samples=planner.checks))
    if runs:
        report["diagnostics"]["nsga2"] = runs[0]
        if comparison_seeds is not None:
            report["diagnostics"]["nsga2_runs"] = runs
    result = finish_plan_report(report, plans, params)
    stats["planning_wall_s"] = perf_counter() - started
    if progress:
        progress(1., result["message"])
    return result
