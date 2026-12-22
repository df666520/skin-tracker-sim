"""Offline, sampled planning of a single closed machining contour.

Only verified cuts and transfers enter the reported finite-graph solution.
All FK, aim, geometry queries and IK branches belong to the private worker.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
from functools import lru_cache
import math
import time

import numpy as np
from scipy.spatial.transform import Rotation

from .model import WorkcellModel
from .multistation_graph import candidate_boundaries, prepare_contour, rotate_local_z, solve_segments
from .multistation_pareto import solve_pareto_segments
from .multistation_roll import refine_rolls, roll_grid, roll_search_report, roll_span
from .multistation_contour import ContourPolicy, rebase_operations
from .multistation_posture import CuttingPosture, cut_jacobian_cache, posture_minima
from .multistation_toolpath import endpoint_pose
from .multistation_time import finish_plan_report, lead_distance_mm
from .optics import _bind_pose
from .stations import station_names
from .tracker import aim_tracking_pair
from .trajectory import RobotKinematics


SOLVER_MODES = {"pareto": "双目标动态规划（变形 / 工时）", "minimax": "单目标动态规划（最小化最大变形）",
                "coupled": "站位—轨迹分配—冗余角序列耦合优化", "mdg": "MDG 求解（多层有向图）",
                "mdg_paper": "论文 MDG 求解（完整刀位序列）"}
MDG_GRAPH_MODES = {"sparse": "稀疏图（站位聚合）", "dense": "稠密图（逐构型配对）",
                   "compare": "同图对比（稠密 / 稀疏）"}
PAPER_METHODS = {"mdg": "MDG", "nsga2_baseline": "NSGA-II 基线",
                 "compare_nsga2_baseline": "MDG / NSGA-II 基线对比",
                 "nsga2": "NSGA-II 图引导", "compare_nsga2": "MDG / NSGA-II 同图对比"}
NSGA_STANDALONE = {"nsga2", "nsga2_baseline"}
NSGA_COMPARISONS = {"compare_nsga2", "compare_nsga2_baseline"}
NSGA_BASELINE = {"nsga2_baseline", "compare_nsga2_baseline"}

DEFAULTS = dict(planning_mode="line_assignment", solver_mode="pareto", station_mode="preset",
                paper_method="mdg", nsga_population=80, nsga_initial_extra=20, nsga_generations=100, nsga_seed=42,
                nsga_crossover=.9, nsga_mutation=.3,
                mdg_graph_mode="sparse", mdg_exact_station_count=0, mdg_workers=0,
                mdg_switch_overhead_s=2., mdg_joint_speeds_deg_s=[30.] * 6,
                continuous_station_count=5, assignment_max_interruptions=0,
                coupled_quality="deformation", sequence_max_joint_speed_deg_s=30., sequence_max_joint_step_deg=45.,
                gamma_start_deg=0., gamma_end_deg=360., gamma_step_deg=5.,
                min_length_mm=100., max_interruptions=5,
                feed_mm_s=30., rail_speed_mm_s=15.,
                min_joint_margin_deg=3., min_position_isotropy=.18, min_stiffness_n_mm=550.,
                retract_mm=30., lead_in_mm=10., lead_out_mm=10., sample_mm=40., boundary_count=18,
                force_n=[50., 50., 100.],
                stiffness_nm_rad=[1.199e7, 5.e6, 4.367e6, 2.217e6, 2.301e6, 2.328e6])


def validate_settings(value=None, *, for_execution=True):
    if value is None:
        value = {}
    if not isinstance(value, dict) or set(value) - DEFAULTS.keys():
        raise ValueError("多站位规划参数无效或包含未知字段")
    data = {**DEFAULTS, **value}
    if data["planning_mode"] not in ("line_assignment", "full_process"):
        raise ValueError("多站位规划模式须为直线站位分配或完整工序规划")
    if data["solver_mode"] not in SOLVER_MODES:
        raise ValueError("多站位规划的求解模式无效")
    if data["mdg_graph_mode"] not in MDG_GRAPH_MODES:
        raise ValueError("MDG 跨站图结构须为 sparse、dense 或 compare")
    if data["paper_method"] not in PAPER_METHODS:
        raise ValueError("论文求解方法无效，请选择 MDG、NSGA-II 或对比模式")
    for key, minimum in (("nsga_population", 4), ("nsga_initial_extra", 0),
                         ("nsga_generations", 1), ("nsga_seed", 0)):
        if type(data[key]) is not int or data[key] < minimum:
            raise ValueError(f"{key} 须为不小于 {minimum} 的整数")
    for key in ("nsga_crossover", "nsga_mutation"):
        probability = data[key]
        if (isinstance(probability, bool) or not isinstance(probability, (int, float))
                or not 0 <= probability <= 1):
            raise ValueError(f"{key} 须为 0 至 1 之间的概率")
        data[key] = float(probability)
    if for_execution and data["solver_mode"] == "mdg_paper" and data["paper_method"] in NSGA_STANDALONE:
        data["mdg_graph_mode"] = "sparse"
    count = data["mdg_exact_station_count"]
    if type(count) is not int or count < 0:
        raise ValueError("MDG 实际使用站位数须为非负整数，0 表示不限")
    workers = data["mdg_workers"]
    if type(workers) is not int or not 0 <= workers <= 16:
        raise ValueError("论文 MDG 进程数须为 0–16 的整数，0 表示自动，1 表示串行")
    if data["coupled_quality"] not in ("deformation", "stiffness"):
        raise ValueError("耦合优化的加工指标须为最大横向变形或平均载荷刚度")
    if data["station_mode"] not in ("preset", "continuous"):
        raise ValueError("站位来源须为预设站位或导轨连续选站")
    mdg = data["solver_mode"] in ("mdg", "mdg_paper")
    overhead = data["mdg_switch_overhead_s"]
    if (isinstance(overhead, bool) or not isinstance(overhead, (int, float))
            or not math.isfinite(overhead) or overhead < 0):
        raise ValueError("换站抬落刀总时间须为非负有限数，单位 s")
    data["mdg_switch_overhead_s"] = float(overhead)
    limits = data["mdg_joint_speeds_deg_s"]
    if (not isinstance(limits, (tuple, list, np.ndarray)) or np.shape(limits) != (6,)
            or any(isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, float, np.number))
                   or not math.isfinite(x) or x <= 0 for x in limits)):
        raise ValueError("论文 MDG 需要六个有限正关节速度上限，单位 °/s")
    data["mdg_joint_speeds_deg_s"] = [float(x) for x in limits]
    if mdg and for_execution:
        # The MDG switch cost includes axial lift/lower and rail travel only.
        # Saving UI preferences separately preserves the other solvers' leads.
        data.update(station_mode="preset", coupled_quality="stiffness", lead_in_mm=0., lead_out_mm=0.)
    min_lead = 0. if mdg else .1
    for key, lo, hi in (("gamma_start_deg", -360, 360), ("gamma_end_deg", -360, 360),
                        ("gamma_step_deg", 1, 180), ("min_length_mm", 0, 100000),
                        ("continuous_station_count", 1, 16),
                        ("max_interruptions", 0, 15), ("assignment_max_interruptions", 0, 15),
                        ("retract_mm", -500, 500),
                        ("min_joint_margin_deg", 0, 180), ("min_position_isotropy", 0, 1),
                        ("lead_in_mm", min_lead, 500.), ("lead_out_mm", min_lead, 500.),
                        ("sample_mm", 5, 200), ("boundary_count", 4, 48)):
        x = data[key]
        if isinstance(x, bool) or not isinstance(x, (int, float)) or not lo <= x <= hi:
            raise ValueError(f"{key} 必须位于 {lo}～{hi}")
        if key in ("max_interruptions", "assignment_max_interruptions", "boundary_count", "continuous_station_count"):
            if int(x) != x:
                raise ValueError(f"{key} 必须是整数")
            data[key] = int(x)
        else:
            data[key] = float(x)
    roll_span(data["gamma_start_deg"], data["gamma_end_deg"])
    if abs(data["retract_mm"]) < 1.:
        raise ValueError("退刀距离绝对值至少为 1 mm")
    stiffness_min = data["min_stiffness_n_mm"]
    if (isinstance(stiffness_min, bool) or not isinstance(stiffness_min, (int, float))
            or not math.isfinite(stiffness_min) or stiffness_min < 0):
        raise ValueError("最弱方向平移刚度下限须是有限非负数，单位 N/mm")
    data["min_stiffness_n_mm"] = float(stiffness_min)
    for key, label, unit in (("feed_mm_s", "进给速度", "mm/s"), ("rail_speed_mm_s", "导轨速度", "mm/s"),
                             ("sequence_max_joint_speed_deg_s", "切削关节平均速度上限", "°/s"),
                             ("sequence_max_joint_step_deg", "相邻切削点关节角差上限", "°")):
        speed = data[key]
        if isinstance(speed, bool) or not isinstance(speed, (int, float)) or not math.isfinite(speed) or speed <= 0:
            raise ValueError(f"{label}必须是有限正数，单位 {unit}")
        data[key] = float(speed)
    for key, size in (("force_n", 3), ("stiffness_nm_rad", 6)):
        values = np.asarray(data[key], dtype=float)
        if values.shape != (size,) or not np.isfinite(values).all():
            raise ValueError(f"{key} 必须包含 {size} 个有限值")
        if key == "stiffness_nm_rad" and np.any(values <= 0):
            raise ValueError("六个关节刚度须为正数，单位 N·m/rad")
        data[key] = values.tolist()
    if (data["solver_mode"] == "mdg" or (data["solver_mode"] == "coupled" and data["coupled_quality"] == "stiffness")) and not any(data["force_n"]):
        raise ValueError("平均载荷刚度需要至少一个非零切削力分量")
    return data


def planning_stations(config, frames, operations, settings, *, feed_reference, cancel_event, progress):
    """Give all cuts one shared station table local to this planning run."""
    mode = settings["station_mode"]
    if mode == "preset":
        return config, dict(mode=mode, positions_m=list(config["stations_m"]),
                            names=station_names(config), rail_limits_m=list(config["rail_limits_m"])), progress

    from .multistation_placement import propose_stations

    def search_progress(fraction, message):
        progress(.15 * fraction, message)

    def assignment_progress(fraction, message):
        progress(.15 + .85 * fraction, message)

    positions, diagnostics = propose_stations(
        config, frames, operations, settings, feed_reference=feed_reference,
        cancel_event=cancel_event, progress=search_progress if progress else None)
    lo, hi = config["rail_limits_m"]
    positions = [float(x) for x in positions]
    if (not 1 <= len(positions) <= settings["continuous_station_count"]
            or any(not lo <= x <= hi for x in positions)
            or any(a >= b for a, b in zip(positions, positions[1:]))):
        raise ValueError("连续选站未得到行程内有效的候选站位")
    names = [f"C{i+1}" for i in range(len(positions))]
    search = {**diagnostics, "mode": mode, "positions_m": positions, "names": names,
              "rail_limits_m": [lo, hi], "max_stations": settings["continuous_station_count"]}
    return (dict(config, stations_m=positions, station_names=names), search,
            assignment_progress if progress else None)


def cutting_basis(tool_axis, tangent):
    """Force axes: projected feed, cross-feed, tool axis. Independent of tool roll."""
    z = np.array(tool_axis, dtype=float, copy=True)
    z /= np.linalg.norm(z)
    feed = tangent - np.dot(tangent, z) * z
    if np.linalg.norm(feed) < 1e-8:
        raise ValueError("进给方向与刀轴平行，无法定义轮廓横向")
    feed /= np.linalg.norm(feed)
    return np.column_stack((feed, np.cross(z, feed), z))


def load_deflection_mm(jacobian, basis, force_n, stiffness_nm_rad):
    """World TCP displacement under the tool's feed, cross-feed and axial loads."""
    linear = np.asarray(jacobian)[:3]
    force_world = basis @ force_n
    return (linear @ ((linear.T @ force_world) / stiffness_nm_rad)) * 1000.


def contour_error_mm(jacobian, basis, force_n, stiffness_nm_rad):
    """Lateral TCP deflection in mm under a force applied at the TCP (no free couple)."""
    return float(abs(basis[:, 1] @ load_deflection_mm(jacobian, basis, force_n, stiffness_nm_rad)))


class _Rejected(Exception):
    """One candidate failed a physical test. Unexpected errors must abort the job."""

    def __init__(self, reason, *, details=None):
        super().__init__(reason)
        self.details = details or {}


class _LeadRejected(_Rejected):
    def __init__(self, stage, reason):
        self.stage = stage
        super().__init__(str(reason))


@dataclass
class _State:
    rail: float
    arm: np.ndarray
    sts: np.ndarray
    tracker: np.ndarray
    pose: np.ndarray
    phase: str = "cut"
    posture: CuttingPosture | None = None

    def record(self):
        return dict(rail_m=float(self.rail), arm_deg=self.arm.tolist(),
                    sts_rad=self.sts.tolist(), tracker_rad=self.tracker.tolist(),
                    tcp_world_m=self.pose[:3, 3].tolist(), phase=self.phase)


def _rotation_step(a, b):
    return Rotation.from_matrix(a[:3, :3].T @ b[:3, :3]).as_rotvec()


def _interpolate(a, b, rotvec, u):
    if u == 1:
        return b
    pose = a.copy()
    pose[:3, :3] = a[:3, :3] @ Rotation.from_rotvec(rotvec * u).as_matrix()
    pose[:3, 3] += u * (b[:3, 3] - a[:3, 3])
    return pose


def _nearby_aim(optics, parents, axes, limits, prior):
    """Try a nearby four-joint correction using both *moving* optical centres.

    The two signed unit-vector residuals are evaluated together. A trial can
    only replace the general bounded aim solver after exact FK confirms both
    directions at the candidate coordinates and all joint limits are satisfied.
    """
    initial = np.concatenate((prior.sts, prior.tracker))
    q = initial.copy()
    # Both parents stay fixed throughout the finite differences for this sample.
    evaluate = [_bind_pose(o, p) for o, p in zip(optics, parents)]

    def residual(poses):
        d = poses[1][:3, 3] - poses[0][:3, 3]
        length = np.linalg.norm(d)
        if length < 1e-12:
            raise ValueError("激光跟踪仪与 STS 光心重合")
        d /= length
        return np.concatenate((poses[0][:3, :3] @ axes[0] - d, poses[1][:3, :3] @ axes[1] + d))

    for iteration in range(4):
        pairs = q.reshape(2, 2)
        poses = [pose(pair) for pose, pair in zip(evaluate, pairs)]
        r = residual(poses)
        error = np.linalg.norm(r)
        # A chord error of 5e-9 is stricter than the general solver's 1e-8 rad.
        if error <= 5e-9:
            return q[:2], q[2:]
        if iteration == 3 or error > .2:
            break
        jac = np.empty((6, 4))
        for column in range(4):
            head, joint = divmod(column, 2)
            perturb = pairs[head].copy()
            perturb[joint] += 1e-6
            trial = poses.copy()
            trial[head] = evaluate[head](perturb)
            jac[:, column] = (residual(trial) - r) / 1e-6
        q -= np.linalg.lstsq(jac, r, rcond=1e-8)[0]
        if (np.any(q < limits[0]) or np.any(q > limits[1])
                or np.max(abs(q - initial)) > .15):
            break
    return None


class _Planner:
    def __init__(self, config, frames, arc, settings, factory, cancel_event, progress, seams=None,
                 *, shared_workcell=None, coordinator_only=False):
        self.config, self.settings = config, settings
        self.cancel_event, self.progress = cancel_event, progress
        self.last_notice = 0.
        self.rejected = Counter()
        self.failure_examples = {}
        self.checks = self.ik_calls = self.blocks = self.connections = 0
        self.collision_s = 0.
        if shared_workcell is None:
            self.model = WorkcellModel(config)
            self.kin = RobotKinematics(self.model, nominal=False)
        else:
            self.model, self.kin, self.safety = shared_workcell
        attached = self.model.attachment
        tracker = self.model.tracker_device
        self.seed = np.asarray(config["initial_arm_deg"], dtype=float)
        if settings["solver_mode"] == "mdg_paper":
            # Both mechanisms remain at their physical starting angles. Their
            # meshes still participate in collision checks, even without optics.
            sts = (attached.cfg[[attached.urdf.actuated_joint_names.index(j) for j in attached.joint_names]]
                   if attached is not None else np.empty(0))
            self.optical_seed = (sts, tracker.angles.copy() if tracker is not None else np.empty(0))
            # Keep the established two-axis playback record shape for absent heads.
            self.fixed_heads = tuple(a if len(a) else np.zeros(2) for a in self.optical_seed)
        else:
            if (not attached or not tracker or not self.model.optics or not self.model.optics.axis
                    or not tracker.optics.axis):
                raise ValueError("多站位规划需要带光学中心和有向轴的 STS、激光跟踪仪及刀具 TCP")
            self.optical_seed = (np.deg2rad(attached.spec["initial_joint_deg"]), tracker.angles.copy())
            bounds = [mechanism.joint_limits(i) for mechanism in (attached, tracker.mechanism)
                      for i in range(2)]
            self.head_limits = (np.array([lo if lo is not None else -np.inf for lo, _ in bounds]),
                                np.array([hi if hi is not None else np.inf for _, hi in bounds]))
            self.head_axes = self.model.optics.axis_vector, tracker.optics.axis_vector
            tracker.auto_aim = True
        self.source_policy = seams if seams is not None else ContourPolicy(len(frames), (), True)
        frames, arc, self.seams, self.source_indices = rebase_operations(frames, arc, self.source_policy)
        self.frames, self.arc = frames, arc
        self.feed = np.diff(frames[:, :3, 3], axis=0) / np.diff(arc)[:, None]
        self.names = station_names(config)
        self.fraction = .01
        self.force = np.asarray(settings["force_n"])
        self.stiffness = np.asarray(settings["stiffness_nm_rad"])
        self.cached_cut_jacobian = cut_jacobian_cache(self.kin, self.stiffness)
        if settings["solver_mode"] != "mdg_paper":
            self._init_segment_tables()
        if coordinator_only:
            self.safety = None
        elif shared_workcell is None:
            self.setup_safety(factory)
        self.check_cancel()

    def setup_safety(self, factory):
        self.notice("正在为场景 CAD 三角网格建立碰撞检测数据…" if self.settings["solver_mode"] == "mdg_paper"
                    else "正在为场景 CAD 三角网格建立碰撞和光路检测数据…", force=True)
        self.safety = factory(self.model)

    def _init_segment_tables(self):
        """Legacy interval planners use coarse boundaries and cached roll poses."""
        frames, arc, settings = self.frames, self.arc, self.settings
        self.roll_grid, self.roll_anchors = roll_grid(
            settings["gamma_step_deg"], settings["gamma_start_deg"], settings["gamma_end_deg"])
        self.rolls_refined = settings["gamma_step_deg"] > 10.
        self.pilot_ik_calls = 0
        self.modes = [(s, float(g)) for s in range(len(self.names)) for g in self.roll_anchors]
        count = max(settings["boundary_count"], math.ceil(arc[-1] * 1000. / settings["sample_mm"]))
        self.mandatory = set(self.seams.mandatory_seams)
        boundaries = np.union1d(self.seams.boundaries(arc, settings["boundary_count"]),
                                np.asarray(sorted(self.mandatory), dtype=int))
        self.indices = np.union1d(candidate_boundaries(arc, count), boundaries)
        workload = len(self.indices) * len(self.modes)
        if (self.rolls_refined and (workload > 20000 or len(self.modes) > 256)) or len(frames) > 20000:
            raise ValueError("采样规模超过首版预算，请增大角度步长或粗筛间距，或减少站位/轨迹点")
        # Two square float64 tables hold cutting costs and DP predecessors;
        # many CAD edges can exceed that memory even on a sparse coarse grid.
        table_entries = len(boundaries)**2 * len(self.modes)
        if table_entries * 16 > 512 * 1024**2:
            raise ValueError("CAD 工序及切缝候选的规划表超过 512 MiB，请减少站位或角度候选，或分轮廓规划")
        self.rolls = {g: rotate_local_z(frames, g) for g in dict.fromkeys(g for _, g in self.modes)}
        self.coarse_index = {int(j): h for h, j in enumerate(self.indices)}
        self.boundaries = np.searchsorted(self.indices, boundaries)
        self.joints = np.full((len(self.modes), len(self.indices), 6), np.nan)
        self.endpoints, self.cut_paths, self.transfers = {}, {}, {}
        self.side_joints = {}
        self.approaches = {}

    def check_cancel(self):
        if self.cancel_event is not None and self.cancel_event.is_set():
            raise RuntimeError("多站位规划已取消")

    def notice(self, text, *, force=False):
        self.check_cancel()
        t = time.monotonic()
        if self.progress and (force or t - self.last_notice > .4):
            self.progress(self.fraction, text)
            self.last_notice = t

    def solve_ik(self, pose, rail, seed):
        self.check_cancel()
        self.ik_calls += 1
        answer = self.kin.solve(pose, rail, seed, position_tolerance_m=.0002,
                                orientation_tolerance_deg=.2, max_nfev=30,
                                cancel_event=self.cancel_event)
        self.check_cancel()
        if not answer.success:
            raise _Rejected("IK 未达容差")
        return answer.arm_deg

    def rail(self, mode):
        return float(self.config["stations_m"][self.modes[mode][0]])

    def pose_at(self, mode, j, side):
        gamma = self.modes[mode][1]
        if self.seams.feed_reference and (j in self.mandatory or j in (0, len(self.frames)-1)):
            tangent = self.feed[j if side == "start" else j-1]
            return rotate_local_z(endpoint_pose(self.frames[j], tangent, True), gamma)
        return self.rolls[gamma][j]

    def note_rejection(self, exc, mode, point, phase, *, edge_start=None, to_mode=None):
        reason = str(exc)
        self.rejected[reason] += 1
        activity = "转移" if to_mode is not None else phase
        key = activity, reason
        if key in self.failure_examples:
            return
        station, gamma = self.modes[mode]
        example = dict(reason=reason, activity=activity, phase=phase, point_index=int(self.source_indices[point]),
                       station_index=station, station_name=self.names[station], gamma_deg=gamma)
        example.update(getattr(exc, "details", {}))
        if edge_start is not None:
            example["edge_start_index"] = int(self.source_indices[edge_start])
        if to_mode is not None:
            destination, angle = self.modes[to_mode]
            example.update(to_station_index=destination, to_station_name=self.names[destination],
                           to_gamma_deg=angle)
        self.failure_examples[key] = example

    def checked_cut_jacobian(self, rail, q):
        jac, posture = self.cached_cut_jacobian(float(rail), tuple(q))
        self.check_cut_posture(posture)
        return jac, posture

    def check_cut_posture(self, posture):
        for key, value, reason in (
                ("min_joint_margin_deg", posture.joint_margin_deg, "加工关节限位余量不足"),
                ("min_position_isotropy", posture.position_isotropy, "TCP 平移雅可比奇异值比过低"),
                ("min_stiffness_n_mm", posture.stiffness_n_mm, "刀尖最弱方向平移刚度不足")):
            threshold = self.settings[key]
            if threshold > 0 and value < threshold:
                raise _Rejected(reason, details=dict(metric=key, actual=value, threshold=threshold))

    def score(self, rail, q, tool_axis, directions, *, lower_bound=False):
        jac, _ = self.checked_cut_jacobian(rail, q)
        values = []
        for direction in directions:
            basis = cutting_basis(tool_axis, direction)
            values.append(contour_error_mm(jac, basis, self.force, self.stiffness))
        return min(values) if lower_bound else max(values)

    def refine_modes(self):
        if self.rolls_refined or len(self.roll_grid) == len(self.roll_anchors):
            self.rolls_refined = True
            return
        step = self.settings["gamma_step_deg"]
        # Probe widely separated path locations before building complete IK tracks.
        # Include both sides of a sampled CAD junction if their feed poses differ.
        sample_count = min(5, len(self.indices))
        pilot_indices = self.indices[np.linspace(0, len(self.indices) - 1, sample_count).round().astype(int)]
        probes = []
        for j in pilot_indices:
            sides = ("end", "start") if j in self.mandatory else (
                "end" if j == len(self.frames) - 1 else "start",)
            for side in sides:
                direction = self.feed[j if side == "start" else j - 1]
                follow = self.seams.feed_reference and (j in self.mandatory or j in (0, len(self.frames) - 1))
                probes.append((endpoint_pose(self.frames[j], direction, follow), direction[None, :]))

        @lru_cache(None)
        def poses(angle):
            return rotate_local_z([p for p, _ in probes], angle)

        modes = []
        before = self.ik_calls
        for station, name in enumerate(self.names):
            self.notice(f"冗余角分层预筛 · {name} · 目标步长 {step:g}°", force=True)
            rail = self.config["stations_m"][station]

            def probe(angle):
                values = []
                for pose, (_, directions) in zip(poses(angle), probes):
                    try:
                        q = self.solve_ik(pose, rail, self.seed)
                        values.append(self.score(rail, q, pose[:3, 2], directions))
                    except _Rejected:
                        values.append(np.inf)
                return values

            selected = refine_rolls(self.roll_grid, self.roll_anchors, step, probe)
            modes.extend((station, angle) for angle in selected)
        self.pilot_ik_calls = self.ik_calls - before
        # Graph and path-sized allocations use only the shortlisted modes.
        angles = set(g for _, g in modes)
        if (len(self.boundaries)**2 * len(modes) * 16
                + len(self.frames) * len(angles) * 128
                + len(self.indices) * len(modes) * 48 > 512 * 1024**2):
            raise ValueError("冗余角筛选后的规划表超过 512 MiB，请减少候选切分点或分轮廓规划")
        self.modes = modes
        for angle in angles.difference(self.rolls):
            self.rolls[angle] = rotate_local_z(self.frames, angle)
        self.joints = np.full((len(modes), len(self.indices), 6), np.nan)
        self.rolls_refined = True

    def coarse(self):
        self.refine_modes()
        errors = np.full(self.joints.shape[:2], np.inf)
        modes, points = errors.shape
        possible_seams = set(self.boundaries)
        for m in range(len(self.modes)):
            rail = self.rail(m)
            q = self.seed
            for h, j in enumerate(self.indices):
                self.fraction = .05 + .40 * ((m * points + h) / (modes * points))
                self.notice(f"构型粗筛 {m*points+h+1}/{modes*points}，IK 未达容差 {self.rejected['IK 未达容差']} 次")
                directions = self.feed[max(0, j-1):j+1]
                # A CAD junction has a distinct approach and departure pose.
                # The shared scalar in the relaxed graph must lower-bound both
                # sides even if only one side admits IK for this mode.
                sides = ("end", "start") if j in self.mandatory else (
                    "end" if j == len(self.frames)-1 else "start",)
                scores = []
                for side in sides:
                    try:
                        q = self.solve_ik(self.pose_at(m, j, side), rail, q)
                    except _Rejected as exc:
                        self.note_rejection(exc, m, j, "构型粗筛")
                        q = self.seed
                        continue
                    self.joints[m, h] = q
                    if j in self.mandatory:
                        self.side_joints[m, h, side] = q
                        directions = self.feed[j:j+1] if side == "start" else self.feed[j-1:j]
                    axis = self.kin.pose(rail, q)[:3, 2]
                    try:
                        scores.append(self.score(rail, q, axis, directions, lower_bound=h in possible_seams))
                    except _Rejected as exc:
                        self.note_rejection(exc, m, j, "构型粗筛")
                # At a possible interruption either neighbor's feed may belong to
                # another mode. Their minimum bounds the cost from either side;
                # fine validation then charges exactly the directions cut here.
                if scores:
                    errors[m, h] = min(scores)
        return errors

    def paper_sample(self, rail, q, phase, posture):
        """Apply robot FK and check solid geometry with no optical constraints."""
        self.model.update(rail, q)
        started = time.perf_counter()
        reason = self.safety(None, None, phase)
        self.collision_s += time.perf_counter() - started
        if reason is not None:
            raise _Rejected(reason)
        return _State(rail, q.copy(), *self.fixed_heads, self.model.tcp_transform, posture=posture)

    def sample(self, rail, q, prior, phase, *, anchor=None, aim_hint=None, cut_posture=None):
        self.checks += 1
        if self.settings["solver_mode"] in ("mdg", "mdg_paper"):
            self.notice(f"MDG · 已检查 {self.checks} 个运动采样姿态")
        elif self.settings["planning_mode"] == "line_assignment":
            self.notice(f"验证直线切削 · 加工区间 {self.blocks} · 已检查 {self.checks} 个姿态")
        else:
            self.notice(f"验证轮廓及转移 · 加工区间 {self.blocks} · 转移 {self.connections} · 已检查 {self.checks} 个姿态")
        posture = None
        if phase == "cut":
            if cut_posture is None:
                posture = self.checked_cut_jacobian(rail, q)[1]
            else:
                self.check_cut_posture(cut_posture)
                posture = cut_posture
        if self.settings["solver_mode"] == "mdg_paper":
            return self.paper_sample(rail, q, phase, posture)
        self.model.update(rail, q)
        sts, tracker = self.model.attachment, self.model.tracker_device
        optics = self.model.optics
        parent = self.model.transform(sts.parent_link)
        near = None
        # A neighbouring IK sample can seed an independent node. Only a
        # physical predecessor imposes tracking-axis continuity.
        guess = prior if prior is not None else aim_hint
        if guess is not None and anchor is None:
            try:
                near = _nearby_aim((optics, tracker.optics), (parent, tracker.parent_transform),
                                   self.head_axes, self.head_limits, guess)
            except (ValueError, np.linalg.LinAlgError):
                pass  # The full solver below also handles ill-conditioned geometry.
        if anchor is None and near is None:
            s0, t0 = self.optical_seed if prior is None else (prior.sts, prior.tracker)
            tracker.update(t0)
            try:
                a, b = aim_tracking_pair(optics, parent, tracker, s0, sts_auto=True)
            except ValueError as exc:
                raise _Rejected(f"光轴对准不可用：{exc}") from exc
            if not a or not b or not a.reachable or not b.reachable:
                raise _Rejected("光轴无法同时对准")
            sa, ta = np.array([a.yaw, a.pitch]), np.array([b.yaw, b.pitch])
        else:
            # Anchor was already solved at exactly this rail/arm state. Restore
            # its actual winding on both heads to compose independently verified blocks.
            sa, ta = near if anchor is None else (anchor.sts, anchor.tracker)
            sts.update(sa)
            tracker.update(ta)
        if prior is not None and max(np.max(abs(sa - prior.sts)), np.max(abs(ta - prior.tracker))) > np.deg2rad(30):
            raise _Rejected("跟踪轴分支跳变")
        origin, target = tracker.optical_center, optics.pose(parent, sa)[:3, 3]
        started = time.perf_counter()
        reason = self.safety(origin, target, phase)
        self.collision_s += time.perf_counter() - started
        if reason is not None:
            raise _Rejected(reason)
        return _State(rail, q.copy(), sa.copy(), ta.copy(), self.model.tcp_transform, posture=posture)

    def endpoint(self, mode, h, side="start"):
        if self.indices[h] in self.mandatory:
            key = mode, h, side
            if key not in self.side_joints:
                raise _Rejected("IK 未达容差")
            q = self.side_joints[key]
        else:
            key = mode, h
            q = self.joints[mode, h]
        if key not in self.endpoints:
            try:
                self.endpoints[key] = self.sample(self.rail(mode), q, None, "cut")
            except _Rejected as exc:
                self.endpoints[key] = (str(exc), exc.details)
        state = self.endpoints[key]
        if isinstance(state, tuple):
            reason, details = state
            raise _Rejected(reason, details=details)
        return state

    def joint_move(self, start, rail, q, phase, *, anchor=None):
        # Only the finite joint path below is tested, not all possible connectors.
        count = max(1, math.ceil(np.max(abs(q - start.arm)) / 2.),
                    math.ceil(abs(rail - start.rail) / .015))
        result = []
        prior = start
        for i in range(1, count+1):
            u = i / count
            pos = rail if i == count else start.rail + (rail - start.rail) * u
            arm = q if i == count else start.arm + (q - start.arm) * u
            prior = self.sample(pos, arm, prior, phase, anchor=anchor if i == count else None)
            result.append(prior)
        return result

    def cartesian_move(self, start, target0, target1, phase, *, final_q=None, anchor=None, refinements=0):
        rail = start.rail
        delta = _rotation_step(target0, target1)
        length = np.linalg.norm(target1[:3, 3] - target0[:3, 3])
        count = max(1, math.ceil(length / min(.015, self.settings["sample_mm"] / 1000)),
                    math.ceil(np.linalg.norm(delta) / np.deg2rad(4.)))
        result = []
        prior = start
        for i in range(1, count+1):
            goal = _interpolate(target0, target1, delta, i/count)
            q = final_q if i == count and final_q is not None else self.solve_ik(goal, rail, prior.arm)
            if np.max(abs(q - prior.arm)) > 15:
                raise _Rejected("机械臂切削或进退刀时分支跳变")
            states = self.joint_move(prior, rail, q, phase, anchor=anchor if i == count else None)
            for k, state in enumerate(states, 1):
                desired = _interpolate(target0, target1, delta, ((i-1) + k/len(states))/count)
                if (np.linalg.norm(desired[:3, 3] - state.pose[:3, 3]) > .0005
                        or np.linalg.norm(_rotation_step(desired, state.pose)) > np.deg2rad(.5)):
                    if not refinements or k == len(states):
                        raise _Rejected("TCP 插值超出轮廓容差")
                    # On a curved joint trajectory a coarse joint chord can
                    # miss the Cartesian tolerance. Split that step in TCP
                    # space and recheck both parts with the original endpoint.
                    left = _interpolate(target0, target1, delta, (i-1)/count)
                    mid = _interpolate(target0, target1, delta, (i-.5)/count)
                    first = self.cartesian_move(prior, left, mid, phase, refinements=refinements-1)
                    last = self.cartesian_move(first[-1], mid, goal, phase, final_q=q,
                                               anchor=anchor if i == count else None, refinements=refinements-1)
                    states = first + last
                    break
            result.extend(states)
            prior = result[-1]
        return result

    def validate_cut(self, mode, a, b, *, require_lap_leads=True):
        self.blocks += 1
        rail = self.rail(mode)
        frames = self.rolls[self.modes[mode][1]]
        i0, i1 = self.indices[[a, b]]
        point, edge_start = i0, None
        try:
            start = self.endpoint(mode, a, "start")
            point = i1
            end = self.endpoint(mode, b, "end")
            states = [start]
            previous_pose = self.pose_at(mode, i0, "start")
            error = self.score(rail, start.arm, start.pose[:3, 2], self.feed[i0:i0+1])
            for j in range(i0+1, i1+1):
                point, edge_start = j, j-1
                h = self.coarse_index.get(j)
                q = self.joints[mode, h] if h is not None else None
                goal = self.pose_at(mode, j, "end") if j == i1 else frames[j]
                steps = self.cartesian_move(states[-1], previous_pose, goal, "cut",
                                            final_q=end.arm if j == i1 else q,
                                            anchor=end if j == i1 else None)
                previous_pose = goal
                for state in steps:
                    # Incoming and outgoing loads both act at an interior corner.
                    # The final point of this block only sees the incoming feed.
                    stop = j+1 if state is steps[-1] and j < i1 else j
                    error = max(error, self.score(rail, state.arm, state.pose[:3, 2], self.feed[j-1:stop]))
                states.extend(steps)
        except _Rejected as exc:
            self.note_rejection(exc, mode, point, "切削", edge_start=edge_start)
            return np.inf
        # A cut touching the lap boundary must have a complete checked
        # arrival/departure too. Its failure can exclude this candidate while
        # the graph still considers alternative modes.
        for h, side in ((a, "start"), (b, "end")):
            at_lap_end = ((side == "start" and h == 0)
                          or (side == "end" and h == len(self.indices)-1))
            if require_lap_leads and at_lap_end:
                try:
                    self.lead_path(mode, h, side)
                except _Rejected as exc:
                    self.note_rejection(exc, mode, self.indices[h],
                                        ("首段" if side == "start" else "末段") + exc.stage)
                    return np.inf
        self.cut_paths[mode, a, b] = states
        return error

    def lead_path(self, mode, h, side):
        """Prepare a checked path from/to a canonical cut endpoint.

        IK and optical winding are seeded at the cut and continued outward.
        Reversing those same sampled configurations gives a continuous entry
        without a second IK branch selection at the tangent start.
        """
        key = mode, h, side
        if key not in self.approaches:
            try:
                cut = self.endpoint(mode, h, side)
                j = self.indices[h]
                pose = self.pose_at(mode, j, side)
                tangent = self.feed[j if side == "start" else j-1]
                self.approaches[key] = self.lead_from_endpoint(cut, pose, tangent, side)
            except _Rejected as exc:
                stage = exc.stage if isinstance(exc, _LeadRejected) else "切削端点"
                self.approaches[key] = (stage, str(exc))
        path = self.approaches[key]
        if isinstance(path, tuple):
            raise _LeadRejected(*path)
        return path

    def lead_from_endpoint(self, cut, pose, tangent, side):
        """Follow the cut's actual IK and optical branch outward, then reverse for entry."""
        incoming = side == "start"
        reach = -self.settings["lead_in_mm"] if incoming else self.settings["lead_out_mm"]
        lead = pose.copy()
        lead[:3, 3] += reach / 1000. * tangent
        raised = lead.copy()
        raised[:3, 3] += self.settings["retract_mm"] / 1000. * pose[:3, 2]
        stage = "切向进刀" if incoming else "切向退刀"
        try:
            tangent_states = [cut]
            if reach:
                tangent_states.extend(self.cartesian_move(cut, pose, lead, "lead"))
            stage = "轴向落刀" if incoming else "轴向抬刀"
            lift_states = [tangent_states[-1], *self.cartesian_move(tangent_states[-1], lead, raised, "lead")]
            stage = "抬刀端空移位置"
            top = lift_states[-1]
            self.sample(top.rail, top.arm, top, "transfer", anchor=top)
        except _Rejected as exc:
            raise _LeadRejected(stage, str(exc)) from exc
        if incoming:
            phases = (("approach", reversed(lift_states)), ("lead_in", reversed(tangent_states)))
        else:
            phases = (("lead_out", tangent_states), ("retract", lift_states))
        return [replace(s, phase=p) for p, group in phases for s in group]

    def transition(self, h, old, new):
        key = h, old, new
        if key in self.transfers:
            return self.transfers[key] is not None
        self.connections += 1
        j = self.indices[h]
        phase = "空移"
        try:
            departure = self.lead_path(old, h, "end")
            arrival = self.lead_path(new, h, "start")
            top_a, top_b = departure[-1], arrival[0]
            bridge = [top_a, *self.joint_move(top_a, top_b.rail, top_b.arm, "transfer", anchor=top_b)]
            self.transfers[key] = [*departure, *(replace(s, phase="transfer") for s in bridge), *arrival]
        except _Rejected as exc:
            if isinstance(exc, _LeadRejected):
                phase = exc.stage
            self.note_rejection(exc, old, j, phase, to_mode=new)
            self.transfers[key] = None
        return self.transfers[key] is not None

    def segment_record(self, seg):
        station, gamma = self.modes[seg.mode]
        a, b = map(int, self.indices[[seg.start, seg.end]])
        states = []
        ids = self.boundaries[(self.boundaries >= seg.start) & (self.boundaries <= seg.end)]
        for first, last in zip(ids[:-1], ids[1:]):
            samples = self.cut_paths[seg.mode, first, last]
            states.extend(samples[1:] if states else samples)
        return dict(station_index=station, station_name=self.names[station], rail_m=self.rail(seg.mode),
                    gamma_deg=gamma, start_index=int(self.source_indices[a]), end_index=int(self.source_indices[b]),
                    kind=self.seams.kind_at(a), length_mm=float((self.arc[b] - self.arc[a]) * 1000.),
                    error_mm=seg.error, points_world=self.frames[a:b + 1, :3, 3].tolist(),
                    samples=[state.record() for state in states], posture_minima=posture_minima(states))

    def run(self):
        errors = self.coarse()
        self.fraction = .5
        solver = self.settings["solver_mode"]
        self.notice(f"{SOLVER_MODES[solver]} · 验证切削和换站运动", force=True)
        constraints = dict(min_length_m=self.settings["min_length_mm"]/1000.,
            max_interruptions=self.settings["max_interruptions"], boundaries=self.boundaries,
            mandatory_seams=([self.coarse_index[j] for j in sorted(self.mandatory)] if self.seams.operations else None),
            same_mode_at_ends=self.seams.same_mode_at_ends, validate_cut=self.validate_cut,
            transition_ok=self.transition, cancelled=None if self.cancel_event is None else self.cancel_event.is_set)
        if solver == "minimax":
            result = solve_segments(self.arc[self.indices], errors, **constraints)
            solutions = [result.segments] if result.segments else []
        else:
            result = solve_pareto_segments(
                self.arc[self.indices], errors, **constraints,
                station_positions_m=[self.rail(mode) for mode in range(len(self.modes))],
                rail_speed_mm_s=self.settings["rail_speed_mm_s"],
                lead_time_s=lead_distance_mm(self.settings) / self.settings["feed_mm_s"])
            solutions = [plan.segments for plan in result.plans]
        cut_record = lru_cache(maxsize=None)(self.segment_record)

        @lru_cache(maxsize=None)
        def transfer_record(boundary, old, new):
            j = self.indices[boundary]
            return dict(boundary_index=int(self.source_indices[j]), mandatory=j in self.mandatory,
                        **self.motion_record(self.transfers[boundary, old, new]))

        @lru_cache(maxsize=None)
        def lead_record(mode, h, side):
            return self.motion_record(self.lead_path(mode, h, side))

        plans = []
        for runs in solutions:
            first, last = runs[0], runs[-1]
            moves = [transfer_record(b.start, a.mode, b.mode) for a, b in zip(runs, runs[1:])]
            plans.append(dict(segments=[cut_record(seg) for seg in runs], transfers=moves,
                              entry=lead_record(first.mode, first.start, "start"),
                              exit=lead_record(last.mode, last.end, "end"),
                              extra_interruptions=sum(not move["mandatory"] for move in moves)))
        success = bool(plans)
        failures = dict(self.rejected.most_common())
        message = "" if success else "当前站位、冗余角、切缝网格与转移模板未找到完整可行方案。"
        if not success and failures:
            message += " 候选淘汰原因：" + "；".join(f"{k}（{v}）" for k,v in list(failures.items())[:4])
            # A physical obstruction helps locate the problematic setup even
            # when the coarse sweep rejects a larger number of unrelated IKs.
            examples = sorted(self.failure_examples.values(),
                              key=lambda e: (e["phase"] == "构型粗筛", -failures[e["reason"]]))
            locations = []
            for e in examples[:2]:
                point = f"第 {e['point_index']+1} 点"
                if "edge_start_index" in e:
                    point = f"第 {e['edge_start_index']+1}～{e['point_index']+1} 点间"
                mode = f"{e['station_name']} / {e['gamma_deg']:g}°"
                if "to_station_name" in e:
                    mode += f" → {e['to_station_name']} / {e['to_gamma_deg']:g}°"
                locations.append(f"{point}，{mode}，{e['phase']}，{e['reason']}")
            message += "。 示例：" + "；".join(locations) + "。"
        report = dict(planning_mode="full_process", success=success, message=message, segments=[], transfers=[],
                    entry=None, exit=None, mandatory_transfers=0, extra_interruptions=0, worst_error_mm=None,
                    frontier=[float(x) if np.isfinite(x) else None for x in result.curve],
                    contour_length_mm=float(self.arc[-1]*1000.), settings=self.settings,
                    seam_policy=dict(source=self.seams.source, line_count=self.seams.line_count,
                                     arc_count=self.seams.arc_count, other_count=self.seams.other_count,
                                     line_ranges=[list(pair) for pair in self.source_policy.line_ranges],
                                     mandatory_seams=[int(self.source_indices[j]) for j in sorted(self.mandatory)],
                                     candidates=[int(self.source_indices[j]) for j in
                                                 self.indices[self.boundaries[1:-1]] if j not in self.mandatory],
                                     same_mode_at_ends=self.seams.same_mode_at_ends),
                    diagnostics=dict(roll_search=roll_search_report([self]), ik_calls=self.ik_calls, coarse_points=len(self.indices),
                                     contour_points=len(self.frames), safety_samples=self.checks,
                                     cut_blocks=self.blocks, transfer_trials=self.connections,
                                     failures=failures, failure_examples=list(self.failure_examples.values())))
        return finish_plan_report(report, plans, self.settings)

    @staticmethod
    def motion_record(states):
        return dict(points_world=[s.pose[:3, 3].tolist() for s in states],
                    samples=[s.record() for s in states])


def plan_multistation(config, frames_world, *, closed, settings=None, safety_factory, seams=None,
                      cancel_event=None, progress=None, ik_cache_dir=None, preparation=None, posture_cache=None):
    """Compute on a private model; the lap starts locked on at its raised entry.

    Joint-space moves are sampled (2 degrees / 15 mm of rail per step); cutting
    follows every original vertex with extra samples at 15 mm / 4 deg or less.
    One deterministic IK seed chain per station/roll, finite seam grid and one
    direct lifted transfer template. This is not a continuous safety certificate
    or a servo-dynamics simulation. Output indices are zero-based; a synthesized
    closing frame has index len(input) and identifies the original first pose.
    """
    params = validate_settings(settings)
    if params["solver_mode"] == "mdg_paper":
        from .multistation_paper import plan_paper_assignment
        return plan_paper_assignment(config, frames_world, closed=closed, settings=params,
                                     safety_factory=safety_factory, cancel_event=cancel_event, progress=progress,
                                     ik_cache_dir=ik_cache_dir, preparation=preparation, posture_cache=posture_cache)
    if preparation is not None:
        raise ValueError("逆解预计算和约束分析仅适用于论文求解模式")
    params["planning_mode"] = "full_process"
    if params["solver_mode"] == "coupled":
        raise ValueError("冗余角序列耦合优化请使用直线站位分配，可在完成分配后验证进退刀与换站")
    if params["solver_mode"] == "mdg":
        raise ValueError("MDG 求解目前支持直线站位分配，请在求解后用完整展示验证段间转移。")
    frames, arc = prepare_contour(frames_world, closed=closed)
    search_frames, search_seams = frames, seams
    if params["station_mode"] == "continuous" and seams is not None:
        search_frames, _, search_seams, _ = rebase_operations(frames, arc, seams)
    starts = [i for i, _ in search_seams.operations] if search_seams and search_seams.operations else [0]
    operations = list(zip(starts, [*starts[1:], len(frames)-1]))
    config, search, progress = planning_stations(
        config, search_frames, operations, params, feed_reference=bool(search_seams and search_seams.feed_reference),
        cancel_event=cancel_event, progress=progress)
    result = _Planner(config, frames, arc, params, safety_factory, cancel_event, progress, seams).run()
    result["station_search"] = search
    return result
