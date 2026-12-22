"""Controls for offline planning of a skin machining path across rail stations."""
from __future__ import annotations

import copy
from dataclasses import replace
import hashlib
import html
from itertools import groupby
import json
import threading
import time
import uuid

import numpy as np

from .menu_layout import TRANSFER_PAGE, menu_folder, menu_help
from .config import ROOT, WORKPIECE_CLEARANCE_KEY
from .multistation_assignment import plan_line_assignment
from .multistation_contour import classify_contour
from .multistation_engine import (MDG_GRAPH_MODES, NSGA_BASELINE, NSGA_COMPARISONS, NSGA_STANDALONE,
                                  PAPER_METHODS, SOLVER_MODES, plan_multistation, validate_settings)
from .multistation_geometry import capture_safety
from .multistation_playback import CURVE_NAMES, MultiStationPlayback
from .multistation_preview import prepare_assignment_playback
from .multistation_roll import roll_angles, roll_grid
from .multistation_time import select_pareto_plan
from .path_pose import path_poses
from .paper_threshold_report import build_report, collision_summary, panel_summary
from .stations import station_names


EMPTY = "暂无闭合的完整位姿轨迹"
NEEDS_PATH = "在「蒙皮边界与轨迹」中保存闭合轮廓，并将点定义设为完整位姿。"
PAPER_NEEDS_PATH = "请选择以完整位姿定义的蒙皮轨迹，支持开放或闭合轨迹。"
PLAN_MODES = {"直线站位分配": "line_assignment", "完整工序规划": "full_process"}
STATION_MODES = {"preset": "预设站位", "continuous": "导轨连续选站"}
COUPLED_QUALITY = {"deformation": "最大横向变形最小", "stiffness": "弧长加权平均载荷刚度最大"}
NSGA_FIELDS = ("nsga_population", "nsga_generations", "nsga_seed", "nsga_crossover", "nsga_mutation")
PAPER_IK_CACHE = ROOT / "outputs" / "paper_ik_cache"
_POSTURE_REUSE = {"memory": "已复用姿态与刚度（内存）", "disk": "已复用姿态与刚度（磁盘）"}
_CACHE_PHASES = (*_POSTURE_REUSE.values(), "已复用碰撞检测结果（内存）", "已复用碰撞检测结果（磁盘）",
                 "正在用已保存的姿态进行碰撞校核…", "正在核对碰撞筛选后的连通性…")
NEEDS_LINES = "请选择包含可识别 CAD 直线的蒙皮闭合轮廓。"
EMPTY_SEGMENT = "暂无已分配直线段"
EMPTY_PLAN = "待规划"
PALETTE = ((0, 112, 192), (221, 94, 0), (0, 146, 110), (162, 79, 185),
           (219, 59, 105), (71, 106, 57), (108, 83, 198), (146, 95, 49))
TANGENT_COLOR = (0, 167, 175)
LIFT_COLOR = (159, 95, 190)
TRAVERSE_COLOR = (242, 178, 0)


def _segment_roll(segment):
    """Format the fixed roll or the source-indexed witness for a variable-roll cut."""
    if "gamma_sequence_deg" not in segment:
        return f'{segment["gamma_deg"]:g}°', ""
    angles = segment["gamma_sequence_deg"]
    unwrapped = np.unwrap(angles, period=360.)
    summary = (f"冗余角 {angles[0]:.2f}° → {angles[-1]:.2f}°"
               f"（展开范围 {unwrapped.min():.2f}° ～ {unwrapped.max():.2f}°）")
    values = "".join(f"<tr><td>P{index+1}</td><td>{angle:.2f}°</td></tr>"
                     for index, angle in zip(segment["source_indices"], angles))
    details = (f"<details><summary>逐点冗余角 · {len(angles)} 点</summary>"
               '<div style="max-height:14rem;overflow:auto"><table>'
               f"<thead><tr><th>轨迹点</th><th>冗余角</th></tr></thead><tbody>{values}</tbody>"
               "</table></div></details>")
    return summary, details


def _reuse_summary(cache, *, checked=True, compact=False):
    if not cache:
        return ""
    labels = []
    if cache.get("postures_reused"):
        labels.append(_POSTURE_REUSE.get(cache.get("posture_source"), "已复用姿态与刚度"))
    if checked and (not compact or labels or cache.get("reused_safety_samples") or cache.get("verification_reused")):
        checks = collision_summary(cache, storage=not compact)
        if checks:
            labels.append(checks)
    return " · ".join(labels)


def paper_worker_summary(stats):
    """HTML for both the planner and the MDP comparison table."""
    count = stats.get("worker_count")
    if count is None:
        return ""
    requested = stats.get("worker_request")
    phase = "构图" if stats.get("graph_built", True) else "预处理"
    labels = [f"串行{phase}" if count == 1 else f"{count} 进程并行{phase}"]
    if requested == 0:
        labels[0] += "（自动）"
    elif requested and requested != count:
        labels[0] += f"（请求 {requested}）"
    cache = stats.get("ik_cache")
    reuse = _reuse_summary(cache)
    if reuse:
        labels.append(reuse)
    elif stats.get("collision_checked") and stats.get("node_validation") == "eager":
        labels.append("逐构型检查碰撞")
    if stats.get("occlusion_checked") is False:
        labels.append("未检查光路遮挡")
    if stats.get("parallel_fallback"):
        labels.append(html.escape(str(stats["parallel_fallback"])))
    if cache and cache["enabled"]:
        if not cache.get("postures_reused"):
            labels.append(f'逆解缓存命中 {cache["hits"]:,} · 新计算 {cache["computed"]:,}')
        if cache["errors"]:
            labels.append("部分缓存读写失败。" if reuse else "部分逆解缓存读写失败，已直接计算。")
    elif cache:
        labels.append("逆解缓存已关闭")
    return " · ".join(labels)


def _baseline_feasibility(stats):
    return (f'基线子代可行率 {stats["feasible_rate"]:.2%} '
            f'({stats["feasible_offspring"]:,}/{stats["offspring_count"]:,}) · 最少违规 {stats["min_violations"]}')


def _nsga_performance(stats):
    comparison = stats.get("comparison")
    front = stats["front"]
    rates = ""
    if "crossover_probability" in stats and "mutation_probability" in stats:
        rates = (f'交叉概率 {stats["crossover_probability"]:g} · '
                 f'变异概率 {stats["mutation_probability"]:g}<br>')
    baseline = stats.get("variant") == "baseline"
    title = "NSGA-II 基线近似前沿" if baseline else "NSGA-II 近似前沿"
    scope = "（含子代校核，不含预处理）" if baseline else "（不含构图与构型检测）"
    output = (f'<p><b>{title} · {len(front)} 个方案</b><br>'
              f'种群 {stats["population_size"]} · 进化 {stats["generations"]} 代 · 种子 {stats["seed"]}<br>'
              f'{rates}评价 {stats["evaluations"]:,} 次 · 搜索 {stats["search_s"]*1000:.3f} ms{scope}</p>')
    if baseline:
        first = stats["first_feasible_generation"]
        found = "本次未找到可行解" if first is None else f"首次可行解在第 {first} 代"
        initial_size = stats.get("initial_population_size", stats["population_size"])
        output += f'<p>初始可行个体 {stats["initial_feasible"]}/{initial_size} · {found}<br>'
        if stats.get("initial_extra"):
            output += (f'额外个体 {stats["initial_extra"]} · 完成分段赋值 {stats["block_initialized"]} · '
                       f'其中可行 {stats["block_feasible"]}<br>')
        output += f'{_baseline_feasibility(stats)}</p>'
        if not front and stats.get("history"):
            best = stats["history"][-1]
            output += (f'<p>末代违规最少的个体<br>端点不可行区间 {best["best_invalid_intervals"]} · '
                       f'超速区间 {best["best_speed_violations"]}<br>违规换站 {best["best_invalid_switches"]} · '
                       f'站位数偏差 {best["best_station_error"]}</p>')
    if not comparison:
        return output
    coverage = comparison["coverage"]
    matched = ("无 MDG 参考点，覆盖率未定义" if coverage is None else
               f'匹配 MDG 目标点 {comparison["matched_count"]}/{comparison["mdg_count"]} · 覆盖率 {coverage:.1%}')
    if comparison.get("hv_ratio") is not None:
        matched += f' · HV 比值 {comparison["hv_ratio"]:.1%}（NSGA-II / MDG）'
    if comparison.get("igd_plus") is not None:
        matched += f' · IGD+ {comparison["igd_plus"]:.4g}'
    output += f'<p>{matched}</p>'
    if front:
        rows = "".join(f'<tr><td>{p["station_count"]}</td><td>{p["time_s"]:.3f}</td>'
                       f'<td>{p["mean_stiffness_n_mm"]:.3f}</td></tr>' for p in front)
        output += ('<details><summary>查看 NSGA-II 近似解</summary>'
                   '<div style="max-height:14rem;overflow:auto"><table><thead><tr>'
                   '<th>站位数</th><th>工时 / s</th><th>刚度 / (N/mm)</th></tr></thead>'
                   f'<tbody>{rows}</tbody></table></div></details>')
    return output


def _mdg_performance(stats, nsga=None):
    """Render timings for the actual run; older reports contain only edge counts."""
    if "planning_wall_s" not in stats:
        return _nsga_performance(nsga) if nsga else ""
    baseline = nsga and nsga.get("variant") == "baseline"
    if not stats.get("graph_built", True):
        return (f'<p><b>{paper_worker_summary(stats)}</b><br>本次规划实耗 {stats["planning_wall_s"]:.3f} s'
                f' · 构型预处理 {stats["preprocessing_s"]:.3f} s</p>') + (_nsga_performance(nsga) if nsga else "")
    mode = stats["graph_mode"]
    title = MDG_GRAPH_MODES[mode]
    elapsed_label = "对比总耗时（含两种图重复求解）" if mode == "compare" else "本次规划实耗"
    if nsga and nsga.get("comparison"):
        title = ("MDG / NSGA-II 基线对比 · " if baseline else "MDG / NSGA-II 同图对比 · ") + title
        elapsed_label = "对比总耗时（含两种图重复求解及 NSGA-II）" if mode == "compare" else "两种方法合计实耗"
    elif nsga:
        title = PAPER_METHODS["nsga2"]
    paper = stats.get("front_scope") in ("paper_discrete_graph", "nsga2_last_population")
    check_label = "构型检测" if paper else "切削边验证"
    if paper and stats.get("worker_count", 1) > 1:
        check_label += "（折算）"
    if paper and (workers := paper_worker_summary(stats)):
        title += f"<br>{workers}"
    timing = f'<p><b>{title}</b><br>{elapsed_label} {stats["planning_wall_s"]:.3f} s'
    if baseline:
        timing += (f' · 构型预处理 {stats["preprocessing_s"]:.3f} s'
                   f' · MDG 切削图构建 {stats["cutting_graph_s"]:.3f} s')
    else:
        timing += f' · 候选图构建 {stats["graph_build_s"]:.3f} s'
        if not (stats.get("ik_cache") or {}).get("verification_reused"):
            timing += f' · {check_label} {stats["verification_s"]:.3f} s'
    extra = _nsga_performance(nsga) if nsga else ""
    if mode != "compare":
        if "dp_s" in stats:
            timing += f' · 动态规划 {stats["dp_s"]*1000:.3f} ms'
        return timing + '</p>' + extra
    comparison = stats["comparison"]
    sparse, dense = comparison["sparse_dp_s"], comparison["dense_dp_s"]
    timing += (f'</p><p>动态规划耗时（各验证轮累计，{comparison["repetitions"]} 次重复的中位数）<br>'
               f'稠密图 {dense*1000:.3f} ms · 稀疏图 {sparse*1000:.3f} ms')
    if sparse > 0:
        timing += f' · 耗时比（稠密 / 稀疏）{dense/sparse:.2f}×'
    timing += '</p>'
    if not comparison["sparse_front"] and not comparison["dense_front"]:
        timing += '<p>两种图均未找到覆盖全部刀位的方案。</p>'
    else:
        same = comparison["same_objectives"]
        timing += (f'<p>最终 Pareto 目标值{"一致" if same else "有差异"}'
                   f' · 稠密图 {len(comparison["dense_front"])} 个方案'
                   f' · 稀疏图 {len(comparison["sparse_front"])} 个方案<br>'
                   f'分段、站位和冗余角序列{"一致" if comparison["same_witnesses"] else "有差异"}。'
                   '下方方案与回放使用稀疏图结果。</p>')
        if not same:
            for label, points in (("稠密图", comparison["dense_front"]), ("稀疏图", comparison["sparse_front"])):
                values = "、".join(f'({p["mean_stiffness_n_mm"]:.13g}, {p["time_s"]:.13g})' for p in points)
                timing += f'<p>{label}（N/mm，s）<br>{values or "无可行方案"}</p>'
    if not comparison["all_rounds_same_objectives"]:
        timing += '<p>至少一轮图搜索得到的 Pareto 目标值有差异。</p>'
    return timing + extra


def _switch_rows(result):
    rows = []
    for change in result["internal_switches"]:
        title = "换站" if result["solver_mode"] == "mdg_paper" else f"直线 {change['line_number']} 内部换站"
        rows.append(f"<p>{title} · P{change['point_index']+1}<br>"
                    f"到达 {html.escape(change['from_station'])}，{change['arrival_gamma_deg']:g}° → "
                    f"出发 {html.escape(change['to_station'])}，{change['departure_gamma_deg']:g}°"
                    f" · 估算 {change['switch_s']:.2f} s</p>")
    return "".join(rows)


def _paper_summary(result):
    timing = result["timing"]
    decision = result["paper"]
    graph = result["diagnostics"]["mdg"]
    stations = dict.fromkeys(html.escape(str(segment["station_name"])) for segment in result["segments"])
    summary = (
        f'<p><b>弧长加权轮廓法向刚度 {result["mean_stiffness_n_mm"]:.2f} N/mm</b><br>'
        f'<b>预计总工时 {timing["total_s"]:.2f} s</b><br>'
        f'切削 {timing["cutting_s"]:.2f} s（{timing["cutting_mm"]:.1f} mm）<br>'
        f'换站 {timing["switch_s"]:.2f} s（抬落刀 {timing["lead_s"]:.2f} s，'
        f'导轨移动 {timing["rail_s"]:.2f} s）</p>'
        f'<p>{len(decision["A"])} 个刀位 · {len(result["segments"])} 个轨迹段 · '
        f'换站 {decision["switch_count"]} 次<br>使用 {len(stations)} 个站位 · {"、".join(stations)}</p>')
    if not graph.get("graph_built", True):
        return summary + f'<p>{graph["candidate_nodes"]} 个可行构型</p>'
    return summary + (
        f'<p>{graph["candidate_nodes"]} 个可行构型 · {graph["candidate_cut_edges"]} 条切削边<br>'
        f'跨站连接 · 稠密 {graph["dense_switch_edges"]} 条 · 稀疏 {graph["sparse_switch_edges"]} 条</p>')


def world_frames(path, world, *, allow_open=False):
    if (path.get("target") != "skin" or path.get("definition") != "pose"
            or (not allow_open and not path.get("closed"))):
        raise ValueError(PAPER_NEEDS_PATH if allow_open else "请选择闭合且以完整位姿定义的蒙皮边界轨迹")
    points, rotations = path_poses(path, world, mode="pose")
    frames = np.broadcast_to(np.eye(4), (len(points), 4, 4)).copy()
    frames[:, :3, :3] = rotations
    frames[:, :3, 3] = points
    return frames


def live_config(sim):
    # GeometryWorkbench data can be large. The selected path is already a
    # detached array, and the worker's robot only needs physical scene inputs.
    cfg = copy.deepcopy({k: v for k, v in sim.config.items() if k != "geometry_workbench"})
    cfg.update(initial_rail_m=float(sim.rail), initial_arm_deg=np.asarray(sim.arm).tolist(),
               tracker_position_m=np.asarray(sim.tracker).tolist(), tool_tcp=copy.deepcopy(sim.model.tcp_spec))
    if sim.model.attachment:
        cfg["attached_target"] = copy.deepcopy(sim.model.attachment.spec)
        cfg["attached_target"]["initial_joint_deg"] = np.rad2deg([sim.yaw, sim.pitch]).tolist()
    if sim.model.tracker_device:
        cfg["tracker_mechanism"] = copy.deepcopy(sim.model.tracker_device.spec)
        angles = getattr(sim.model.tracker_device, "angles", None)
        if angles is not None:
            cfg["tracker_mechanism"]["initial_joint_deg"] = np.rad2deg(angles).tolist()
    cfg["detection"] = copy.deepcopy(sim.detection.settings)
    return cfg


def _job_worker(cfg, frames, settings, safety, seams, cancel, queue, token, closed=True,
                ik_cache_dir=None, preparation=None, posture_cache=None):
    last_update = 0.
    pending_phases = set(_CACHE_PHASES)

    def progress(fraction, text):
        nonlocal last_update
        now = time.monotonic()
        # A cache hit can finish within one normal progress update period.
        phases = {phase for phase in pending_phases if phase in text}
        if (phases or now - last_update >= .2) and not cancel.is_set():
            pending_phases.difference_update(phases)
            if settings.get("paper_method") == "nsga2_baseline":
                text = str(text).replace("论文候选图 · ", "构型预处理 · ", 1)
            queue.put(("multi:progress", (token, float(fraction), str(text))))
            last_update = now

    try:
        planner = plan_line_assignment if settings["planning_mode"] == "line_assignment" else plan_multistation
        options = {}
        if settings["solver_mode"] == "mdg_paper":
            options.update(ik_cache_dir=ik_cache_dir, preparation=preparation, posture_cache=posture_cache)
        result = planner(cfg, frames, closed=closed, settings=settings, seams=seams,
                         safety_factory=safety, cancel_event=cancel, progress=progress, **options)
        if not cancel.is_set():
            queue.put(("multi:done", (token, result)))
    except Exception as exc:
        if not cancel.is_set():
            queue.put(("multi:error", (token, str(exc))))


def _preview_worker(cfg, segments, settings, safety, cancel, queue, token):
    def progress(text):
        if not cancel.is_set():
            queue.put(("multi:preview_progress", (token, text)))

    try:
        plan = prepare_assignment_playback(cfg, segments, settings, safety, cancel, progress)
        if not cancel.is_set():
            queue.put(("multi:preview_ready", (token, plan)))
    except Exception as exc:
        if not cancel.is_set():
            queue.put(("multi:preview_failed", (token, str(exc))))


class MultiStationPlanner:
    def __init__(self, sim):
        self.sim = sim
        self.job = self.cancel_event = self.worker = None
        self.signature = self.result = self.run_metadata = None
        self.playback = MultiStationPlayback(sim)
        self._play_error = None
        self._building_preview = False
        self._complete_preview = None
        self._contour_inputs = None
        self._contour = None
        self._last_refresh = 0.
        self._layer_handles = []
        self._paths = {}
        self._stations = None
        self._show_details = False
        self.diagnostic = None
        self._preparing = None
        self._posture_cache = {}
        saved = validate_settings(sim.config.get("multistation_planning"), for_execution=False)
        gui = sim.server.gui
        self.fields = {}

        def number(key, label, **options):
            self.fields[key] = sim.watch(gui.add_number(label, saved[key], **options), "multi:settings")

        with menu_folder(sim, "多站位加工规划", expand_by_default=True):
            self.details = sim.button("显示详情", "multi:details", visible=False)
            self.open_transfer = sim.button("打开" + TRANSFER_PAGE, "menu:open_transfer", visible=False)
            self.mode_ui = sim.watch(gui.add_dropdown("规划范围", list(PLAN_MODES),
                initial_value=next(label for label, key in PLAN_MODES.items()
                                   if key == saved["planning_mode"])), "multi:settings")
            self.solver_ui = sim.watch(gui.add_dropdown("求解模式", list(SOLVER_MODES.values()),
                initial_value=SOLVER_MODES[saved["solver_mode"]]), "multi:settings")
            self.paper_method_ui = sim.watch(gui.add_dropdown("论文求解方法", list(PAPER_METHODS.values()),
                initial_value=PAPER_METHODS[saved["paper_method"]]), "multi:settings")
            self.mdg_graph_ui = sim.watch(gui.add_dropdown("跨站图结构", list(MDG_GRAPH_MODES.values()),
                initial_value=MDG_GRAPH_MODES[saved["mdg_graph_mode"]]), "multi:settings")
            self.mdg_graph_ui.hint = ("选择稀疏图或稠密图只求解 1 次。同图对比各求解 6 次，分别取耗时中位数。"
                                      "2/12 表示共 12 次求解，当前为第 2 次。")
            number("mdg_workers", "构图进程数（0 自动，1 串行）", min=0, max=16, step=1)
            self.nsga_folder = gui.add_folder("NSGA-II 参数", expand_by_default=True)
            with self.nsga_folder:
                number("nsga_population", "种群规模", min=4, step=1)
                number("nsga_initial_extra", "额外分段初始个体", min=0, step=1)
                self.fields["nsga_initial_extra"].hint = (
                    "设为 0 时全随机初始化。初始个体全部评价后，按约束支配筛回每代种群规模。")
                number("nsga_generations", "进化代数", min=1, step=1)
                number("nsga_seed", "随机种子", min=0, step=1)
                number("nsga_crossover", "交叉概率", min=0., max=1., step=.01)
                number("nsga_mutation", "变异概率", min=0., max=1., step=.01)
            self.quality_ui = sim.watch(gui.add_dropdown("耦合求解质量目标", list(COUPLED_QUALITY.values()),
                initial_value=COUPLED_QUALITY[saved["coupled_quality"]]), "multi:settings")
            self.station_mode_ui = sim.watch(gui.add_dropdown("站位求解方式", list(STATION_MODES.values()),
                initial_value=STATION_MODES[saved["station_mode"]]), "multi:settings")
            number("continuous_station_count", "连续选站候选数上限", min=1, max=16, step=1)
            self.path_choice = sim.watch(gui.add_dropdown("规划用闭合轮廓", [EMPTY]), "multi:path")
            self.path_summary = gui.add_html("")
            self.station_info = gui.add_markdown("")
            self.contour_info = gui.add_markdown("")
            self.operation_folder = gui.add_folder("工序起点和直线可切分区间", expand_by_default=False)
            with self.operation_folder:
                self.operation_info = gui.add_markdown("")
                self.seam_info = gui.add_markdown("")
            for key, label in (("gamma_start_deg", "冗余角起点 / °"), ("gamma_end_deg", "冗余角终点 / °")):
                number(key, label, min=-360., max=360., step=.1)
                self.fields[key].hint = ("从起点沿局部 +Z 正向采样。起点大于终点时跨周期，起终点相等时固定角度。"
                                         "终点落在网格上时计入，整圈不重复计入终点。")
            number("gamma_step_deg", "局部 Z 冗余角目标步长 / °", min=1., max=180., step=1.)
            self.roll_summary = gui.add_html("")
            self._roll_error = None
            self.roll_info = gui.add_markdown("")
            number("min_length_mm", "最短连续切削长度 / mm", min=0., max=100000., step=1.)
            number("max_interruptions", "直线内额外中断上限", min=0, max=15, step=1)
            number("assignment_max_interruptions", "所有直线合计额外切分上限", min=0, max=15, step=1)
            self.lead_folder = gui.add_folder("进退刀与工时设置", expand_by_default=True)
            self.lead_folder.visible = True
            with self.lead_folder:
                number("feed_mm_s", "切削与进退刀进给速度 / mm/s", min=0., step=.1)
                number("rail_speed_mm_s", "换站导轨速度 / mm/s", min=0., step=.1)
                number("mdg_switch_overhead_s", "每次换站抬落刀总时间 t₀ / s", min=0., step=.1)
                number("lead_in_mm", "切向进刀长度 / mm", min=.1, max=500., step=1.)
                number("lead_out_mm", "切向退刀长度 / mm", min=.1, max=500., step=1.)
                number("retract_mm", "轴向抬刀距离（沿局部 +Z，有符号）/ mm", min=-500., max=500., step=1.)
            self.sampling_folder = gui.add_folder("规划采样", expand_by_default=False)
            with self.sampling_folder:
                number("sample_mm", "加工采样间距 / mm", min=5., max=200., step=1.)
                number("boundary_count", "候选分段边界数", min=4, max=48, step=1)
            self.posture_folder = gui.add_folder("切削姿态约束", expand_by_default=False)
            with self.posture_folder:
                self.joint_speeds = [
                    sim.watch(gui.add_number(f"J{i} 速度上限 / (°/s)", float(value), min=.01, step=1.),
                              "multi:settings")
                    for i, value in enumerate(saved["mdg_joint_speeds_deg_s"], 1)]
                number("sequence_max_joint_step_deg", "相邻点单关节最大角差 / °", min=.01, step=1.)
                number("sequence_max_joint_speed_deg_s", "区间单关节平均速度上限 / (°/s)", min=.01, step=1.)
                number("min_joint_margin_deg", "最低关节限位余量 / °", min=0., max=180., step=.5)
                number("min_position_isotropy", "最低平移雅可比奇异值比", min=0., max=1., step=.005)
                number("min_stiffness_n_mm", "最弱方向刚度下限 / (N/mm)", min=0., step=10.)
                menu_help(sim, "每项填 0 可关闭。奇异值比越接近 0，刀尖在某一方向越难移动。"
                          "刚度取所有平移方向中最低的估计值。")
            self.diagnostic_folder = gui.add_folder("逆解缓存与约束诊断", expand_by_default=True)
            with self.diagnostic_folder:
                self.cache_ik = sim.watch(gui.add_checkbox(
                    "保存并复用逆解", True,
                    hint="将逆解、姿态、刚度和碰撞检测结果保存到磁盘。分析与求解可复用内存或磁盘中的匹配结果。关闭后重新计算。"),
                    "multi:cache")
                self.precompute = sim.button("仅预计算逆解", "multi:ik")
                self.check_diagnostic = gui.add_checkbox(
                    "校核碰撞", False,
                    hint="勾选后，分析会校核当前设置下的碰撞。正式求解始终校核碰撞，复用匹配的结果并补查其余构型。")
                self.diagnose = sim.button("分析姿态与刚度", "multi:diagnose")
                self.diagnostic_summary = gui.add_html("")
                self.download_diagnostic = sim.button("下载约束诊断报告", "multi:diagnostic_export", visible=False)
            self.stiffness_folder = gui.add_folder("载荷与关节刚度", expand_by_default=False)
            with self.stiffness_folder:
                gui.add_markdown("默认刚度沿用原 MATLAB 工程的 KR360-2 等效参数，单位 N·m/rad，可替换为实测值。")
                self.force = [sim.watch(gui.add_number(f"{axis}力 / N", float(value), step=1.),
                                        "multi:settings")
                              for axis, value in zip(("进给", "横向", "轴向"), saved["force_n"])]
                self.stiffness = [sim.watch(gui.add_number(f"J{i+1} 刚度 / N·m/rad", float(value),
                                                           min=1e-9, step=1000.), "multi:settings")
                                  for i, value in enumerate(saved["stiffness_nm_rad"])]
            self.start = sim.button("规划多站位加工", "multi:start")
            self.stop = sim.button("取消多站位规划", "multi:cancel", disabled=True)
            self.progress = gui.add_progress_bar(0.)
            self.status = gui.add_markdown("请选择轮廓并开始规划。")
            self.plan_choice = sim.watch(gui.add_dropdown("Pareto 方案（变形 / 估算工时）", [EMPTY_PLAN]),
                                         "multi:plan")
            self.plan_choice.visible = False
            self.preview = sim.watch(gui.add_checkbox("显示切削、进退刀和转移路径", True), "multi:preview")
            self.result_table = gui.add_html("")
            self.playback_folder = gui.add_folder("规划结果仿真", expand_by_default=True)
            with self.playback_folder:
                self.segment_choice = sim.watch(gui.add_dropdown("回放切削段", [EMPTY_SEGMENT]), "multi:segment")
                self.play = sim.button("开始多站位仿真", "multi:play", disabled=True)
                self.full_play = sim.button("完整展示（进退刀与换站）", "multi:full_play", disabled=True)
                self.pause = sim.button("暂停多站位仿真", "multi:pause", disabled=True)
                self.end_play = sim.button("停止多站位仿真", "multi:end_play", disabled=True)
                self.play_speed = sim.watch(gui.add_number("仿真回放速度 / ×", 1.,
                                                           min=.25, max=8., step=.25), "multi:speed")
                self.play_progress = gui.add_progress_bar(0.)
                self.play_status = gui.add_markdown("")
            self.export = sim.button("导出多站位规划报告", "multi:export", disabled=True)
            self.mode_help = menu_help(sim, "")
        self.update(force=True)

    @property
    def active(self):
        return self.job is not None

    @property
    def assigning(self):
        return PLAN_MODES[self.mode_ui.value] == "line_assignment"

    @property
    def continuous(self):
        return not self.mdg and self.station_mode_ui.value == STATION_MODES["continuous"]

    @property
    def coupled(self):
        return self.solver_ui.value == SOLVER_MODES["coupled"]

    @property
    def mdg(self):
        return self.paper or self.solver_ui.value == SOLVER_MODES["mdg"]

    @property
    def paper(self):
        return self.solver_ui.value == SOLVER_MODES["mdg_paper"]

    @property
    def paper_method(self):
        if not self.paper:
            return "mdg"
        return next(key for key, label in PAPER_METHODS.items() if label == self.paper_method_ui.value)

    def open_mdg(self, *, paper=False):
        self.mode_ui.value = "直线站位分配"
        self._sync_solver_choices()
        self.solver_ui.value = SOLVER_MODES["mdg_paper" if paper else "mdg"]
        self.dispatch("multi:settings")
        self.open_toolpath()

    def open_toolpath(self):
        """On menu entry, prefer the current scene selection over the first compatible path."""
        geometry, manager = self.sim.geometry, self.sim.path_manager
        if not getattr(geometry, "path_map", None) or self.playback.active:
            return
        self.update(force=True)
        if not self._paths:
            return
        selected = manager.selected
        displayed = geometry.path_map.get(geometry.path_choice.value)
        if self.signature is None and not self.active:
            preferred = (selected[0] if selected else None, displayed["id"] if displayed else None)
            labels = {path["id"]: key for key, path in self._paths.items()}
            key = next((labels[identifier] for identifier in preferred if identifier in labels), self.path_choice.value)
            if key != self.path_choice.value:
                self.path_choice.value = key
                self.update(force=True)
        if manager.active or getattr(self.sim.execution, "playing", False):
            return
        path = self._paths[self.path_choice.value]
        shown_index = (round(geometry.preview.value / 100. * (len(path["points_m"]) - 1))
                       if displayed is path else None)
        if selected == (path["id"], shown_index):
            geometry.hide_boundary_highlight()
            return
        index = selected[1] if selected and selected[0] == path["id"] else (shown_index or 0)
        self._show_toolpath(path, index)

    def on_path_edited(self, identifier):
        """Refresh replaced frames and preserve the point already selected by PathManager."""
        busy = self.active or self.playback.active or (self.worker is not None and self.worker.is_alive())
        self.update(force=True)
        if not busy:
            key = next((key for key, path in self._paths.items() if path["id"] == identifier), None)
            if key is not None and key != self.path_choice.value:
                self.path_choice.value = key
                self.update(force=True)

    def _show_toolpath(self, path, index=0):
        """Preview the chosen CL point without starting a positioning job."""
        manager = self.sim.path_manager
        manager.select(path["id"], index, reveal=True)
        self.sim.geometry.hide_boundary_highlight()
        manager.update()

    def _sync_solver_choices(self):
        if self.paper and not self.assigning:
            self.mode_ui.value = "直线站位分配"
        options = tuple(label for key, label in SOLVER_MODES.items() if self.assigning or key not in ("coupled", "mdg"))
        if tuple(self.solver_ui.options) != options:
            selected = self.solver_ui.value
            self.solver_ui.options = options
            self.solver_ui.value = selected if selected in options else SOLVER_MODES["pareto"]

    def _settings(self, *, for_execution=True):
        saved = dict(self.sim.config.get("multistation_planning") or {})
        hidden = {"max_interruptions"} if self.assigning else {"assignment_max_interruptions"}
        if not self.continuous:
            hidden.add("continuous_station_count")
        if self.paper or not (self.coupled or self.mdg):
            hidden.update(("sequence_max_joint_step_deg", "sequence_max_joint_speed_deg_s"))
        method = self.paper_method
        if method == "mdg":
            hidden.update(NSGA_FIELDS)
        if method not in NSGA_BASELINE:
            hidden.add("nsga_initial_extra")
        values = {k: h.value for k, h in self.fields.items() if k not in hidden}
        for key in ("mdg_workers", "nsga_population", "nsga_initial_extra", "nsga_generations", "nsga_seed"):
            number = values.get(key)
            if isinstance(number, float) and number.is_integer():
                values[key] = int(number)
        return validate_settings({**saved, **values,
                                  "planning_mode": PLAN_MODES[self.mode_ui.value],
                                  "station_mode": next(key for key, label in STATION_MODES.items()
                                                       if label == self.station_mode_ui.value),
                                  "solver_mode": next(key for key, label in SOLVER_MODES.items()
                                                      if label == self.solver_ui.value),
                                  "paper_method": method,
                                  "mdg_graph_mode": next(key for key, label in MDG_GRAPH_MODES.items()
                                                         if label == self.mdg_graph_ui.value),
                                  "mdg_joint_speeds_deg_s": [h.value for h in self.joint_speeds],
                                  "coupled_quality": next(key for key, label in COUPLED_QUALITY.items()
                                                          if label == self.quality_ui.value),
                                  "force_n": [h.value for h in self.force],
                                  "stiffness_nm_rad": [h.value for h in self.stiffness]}, for_execution=for_execution)

    def _candidate_count(self, path, angle_count):
        points = path.get("points_m", ()) if path else ()
        layers = len(points)
        if not layers:
            return "—"
        if self.paper and path.get("closed") and not np.array_equal(points[0], points[-1]):
            # Match prepare_contour's world-space seam test. The scene may still be loading.
            try:
                linear = self.sim.path_manager.world(path)[:3, :3]
                if np.linalg.norm(linear @ np.subtract(points[-1], points[0])) > 1e-9:
                    layers += 1
            except (ValueError, TypeError, KeyError):
                return "—"
        stations = self.fields["continuous_station_count"].value if self.continuous else len(self._stations)
        return f"{layers * stations * angle_count:,.0f}"

    def _sync_roll_summary(self, path):
        step, start, end = (self.fields[k].value for k in ("gamma_step_deg", "gamma_start_deg", "gamma_end_deg"))
        try:
            grid = roll_angles(step, start, end) if self.paper else roll_grid(step, start, end)[0]
        except ValueError as exc:
            self._roll_error = str(exc)
            self.roll_summary.content = (
                f'<div style="margin:2px 9px;color:#b42318">{html.escape(self._roll_error)}</div>')
            return
        self._roll_error = None
        count = self._candidate_count(path, len(grid))
        label = "候选构型" if self.paper else "候选构型估算"
        hint = ("总量按刀位数、候选站位数与采样角数相乘计算。" if self.paper else
                "按输入刀位、候选站位和网格角数估算，实际数量受重采样和分层筛选影响。")
        self.roll_summary.content = (
            f'<div style="margin:2px 9px 5px;font-size:12px;color:#365d7a" title="{hint}">'
            f'<span>采样角数</span> <strong>{len(grid)}</strong> · '
            f'<span>{label}</span> <strong>{count}</strong></div>')

    def _sync_inputs(self):
        self._sync_solver_choices()
        paper = self.paper
        method = self.paper_method
        self.mode_ui.visible = not paper
        self.quality_ui.visible = self.coupled
        self.paper_method_ui.visible = paper
        self.mdg_graph_ui.visible = self.mdg and method not in NSGA_STANDALONE
        self.fields["mdg_workers"].label = ("预处理进程数（0 自动，1 串行）" if method == "nsga2_baseline"
                                            else "构图进程数（0 自动，1 串行）")
        self.station_mode_ui.visible = not self.mdg
        self.fields["lead_in_mm"].visible = self.fields["lead_out_mm"].visible = not self.mdg
        self.fields["mdg_switch_overhead_s"].visible = paper
        self.fields["retract_mm"].label = ("回放用轴向抬刀距离（沿局部 +Z）/ mm" if paper
                                           else "轴向抬刀距离（沿局部 +Z，有符号）/ mm")
        self.fields["sequence_max_joint_step_deg"].visible = (self.coupled or self.mdg) and not paper
        self.fields["sequence_max_joint_speed_deg_s"].visible = (self.coupled or self.mdg) and not paper
        for field in self.joint_speeds:
            field.visible = paper
        for field in self.force:
            field.visible = not paper
        self.stiffness_folder.label = "关节刚度" if paper else "载荷与关节刚度"
        self.operation_folder.visible = not paper
        self.sampling_folder.visible = self.fields["sample_mm"].visible = not paper
        self.mode_help.content = (
            "进程数设为 0 时自动选择，手动可设 1–16。换站时抬落刀总时间为 t₀，"
            "导轨移动期间同步调整姿态。完整展示另行验证运动过程。"
            if paper else "直线分配按站位和绕刀轴的冗余角评价切削段。每段回放直接从已就位的起点开始。"
            "完整工序规划还验证圆弧、进退刀和工序间的转移。")
        paths = {f"{p['name']} · {p['id']}": p for p in self.sim.geometry.state["paths"]
                 if p.get("target") == "skin" and (paper or p.get("closed")) and p.get("definition") == "pose"}
        options = list(paths) or ["暂无完整位姿轨迹" if paper else EMPTY]
        if tuple(self.path_choice.options) != tuple(options):
            selected = self.path_choice.value
            self.path_choice.options = options
            self.path_choice.value = selected if selected in paths else options[0]
        self._paths = paths
        self.path_choice.disabled = not paths
        path = paths.get(self.path_choice.value)
        topology = None if paper else getattr(self.sim.geometry, "topologies", {}).get("skin")
        if (self._contour_inputs is None or self._contour_inputs[0] is not path
                or self._contour_inputs[1] is not topology or self._contour_inputs[2:] != (self.assigning, paper)):
            self._contour_inputs = path, topology, self.assigning, paper
            self._contour = None
            try:
                if path is not None and not paper:
                    self._contour = classify_contour(path, topology)
                if paper and path:
                    kind = "闭合" if path.get("closed") else "开放"
                    self.contour_info.content = f"{kind}轨迹 · {len(path['points_m'])} 个输入刀位 · 每个内部刀位可换站"
                elif self._contour is None:
                    self.contour_info.content = ""
                elif self.assigning and self._contour.source == "unknown":
                    self.contour_info.content = "轨迹与蒙皮 CAD 边的对应关系无法核实。"
                elif self.assigning and not self._contour.line_count:
                    self.contour_info.content = "所选 CAD 轮廓没有直线边。"
                else:
                    self.contour_info.content = self._contour.summary
            except (ValueError, KeyError, TypeError, IndexError) as exc:
                self.contour_info.content = f"无法识别轮廓区间：{exc}"
            ranges = self._contour.line_ranges if self._contour is not None else ()
            operations = getattr(self._contour, "operations", ())
            self.operation_info.content = " · ".join(
                f"P{i+1} {CURVE_NAMES[kind]}" for i, kind in operations if not self.assigning or kind == "line")
            self.seam_info.content = "、".join(
                f"P{a+1}–P{b+1}" if a != b else f"P{a+1}" for a, b in ranges
            ) or "没有可选的直线内部切分点。"
        self._stations = () if self.continuous else tuple(zip(
            station_names(self.sim.config), self.sim.config["stations_m"]))
        self.fields["continuous_station_count"].visible = self.continuous
        self.fields["max_interruptions"].visible = not self.assigning
        self._sync_roll_summary(path)
        step = self.fields["gamma_step_deg"].value
        roll_info = (f"按 {step:g}° 网格分层筛选冗余角。" if step <= 10.
                     else f"按 {step:g}° 均匀枚举。步长设为 1–10° 可启用分层细化。")
        search = (self.result or {}).get("diagnostics", {}).get("roll_search")
        if self.mdg:
            if paper:
                roll_info = (f"论文 {PAPER_METHODS[method]} · 逐刀位枚举 {step:g}° 冗余角网格 · 预设站位。"
                             "固定光学头和跟踪仪的关节角，逐构型检查碰撞，跳过光路遮挡检测。"
                             "优化弧长加权轮廓法向刚度与预计工时。轮廓法向取施加冗余角前的参考刀位系 +Y。")
                if method in NSGA_BASELINE:
                    if self.fields["nsga_initial_extra"].value:
                        roll_info += (" 仅在初始化时额外加入分段个体。每段连续刀位随机选用能覆盖全段的站位和角度，"
                                      "无法分段赋值时保留随机个体。")
                    else:
                        roll_info += " 基线采用全随机初始化。"
                    roll_info += " 交叉和变异后校核约束，不使用切削图或子代修复。"
                    if method == "compare_nsga2_baseline":
                        roll_info += " 两种方法共用构型数据。选择与回放使用 MDG 方案。"
                elif method == "nsga2":
                    roll_info += " NSGA-II 输出近似 Pareto 前沿，可切换方案回放。"
                elif method == "compare_nsga2":
                    roll_info += " 两种方法共用候选图。NSGA-II 输出近似前沿，方案选择与回放使用 MDG 结果。"
                if method not in NSGA_STANDALONE and self.mdg_graph_ui.value == MDG_GRAPH_MODES["compare"]:
                    roll_info += " 图结构对比会各运行 6 次稠密图和稀疏图。调参可先选稀疏图。"
            else:
                roll_info = (f"MDG · 预设站位 · 角度步长 {step:g}° · 弧长加权平均载荷刚度 / 工时。"
                             "换站计轴向抬落刀与导轨移动。")
                if self.fields["assignment_max_interruptions"].value == 0:
                    roll_info += " 当前每条直线整段加工；允许直线内换站请增大额外切分上限。"
            graph = (self.result or {}).get("diagnostics", {}).get("mdg")
            if graph and graph.get("graph_built", True):
                roll_info += (f" 本次 {graph['layers']} 个刀位层，{graph['candidate_nodes']} 个候选构型，"
                              f"{graph['candidate_cut_edges']} 条候选切削边。")
        elif self.coupled:
            roll_info = f"候选冗余角步长 {step:g}°。同一切削段保持站位，冗余角可沿刀路变化。"
            sequence = (self.result or {}).get("diagnostics", {}).get("sequence_search")
            if sequence:
                roll_info += (f" 已复核 {sequence['validated_intervals']} 个站位与区间组合，"
                              f"其中 {sequence['feasible_intervals']} 个通过切削验证。")
        elif search:
            roll_info += (f" 本次精查 {search['evaluated_modes']} / {search['full_grid_modes']} 个候选，"
                          f"预筛调用 IK {search['pilot_ik_calls']} 次。")
        self.roll_info.content = roll_info
        self.fields["assignment_max_interruptions"].visible = self.assigning and not paper
        can_split = not paper and (not self.assigning or self.fields["assignment_max_interruptions"].value > 0)
        self.fields["min_length_mm"].visible = self.fields["boundary_count"].visible = can_split
        self.segment_choice.visible = self.assigning
        if self.result is None:
            empty = "暂无已分配轨迹段" if paper else EMPTY_SEGMENT
            if tuple(self.segment_choice.options) != (empty,):
                self.segment_choice.options = (empty,)
                self.segment_choice.value = empty
        self.play.visible = self.assigning
        if not paths and self.result is None and not self.active:
            self.status.content = PAPER_NEEDS_PATH if paper else NEEDS_PATH
        elif paths and self._contour and self.assigning and not self._contour.line_count:
            self.status.content = NEEDS_LINES
        elif paths and self.status.content in (NEEDS_PATH, PAPER_NEEDS_PATH, NEEDS_LINES):
            self.status.content = "请选择轮廓并开始规划。"

    def sync_presentation(self):
        """Change only labels and visibility, preserving the live job and its witnesses."""
        compact = getattr(getattr(self.sim, "menu", None), "settings", {}).get("mode") == "compact"
        paper, method = self.paper, self.paper_method
        brief = compact and paper and not self._show_details
        self.details.visible = compact and paper
        self.details.label = "收起详情" if self._show_details else "显示详情"
        self.open_transfer.visible = compact and not brief
        self.solver_ui.visible = not brief
        self.nsga_folder.visible = method != "mdg" and not brief
        self.fields["nsga_initial_extra"].visible = method in NSGA_BASELINE and not brief
        self.fields["nsga_population"].label = "每代种群规模" if method in NSGA_BASELINE else "种群规模"
        self.fields["mdg_workers"].visible = paper and not brief
        self.station_info.visible = self.contour_info.visible = self.roll_info.visible = not brief
        self.fields["gamma_start_deg"].visible = self.fields["gamma_end_deg"].visible = self.roll_summary.visible = True
        self.posture_folder.visible = self.stiffness_folder.visible = not brief
        self.diagnostic_folder.visible = paper and not brief
        self.download_diagnostic.visible = self.diagnostic is not None
        self.fields["retract_mm"].visible = not brief
        self.path_summary.visible = brief
        if brief:
            path = self._paths.get(self.path_choice.value)
            count = len(path.get("points_m", ())) if path else 0
            kind = ("闭合" if path.get("closed") else "开放") if path else "未选择"
            cache = (self.result or {}).get("diagnostics", {}).get("mdg", {}).get("ik_cache")
            reuse = _reuse_summary(cache, compact=True)
            self.path_summary.content = (
                '<div class="skin-plan-summary">'
                f'<div><span>刀位点</span><strong>{count:,}</strong></div>'
                f'<div><span>候选站位</span><strong>{len(self._stations)}</strong></div>'
                f'<div><span>轨迹</span><strong>{kind}</strong></div></div>'
                + (f'<div style="margin:0 9px;font-size:12px;color:#486278">{reuse}</div>' if reuse else ""))

        self.paper_method_ui.label = "求解方法" if brief else "论文求解方法"
        self.mdg_graph_ui.label = "图结构" if brief else "跨站图结构"
        self.path_choice.label = "加工轨迹" if brief else ("加工轨迹（完整位姿）" if paper else "规划用闭合轮廓")
        self.fields["gamma_step_deg"].label = "冗余角步长 / °" if brief else "局部 Z 冗余角目标步长 / °"
        self.lead_folder.label = "加工参数" if brief else "进退刀与工时设置"
        self.fields["feed_mm_s"].label = ("进给速度 / mm/s" if brief else
                                         "切削进给速度 / mm/s" if paper else "切削与进退刀进给速度 / mm/s")
        self.fields["rail_speed_mm_s"].label = "导轨速度 / mm/s" if brief else "换站导轨速度 / mm/s"
        self.fields["mdg_switch_overhead_s"].label = "抬落刀时间 / s" if brief else "每次换站抬落刀总时间 t₀ / s"

        ready = bool(self.result and self.result["success"])
        self.stop.visible = not brief or self.active
        self.progress.visible = not brief or (self.active and not self._building_preview)
        self.status.visible = not brief or self.status.content not in (
            "请选择轮廓并开始规划。", "已取消多站位规划。", "输入已更改，请重新规划。", "轮廓、安装、参数或站位已更改，请重新规划。")
        self.preview.visible = self.playback_folder.visible = not brief or ready
        self.result_table.visible = not brief
        self.export.visible = not brief or self.result is not None
        self.pause.visible = self.end_play.visible = self.play_progress.visible = not brief or self.playback.active
        self.play_status.visible = not brief or self.playback.active or bool(self._play_error)
        self.play_speed.visible = not brief
        compare_graphs = method == "mdg" and self.mdg_graph_ui.value == MDG_GRAPH_MODES["compare"]
        if paper:
            self.preview.label = "显示轨迹分配结果"
            self.play.label = "回放所选段" if brief else "回放所选轨迹段（离散刀位）"
            if brief:
                self.start.label = "开始对比" if compare_graphs or method in NSGA_COMPARISONS else "开始求解"
                self.export.label = "导出报告"
                self.plan_choice.label = ("近似 Pareto 方案" if method in NSGA_STANDALONE else
                                          "MDG 方案" if method in NSGA_COMPARISONS else "Pareto 方案")
                return
            if method in NSGA_COMPARISONS:
                self.start.label = f"运行 {PAPER_METHODS[method]}"
                self.export.label = ("导出 MDG / NSGA-II 基线对比报告" if method == "compare_nsga2_baseline"
                                     else "导出 MDG / NSGA-II 对比报告")
            elif method in NSGA_STANDALONE:
                self.start.label = f"运行 {PAPER_METHODS[method]}"
                self.export.label = f"导出 {PAPER_METHODS[method]}报告"
            else:
                action = "图结构对比" if compare_graphs else "求解"
                self.start.label = f"运行论文 MDG {action}"
                self.export.label = "导出论文 MDG 报告"
            prefix = "NSGA-II 近似 " if method in NSGA_STANDALONE else "MDG " if method in NSGA_COMPARISONS else ""
            self.plan_choice.label = prefix + "Pareto 方案（轮廓法向刚度 / 预计工时）"
            return
        if self.mdg:
            self.start.label = "运行 MDG 图结构对比" if compare_graphs else "运行 MDG 求解"
        elif self.coupled:
            self.start.label = "求解站位、分配与冗余角序列"
        else:
            self.start.label = "分配直线站位" if self.assigning else "规划多站位加工"
        self.preview.label = "显示直线分配结果" if self.assigning else "显示切削、进退刀和转移路径"
        self.play.label = "回放所选切削段" if self.assigning else "开始多站位仿真"
        self.export.label = "导出直线分配报告" if self.assigning else "导出多站位规划报告"

    def _station_summary(self):
        if not self.continuous:
            info = "候选站位 · " + " / ".join(
                f"{html.escape(n)} ({r*1000:g} mm)" for n, r in self._stations)
            return info, bool(self._stations)
        limits = np.asarray(self.sim.config.get("rail_limits_m"), dtype=float)
        if limits.shape != (2,) or not np.isfinite(limits).all() or limits[0] >= limits[1]:
            return "请在场景中设置有效的导轨行程。", False
        cap = self.fields["continuous_station_count"].value
        info = (f"导轨行程 {limits[0]*1000:g} ～ {limits[1]*1000:g} mm · 最多 {cap:g} 个候选站位。"
                "每段切削期间导轨固定。")
        search = (self.result or {}).get("station_search", {})
        if search.get("mode") == "continuous":
            labels = " / ".join(f"{html.escape(name)} ({r*1000:.2f} mm)"
                                for name, r in zip(search["names"], search["positions_m"]))
            info += (f"\n\n本次候选站位 · {labels}\n\n"
                     "分配仅在入选站位上求解，并按路径采样检查加工约束。")
            if "evaluated_positions" in search:
                info += (f" 预筛试算 {search['evaluated_positions']} 个导轨位置"
                         f"（{search['pilot_points']} 个代表点，{search['pilot_ik_calls']} 次 IK）。")
        return info, True

    def _signature(self):
        sim = self.sim
        path = self._paths.get(self.path_choice.value)
        if path is None:
            return None
        cfg = sim.config
        # Workbench validates and replaces the path object when its definition
        # changes, even if the stable path ID and point count stay the same.
        fields = {k: cfg.get(k) for k in (
            "robot_urdf", "robot_base_rpy_deg", "robot_parameter_errors", "rail_installation",
            "rail_limits_m", "meshes", "workpiece_setup", WORKPIECE_CLEARANCE_KEY)}
        fields.update(model=id(sim.model), path=id(path), topology=id(self._contour_inputs[1]),
                      world=sim.path_manager.world(path).tolist(),
                      stations=() if self.continuous else self._stations, tcp=sim.model.tcp_spec,
                      tracker=np.asarray(sim.tracker).tolist(), settings=self._settings())
        if not self.paper:
            fields["optical_limits"] = {k: sim.detection.settings.get(k) for k in (
                "optical_windows_transmit", "start_margin_mm", "end_margin_mm")}
        for key, device in (("sts", sim.model.attachment), ("tracker_device", sim.model.tracker_device)):
            fields[key] = {k: v for k, v in device.spec.items()
                           if k not in ("initial_joint_deg", "appearance", "auto_aim")} if device else None
        return hashlib.sha256(json.dumps(fields, sort_keys=True, ensure_ascii=False).encode()).hexdigest()

    def _clear_layers(self):
        for handle in self._layer_handles:
            handle.remove()
        self._layer_handles.clear()

    def _invalidate(self, message, *, keep_diagnostic=False):
        if self.cancel_event is not None:
            self.cancel_event.set()
        self.playback.stop("待回放")
        self._complete_preview = None
        self._building_preview = False
        self._play_error = None
        self.job = self.result = self.run_metadata = self._preparing = None
        if not keep_diagnostic or self.diagnostic is None:
            self.signature = self.diagnostic = None
            self.diagnostic_summary.content = ""
        self._clear_layers()
        empty = "暂无已分配轨迹段" if self.paper else EMPTY_SEGMENT
        self.segment_choice.options = (empty,)
        self.segment_choice.value = empty
        self.plan_choice.visible = False
        self.plan_choice.options = (EMPTY_PLAN,)
        self.plan_choice.value = EMPTY_PLAN
        self.result_table.content = ""
        self.export.disabled = self.stop.disabled = True
        self.progress.value = 0.
        self.progress.animated = False
        self.status.content = message
        self._sync_playback()

    def _sync_playback(self):
        running = self.playback.active
        ready = bool(self.result and self.result["success"])
        self.plan_choice.disabled = running or self.active or not ready or len(self.plan_choice.options) < 2
        self.segment_choice.disabled = running or self.active or not ready
        self.full_play.disabled = self.play.disabled = running or self.active or not ready
        self.stop.label = "取消完整展示准备" if self._building_preview else "取消多站位规划"
        self.pause.disabled = self.end_play.disabled = not running
        self.pause.label = "继续多站位仿真" if self.playback.paused else "暂停多站位仿真"
        self.play_progress.value = 100. * self.playback.progress if ready else 0.
        self.play_status.content = self._play_error or (
            self.playback.status if ready else ("分配完成后可回放所选切削段。" if self.assigning else "完整规划成功后可播放。"))
        self.sync_presentation()

    def update(self, force=False):
        now = time.monotonic()
        if not force and now - self._last_refresh < .5:
            return
        self._last_refresh = now
        self._sync_inputs()
        if self.signature is not None:
            try:
                same = self._signature() == self.signature
            except (ValueError, TypeError, KeyError):
                same = False
            if not same:
                self._invalidate("轮廓、安装、参数或站位已更改，请重新规划。")
        draining = self.worker is not None and self.worker.is_alive()
        station_summary, stations_ready = self._station_summary()
        if station_summary != self.station_info.content:
            self.station_info.content = station_summary
        valid_path = bool(self._paths) if self.paper else (
            self._contour is not None and (not self.assigning or self._contour.line_count > 0))
        self.start.disabled = (self.active or draining or self.playback.active or not valid_path
                               or not stations_ready or self._roll_error is not None)
        self.cache_ik.disabled = self.check_diagnostic.disabled = self.active
        self.precompute.disabled = self.start.disabled or not self.cache_ik.value
        self.diagnose.disabled = self.start.disabled
        self._sync_playback()
        for handle in self._layer_handles:
            handle.visible = bool(self.preview.value and self.sim.skin_ui.value)

    def close(self):
        self._invalidate("多站位规划已关闭。")

    def _safety_snapshot(self, cfg):
        snapshot = capture_safety(self.sim)
        clearance = cfg.get(WORKPIECE_CLEARANCE_KEY, 0.)
        return replace(snapshot, workpiece_clearance_mm=clearance) if clearance else snapshot

    def _begin(self, preparation=None):
        self.update(force=True)
        if self._roll_error:
            raise ValueError(self._roll_error)
        if self.active or (self.worker is not None and self.worker.is_alive()):
            raise ValueError("上一轮规划仍在结束")
        if self.playback.active:
            raise ValueError("请先停止多站位仿真。")
        if preparation and not self.paper:
            raise ValueError("逆解预计算和约束分析仅适用于论文求解模式")
        cache_dir = PAPER_IK_CACHE if self.paper and self.cache_ik.value else None
        if preparation == "ik" and cache_dir is None:
            raise ValueError("预计算需要启用逆解缓存。")
        path = self._paths.get(self.path_choice.value)
        if path is None:
            raise ValueError(PAPER_NEEDS_PATH if self.paper else "需要一条以完整位姿定义的闭合蒙皮轮廓")
        if not self.paper and self._contour is None:
            raise ValueError(self.contour_info.content)
        if self.assigning and not self.paper and not self._contour.line_count:
            raise ValueError(NEEDS_LINES)
        if self.sim.model.tcp_spec is None:
            raise ValueError("请先定义刀尖 TCP")
        if not self._station_summary()[1]:
            raise ValueError("请设置有效的导轨行程。" if self.continuous else "请先设置候选站位。")
        settings = self._settings()
        world = self.sim.path_manager.world(path)
        frames = world_frames(path, world, allow_open=self.paper)
        cfg = live_config(self.sim)
        safety = None if preparation in ("ik", "screen") else self._safety_snapshot(cfg)
        if preparation:
            self._preparing = preparation
            self.status.content = "准备刀位与候选站位…"
            self.progress.value = 0.
        else:
            # update(force=True) above already discarded any stale report.
            self._invalidate("准备刀位与候选站位…" if self.assigning else "准备候选加工段与换站检查…",
                             keep_diagnostic=self.paper)
        self.sim.config["multistation_planning"] = self._settings(for_execution=False)
        self.signature = self._signature()
        if not preparation:
            self._set_run_metadata(settings, path, frames, world, cfg, cache_dir)
        self.job = uuid.uuid4().hex
        self.cancel_event = threading.Event()
        self.progress.animated = True
        self.start.disabled = True
        self.stop.disabled = False
        self.worker = threading.Thread(target=_job_worker, daemon=True, name="multi-station-planner",
                                       args=(cfg, frames, settings, safety, self._contour, self.cancel_event,
                                             self.sim.events, self.job, bool(path.get("closed")),
                                             cache_dir, preparation, self._posture_cache if cache_dir else None))
        self.worker.start()

    def _set_run_metadata(self, settings, path, frames, world, cfg, cache_dir):
        self.run_metadata = dict(planning_mode=settings["planning_mode"], solver_mode=settings["solver_mode"],
                                 station_mode=settings["station_mode"], path_id=path["id"],
                                 gamma_start_deg=settings["gamma_start_deg"], gamma_end_deg=settings["gamma_end_deg"],
                                 gamma_step_deg=settings["gamma_step_deg"],
                                 path_name=path["name"], points=len(frames), closed=bool(path.get("closed")),
                                 world_from_source=world.tolist(), initial_rail_m=cfg["initial_rail_m"],
                                 initial_arm_deg=cfg["initial_arm_deg"], tool_tcp=copy.deepcopy(cfg["tool_tcp"]))
        if "orientation_edit" in path:
            edit = path["orientation_edit"]
            self.run_metadata["orientation_edit"] = dict(mode=edit["mode"], rpy_deg=list(edit["rpy_deg"]))
        if self.coupled or self.mdg:
            self.run_metadata["coupled_quality"] = settings["coupled_quality"]
        if self.mdg:
            self.run_metadata["mdg_graph_mode"] = settings["mdg_graph_mode"]
        if self.paper:
            self.run_metadata["ik_cache_enabled"] = cache_dir is not None
            self.run_metadata["mdg_workers"] = settings["mdg_workers"]
            self.run_metadata["paper_method"] = settings["paper_method"]
            if settings["paper_method"] != "mdg":
                self.run_metadata.update({key: settings[key] for key in NSGA_FIELDS})
            if settings["paper_method"] in NSGA_BASELINE:
                self.run_metadata["nsga_initial_extra"] = settings["nsga_initial_extra"]
        if self.continuous:
            self.run_metadata.update(rail_limits_m=cfg["rail_limits_m"],
                                     continuous_station_count=settings["continuous_station_count"])
        else:
            self.run_metadata.update(stations_m=cfg["stations_m"], station_names=station_names(cfg))

    def _show_preparation(self, report):
        ctx = report["context"]
        ctx["path_name"] = self.path_choice.value
        if report["preparation"] != "ik":
            self.diagnostic = report
            self.diagnostic_summary.content = panel_summary(report)
        title = "逆解预计算完成" if report["preparation"] == "ik" else "约束诊断完成"
        reuse = _reuse_summary(ctx["ik_cache"], checked="verified" in ctx, compact=True)
        summary = (reuse if ctx["ik_cache"].get("postures_reused") else
                   f'逆解缓存命中 {ctx["ik_hits"]:,} · 新计算 {ctx["ik_calls"]:,}')
        self.status.content = (f'{title} · {ctx["elapsed_s"]:.2f} s\n\n'
                               f'逆解成功 {ctx["ik_success"]:,}/{ctx["total"]:,} · {summary}')
        if ctx["ik_cache"]["enabled"] and ctx["ik_calls"]:
            self.status.content += f' · 新写入 {ctx["ik_cache"]["saved"]:,}'
        if ctx["ik_cache"]["errors"]:
            self.status.content += "\n\n部分缓存读写失败。" if reuse else "\n\n部分逆解缓存读写失败，已直接计算。"

    def _line(self, name, points, color, width):
        coordinates = np.asarray(points, dtype=np.float32)
        if len(coordinates) >= 2:
            pairs = np.stack((coordinates[:-1], coordinates[1:]), axis=1)
            self._layer_handles.append(self.sim.server.scene.add_line_segments(
                f"/multistation/{name}", pairs, color, thickness=width, thickness_units="screen",
                visible=bool(self.preview.value and self.sim.skin_ui.value)))

    def _motion_lines(self, name, move):
        points = move["points_world"]
        samples = move.get("samples", [])
        if len(samples) != len(points) or not samples:
            self._line(name, points, TRAVERSE_COLOR, 2.)
            return
        start = 0
        for kind, records in groupby(samples, key=lambda sample: sample.get("phase")):
            end = start + sum(1 for _ in records)
            color = (TANGENT_COLOR if kind in ("lead_in", "lead_out") else
                     LIFT_COLOR if kind in ("retract", "approach") else TRAVERSE_COLOR)
            # Include the shared point so adjacent coloured polylines meet.
            self._line(f"{name}_{start}", points[max(0, start-1):end], color, 2.)
            start = end

    def _show_result(self, result):
        self._clear_layers()
        self._complete_preview = None
        self.result = result
        self.export.disabled = False
        self.status.content = str(result["message"])
        minimax = result.get("solver_mode") == "minimax"
        paper = result.get("solver_mode") == "mdg_paper"
        method = result.get("settings", {}).get("paper_method", "mdg") if paper else "mdg"
        stiffness_goal = paper or (result.get("solver_mode") in ("coupled", "mdg")
                          and result["settings"]["coupled_quality"] == "stiffness")
        plans = [] if minimax else result.get("pareto_plans") or []
        self.plan_choice.visible = bool(plans)
        if not paper:
            self.plan_choice.label = "Pareto 方案（平均刚度 / 估算工时）" if stiffness_goal else "Pareto 方案（变形 / 估算工时）"
        diagnostics = result.get("diagnostics", {})
        nsga = diagnostics.get("nsga2")
        performance = _mdg_performance(diagnostics.get("mdg", {}), nsga)
        baseline = nsga and nsga.get("variant") == "baseline"
        if not result["success"]:
            if baseline:
                self.status.content += "\n\n" + _baseline_feasibility(nsga)
            cases = result.get("diagnostics", {}).get("failure_examples", [])
            shown = set()
            examples = []
            for case in cases:
                metric = case.get("metric")
                if metric is None or metric in shown:
                    continue
                shown.add(metric)
                unit = {"min_joint_margin_deg": "°", "min_stiffness_n_mm": " N/mm"}.get(metric, "")
                examples.append(f'P{case["point_index"]+1} · {html.escape(str(case["station_name"]))} · '
                                f'{case["gamma_deg"]:g}° · {html.escape(case["reason"])} '
                                f'({case["actual"]:.4g}{unit} &lt; {case["threshold"]:.4g}{unit})')
            examples_html = ('<p><b>切削姿态筛选示例</b><br>' + '<br>'.join(examples) + '</p>') if examples else ""
            self.result_table.content = performance + examples_html
            return
        assignment = result.get("planning_mode") == "line_assignment"
        choices = []
        precision = 6 if minimax or plans else 4
        if plans:
            if paper:
                qualities = [f'{len(p["paper"]["selected_station_indices"])} 站 · {p["mean_stiffness_n_mm"]:.2f} N/mm'
                             for p in plans]
            elif stiffness_goal:
                qualities = [f'{p["mean_stiffness_n_mm"]:.2f} N/mm' for p in plans]
            else:
                qualities = [f'{p["worst_error_mm"]:.{precision}f} mm' for p in plans]
            labels = tuple(f'{i}. {quality} / {p["timing"]["total_s"]:.2f} s'
                           for i, (quality, p) in enumerate(zip(qualities, plans), 1))
            self.plan_choice.options = labels
            self.plan_choice.value = labels[result["selected_plan"]]
            order = "平均载荷刚度从大到小" if stiffness_goal else "预测变形从小到大"
            if paper:
                order = "轮廓法向刚度从大到小"
            self.status.content = f"已找到 {len(plans)} 个非支配方案，按{order}排列。"
            if method in NSGA_STANDALONE:
                self.status.content = f"NSGA-II 近似前沿包含 {len(plans)} 个方案，按{order}排列。"
            elif method in NSGA_COMPARISONS:
                self.status.content = f"MDG 前沿包含 {len(plans)} 个方案，按{order}排列。选择与回放使用 MDG 方案。"
                if baseline:
                    self.status.content += f' 基线找到 {len(nsga["front"])} 个非支配方案。'
        elif minimax:
            self.status.content = "已按最小最大变形得到一个方案。"
        if paper:
            self.status.content += " 完整展示将加密检查切削、进退刀及换站运动中的碰撞，跳过光路遮挡检测。"
        elif assignment:
            self.status.content += " 换站可行性待验证。完整展示会检查本方案的进退刀和段间转移。"
        elif "entry" in result:
            self.status.content += " 回放从首段进刀前已就位并锁光的抬刀位置开始。"
        rows = []
        for number, segment in enumerate(result["segments"], 1):
            color = PALETTE[int(segment["station_index"]) % len(PALETTE)]
            self._line(f"cut_{number}", segment["points_world"], color, 4.)
            station = str(segment["station_name"])
            if result.get("station_search", {}).get("mode") == "continuous":
                station += f'（导轨 {segment["rail_m"]*1000:.2f} mm）'
            kind = CURVE_NAMES.get(segment.get("kind"), "切削")
            swatch = "#" + "".join(f"{v:02x}" for v in color)
            end = segment["end_index"]
            end_label = "P1（闭合）" if end >= self.run_metadata["points"] else f"P{1+end}"
            interval = f'P{1+segment["start_index"]} → {end_label}'
            title = f"直线 {segment['line_number']}" if assignment else f"{kind}段 {number}"
            if paper:
                title = "轨迹段"
            if assignment:
                choices.append(f"{number}. {title} · {interval} · {station}")
            metrics = segment.get("posture_minima")
            quality = ""
            if metrics:
                margin = metrics["joint_margin_deg"]
                joint_text = f"{margin:.1f}°" if margin is not None else "无限位"
                stiffness = metrics["stiffness_n_mm"]
                stiffness_text = f"{stiffness:.0f} N/mm" if stiffness is not None else "∞"
                quality = (f'<br>本段最低值 · 关节余量 {joint_text} · 奇异值比 '
                           f'{metrics["position_isotropy"]:.3f} · 刚度 {stiffness_text}')
            roll, roll_details = _segment_roll(segment)
            if paper:
                quality = f' · 轮廓法向刚度 {segment["mean_stiffness_n_mm"]:.2f} N/mm' + quality
            elif stiffness_goal:
                quality = f' · 平均载荷刚度 {segment["mean_stiffness_n_mm"]:.2f} N/mm' + quality
            error = "" if paper else f' · 最大 {segment["error_mm"]:.{precision}f} mm'
            rows.append(f'<p><span style="color:{swatch}">●</span> {title} · {html.escape(station)} · '
                        f'{roll}<br>{interval} · {segment["length_mm"]:.1f} mm{error}{quality}</p>{roll_details}')
        if assignment:
            self.segment_choice.options = tuple(choices)
            self.segment_choice.value = choices[0]
        if paper:
            self.result_table.content = _paper_summary(result) + performance + _switch_rows(result) + "".join(rows)
            return
        frontier_unit = "N/mm" if stiffness_goal else "mm"
        frontier_precision = 2 if stiffness_goal else precision
        frontier = " / ".join(f"{k} 次：{'未找到' if value is None else f'{value:.{frontier_precision}f} {frontier_unit}'}"
                              for k, value in enumerate(result["frontier"]))
        heading = f'<p><b>最坏预测横向变形 {result["worst_error_mm"]:.{precision}f} mm</b><br>'
        if stiffness_goal:
            heading = (f'<p><b>弧长加权平均载荷刚度 {result["mean_stiffness_n_mm"]:.2f} N/mm</b><br>'
                       f'最坏预测横向变形 {result["worst_error_mm"]:.{precision}f} mm<br>')
        if minimax:
            heading += f'本方案预计用时 {result["timing"]["total_s"]:.2f} s（参考）<br>'
        if plans:
            timing = result["timing"]
            scope = "直线工序" if assignment else "整圈工序"
            heading += (f'<b>{scope}估算总工时 {timing["total_s"]:.2f} s</b><br>'
                        f'切削 {timing["cutting_s"]:.2f} s（{timing["cutting_mm"]:.1f} mm）<br>'
                        f'进退刀 {timing["lead_s"]:.2f} s（{timing["lead_mm"]:.1f} mm，含轴向抬落刀）<br>'
                        f'站位切换 {timing["rail_s"]:.2f} s（导轨累计 {timing["rail_mm"]:.1f} mm）<br>'
                        '导轨用时按相邻切削段的站位计算，首站就位和末站返回均不计入。<br>')
        if assignment:
            curve_label = "平均载荷刚度" if stiffness_goal else "最坏变形"
            if result.get("solver_mode") == "mdg":
                graph = result["diagnostics"]["mdg"]
                summary = (f"<p>MDG · 可换站层 {graph['switch_layers']} 个 · "
                           f"加密验证通过 {graph['verified_cut_edges']} 条切削边，淘汰 {graph['rejected_cut_edges']} 条。"
                           "前沿按已验证切削边计算。</p>")
                summary += ("<p>直线内部可换站层的候选连接总数<br>"
                            f"稠密图逐构型配对 {graph['dense_switch_edges']} 条 · "
                            f"稀疏图按站位聚合 {graph['sparse_switch_edges']} 条</p>")
                summary += _switch_rows(result)
            else:
                summary = f'<p>额外切分上限与{curve_label}<br>{frontier}</p>'
            self.result_table.content = (
                performance + heading + f'{result["line_count"]} 条直线 · 已分配 {result["assigned_length_mm"]:.1f} mm'
                + f' · 额外切分 {result["extra_interruptions"]} 次</p>' + "".join(rows)
                + summary)
            return
        for name in ("entry", "exit"):
            if name in result:
                self._motion_lines(name, result[name])
        for number, transfer in enumerate(result.get("transfers", []), 1):
            self._motion_lines(f"transfer_{number}", transfer)
        fixed = result.get("mandatory_transfers", 0)
        extra = result.get("extra_interruptions", len(rows)-1-fixed)
        segments = result["segments"]
        rail_moves = sum(before["station_index"] != after["station_index"]
                         for before, after in zip(segments, segments[1:]))
        self.result_table.content = (
            heading + f'{len(rows)} 个切削段 · 工序间转移 {fixed} 次 · 额外中断 {extra} 次 · 换站 {rail_moves} 次</p>'
            + "".join(rows) + f'<p>直线内额外中断上限与最坏变形<br>{frontier}</p>'
            + ("<p>青色为切向进退刀，紫色为轴向抬落刀，黄色为空移。</p>"
               if "entry" in result else ""))

    def _play_complete(self):
        if self.active or self.playback.active:
            raise ValueError("请先结束当前规划或回放")
        if self.result is None or not self.result["success"]:
            raise ValueError("请先完成多站位规划")
        if self.result.get("planning_mode") != "line_assignment":
            self.playback.start(self.result)
            return
        if self._complete_preview is not None:
            self.playback.start(self._complete_preview)
            return
        if self.worker is not None and self.worker.is_alive():
            raise ValueError("上一轮计算仍在结束")
        cfg = live_config(self.sim)
        search = self.result.get("station_search", {})
        if search.get("mode") == "continuous":
            cfg.update(stations_m=list(search["positions_m"]), station_names=list(search["names"]))
        safety = self._safety_snapshot(cfg)
        self._building_preview = True
        self._play_error = "正在验证所选方案的进退刀与段间转移…"
        self.job = uuid.uuid4().hex
        self.cancel_event = threading.Event()
        self.stop.disabled = False
        self.worker = threading.Thread(target=_preview_worker, daemon=True, name="multi-preview",
            args=(cfg, self.result["segments"], self.result.get("settings") or self._settings(), safety,
                  self.cancel_event, self.sim.events, self.job))
        self.worker.start()

    def dispatch(self, action, value=None):
        op = action.removeprefix("multi:")
        if op == "details":
            self._show_details = not self._show_details
            self.sync_presentation()
            return
        if op in ("preview_progress", "preview_ready", "preview_failed"):
            if not self._building_preview or value[0] != self.job:
                return
            self.update(force=True)
            if value[0] != self.job:
                return
            if op == "preview_progress":
                self._play_error = str(value[1])
            else:
                self._building_preview = False
                self.job = None
                self.stop.disabled = True
                if op == "preview_failed":
                    self._play_error = "完整展示未就绪：" + value[1]
                else:
                    self._play_error = None
                    preview = self._complete_preview = value[1]
                    for key in ("entry", "exit"):
                        self._motion_lines(key, preview[key])
                    for i, move in enumerate(preview["transfers"], 1):
                        self._motion_lines(f"transfer_{i}", move)
                    self.status.content = ("切削、进退刀和段间转移已通过碰撞采样检查，未检查光路遮挡。" if self.paper else
                                           "所选直线方案的进退刀和段间转移已通过采样验证。")
                    try:
                        self.playback.start(preview)
                    except (ValueError, RuntimeError) as exc:
                        self._play_error = str(exc)
        elif op in ("progress", "done", "error"):
            if not self.active or value[0] != self.job:
                return
            if op == "progress":
                self.progress.value = float(np.clip(value[1], 0., 1.)) * 100.
                self.status.content = value[2]
                return
            self.update(force=True)
            if value[0] != self.job:
                return
            self.job = None
            self.stop.disabled = True
            self.progress.animated = False
            preparing, self._preparing = self._preparing, None
            if op == "done":
                self.progress.value = 100.
                if preparing:
                    self._show_preparation(value[1])
                else:
                    self._show_result(value[1])
            elif preparing:
                self.status.content = "多站位规划未完成：" + value[1]
            else:
                self._invalidate("多站位规划未完成：" + value[1], keep_diagnostic=self.paper)
        elif op in ("start", "ik", "diagnose"):
            try:
                preparation = None if op == "start" else op
                if op == "diagnose" and not self.check_diagnostic.value:
                    preparation = "screen"
                self._begin(preparation)
            except (ValueError, RuntimeError, OSError) as exc:
                self.status.content = "无法开始多站位规划：" + str(exc)
        elif op == "diagnostic_export":
            self.update(force=True)
            if self.diagnostic and value is not None:
                language = getattr(getattr(self.sim, "menu", None), "settings", {}).get("language", "zh")
                value.send_file_download("posture_diagnostics.html",
                                         build_report(self.diagnostic, language).encode("utf-8"),
                                         save_immediately=True)
        elif op == "cancel":
            if self._preparing:
                self.cancel_event.set()
                self._preparing = self.job = None
                self.progress.animated = False
                self.stop.disabled = True
                self.status.content = "已取消多站位规划。"
            elif self._building_preview:
                self.cancel_event.set()
                self._building_preview = False
                self.job = None
                self.stop.disabled = True
                self._play_error = "已取消完整展示准备。"
            else:
                self._invalidate("已取消多站位规划。", keep_diagnostic=self.paper)
        elif op == "plan":
            self.update(force=True)
            if self.result and self.result.get("pareto_plans"):
                choices = self.plan_choice.options
                selected = self.result["selected_plan"]
                label = self.plan_choice.value if value is None else value
                if label in choices and not self.playback.active and not self.active:
                    index = choices.index(label)
                    if index != selected:
                        select_pareto_plan(self.result, index)
                        self.playback.stop("待回放")
                        self._play_error = None
                        self._show_result(self.result)
                else:
                    self.plan_choice.value = choices[selected]
        elif op in ("full_play", "play", "pause", "end_play", "speed"):
            self.update(force=True)
            try:
                self._play_error = None
                if op == "full_play":
                    self._play_complete()
                elif op == "play":
                    if self.result is None or not self.result["success"]:
                        raise ValueError("请先完成轨迹站位分配。" if self.assigning else "请先完成整条轮廓的多站位规划。")
                    if self.result.get("planning_mode") == "line_assignment":
                        index = self.segment_choice.options.index(self.segment_choice.value)
                        self.playback.start_segment(self.result, index)
                    else:
                        self.playback.start(self.result)
                elif op == "pause" and self.playback.active:
                    if self.playback.paused:
                        self.playback.resume()
                    else:
                        self.playback.pause()
                elif op == "end_play":
                    self.playback.stop()
                elif op == "speed":
                    self.playback.speed = float(value)
            except (ValueError, RuntimeError) as exc:
                self._play_error = str(exc)
        elif op == "path":
            # A newer selection may already have reached the handle before this event.
            selected = self.path_choice.value
            if value is not None and value != selected:
                return
            self.update(force=True)
            path = self._paths.get(selected)
            if path is not None:
                self._show_toolpath(path)
            return
        elif op == "settings":
            previous_solver = self.solver_ui.value
            switch_scope = not self.assigning and (self.coupled or previous_solver == SOLVER_MODES["mdg"])
            self._sync_solver_choices()
            try:
                self.sim.config["multistation_planning"] = self._settings(for_execution=False)
            except ValueError as exc:
                self._sync_roll_summary(self._paths.get(self.path_choice.value))
                self._invalidate("输入已更改，请重新规划。" if self._roll_error else str(exc))
                self.update(force=True)
                return
            if self.signature is not None and self._signature() != self.signature:
                self._invalidate("输入已更改，请重新规划。")
            if switch_scope:
                scope_name = "MDG 求解" if previous_solver == SOLVER_MODES["mdg"] else "耦合求解"
                self.status.content = f"{scope_name}适用于直线站位分配，完整工序已选择双目标动态规划。"
        elif op == "export":
            self.update(force=True)
            if self.result is not None and value is not None:
                if self.result.get("planning_mode") == "line_assignment":
                    filename, schema = "line_station_assignment.json", "line_station_assignment_v1"
                    if "pareto_plans" in self.result:
                        schema = "line_station_assignment_v2"
                    if "solver_mode" in self.result:
                        schema = "line_station_assignment_v3"
                    if self.result.get("station_search", {}).get("mode") == "continuous":
                        schema = "line_station_assignment_v4"
                    if self.result.get("solver_mode") == "coupled":
                        filename, schema = "coupled_station_assignment.json", "line_station_assignment_v5"
                    if self.result.get("solver_mode") == "mdg_paper":
                        mode = self.result["settings"]["mdg_graph_mode"]
                        method = self.result["settings"].get("paper_method", "mdg")
                        filename, schema = f"mdg_paper_{mode}.json", "mdg_paper_v1"
                        if method == "nsga2_baseline":
                            filename = "nsga2_baseline_paper.json"
                        elif method == "compare_nsga2_baseline":
                            filename = f"mdg_paper_{mode}_vs_nsga2_baseline.json"
                        elif method == "nsga2":
                            filename = "nsga2_paper.json"
                        elif method == "compare_nsga2":
                            filename = f"mdg_paper_{mode}_vs_nsga2.json"
                    if self.result.get("solver_mode") == "mdg":
                        filename, schema = "mdg_station_assignment.json", "mdg_station_assignment_v1"
                        mode = self.result.get("settings", {}).get("mdg_graph_mode", "sparse")
                        if mode == "compare":
                            filename = "mdg_graph_comparison.json"
                        elif mode == "dense":
                            filename = "mdg_station_assignment_dense.json"
                else:
                    filename = "multistation_plan.json"
                    schema = "multistation_plan_v2" if "entry" in self.result else "multistation_plan_v1"
                    if "pareto_plans" in self.result:
                        schema = "multistation_plan_v3"
                    if "solver_mode" in self.result:
                        schema = "multistation_plan_v4"
                    if self.result.get("station_search", {}).get("mode") == "continuous":
                        schema = "multistation_plan_v5"
                report = dict(schema=schema, inputs=self.run_metadata, result=self.result)
                value.send_file_download(filename,
                                         json.dumps(report, ensure_ascii=False, indent=2,
                                                    allow_nan=False).encode("utf-8"))
        self.update(force=True)
