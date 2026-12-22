"""Batch MDG experiments on a snapshot of the current workcell."""
from __future__ import annotations

from datetime import datetime, timezone
from hashlib import sha256
from html import escape
import json
from threading import Event, Thread
from time import monotonic
from uuid import uuid4

from .mdp_experiments import (PAPER_SWEEP_PARAMETERS, SWEEP_PARAMETERS, export_csv, prepare_cases,
                              roll_fields, run_experiments)
from .mdp_plot import pareto_svg
from .menu_layout import menu_folder
from .multistation_contour import classify_contour
from .multistation_engine import MDG_GRAPH_MODES, validate_settings
from .multistation_ui import EMPTY, NEEDS_LINES, NEEDS_PATH, live_config, paper_worker_summary, world_frames
from .stations import station_names


STATUS = {"success": "可行", "infeasible": "无可行解", "error": "求解出错", "cancelled": "已取消"}
MODES = {"直线 MDG": "mdg", "论文 MDG（完整刀位序列）": "mdg_paper"}


def _run_batch(config, frames, options, events, job):
    """Only queue messages from this thread. All Viser handles belong to the panel."""
    last_update = 0.

    def progress(fraction, message):
        nonlocal last_update
        now = monotonic()
        if now - last_update >= .2:
            events.put(("mdptest:progress", (job, fraction, message)))
            last_update = now

    def case_finished(run):
        events.put(("mdptest:case", (job, run)))

    try:
        report = run_experiments(config, frames, **options, progress=progress, on_case=case_finished)
        events.put(("mdptest:done", (job, report)))
    except Exception as exc:
        events.put(("mdptest:error", (job, str(exc))))


def _roll_caption(settings, *, show_count=True):
    fields = roll_fields(settings)
    start, end = fields["gamma_start_deg"], fields["gamma_end_deg"]
    label = f"固定冗余角 {start:g}°" if start == end else f"冗余角范围 {start:g}° → {end:g}°"
    if show_count and "gamma_sample_count" in fields:
        label += f' · 角度数 {fields["gamma_sample_count"]}'
    return label


def _case_table(report):
    """Show setup, wall time and objective points even in a narrow software sidebar."""
    rows = []
    paper = report.get("solver_mode") == "mdg_paper"
    stiffness = "轮廓法向刚度" if paper else "平均载荷刚度"
    for run in report["runs"]:
        points = run["front"]
        summary = (f'{escape(run["label"])} · {STATUS[run["status"]]} · {len(points)} 解'
                   f' · 求解 {run["elapsed_s"]:.3f} s')
        stats = run["diagnostics"].get("mdg", {})
        metrics = [_roll_caption(run["settings"])]
        if paper and (workers := paper_worker_summary(stats)):
            metrics.append(workers)
        if "candidate_nodes" in stats:
            metrics.append(f'{stats["candidate_nodes"]} 个构型')
        check_label = "构型检测" if paper else "复核"
        if paper and stats.get("worker_count", 1) > 1:
            check_label += "（折算）"
        for key, label in (("graph_build_s", "构图"), ("dp_s", "动态规划"), ("verification_s", check_label)):
            if key in stats:
                metrics.append(f'{label} {stats[key]:.4f} s')
        if paired := stats.get("comparison"):
            metrics.append(f'动态规划中位数：稠密 {1000*paired["dense_dp_s"]:.3f} ms / '
                           f'稀疏 {1000*paired["sparse_dp_s"]:.3f} ms')
        table = ""
        if points:
            head = f'<th>工时 (s)</th><th>{stiffness} (N/mm)</th><th>站数</th>'
            if paper:
                head += '<th>换站次数</th>'
            entries = []
            for point in points:
                cells = (f'<td>{point["time_s"]:.3f}</td><td>{point["mean_stiffness_n_mm"]:.3f}</td>'
                         f'<td>{point["used_station_count"]}</td>')
                if paper:
                    cells += f'<td>{point["paper"]["switch_count"]}</td>'
                entries.append(f'<tr>{cells}</tr>')
            table = (f'<div style="overflow-x:auto"><table><thead><tr>{head}</tr></thead>'
                     f'<tbody>{"".join(entries)}</tbody></table></div>')
        rows.append(f'<details><summary>{summary}</summary><p>{" · ".join(metrics)}</p>{table}'
                    f'<p>{escape(str(run.get("message", "")))}</p></details>')
    return "".join(rows)


class MDPExperimentPanel:
    def __init__(self, sim):
        self.sim = sim
        self.paths = {}
        self.report = self.job = self.worker = self.cancel_event = None
        self._contour_key = self._preview_key = self._contour = None
        self._contour_hint = ""
        self._last_refresh = 0.
        gui = sim.server.gui
        with menu_folder(sim, "MDP 测试", expand_by_default=True):
            self.mode_ui = sim.watch(gui.add_dropdown("测试方法", list(MODES)), "mdptest:inputs")
            self.path = sim.watch(gui.add_dropdown("测试轨迹", [EMPTY]), "mdptest:inputs")
            self.parameter = sim.watch(gui.add_dropdown("扫描参数", list(SWEEP_PARAMETERS.values()),
                initial_value=SWEEP_PARAMETERS["gamma_step_deg"]), "mdptest:inputs")
            self.values = sim.watch(gui.add_text("参数值（逗号分隔，留空沿用当前值）", ""), "mdptest:inputs")
            self.station_counts = sim.watch(gui.add_text("实际使用站位数 K（留空不限）", ""), "mdptest:inputs")
            self.preview = gui.add_markdown("")
            with gui.add_folder("当前 MDG 基准设置", expand_by_default=False):
                self.baseline = gui.add_markdown("")
            self.start = sim.button("开始 MDP 批量测试", "mdptest:start")
            self.cancel = sim.button("取消测试", "mdptest:cancel", disabled=True)
            self.progress = gui.add_progress_bar(0.)
            self.status = gui.add_markdown("")
            self.input_notice = gui.add_markdown("")
            self.chart = gui.add_html("")
            self.enlarge = sim.button("放大 Pareto 图", "mdptest:enlarge", disabled=True)
            self.table = gui.add_html("")
            self.downloads = {fmt: sim.button(label, "mdptest:" + fmt, disabled=True)
                              for fmt, label in (("svg", "导出 Pareto 图 (SVG)"), ("csv", "导出对比数据 (CSV)"),
                                                 ("json", "导出实验报告 (JSON)"))}
        self.update(force=True)

    def on_path_edited(self, identifier):
        # Experiments own a frozen copy of their input. Keep runs available
        # for export, but separate them from the newly edited geometry.
        if self.report and self.report["metadata"]["path_id"] == identifier:
            self.input_notice.content = "本批实验使用修改前的轨迹姿态。请重新启动测试以使用新姿态。"
        if self.job is None:
            self._refresh_path()
            self.path.value = next((k for k, p in self.paths.items() if p["id"] == identifier), self.path.value)
            self.update(force=True)

    def _baseline(self):
        settings = self.sim.multistation._settings(for_execution=False)
        return validate_settings({**settings, "solver_mode": MODES[self.mode_ui.value], "planning_mode": "line_assignment",
                                  "paper_method": "mdg", "mdg_exact_station_count": 0})

    @property
    def paper(self):
        return MODES[self.mode_ui.value] == "mdg_paper"

    def _parameter_key(self):
        parameters = PAPER_SWEEP_PARAMETERS if self.paper else SWEEP_PARAMETERS
        choices = tuple(parameters.values())
        if tuple(self.parameter.options) != choices:
            previous = self.parameter.value
            self.station_counts.label = f"实际使用站位数 {'P' if self.paper else 'K'}（留空不限）"
            self.parameter.options = choices
            if previous in choices:
                self.parameter.value = previous
            else:
                self.parameter.value = choices[0]
                self.values.value = ""
        return next(key for key, label in parameters.items() if label == self.parameter.value)

    def _refresh_path(self):
        self.paths = {f"{p['name']} · {p['id']}": p for p in self.sim.geometry.state["paths"]
                      if (self.paper or p.get("closed")) and p.get("target") == "skin" and p.get("definition") == "pose"}
        empty = "暂无完整位姿蒙皮轨迹" if self.paper else EMPTY
        choices = tuple(self.paths) or (empty,)
        if tuple(self.path.options) != choices:
            selected = self.path.value
            self.path.options = choices
            self.path.value = selected if selected in self.paths else choices[0]
        self.path.disabled = not self.paths
        path = self.paths.get(self.path.value)
        if self.paper:
            self._contour_key = self._contour = None
            self._contour_hint = "" if path is not None else "请保存一条以完整位姿定义的蒙皮轨迹，可开放或闭合。"
            return
        topology = getattr(self.sim.geometry, "topologies", {}).get("skin")
        if (self._contour_key is None or path is not self._contour_key[0]
                or topology is not self._contour_key[1]):
            self._contour_key = (path, topology)
            self._contour = None
            self._contour_hint = NEEDS_PATH
            if path is not None:
                try:
                    self._contour = classify_contour(path, topology)
                    self._contour_hint = "" if self._contour.line_count else NEEDS_LINES
                except (ValueError, TypeError, KeyError, IndexError) as exc:
                    self._contour_hint = f"无法识别轮廓的直线区间：{exc}"

    def update(self, force=False):
        now = monotonic()
        if self.job is not None or (not force and now - self._last_refresh < .7):
            return
        self._last_refresh = now
        self._refresh_path()
        config = self.sim.config
        key = self._parameter_key()
        signature = None
        try:
            settings = self._baseline()
            stations = tuple(zip(station_names(config), config["stations_m"]))
            signature = (self._contour_hint, settings, stations, key, self.values.value, self.station_counts.value,
                         self.sim.model.tcp_spec is not None)
            if not force and signature == self._preview_key:
                return
            positions = "、".join(f"{escape(name)} ({r * 1000:g} mm)" for name, r in stations)
            count_symbol = "P" if self.paper else "K"
            if self.paper:
                speeds = " / ".join(f'{speed:g}' for speed in settings["mdg_joint_speeds_deg_s"])
                workers = settings["mdg_workers"]
                worker_label = "自动" if workers == 0 else "1（串行）" if workers == 1 else str(workers)
                detail = (f'全刀位 · 轮廓法向刚度 · 换站抬落刀 {settings["mdg_switch_overhead_s"]:g} s。'
                          f'\n\nJ1–J6 速度上限 (°/s) {speeds}。'
                          f'\n\n构图进程数 {worker_label} · 逐构型检查碰撞，跳过光路遮挡检测。')
            else:
                detail = (f'采样 {settings["sample_mm"]:g} mm · '
                          f'直线额外切分上限 {settings["assignment_max_interruptions"]}。')
            self.baseline.content = (
                f'读取「多站位加工规划」当前参数，启动时固定本次实验输入。\n\n'
                f'候选站位 {len(stations)} 个：{positions or "无"}。{count_symbol} 按切削实际使用的不同站位计数。\n\n'
                f'{_roll_caption(settings)}\n\n'
                f'{MDG_GRAPH_MODES[settings["mdg_graph_mode"]]} · 冗余角步长 {settings["gamma_step_deg"]:g}°'
                f' · {detail}'
                f'\n\n进给 {settings["feed_mm_s"]:g} mm/s · 导轨 {settings["rail_speed_mm_s"]:g} mm/s。')
            if self._contour_hint:
                raise ValueError(self._contour_hint)
            if not stations:
                raise ValueError("请先在导轨上设置候选站位。")
            if self.sim.model.tcp_spec is None:
                raise ValueError("请先定义刀尖 TCP。")
            cases = prepare_cases(config, settings, key, self.values.value, self.station_counts.value)
            if key == "mdg_graph_mode":
                value_hint = f'当前为 {settings[key]}，可填 sparse、dense、compare'
            elif key == "mdg_workers":
                value_hint = f'当前值 {settings[key]}，0 自动，1 串行，2–16 并行'
            elif key == "candidate_station_count":
                value_hint = f'当前值 {len(stations)}，从已有站位表按序号均匀取样'
            else:
                value_hint = f'当前值 {settings[key]:g}'
            # A step sweep has different sample counts per run. Show those with the results.
            angles = _roll_caption(settings, show_count=key != "gamma_step_deg" or not self.values.value.strip())
            self.preview.content = (f'{self.parameter.value} · {value_hint}。\n\n{angles}\n\n'
                                    f'候选站位 {len(stations)} 个 · 预计 {len(cases)} 组实验。'
                                    f' {count_symbol} 可填 0,1,2 等，0 表示使用站位数不限。')
            self.start.disabled = False
        except (ValueError, TypeError, KeyError) as exc:
            self.preview.content = str(exc)
            self.start.disabled = True
        self._preview_key = signature

    def _begin(self):
        if self.job is not None:
            return
        self.update(force=True)
        if self.start.disabled:
            self.status.content = self.preview.content
            return
        sim = self.sim
        path = self.paths[self.path.value]
        world = sim.path_manager.world(path)
        frames = world_frames(path, world, allow_open=self.paper)
        cfg = live_config(sim)
        settings = self._baseline()
        key = self._parameter_key()
        cases = prepare_cases(cfg, settings, key, self.values.value, self.station_counts.value)
        safety = sim.multistation._safety_snapshot(cfg)
        metadata = dict(started_utc=datetime.now(timezone.utc).isoformat(), path_id=path["id"], path_name=path["name"],
                        points=len(frames), world_from_source=world.tolist(),
                        world_frames_sha256=sha256(frames.astype("<f8", copy=False).tobytes()).hexdigest(),
                        initial_rail_m=cfg["initial_rail_m"], initial_arm_deg=cfg["initial_arm_deg"],
                        tool_tcp=cfg["tool_tcp"], scene_file=str(getattr(sim, "config_path", "")),
                        initial_settings=settings, sweep_parameter=key,
                        requested_cases=[{k: case[k] for k in ("index", "value", "exact_station_count")}
                                         for case in cases])
        if "orientation_edit" in path:
            edit = path["orientation_edit"]
            metadata["orientation_edit"] = dict(mode=edit["mode"], rpy_deg=list(edit["rpy_deg"]))
        closed = bool(path.get("closed"))
        self.report = dict(schema="mdp_experiments_v1", runs=[], cancelled=False, total_cases=len(cases),
                           metadata=metadata, solver_mode=settings["solver_mode"], closed=closed)
        self.input_notice.content = ""
        self.job, self.cancel_event = uuid4().hex, Event()
        options = dict(settings=settings, closed=closed, seams=self._contour, safety_factory=safety, sweep_parameter=key,
                       sweep_values=self.values.value, station_counts=self.station_counts.value,
                       cancel_event=self.cancel_event)
        self._enable_inputs(False)
        self.progress.value, self.progress.animated = 0., True
        self.status.content = f'正在测试 {escape(path["name"])} · 共 {len(cases)} 组。'
        self._show_results()
        self.worker = Thread(target=_run_batch, daemon=True, name="mdp-experiment",
                             args=(cfg, frames, options, sim.events, self.job))
        self.worker.start()

    def _enable_inputs(self, enabled):
        for handle in (self.mode_ui, self.path, self.parameter, self.values, self.station_counts, self.start):
            handle.disabled = not enabled
        self.cancel.disabled = enabled

    def _show_results(self):
        runs = self.report["runs"]
        has_points = any(run["front"] for run in runs)
        svg = pareto_svg(self.report) if has_points else ""
        self.chart.content = svg.replace("<svg ", '<svg style="display:block;width:100%;height:auto" ', 1)
        self.enlarge.disabled = not has_points
        self.table.content = _case_table(self.report)
        for fmt, button in self.downloads.items():
            button.disabled = not (has_points if fmt == "svg" else runs)

    def _export(self, fmt, client):
        if client is None or not self.report or self.downloads[fmt].disabled:
            return
        if fmt == "svg":
            data = pareto_svg(self.report).encode("utf-8")
        elif fmt == "csv":
            data = export_csv(self.report)
        else:
            data = json.dumps(self.report, ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8")
        started = datetime.fromisoformat(self.report["metadata"]["started_utc"])
        client.send_file_download(f"MDP_{started:%Y%m%d_%H%M%S_%f}Z.{fmt}", data)

    def _finish(self):
        self.job = self.cancel_event = None
        self._enable_inputs(True)
        self.progress.animated = False
        self._show_results()
        self.update(force=True)

    def dispatch(self, action, value=None):
        op = action.removeprefix("mdptest:")
        if op in ("progress", "case", "error", "done") and (self.job is None or value[0] != self.job):
            return
        if op == "inputs":
            self.update(force=True)
        elif op == "start":
            try:
                self._begin()
            except Exception as exc:
                if self.job is not None:
                    self._finish()
                self.status.content = f"无法启动测试：{exc}"
        elif op == "cancel" and self.cancel_event is not None:
            self.cancel_event.set()
            self.cancel.disabled = True
            self.status.content = "正在取消，已完成的实验组可导出。"
        elif op == "progress" and not self.cancel_event.is_set():
            self.progress.value = 100 * max(0., min(1., float(value[1])))
            self.status.content = escape(str(value[2]))
        elif op == "case":
            self.report["runs"].append(value[1])
            if value[1]["status"] != "cancelled":
                finished = len(self.report["runs"])
                self.progress.value = 100. * finished / self.report["total_cases"]
            self._show_results()
        elif op == "done":
            self.report = {**value[1], "metadata": self.report["metadata"]}
            runs = self.report["runs"]
            total = self.report["total_cases"]
            finished = sum(r["status"] != "cancelled" for r in runs)
            self.progress.value = 100. * finished / total
            outcome = "已取消" if self.report["cancelled"] else "已完成"
            feasible = sum(r["status"] == "success" for r in runs)
            self.status.content = (f'{escape(self.report["metadata"]["path_name"])} · {outcome} · '
                                   f'完成 {finished}/{total} 组，其中 {feasible} 组有可行解。')
            self._finish()
        elif op == "error":
            self.report["batch_error"] = str(value[1])
            self.status.content = f"测试中止：{escape(str(value[1]))}。已完成的实验组可导出。"
            self._finish()
        elif op in self.downloads:
            self._export(op, value)
        elif op == "enlarge" and value is not None and not self.enlarge.disabled:
            gui = value.gui
            with gui.add_modal("Pareto 前沿") as modal:
                gui.add_html('<style>[role="dialog"]:has(.mdp-enlarged-chart){'
                             '--modal-size:min(94vw,64rem);width:var(--modal-size);'
                             'flex-basis:var(--modal-size)}</style><div class="mdp-enlarged-chart">'
                             + self.chart.content + '</div>')
                gui.add_button("关闭图表").on_click(lambda event: modal.close())

    def close(self):
        if self.cancel_event is not None:
            self.cancel_event.set()
        self.job = None
