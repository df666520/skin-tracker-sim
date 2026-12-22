"""Standalone, read-only report of the sampled paper graph and one-factor scans."""
from html import escape
from math import isfinite


_PARAMETERS = (
    ("min_joint_margin_deg", "关节限位余量下限", "Minimum joint limit margin", "°"),
    ("min_position_isotropy", "平移雅可比奇异值比下限", "Minimum translational singular value ratio", ""),
    ("min_stiffness_n_mm", "最弱方向刚度下限", "Minimum weakest-direction stiffness", " N/mm"),
    ("speed_scale", "六轴速度上限倍率", "Joint speed limit multiplier", "×"),
)

_STYLE = """
*{box-sizing:border-box}
body{background:#f1f5f8;color:#183449;margin:0;font:14px/1.55 "Segoe UI","Microsoft YaHei",sans-serif;
     font-variant-numeric:tabular-nums}
main{margin:26px auto;padding:0 20px;max-width:1220px}
section,header{background:white;border:1px solid #d7e1e8;border-radius:7px;margin-bottom:16px;padding:18px 22px}
header{border-top:4px solid #175f86}
h1,h2,p{margin:0}
h1{font-size:23px}h2{font-size:17px}
p{color:#496174;margin-top:6px;overflow-wrap:anywhere}
strong{color:#173c58}small{font-size:12px;color:#496174}
.counts{display:grid;grid-template-columns:repeat(auto-fit,minmax(135px,1fr));gap:10px;margin:15px 0}
.counts div{padding:6px 12px;border-left:2px solid #a6c7da;background:#f4f8fb}
.counts strong{display:block;font-size:20px}
.scroll{overflow-x:auto;margin:12px 0 6px}
table{width:100%;border-collapse:collapse;white-space:nowrap;font-size:13px}
th,td{text-align:right;padding:6px 10px;border-bottom:1px solid #dfe8ee}
th{font-weight:600}th:first-child{text-align:left}
thead{background:#edf3f7;color:#35566f}
tr.current{background:#e7f4ff;box-shadow:inset 3px 0 #176299}
.current th{color:#145983}
tbody tr:hover{background:#f1f7fa}
.pass,.fail{font-weight:600}.pass{color:#096656}.fail{color:#a13922}
.track{display:inline-block;vertical-align:middle;width:72px;height:6px;background:#e1e9ef;margin-left:8px}
.track i{display:block;height:100%;background:#397dab}
.context{margin:22px 2px 12px}
@media print{
 body,main{background:white;margin:0;padding:0;font-size:9pt}
 section,header{break-inside:avoid;padding:8px;margin:8px 0}
 .scroll{overflow:visible}table{font-size:8pt;white-space:normal}
 th,td{padding:3px}.track{display:none}.counts{grid-template-columns:repeat(5,1fr)}
}
"""


def _number(value, *, rounded=False):
    if value is None or not isfinite(value):
        return "—"
    if rounded:
        return f"{value:.5g}"
    # Keep exact tested values distinguishable, including a point-coverage ceiling.
    return str(float(value)).removesuffix(".0")


def _point(index):
    return "—" if index is None else f"P{int(index)}"


def _display(value):
    exact = _number(value)
    if len(exact) <= 10:
        return exact
    return f'<span title="{exact}">≈ {value:.7g}</span>'


def _legacy_checks(ctx):
    timing = ctx.get("timing") or {}
    return "alignment_worker_s" in timing and "model_worker_s" not in timing


def _roll_summary(ctx, t, *, details=False):
    """Use the recorded samples so that a wrapped or unaligned end is unambiguous."""
    start, end = ctx.get("gamma_start_deg"), ctx.get("gamma_end_deg")
    angles = ctx.get("sampled_angles_deg")
    parts = []
    if start is not None and end is not None:
        if start == end:
            parts.append(f'<span>{t("固定冗余角", "Fixed roll")}</span> {_number(start)}°')
        else:
            parts.append(f'<span>{t("冗余角范围", "Roll range")}</span> {_number(start)}° → {_number(end)}°')
    if angles is not None:
        parts.append(f'<span>{t("采样角数", "Angle count")}</span> <strong>{len(angles)}</strong>')
    summary = "<p>" + " · ".join(parts) + "</p>" if parts else ""
    if details and angles is not None and len(angles):
        values = ", ".join(f"{_display(angle)}°" for angle in angles)
        summary += (f'<details><summary>{t("查看实际采样角度", "Show sampled angles")}</summary>'
                    f'<p>{values}</p></details>')
    return summary


def collision_summary(cache, t=lambda zh, en: zh, *, storage=True):
    """Summarize cached and newly checked configurations, including partial hits."""
    reused = cache.get("reused_safety_samples", 0)
    fresh = cache.get("new_safety_samples")
    source = cache.get("collision_source")
    labels = []
    if reused or cache.get("verification_reused"):
        if source == "memory":
            labels.append(t("已复用碰撞检测结果（内存）", "Reused collision checks from memory"))
        elif source == "disk":
            labels.append(t("已复用碰撞检测结果（磁盘）", "Reused collision checks from disk"))
        else:
            labels.append(t("已复用碰撞检测结果", "Reused collision checks"))
    if fresh is not None:
        if not labels:
            labels.append(t("碰撞校核", "Collision checks"))
        labels.append(t(f"复用 {reused:,} 次 · 新校核 {fresh:,} 次", f"{reused:,} reused · {fresh:,} new"))
    if cache.get("collisions_saved") is False:
        labels.append(t("碰撞结果未能写入磁盘。", "Could not save collision results to disk."))
    elif storage and cache.get("collisions_saved"):
        labels.append(t("碰撞结果已保存到磁盘。", "Collision results saved to disk."))
    return " · ".join(labels)


def _timing(ctx, t):
    """Keep wall time separate from the sum of concurrent worker durations."""
    times = ctx.get("timing") or {}
    cache = ctx.get("ik_cache", {})
    source = cache.get("posture_source")
    if source == "disk":
        note = t("姿态指标来自磁盘缓存。", "Posture metrics loaded from disk.")
    elif source == "memory":
        note = t("姿态指标来自内存缓存。", "Posture metrics loaded from memory.")
    elif cache.get("postures_saved") is False:
        note = t("姿态指标未能写入磁盘。", "Could not save posture metrics to disk.")
    elif cache.get("postures_saved"):
        note = t("姿态与刚度已保存，可供求解复用。", "Posture and stiffness saved for the solver.")
    else:
        note = ""
    rows = []
    if not cache.get("postures_reused"):
        rows += [(t("逆解与读取", "IK and lookup"), "ik_worker_s"),
                 (t("姿态与刚度", "Posture and stiffness"), "posture_worker_s")]
    if "verified" in ctx and not cache.get("verification_reused"):
        rows.append((t("对准与模型更新", "Alignment and model updates"), "alignment_worker_s")
                    if _legacy_checks(ctx) else (t("模型更新", "Model updates"), "model_worker_s"))
        rows.append((t("碰撞检测", "Collision checks"), "collision_worker_s"))
    rows = [(label, key) for label, key in rows if key in times]
    body = ""
    if rows:
        body = ('<table><thead><tr><th>' + t("节点筛选", "Node screening") + '</th><th>' +
                t("各进程累计", "Worker total") + '</th></tr></thead><tbody>')
        body += "".join(f'<tr><td>{label}</td><td>{times[key]:.3f} s</td></tr>' for label, key in rows)
        body += '</tbody></table>'
    if "scan_s" in times:
        body += ('<p><span>' + t("阈值与连通性分析", "Thresholds and connectivity") +
                 f'</span> <strong>{times["scan_s"]:.3f} s</strong></p>')
    if note:
        body += f'<p>{note}</p>'
    if "verified" not in ctx:
        body += '<p>' + t("本次只做了运动学预筛，尚未校核碰撞。", "Kinematic screen only. Collisions have not been checked.") + '</p>'
    elif _legacy_checks(ctx) and cache.get("verification_reused"):
        body += '<p>' + t("已复用同场景的对准与碰撞校核", "Reused alignment and collision checks for the same scene") + '</p>'
    elif summary := collision_summary(cache, t):
        body += f'<p>{summary}</p>'
    return body


def panel_summary(data):
    """Compact Viser view. Each caption has a translation in planner_english."""
    ctx = data["context"]
    rows = [("运动学预筛", data["current"])]
    if "verified" in ctx:
        rows.append(("对准与碰撞后" if _legacy_checks(ctx) else "碰撞校核后", ctx["verified"]))
    parts = ['<div class="skin-threshold">', _roll_summary(ctx, lambda zh, en: zh),
             '<table><thead><tr><th>阶段</th><th>节点</th>'
             '<th>切削边</th><th>连通性</th></tr></thead><tbody>']
    for label, row in rows:
        status = "连通" if row["connected"] else _point(row["first_gap"])
        color = "#126657" if row["connected"] else "#a13922"
        parts.append(f'<tr><td>{label}</td><td>{row["nodes"]:,}</td><td>{row["cut_edges"]:,}</td>'
                     f'<td style="color:{color}">{status}</td></tr>')
    parts.append('</tbody></table><p>点号表示首个不可达刀位。</p>'
                 '<table><thead><tr><th>下限</th><th>当前</th><th>运动学连通上限</th></tr></thead><tbody>')
    for (key, _, _, _), label in zip(_PARAMETERS, ("余量 (°)", "奇异值比", "刚度 (N/mm)")):
        ceiling = data["metrics"][key].get("path_ceiling")
        limit = "—" if ceiling is None else f"≈ {ceiling:.5g}"
        parts.append(f'<tr><td>{label}</td><td>{ctx["settings"][key]:g}</td>'
                     f'<td title="{_number(ceiling)}">{limit}</td></tr>')
    parts.append('</tbody></table><p>逐项改变，其他参数固定。上限未计碰撞。</p>')
    parts.append(_timing(ctx, lambda zh, en: zh))
    parts.append('</div>')
    return "".join(parts)


def _interpret(t, current, verified, legacy=False):
    if current.get("empty_layers"):
        return t("运动学预筛后存在空刀位。只调整速度无法补充节点，请先检查逆解和三项下限。",
                 "Some points have no nodes after kinematic screening. Speed changes alone cannot add nodes. "
                 "Check IK results and the three posture limits first.")
    if not current["connected"]:
        if current.get("min_cut_edges") == 0:
            return t("至少一个区间没有切削边。请核对相邻刀位是否有共同站位，以及六轴速度是否满足限制。",
                     "At least one interval has no cutting edges. Check for a shared station at adjacent points "
                     "and inspect the six joint speed limits.")
        return t("起点与终点不连通。请从首次断点向前检查哪些构型能接续到下一刀位。",
                 "There is no end-to-end path. Work back from the first gap to inspect which configurations "
                 "can reach the next point.")
    if verified is not None and not verified["connected"]:
        if legacy:
            return t("运动学预筛连通，加入对准与碰撞检查后断开。请先排查断点附近被淘汰的构型。",
                     "The kinematic path disappears after alignment and collision checks. Inspect configurations "
                     "rejected near the gap.")
        return t("运动学预筛连通，加入碰撞校核后断开。请先排查断点附近被淘汰的构型。",
                 "The kinematic path disappears after collision checks. Inspect configurations rejected near the gap.")
    return t("当前图连通。可比较仍连通的扫描行，观察减少切削边时最少节点数和最少区间边数如何变化。",
             "The current graph is connected. Compare connected scan rows to see how the minimum node and "
             "edge counts change as the graph gets smaller.")


def _table(t, title, rows):
    headings = [
        title, t("节点", "Nodes"), t("最少节点 @ 刀位", "Min. nodes @ point"),
        t("切削边", "Cutting edges"), t("每区间最少边数", "Min. per interval"),
        t("稠密换站边", "Dense switches"), t("稀疏换站边", "Sparse switches"),
        t("连通 / 首次断点", "Path / first gap"),
    ]
    peak = max((row["cut_edges"] for _, row, _ in rows), default=0) or 1
    body = []
    for label, row, current in rows:
        tag = ' class="current" aria-current="true"' if current else ""
        if current:
            label += " · " + t("当前", "Current")
        status = (f'<span class="pass">{t("连通", "Connected")}</span>' if row["connected"] else
                  f'<span class="fail">{t("断于", "Gap at")} {_point(row["first_gap"])}</span>')
        width = 100 * row["cut_edges"] / peak
        minimum = row.get("min_cut_edges")
        body.append(
            f'<tr{tag}><th scope="row">{label}</th><td>{row["nodes"]:,}</td>'
            f'<td>{row["min_nodes"]:,} @ {_point(row["bottleneck"])}</td>'
            f'<td>{row["cut_edges"]:,}<span aria-hidden="true" class="track">'
            f'<i style="width:{width:.3f}%"></i></span></td>'
            f'<td>{format(minimum, ",") if minimum is not None else "—"}</td>'
            f'<td>{row["dense_switch_edges"]:,}</td><td>{row["sparse_switch_edges"]:,}</td>'
            f'<td>{status}</td></tr>')
    columns = "".join(f'<th scope="col">{label}</th>' for label in headings)
    return (f'<div class="scroll"><table><thead><tr>{columns}</tr></thead>'
            f'<tbody>{"".join(body)}</tbody></table></div>')


def _scan(t, key, title, unit, settings, rows, metrics):
    speed = key == "speed_scale"
    current = 1 if speed else settings[key]
    samples = sorted(rows, key=lambda row: row["value"])
    table_rows = [(_display(row["value"]) + unit, row, row["value"] == current) for row in samples]
    units = f" ({unit.strip()})" if unit and not speed else ""
    parts = [f"<section><h2>{title}{units}</h2>"]
    if speed:
        parts.append("<p>" + t(
            "倍率 r 同时缩放六轴速度上限，仅用于数值分析。保持原限速并把进给速度除以 r，切削边筛选条件相同。请勿据此提高设备限速。",
            "The multiplier r scales all six speed limits for analysis only. Dividing the feed rate by r at "
            "the original limits gives the same cutting-edge test. Do not use this scan to raise machine limits."
        ) + "</p>")
    else:
        percentiles = " / ".join(_number(metrics.get(p), rounded=True) for p in ("p10", "p50", "p90"))
        rejected = metrics.get("rejected")
        count = f"{rejected:,}" if rejected is not None else "—"
        parts.append(f'<p>P10 / P50 / P90 <strong>{percentiles}</strong> · '
                     f'{t("单项排除", "Rejected by this limit alone")} <strong>{count}</strong> · '
                     f'{t("逐点覆盖上限", "Point coverage ceiling")} '
                     f'<strong>{_display(metrics.get("coverage_ceiling"))}</strong></p>')
        if "path_ceiling" in metrics:
            parts.append("<p>" + t("运动学连通上限", "Kinematic path ceiling") +
                         f' <strong>{_display(metrics["path_ceiling"])}</strong></p>')
    if key == "min_stiffness_n_mm":
        parts.append("<p>" + t(
            "此处约束刀尖在所有平移方向上的最低刚度。优化目标使用沿弧长加权的轮廓法向刚度。",
            "The threshold applies to the lowest TCP stiffness across all translation directions. "
            "The objective uses arc-length-weighted contour-normal stiffness."
        ) + "</p>")
    parts.append(_table(t, t("倍率", "Multiplier") if speed else t("下限", "Minimum"), table_rows))
    connected = [row["value"] for row in samples if row["connected"]]
    if connected:
        note = (t("已测倍率中，保持运动学连通的最小值为 ", "The lowest tested multiplier with a kinematic path is ")
                if speed else t("已测下限中，保持运动学连通的最大值为 ", "The highest tested minimum with a kinematic path is "))
        note += f"<strong>{_display(min(connected) if speed else max(connected))}{unit}</strong>"
    else:
        note = t("仅调整此项，所有已测取值均未连通。", "No tested value of this parameter alone produced a kinematic path.")
    parts.append(f"<p>{note}</p></section>")
    return "".join(parts)


def build_report(data, language="zh"):
    """Render the diagnostic snapshot without fetching assets or running scripts."""
    def t(zh, en):
        return en if language == "en" else zh

    ctx = data["context"]
    settings = ctx["settings"]
    title = t("切削姿态与刚度约束诊断", "Cutting posture and stiffness diagnostics")
    path = escape(str(ctx.get("path_name") or t("加工轨迹", "Toolpath")))
    positions = ctx.get("stations_m", ())
    stations = " · ".join(escape(str(s)) + (f" ({positions[i]*1000:g} mm)" if i < len(positions) else "")
                          for i, s in enumerate(ctx["stations"]))
    speeds = " / ".join(_number(v) for v in settings.get("mdg_joint_speeds_deg_s", ()))
    stiffness = " / ".join(_number(v) for v in settings.get("stiffness_nm_rad", ()))
    stages = [(t("运动学预筛", "Kinematic screen"), data["current"], False)]
    legacy = _legacy_checks(ctx)
    if ctx.get("verified") is not None:
        stage = (t("加上对准与碰撞检查", "With alignment and collision checks") if legacy else
                 t("碰撞校核后", "After collision checks"))
        stages.append((stage, ctx["verified"], False))
    thresholds = " · ".join(f'{t(zh, en)} <strong>{_number(settings[key])}{unit}</strong>'
                            for key, zh, en, unit in _PARAMETERS[:-1])
    hit_label = (("ik_hits", "复用网格构型", "Reused grid configurations")
                 if ctx.get("ik_cache", {}).get("postures_reused") else ("ik_hits", "逆解缓存命中", "IK cache hits"))
    counts = (("total", "网格构型", "Grid configurations"), ("ik_success", "逆解成功", "IK successes"),
              ("nonsingular", "非奇异构型", "Nonsingular states"), hit_label,
              ("ik_calls", "本次新求逆解", "New IK calls"))
    cards = "".join(f'<div>{t(zh, en)}<strong>{ctx[key]:,}</strong></div>' for key, zh, en in counts)
    runtime = (f'<small>{t("本次诊断耗时", "Diagnostic runtime")} '
               f'{_number(ctx["elapsed_s"], rounded=True)} s</small>' if ctx.get("elapsed_s") is not None else "")
    if ctx.get("ik_cache", {}).get("postures_reused"):
        runtime += t(" · 复用上次姿态指标", " · Reused posture metrics")
    if ctx.get("ik_cache", {}).get("errors"):
        runtime += t(" · 部分缓存读写失败。", " · Some cache operations failed.")
    if ctx.get("verified") is not None:
        lost = data["current"]["nodes"] - ctx["verified"]["nodes"]
        removed = (t("对准与碰撞阶段排除", "Removed during alignment and collision checks") if legacy else
                   t("碰撞校核排除的构型", "Configurations rejected by collision checks"))
        runtime += f'<p>{removed} <strong>{lost:,}</strong>'
        if legacy:
            collisions = sum(v for k, v in ctx.get("failures", {}).items() if k.startswith("碰撞"))
            runtime += f' · {t("其中检出碰撞", "Collision rejections")} <strong>{collisions:,}</strong>'
        runtime += '</p>'
    parts = [
        f'<!doctype html><html lang="{t("zh-CN", "en")}"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f'<title>{title}</title><style>{_STYLE}</style></head><body><main><header><h1>{title}</h1>',
        f'<p><strong>{path}</strong> · {ctx["points"]:,} {t("个刀位", "CL points")} · '
        f'{t("冗余角步长", "Roll step")} {_number(ctx["gamma_step_deg"])}° · '
        f'{t("进给", "Feed")} {_number(settings.get("feed_mm_s"))} mm/s</p>',
        _roll_summary(ctx, t, details=True),
        f'<p>{t("候选站位", "Stations")}　{stations}　|　J1–J6　{speeds} °/s</p>',
        f'<p>{t("关节刚度", "Joint stiffness")}　J1–J6　{stiffness} N·m/rad</p>' if stiffness else "",
        f'<div class="counts">{cards}</div>',
        f'<h2>{t("当前设置下的连通性", "Connectivity at the current settings")}</h2>',
        f'<p>{thresholds}</p>',
        _table(t, t("检查阶段", "Stage"), stages),
        '<p><strong>' + _interpret(t, data["current"], ctx.get("verified"), legacy) + '</strong></p>',
        runtime,
        _timing(ctx, t),
        "" if legacy else "<p>" + t("计算期间，光学头和跟踪仪的关节角保持初始值。",
                                     "The optical head and tracker keep their initial joint angles.") + "</p>",
        "<p>" + t(
            "断点是从起点出发首次无法到达的刀位，即使每个刀位都有节点也可能断开。"
            "连通性未限定实际使用的站位数，也未验证光路遮挡、切削点间的连续运动、进退刀和换站运动。",
            "A gap marks the first point unreachable from the start, even if every point has nodes. "
            "Connectivity excludes exact station counts, optical occlusion, continuous motion between samples, "
            "approach, retraction and transfer motions."
        ) + "</p></header>",
    ]
    if data.get("scans"):
        parts.append('<div class="context"><h2>' + t("单参数扫描 · 仅运动学预筛", "One-factor scans · Kinematic screen only") +
                     "</h2><p>" + t(
                         "每次仅改变一项，其余取当前值。下表未检查碰撞。条形按各表最大切削边数缩放，边数用于比较图规模，实际用时需另行测量。",
                         "Each scan changes one setting and holds the others fixed. Scans omit collision "
                         "checks. Bars use each table’s largest cutting-edge count. Edge counts indicate "
                         "graph size. Measure runtime separately."
                     ) + "</p><p>" + t(
                         "分位数取自非奇异构型。单项排除数可重叠。逐点覆盖上限是其余两项达标时每个刀位至少保留一个节点的最大下限，仍需检查连通性。扫描结果仅适用于本次采样。",
                         "Percentiles use nonsingular states. Rejections may overlap. The coverage ceiling is the "
                         "largest minimum retaining a node at every point under the other two posture limits. "
                         "Check connectivity separately. Results apply only to this sample grid."
                     ) + "</p><p>" + t(
                         "运动学连通上限还要求从起点到终点有一条满足六轴速度上限的路径。横线表示单独放宽该项也无法连通。各项上限不能同时套用。",
                         "The path ceiling also requires an end-to-end path under the six joint speed limits. "
                         "A dash means that relaxing this limit alone cannot restore a path. Do not combine ceilings."
                     ) + "</p></div>")
        for key, zh, en, unit in _PARAMETERS:
            rows = data["scans"].get(key)
            if rows:
                parts.append(_scan(t, key, t(zh, en), unit, settings, rows, data["metrics"].get(key) or {}))
    return "".join(parts) + "</main></body></html>"
