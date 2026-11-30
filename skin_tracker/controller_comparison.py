"""Sequential comparison on one immutable plan, driven on the simulation thread."""
from __future__ import annotations

import copy
import csv
from datetime import datetime
import hashlib
import html
import json
from pathlib import Path
import uuid

import numpy as np

from .closed_loop import CONTROLLER_LABELS, CONTROLLER_SOURCES
from .config import ROOT
from .control_trace import trace_fields, trace_row
from .menu_layout import menu_folder, menu_help

METHODS=("open_loop","ik_p","task_pi","lie_smc","lie_asmc")
COLORS={"open_loop":"#808c99","ik_p":"#1675c5","task_pi":"#db8b10",
        "lie_smc":"#8b55ba","lie_asmc":"#d54e48"}
SHORT={"open_loop":"开环","ik_p":"IK-P","task_pi":"PI","lie_smc":"Lie-SMC","lie_asmc":"Lie-ASMC"}
STATUS={"complete":"完成","failed":"失败","skipped":"跳过","cancelled":"中止","not_run":"未运行"}


def comparison_html(rows,curves,length,*,show_open=True,detailed=False):
    """Same axes for all methods; incomplete runs never receive an improvement score."""
    esc=html.escape
    def number(value):return "—" if value is None else f"{value:.4f}"
    header="<th>位置峰值<br>mm</th><th>姿态峰值<br>°</th><th>限幅次数</th><th>位置 RMS 改善</th>" if detailed else ""
    table=['<div style="overflow-x:auto"><table class="comparison-table" style="width:100%;border-collapse:collapse;font-size:11px"><thead><tr><th>方法</th><th>状态 / 进度</th><th>位置 RMS<br>mm</th><th>姿态 RMS<br>°</th>'+header+'</tr></thead><tbody>']
    baseline=next((r for r in rows if r['method']=='open_loop' and r['status']=='complete'),None)
    for row in rows:
        method=row['method'];rms=row['rms'];peaks=row['peaks']
        improvement=None
        if baseline and row['status']=='complete' and baseline['rms'][0]>1e-12:
            improvement=100*(1-rms[0]/baseline['rms'][0])
        extra=(f'<td>{number(peaks[0])}</td><td>{number(peaks[1])}</td><td>{row["saturated"]}</td><td>{"—" if improvement is None else f"{improvement:.2f}%"}</td>') if detailed else ''
        table.append(f'<tr><td style="color:{COLORS[method]}">{SHORT[method]}</td><td title="{esc(row["reason"],quote=True)}">{STATUS[row["status"]]} {row["completion_pct"]:.1f}%</td><td>{number(rms[0])}</td><td>{number(rms[1])}</td>{extra}</tr>')
    table.append('</tbody></table></div>')
    if not rows:table.append('<p>尚无完成记录。曲线随各方法执行更新。</p>')
    table.append('<p style="font-size:11px;color:#65778a">RMS 含起点收敛段；失败/中止仅统计已执行段，不参与完整轨迹改善率比较。</p>')
    selected=[key for key in METHODS if key in curves and (key!='open_loop' or show_open)]
    legend=' '.join(f'<span style="color:{COLORS[key]};white-space:nowrap">● {SHORT[key]}</span>' for key in selected)
    table.append(f'<div style="font-size:11px">{legend}</div>')
    for index,label in ((2,"位置误差 / mm"),(3,"姿态误差 / °")):
        top=max([.001,*[float(p[index]) for key in selected for p in curves[key]]])*1.08
        lines=[]
        for key in selected:
            points=' '.join(f'{40+300*p[1]/max(length,1e-12):.3f},{148-110*p[index]/top:.3f}' for p in curves[key])
            lines.append(f'<polyline data-method="{key}" fill="none" stroke="{COLORS[key]}" stroke-width="1.7" points="{points}"/>')
        table.append(f'<svg viewBox="0 0 360 178" style="width:100%;background:#fafcfe"><text x="9" y="18" font-size="12">{label}</text><path d="M40 32V148H342" fill="none" stroke="#b5c4d2"/><text x="3" y="41" font-size="10">{top:.3g}</text><text x="25" y="151" font-size="10">0</text>{"".join(lines)}<text x="36" y="167" font-size="10">0%</text><text x="313" y="167" font-size="10">100%</text><text x="137" y="167" font-size="10">轨迹进度</text></svg>')
    return '<div style="font:12px sans-serif;color:#344354">'+''.join(table)+'</div>'


class ControllerComparison:
    def __init__(self,loop):
        self.loop=loop;self.sim=loop.sim
        self.active=False;self.phase="idle";self.index=-1;self.rows=[];self.curves={}
        self.directory=None;self.plan=None;self.length=0.;self.context={}
        self._file=None;self._writer=None;self._failure=None;self._stride=1;self._samples=0;self._last_sample=None
        self.result_html="";self._ui_state=None
        self.gui()

    def gui(self):
        g=self.sim.server.gui
        with menu_folder(self.sim,"全方法测试",expand_by_default=True):
            g.add_markdown("开环 → IK-P → PI → Lie-SMC → Lie-ASMC")
            self.start_button=self.sim.button("开始全方法测试","compare:start")
            self.pause_button=self.sim.button("暂停全方法测试","compare:pause",disabled=True)
            self.skip_button=self.sim.button("跳过当前方法","compare:skip",disabled=True)
            self.stop_button=self.sim.button("停止全方法测试","compare:stop",disabled=True)
            self.progress=g.add_progress_bar(0.)
            self.status=g.add_markdown("选择轨迹并设置闭环参数。开始后复用有效规划；没有规划时自动规划一次。")
            self.show_open=self.sim.watch(g.add_checkbox("对比曲线显示开环",True),"compare:display")
            self.output=g.add_text("全方法结果目录",str(ROOT/"outputs"/"controller_comparisons"))
            self.export_button=g.add_button("导出并下载对比报告",disabled=True)
            self.export_button.on_click(lambda e:self.sim.events.put(("compare:export",e.client_id)))
            self.results_ui=g.add_html("")
            menu_help(self.sim,"只规划一次，各方法从同一名义起点开始，分别重置控制器与噪声种子。只统计沿轨迹阶段，不统计关节空间入轨。测试使用已应用参数；期间修改路径、模型、控制参数或速度将中止本轮对比。碰撞、遮挡与测量失效继续执行原有暂停逻辑；控制限幅导致失败时记录原因并测试下一方法。每轮结果自动写入独立目录，逐样本 CSV 不受单次记录 50000 点限制。")

    def before_action(self,action,value):
        """Cancel a comparison before a user mutation, never silently mix conditions."""
        if not self.active:return False
        if action in {"exec:play","loop:play"}:self.pause_resume();return True
        if action in {"exec:stop","loop:stop"}:self.cancel("用户停止执行");return True
        allowed=(action.startswith(("menu:","compare:","color_")) or action in {
            "save","overview","closeup","tracker_closeup","robot_closeup","tool_closeup","workpiece_closeup","scale:target",
            "tracking_annotations","display","axes","beam","target_bracket","show_workpiece","drag",
            "loop:export","loop:joint","loop:show_traces","loop:measurement_valid","exec:progress","exec:done","exec:error",
            "geo:path_export","geo:path_preview","geo:tool_visible","detect:result","detect:error",
            "paths:page","paths:result","paths:error","paths:speed"})
        if not allowed:
            name={"loop:speed":"轨迹速度","exec:speed":"轨迹速度","exec:entry_speed":"入轨速度",
                  "loop:mode":"控制方法","loop:apply_settings":"控制参数","loop:apply_errors":"机器人参数偏差",
                  "loop:example":"机器人参数偏差","loop:ideal":"机器人参数偏差",
                  "geo:path_select":"所选轨迹","geo:tcp_apply":"TCP 定义","workpiece_layout":"加工平台布局",
                  "load":"场景","rail":"导轨位置"}.get(action,"场景或控制设置")
            if action.startswith('joint:'):name="机器人关节位置"
            self.cancel(name+"已更改")
        return False

    def dispatch(self,action,value=None):
        key=action.removeprefix("compare:")
        if key=="start":self.start()
        elif key=="pause":self.pause_resume()
        elif key=="stop":self.cancel("用户停止全方法测试")
        elif key=="skip" and self.active and self.phase=="running":
            self._finish_method("skipped",self.loop.status_ui.content)
            self._next_method()
        elif key=="export":
            if self.directory is None:raise ValueError("尚无全方法测试结果")
            self._persist()
            client=self.sim.server.get_clients().get(value)
            if client is not None:
                client.send_file_download("controller_comparison.html",(self.directory/"report.html").read_bytes())
            self.sim.feedback.content=f"对比报告及各方法 CSV：{self.directory}"
        self.update_ui()

    def start(self):
        if self.active:raise ValueError("全方法测试正在运行")
        ex=self.sim.execution
        if ex.planning:raise ValueError("轨迹正在规划，请完成或取消后再开始全方法测试")
        if not self.loop.settings['measurement_valid']:raise ValueError("请先恢复有效测量")
        self.original_settings=copy.deepcopy(self.loop.settings)
        self.snapshot_settings=copy.deepcopy(self.loop.settings)
        self.snapshot_errors=copy.deepcopy(self.loop.errors)
        self.speed=float(ex.speed_mm_s);self.constraint=ex.mode
        self.entry_speed=float(ex.entry_speed_deg_s)
        root=Path(self.output.value.strip().strip('"')).expanduser().resolve()
        directory=root/(datetime.now().strftime("%Y%m%d_%H%M%S_")+uuid.uuid4().hex[:8])
        directory.mkdir(parents=True,exist_ok=False);self.directory=directory
        self.rows=[];self.curves={};self.index=-1;self.plan=None;self.length=0.;self._failure=None
        self.context=dict(settings=self.snapshot_settings,robot_parameter_errors=self.snapshot_errors,
            speed_mm_s=self.speed,entry_speed_deg_s=self.entry_speed,constraint=self.constraint,
            methods=list(METHODS),source="simulated_world_tcp",statistics="path phase including initial convergence, excluding approach",
            noise="identical seed reset for each method",collision_and_optical=copy.deepcopy(self.sim.detection.settings))
        (directory/"scene.json").write_text(json.dumps({**self.sim.config,"initial_rail_m":self.sim.rail,
            "initial_arm_deg":np.asarray(self.sim.arm).tolist()},ensure_ascii=False,indent=2),encoding="utf-8")
        self.sim.stop();self.sim.tcp_drag.manual_stop();ex.stop()
        geometry=getattr(self.sim,'geometry',None)
        if geometry is not None:geometry.set_pick(None)
        self.active=True;self.phase="planning"
        try:
            if ex.plan is not None and ex._validate_playback():self._prepare_plan()
            else:
                ex.dispatch("exec:plan")
                if not ex.planning:raise ValueError(ex.status_ui.content)
                self.status.content="全方法测试：正在统一规划参考轨迹…"
        except Exception as exc:
            self.cancel("全方法测试未能开始："+str(exc));raise
        self.update_ui()

    def _prepare_plan(self):
        ex=self.sim.execution;plan=ex.plan
        if plan is None:raise ValueError("没有有效规划")
        if not np.isclose(self.sim.rail,plan.rail_m,atol=1e-9,rtol=0):raise ValueError("导轨已改变，请重新规划")
        self.plan=plan;self.fingerprint=ex._fingerprint;self.length=float(plan.distance_m[-1])
        # Check the SAME feedback velocity budget before running even the baseline.
        self.loop.max_ref_slope=float(np.max(np.abs(np.diff(plan.arm_deg,axis=0))/np.diff(plan.distance_m)[:,None]))
        old=self.loop.settings
        try:
            self.loop.settings={**self.snapshot_settings,"mode":"lie_asmc"}
            self.loop._check_reference_speed(ex)
        finally:self.loop.settings=old
        arrays={k:np.asarray(getattr(plan,k)).copy() for k in ('arm_deg','distance_m','points_world','rotations_world')}
        digest=hashlib.sha256()
        for array in arrays.values():digest.update(np.ascontiguousarray(array).tobytes())
        self.context.update(plan_sha256=digest.hexdigest(),rail_m=float(plan.rail_m),length_m=self.length,
                            nominal_start_deg=plan.arm_deg[0].tolist(),path_name=(ex._snapshot or {}).get('path_name','轨迹'))
        np.savez_compressed(self.directory/"reference_plan.npz",rail_m=plan.rail_m,**arrays)
        self._next_method()

    def _next_method(self):
        self.index+=1
        if self.index>=len(METHODS):
            if self.sim.execution.stage!='complete':self.sim.execution.stop()
            self._restore("complete");self.status.content=f"全方法测试结束：{sum(r['status']=='complete' for r in self.rows)}/5 完成。结果：{self.directory}"
            self._persist();return
        method=METHODS[self.index];ex=self.sim.execution
        self._samples=0;self._stride=1;self._last_sample=None;self._failure=None
        self.curves[method]=[];self.phase="running"
        self.loop.settings={**self.snapshot_settings,"mode":method,
            "measurement_valid":self.loop.settings['measurement_valid'],"show_traces":self.loop.settings['show_traces']}
        self.loop.mode_ui.value=CONTROLLER_LABELS[method];self.loop._sync_method_fields()
        ex.stop();self.loop.clear()
        self._file=(self.directory/(method+".csv")).open("w",encoding="utf-8-sig",newline="")
        self._writer=csv.writer(self._file);self._writer.writerow(trace_fields())
        try:
            ex._start()
            if not ex.playing:raise ValueError(ex.status_ui.content)
        except (ValueError,np.linalg.LinAlgError) as exc:self._failure=str(exc)
        self.status.content=f"全方法测试 {self.index+1}/5：{CONTROLLER_LABELS[method]} · 正在入轨"

    def record(self,record):
        if not self.active or self.phase!="running" or self._writer is None:return
        self._writer.writerow(trace_row(record));self._samples+=1
        point=[float(record['time_s']),float(record['distance_m']),*map(float,record['errors'][:2])]
        self._last_sample=point
        points=self.curves[METHODS[self.index]]
        if (self._samples-1)%self._stride==0:points.append(point)
        if len(points)>2048:
            points[:]=points[::2];self._stride*=2

    def fail(self,reason):
        if self.active and self.phase=="running":self._failure=reason

    def _finish_method(self,status,reason=""):
        if self._file is not None:self._file.close()
        self._file=None;self._writer=None
        method=METHODS[self.index];loop=self.loop
        points=self.curves[method]
        if self._last_sample is not None and (not points or points[-1]!=self._last_sample):points.append(self._last_sample)
        count=loop.count if self._samples else 0
        rms=np.sqrt(loop.sums[:2]/count).tolist() if count else [None,None]
        peaks=loop.maxima[:2].tolist() if count else [None,None]
        distance=self._last_sample[1] if self._last_sample else 0.
        row=dict(method=method,label=CONTROLLER_LABELS[method],status=status,reason=reason,
            completion_pct=100. if status=='complete' else min(100.,100*distance/max(self.length,1e-12)),
            samples=count,time_s=self._last_sample[0] if count else 0.,rms=rms,peaks=peaks,
            saturated=loop.saturated if count else 0,csv=method+".csv",controller_source=CONTROLLER_SOURCES[method])
        self.rows.append(row)
        run_settings=loop.run_settings if loop.run_settings and loop.run_settings['mode']==method else {**self.snapshot_settings,'mode':method}
        (self.directory/(method+".json")).write_text(json.dumps({**row,"settings":copy.deepcopy(run_settings),
            "robot_parameter_errors":self.snapshot_errors,"plan_sha256":self.context.get('plan_sha256')},ensure_ascii=False,indent=2),encoding="utf-8")
        self._persist()

    def _restore(self,phase):
        self.active=False;self.phase=phase;self.loop.running=False
        restored={**self.original_settings,"measurement_valid":self.loop.settings['measurement_valid'],
                  "show_traces":self.loop.settings['show_traces']}
        self.loop.settings=restored;self.sim.config['closed_loop']=copy.deepcopy(restored)
        self.loop.mode_ui.value=CONTROLLER_LABELS[restored['mode']];self.loop._sync_method_fields()

    def cancel(self,reason):
        if not self.active:return
        if self.phase=='running':self._finish_method('cancelled',reason)
        for method in METHODS[len(self.rows):]:
            self.rows.append(dict(method=method,label=CONTROLLER_LABELS[method],status='not_run',reason=reason,
                completion_pct=0.,samples=0,time_s=0.,rms=[None,None],peaks=[None,None],saturated=0,csv=None))
        self.sim.execution.stop();self._restore('cancelled')
        self.status.content="全方法测试已中止："+reason
        self._persist();self.update_ui()

    def pause_resume(self):
        if not self.active or self.phase!='running':return
        ex=self.sim.execution
        if ex.playing:ex.pause()
        elif ex.paused:
            problem=self.loop.measurement_problem()
            if problem:raise ValueError("尚不能继续："+problem)
            det=self.sim.detection
            if det.settings['pause_on_collision'] and det.result and det.result.get('report') and det.result['report'].colliding:
                raise ValueError("尚不能继续：当前检测到碰撞")
            ex._start()
        self.update_ui()

    def tick(self):
        if not self.active:return
        ex=self.sim.execution
        if self.phase=='planning':
            if ex.planning:return
            if ex.plan is None:self.cancel("规划失败："+ex.status_ui.content)
            else:self._prepare_plan()
            return
        if (ex.plan is not self.plan or ex._fingerprint!=self.fingerprint or ex.mode!=self.constraint
                or ex.speed_mm_s!=self.speed or ex.entry_speed_deg_s!=self.entry_speed):
            self.cancel("轨迹或执行条件发生变化");return
        if self._failure:
            self._finish_method('failed',self._failure);self._next_method()
        elif ex.stage=='complete':
            self._finish_method('complete');self._next_method()
        elif ex.stage not in {'entry','path'}:
            self.cancel("执行中断："+ex.status_ui.content)

    def emergency_stop(self,error):
        """Keep the application responsive even if the output device fails."""
        try:self.cancel("测试中断："+str(error))
        except Exception:
            if self._file is not None:
                try:self._file.close()
                except OSError:pass
            self._file=None;self._writer=None
            self.sim.execution.stop();self._restore('cancelled')
            self.status.content="全方法测试中断，结果未完整保存："+str(error)
        self.sim.feedback.content=self.status.content

    def update_ui(self):
        pause_reason=None
        if self.active and self.sim.execution.paused:
            pause_reason=self.loop.measurement_problem()
            det=self.sim.detection
            if not pause_reason and det.settings['pause_on_collision'] and det.result and det.result.get('report') and det.result['report'].colliding:
                pause_reason="检测到碰撞"
        state=(self.active,self.phase,self.index,len(self.rows),self._samples,self.show_open.value,self.sim.execution.playing,self.sim.execution.stage,self.loop.status_ui.content,pause_reason)
        if state==self._ui_state:return
        self._ui_state=state
        self.start_button.disabled=self.active
        self.pause_button.disabled=not (self.active and self.phase=='running')
        self.skip_button.disabled=self.pause_button.disabled
        self.stop_button.disabled=not self.active
        self.export_button.disabled=self.directory is None
        ex=self.sim.execution
        self.pause_button.label="暂停全方法测试" if ex.playing else "继续全方法测试"
        fraction=min(1.,ex._distance/max(self.length,1e-12)) if self.active and self.phase=='running' else 0.
        processed=sum(row['status']!='not_run' for row in self.rows)
        self.progress.value=100. if self.phase=='complete' else min(100.,20*(processed+fraction))
        if self.active and self.phase=='running':
            if ex.paused:
                message="已暂停"+(" · "+pause_reason if pause_reason else "，可继续或跳过当前方法")
            else:message="正在入轨" if ex.stage=='entry' else f"执行 {fraction*100:.1f}%"
            self.status.content=f"全方法测试 {self.index+1}/5：{CONTROLLER_LABELS[METHODS[self.index]]} · {message}"
        curves={key:(points[::max(1,len(points)//250)] if points else []) for key,points in self.curves.items()}
        for key,points in self.curves.items():
            if points and curves[key][-1]!=points[-1]:curves[key].append(points[-1])
        if self.active and self._last_sample is not None and self.phase=='running':
            points=curves[METHODS[self.index]]
            if not points or points[-1]!=self._last_sample:points.append(self._last_sample)
        self.result_html=comparison_html(self.rows,curves,self.length,show_open=self.show_open.value)
        self.results_ui.content=self.result_html

    def _persist(self):
        if self.directory is None:return
        if self._file is not None:self._file.flush()
        data=dict(context=self.context,phase=self.phase,results=self.rows,curves=self.curves,
                  curve_note="decimated visualization; full samples in per-method CSV")
        (self.directory/"summary.json").write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
        with (self.directory/"summary.csv").open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.writer(f);writer.writerow(['method','status','completion_pct','samples','position_rms_mm','rotation_rms_deg','position_peak_mm','rotation_peak_deg','saturated','reason'])
            for row in self.rows:writer.writerow([row['method'],row['status'],row['completion_pct'],row['samples'],*row['rms'],*row['peaks'],row['saturated'],row['reason']])
        notes=''.join(f'<li>{html.escape(row["label"])}：{html.escape(row["reason"])}</li>' for row in self.rows if row['reason'])
        body=comparison_html(self.rows,self.curves,self.length,detailed=True)
        closed=comparison_html(self.rows,self.curves,self.length,show_open=False,detailed=True)
        title=html.escape(str(self.context.get('path_name','轨迹')))
        phase_label={'complete':'测试结束','running':'测试进行中','cancelled':'测试已中止','planning':'正在规划','idle':'待开始'}.get(self.phase,self.phase)
        report=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>全方法轨迹对比</title>
<style>body{{font:15px sans-serif;max-width:1100px;margin:30px auto;padding:0 22px;color:#263c50}}th,td{{padding:10px 8px;border-bottom:1px solid #d9e2eb;text-align:left}}svg{{max-width:540px}}.comparison-table{{font-size:14px!important}}button{{padding:9px 16px;margin:10px 0}}pre{{white-space:pre-wrap;overflow-wrap:anywhere}}[hidden]{{display:none}}</style>
<h1>同一轨迹 · 全方法测试</h1><p>{title} · {self.length*1000:.1f} mm · {self.context.get('speed_mm_s',0):g} mm/s · {html.escape(phase_label)}</p>
<p>统一规划、初始名义关节、参数偏差、控制周期与噪声种子。RMS 包含起点收敛段，不含入轨；仅完整执行结果计算改善率。曲线为抽样显示，CSV 保存全部沿轨迹采样。</p>
<button onclick="document.getElementById('all').hidden=!document.getElementById('all').hidden;document.getElementById('closed').hidden=!document.getElementById('closed').hidden">切换包含开环 / 仅闭环曲线</button><div id="all">{body}</div><div id="closed" hidden>{closed}</div><ul>{notes}</ul>
<details><summary>测试配置及输出目录</summary><p>{html.escape(str(self.directory))}</p><pre>{html.escape(json.dumps(self.context,ensure_ascii=False,indent=2))}</pre></details></html>'''
        (self.directory/"report.html").write_text(report,encoding='utf-8')
