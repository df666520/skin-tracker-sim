"""Independent closed-loop experiment module, driven by trajectory execution."""
from __future__ import annotations

from collections import deque
import copy
import csv
import json
import time
from pathlib import Path

import numpy as np

from .closed_loop import (SimulatedPoseSensor, validate_settings, reference_at, pose_error,
                         make_controller, CONTROLLER_LABELS, CONTROLLER_SOURCES, FEEDBACK_MODES)
from .config import ROOT
from .kinematics import matrix_to_wxyz
from .menu_layout import menu_folder, menu_help
from .robot_errors import validate_robot_errors, example_errors
from .trajectory import RobotKinematics
from .execution import MODES as PATH_MODES
from .control_trace import trace_fields, trace_row
from .controller_comparison import ControllerComparison


MODES={label:key for key,label in CONTROLLER_LABELS.items()}
FIELDS=[("period_ms","仿真控制周期 / ms",1,50,1),
        ("position_gain_mm_s","初始平移增益 / mm/s",.01,500,1),
        ("rotation_gain_deg_s","初始旋转增益 / °/s",.01,90,.1),
        ("position_boundary_mm","平移边界层 / mm",.001,20,.1),
        ("rotation_boundary_deg","旋转边界层 / °",.001,10,.01),
        ("gamma","自适应增益系数 γ",0,100,.1),
        ("decay","增益衰减系数 δ",.01,100,.1),
        ("damping","微分逆解阻尼",.000001,.1,.0001),
        ("joint_speed_deg_s","闭环关节速度上限 / °/s",.1,60,1),
        ("joint_step_deg","单周期关节增量上限 / °",.001,2,.01),
        ("correction_limit_deg","累计关节修正上限 / °",.01,20,.1),
        ("noise_position_mm","测量位置噪声 σ / mm",0,5,.001),
        ("noise_rotation_deg","测量姿态噪声 σ / °",0,2,.001),
        ("ik_position_kp_s","IK-P 平移 Kp / s⁻¹",.01,100,.1),
        ("ik_rotation_kp_s","IK-P 旋转 Kp / s⁻¹",.01,100,.1),
        ("pi_position_kp_s","PI 平移 Kp / s⁻¹",.01,100,.1),
        ("pi_rotation_kp_s","PI 旋转 Kp / s⁻¹",.01,100,.1),
        ("pi_position_ki_s2","PI 平移 Ki / s⁻²",0,100,.1),
        ("pi_rotation_ki_s2","PI 旋转 Ki / s⁻²",0,100,.1),
        ("pi_integral_position_mm_s","PI 平移积分限幅 / mm·s",0,100,.1),
        ("pi_integral_rotation_deg_s","PI 旋转积分限幅 / °·s",0,30,.1)]

METHOD_NOTES={"off":"闭环模块已关闭。","open_loop":"执行名义关节轨迹，记录实际误差。",
    "lie_asmc":"Lie-ASMC：李代数误差＋自适应滑模增益。",
    "lie_smc":"Lie-SMC：固定 K₀，用于对比自适应项。",
    "ik_p":"微分 IK-P：位置与旋转误差分别进行比例反馈。",
    "task_pi":"任务空间 PI：位姿前馈＋比例、积分反馈。"}
LIE_FIELDS={"position_gain_mm_s","rotation_gain_deg_s","position_boundary_mm","rotation_boundary_deg","gamma","decay"}


class ClosedLoopModule:
    def __init__(self,sim):
        self.sim=sim
        self.settings=validate_settings(sim.config.get("closed_loop"))
        sim.config["closed_loop"]=copy.deepcopy(self.settings)
        self.errors=validate_robot_errors(sim.config.get("robot_parameter_errors"))
        sim.config["robot_parameter_errors"]=copy.deepcopy(self.errors)
        self.draft=copy.deepcopy(self.errors);self.joint_index=0
        self.records=deque(maxlen=50000);self.count=0;self.sums=np.zeros(4);self.maxima=np.zeros(4)
        self.elapsed=0.;self.remainder=0.;self.running=False;self._next_ui=0.;self.saturated=0
        self.nominal=self.plant=self.control=self.sensor=None
        self.run_settings=None;self.run_errors=None;self.run_mode=None
        s=sim.server.scene
        self.reference=s.add_frame("/closed_loop/reference",axes_length=.055,axes_radius=.0015,visible=False)
        self.measurement=s.add_icosphere("/closed_loop/measurement",radius=.003,color=(235,142,35),visible=False)
        self.traces={key:s.add_line_segments("/closed_loop/"+key,np.zeros((1,2,3),np.float32),color,
                     thickness=2,thickness_units="screen",visible=False)
                     for key,color in (("desired",(25,130,220)),("actual",(226,80,50)),("baseline",(135,145,155)))}
        self.gui()
        self.comparison=ControllerComparison(self)

    @property
    def active(self):return self.settings["mode"]!="off"

    def gui(self):
        sim=self.sim;g=sim.server.gui
        with menu_folder(sim,"机器人参数偏差",expand_by_default=True):
            self.error_enable=g.add_checkbox("启用实际模型参数偏差",self.errors["enabled"])
            self.joint_ui=sim.watch(g.add_dropdown("偏差关节",[f"A{i+1}" for i in range(6)]),"loop:joint")
            self.zero_ui=g.add_number("关节零位偏差 / °",self.draft["zero_deg"][0],min=-5.,max=5.,step=.001)
            self.origin_ui=g.add_vector3("关节原点偏移 XYZ / mm",tuple(self.draft["origin_mm"][0]),step=.01)
            self.tilt_ui=g.add_vector3("关节轴系偏转 XYZ / °",tuple(self.draft["tilt_deg"][0]),step=.001)
            sim.button("应用参数偏差","loop:apply_errors")
            sim.button("应用小偏差示例","loop:example")
            sim.button("恢复理想参数","loop:ideal")
            self.error_status=g.add_markdown("实际模型与名义模型一致。")
            menu_help(sim,"零位偏差、原点偏移和轴系偏转为固定的几何参数误差；每次运动保持一致。原点与轴系偏转在名义关节局部坐标系内定义。示例为演示参数，并非该机器人的实测标定值。只修改实际模型，规划与全部控制器仍使用名义参数；原始 URDF 文件保持不变。")
        with menu_folder(sim,"在线闭环控制",expand_by_default=True):
            self.mode_ui=sim.watch(g.add_dropdown("闭环运行方式",list(MODES),initial_value=next(k for k,v in MODES.items() if v==self.settings["mode"])),"loop:mode")
            self.method_note=g.add_markdown(METHOD_NOTES[self.settings["mode"]])
            self.constraint_ui=sim.watch(g.add_dropdown("闭环参考约束",list(PATH_MODES),initial_value=sim.execution.mode_ui.value),"loop:constraint")
            self.speed_ui=sim.watch(g.add_number("闭环轨迹速度 / mm/s",sim.execution.speed_mm_s,min=.1,max=500.,step=1.),"loop:speed")
            g.add_markdown("测量来源：仿真 TCP 六维位姿。")
            self.valid_ui=sim.watch(g.add_checkbox("仿真测量有效",self.settings["measurement_valid"]),"loop:measurement_valid")
            self.optical_ui=sim.watch(g.add_checkbox("测量有效性关联光路检测",self.settings["respect_optical"]),"loop:respect_optical")
            self.trace_ui=sim.watch(g.add_checkbox("显示闭环参考与轨迹",self.settings["show_traces"]),"loop:show_traces")
            self.fields={};self.parameter_folders={}
            groups={"lie":"滑模控制参数","ik":"IK-P 控制参数","pi":"PI 控制参数","common":"执行限制与测量参数"}
            for group,title in groups.items():
                with g.add_folder(title,expand_by_default=False) as folder:
                    self.parameter_folders[group]=folder
                    for key,label,low,high,step in FIELDS:
                        category="lie" if key in LIE_FIELDS else "ik" if key.startswith("ik_") else "pi" if key.startswith("pi_") else "common"
                        if category==group:
                            self.fields[key]=g.add_number(label,self.settings[key],min=float(low),max=float(high),step=step)
            sim.button("应用闭环参数","loop:apply_settings")
            self._sync_method_fields()
            sim.button("规划闭环参考轨迹","loop:plan")
            self.run_button=sim.button("开始本轮执行","loop:play")
            sim.button("停止本轮执行","loop:stop")
            self.status_ui=g.add_markdown("选择开环观测或闭环控制方法；使用已选轨迹规划并执行。")
            self.chart=g.add_html("")
            self.export_ui=g.add_text("闭环记录文件",str(ROOT/"outputs"/"closed_loop_trace.csv"))
            sim.button("导出闭环记录","loop:export")
            menu_help(sim,"此处为仿真测量闭环，4 ms 是数值积分周期，不表示浏览器或 Python 达到硬实时。期望位置取自路径；仅位置模式的自由姿态沿用名义规划，法向模式保留规划的自由滚转。蓝色为期望，红色为实际，灰色为同点开环参考。开环参考误差由相同偏差模型执行未修正关节计算，用于对照；不会输入控制器。")
            menu_help(sim,"Lie-SMC 按论文 A3 固定增益消融构造；IK-P 是通用微分逆运动学比例反馈基线，并非文献 [27] 的模糊 PID 复现；任务空间 PI 依据 Modern Robotics 第 11.3 节，增加积分限幅与关节限幅时冻结积分。比较时请固定轨迹、速度、偏差、控制周期和噪声。每次开始重置控制器与噪声种子，暂停/继续保留状态。")

    def _sync_method_fields(self):
        mode=self.settings["mode"]
        self.method_note.content=METHOD_NOTES[mode]
        for group,folder in self.parameter_folders.items():
            folder.visible=(group=="common" or group=="lie" and mode in {"lie_asmc","lie_smc"}
                            or group=="ik" and mode=="ik_p" or group=="pi" and mode=="task_pi")
        for key in ("gamma","decay"):self.fields[key].visible=mode=="lie_asmc"

    def _draft_joint(self):
        draft=copy.deepcopy(self.draft);i=self.joint_index
        draft["zero_deg"][i]=self.zero_ui.value
        draft["origin_mm"][i]=list(self.origin_ui.value)
        draft["tilt_deg"][i]=list(self.tilt_ui.value)
        return validate_robot_errors(draft)

    def _show_joint(self):
        i=self.joint_index
        self.zero_ui.value=self.draft["zero_deg"][i]
        self.origin_ui.value=tuple(self.draft["origin_mm"][i])
        self.tilt_ui.value=tuple(self.draft["tilt_deg"][i])
        self.error_enable.value=self.draft["enabled"]

    def _stop_motion(self,invalidate=False):
        self.sim.stop()
        self.sim.tcp_drag.manual_stop("已切换闭环控制设置。")
        if invalidate:self.sim.execution.invalidate("实际模型参数已改变，请重新规划。")
        else:self.sim.execution.stop()
        self.running=False

    def apply_errors(self,settings):
        settings=validate_robot_errors(settings)
        self._stop_motion(invalidate=True)
        self.sim.model.set_parameter_errors(settings)
        self.sim.config["robot_parameter_errors"]=copy.deepcopy(settings)
        self.errors=copy.deepcopy(settings);self.draft=copy.deepcopy(settings)
        self._show_joint();self.sim.detection.invalidate()
        self.clear()
        self.status_ui.content="实际参数已更新；名义规划参数保持不变，请重新规划后比较开环与闭环。"
        self.sim.dirty=True

    def dispatch(self,action,value=None):
        key=action.removeprefix("loop:")
        if key=="joint":
            old_index=self.joint_index
            try:self.draft=self._draft_joint()
            except Exception:
                self.joint_ui.value=f"A{old_index+1}";raise
            self.draft["enabled"]=self.error_enable.value
            self.joint_index=int(value[1:])-1;self._show_joint()
        elif key=="apply_errors":
            draft=self._draft_joint();draft["enabled"]=self.error_enable.value;self.apply_errors(draft)
        elif key=="example":self.apply_errors(example_errors())
        elif key=="ideal":self.apply_errors(validate_robot_errors())
        elif key=="mode":
            settings=validate_settings({**self.settings,"mode":MODES[value]})
            self._stop_motion();self.settings=settings
            self.mode_ui.value=value
            self.sim.config["closed_loop"]=copy.deepcopy(settings)
            self._sync_method_fields()
            self.status_ui.content=f"已选择 {value}；开始执行会建立新记录。"
        elif key=="constraint":
            self.sim.execution.mode_ui.value=value
            self.sim.execution.dispatch("exec:mode",value)
            self.running=False
        elif key=="speed":
            self.sim.execution.speed_ui.value=value
            self.sim.execution.dispatch("exec:speed",value)
        elif key in {"measurement_valid","respect_optical","show_traces"}:
            self.settings=validate_settings({**self.settings,key:value})
            self.sim.config["closed_loop"]=copy.deepcopy(self.settings)
            if self.sensor:self.sensor.settings=self.settings
            if key!="show_traces" and self.active and self.sim.execution.playing:
                issue=self.measurement_problem()
                if issue:self.sim.execution.pause();self.status_ui.content="测量失效，已暂停："+issue
        elif key=="apply_settings":
            settings=validate_settings({**self.settings,**{k:h.value for k,h in self.fields.items()}})
            self._stop_motion();self.settings=settings
            self.sim.config["closed_loop"]=copy.deepcopy(settings)
            self.status_ui.content="闭环参数已应用，下次开始执行时生效。"
        elif key in {"plan","play"}:
            if not self.active:raise ValueError("请先选择开环观测或闭环控制方法")
            self.sim.stop();self.sim.tcp_drag.manual_stop()
            self.sim.execution.dispatch("exec:"+key)
            if key=="play" and not self.sim.execution.playing:
                self.status_ui.content=self.sim.execution.status_ui.content
        elif key=="stop":self.sim.execution.stop();self.running=False
        elif key=="export":self.export()
        if self.comparison.active:
            self.sim.config['closed_loop']={**copy.deepcopy(self.settings),"mode":self.comparison.original_settings['mode']}
        self._next_ui=0.;self.sim.dirty=True

    def clear(self):
        self.records.clear();self.count=0;self.sums[:]=0.;self.maxima[:]=0.
        self.elapsed=0.;self.remainder=0.;self.saturated=0;self.running=False
        self.nominal=self.plant=self.control=self.sensor=None
        self.reference.visible=False;self.measurement.visible=False
        for handle in self.traces.values():handle.visible=False
        self.chart.content=""

    def begin(self):
        self.clear()
        if not self.active:return
        plan=self.sim.execution.plan
        slopes=np.abs(np.diff(plan.arm_deg,axis=0))/np.diff(plan.distance_m)[:,None]
        self.max_ref_slope=float(np.max(slopes))
        self._check_reference_speed(self.sim.execution)
        self.nominal=RobotKinematics(self.sim.model)
        self.plant=RobotKinematics(self.sim.model,nominal=False)
        self.control=make_controller(self.nominal,self.settings)
        self.sensor=SimulatedPoseSensor(self.plant,self.settings)
        self.run_settings=copy.deepcopy(self.settings);self.run_errors=copy.deepcopy(self.errors)
        self.run_mode=self.sim.execution.mode
        self.running=True
        self.status_ui.content="正在入轨；到达轨迹起点后开始闭环采样。"

    def _check_reference_speed(self,execution):
        if self.settings["mode"] not in FEEDBACK_MODES:return
        allowed=.9*min(self.settings["joint_speed_deg_s"],
                       self.settings["joint_step_deg"]/(self.settings["period_ms"]/1000.))
        requested=self.max_ref_slope*execution.speed_mm_s/1000.
        if requested>allowed+1e-8:
            feed=1000.*allowed/max(self.max_ref_slope,1e-12)
            raise ValueError(f"参考轨迹需要 {requested:.1f}°/s，超过闭环关节速度预算。请将轨迹速度降至 {feed:.2f} mm/s 以下，或调整关节速度与增量上限（预留 10% 修正余量）。")

    def measurement_problem(self):
        if not self.settings["measurement_valid"]:return "仿真测量被设置为无效"
        if self.settings["respect_optical"]:
            det=self.sim.detection
            if not det.settings["occlusion"]:return "请开启光路检测，或关闭测量与光路的关联"
            result=det.result
            if result is None:return "等待光路检测结果，请稍后继续执行"
            if time.monotonic()-result["sampled"]>max(1.,3/det.settings["frequency_hz"]):return "光路检测结果已过期"
            if result["obstruction"] is None:return "光路检测不可用"
            if result["obstruction"].blocked:return "激光光路被遮挡"
            if not result["aligned"]:return "激光跟踪仪与 STS 尚未对准"
        return None

    def _record(self,execution,q,qref,desired,measured):
        actual=self.plant.pose(execution.plan.rail_m,q)
        baseline=self.plant.pose(execution.plan.rail_m,qref)
        err=pose_error(actual,desired);base=pose_error(baseline,desired)
        measured_error=pose_error(measured,desired)
        values=np.array([*err,*base]);self.count+=1
        self.sums+=values**2;self.maxima=np.maximum(self.maxima,values)
        self.records.append(dict(time_s=self.elapsed,distance_m=execution._distance,
            q=np.asarray(q).copy(),q_ref=qref.copy(),desired=desired.copy(),actual=actual,
            measured=measured.copy(),baseline=baseline,errors=values,measured_errors=measured_error))
        comparison=getattr(self,"comparison",None)
        if comparison is not None:comparison.record(self.records[-1])

    def advance(self,execution,dt):
        if not self.running or self.sensor is None:self.begin()
        try:self._check_reference_speed(execution)
        except ValueError as exc:
            execution.pause();self.status_ui.content="闭环已暂停："+str(exc)
            comparison=getattr(self,"comparison",None)
            if comparison is not None:comparison.fail(str(exc))
            self.remainder=0.;return
        issue=self.measurement_problem()
        if issue:
            execution.pause();self.status_ui.content="测量失效，已暂停："+issue
            self.remainder=0.;return
        self.remainder+=dt
        period=self.settings["period_ms"]/1000.
        length=float(execution.plan.distance_m[-1]);speed=execution.speed_mm_s/1000.
        while execution._distance<length:
            h=min(period,(length-execution._distance)/speed)
            if h<=1e-12:execution._distance=length;break
            if self.remainder+1e-12<h:break
            next_distance=min(length,execution._distance+speed*h)
            qref,desired=reference_at(execution.plan,self.nominal,execution._distance,execution.mode)
            qnext_ref,desired_next=reference_at(execution.plan,self.nominal,next_distance,execution.mode)
            q=np.asarray(self.sim.arm).copy()
            measured=self.sensor.read(execution.plan.rail_m,q)
            try:
                if self.settings["mode"] in FEEDBACK_MODES:
                    qnext,info=self.control.step(execution.plan.rail_m,q,measured,desired,desired_next,qnext_ref,h)
                    self.saturated+=int(info["saturated"])
                else:qnext=qnext_ref
            except (ValueError,np.linalg.LinAlgError) as exc:
                execution.pause();self.status_ui.content="闭环已暂停："+str(exc)
                comparison=getattr(self,"comparison",None)
                if comparison is not None:comparison.fail(str(exc))
                self.remainder=0.;return
            self._record(execution,q,qref,desired,measured)
            execution._command(qnext);execution._distance=next_distance
            self.elapsed+=h;self.remainder=max(0.,self.remainder-h)
        if execution._distance>=length:
            qref,desired=reference_at(execution.plan,self.nominal,length,execution.mode)
            measured=self.sensor.read(execution.plan.rail_m,self.sim.arm)
            self._record(execution,self.sim.arm,qref,desired,measured)
            self.running=False
        if self.records:self._show_metrics()

    def _show_metrics(self):
        r=self.records[-1];a=r["errors"];rms=np.sqrt(self.sums/self.count)
        mode=CONTROLLER_LABELS[self.run_settings["mode"]]
        self.status_ui.content=(f"**{mode} · 仿真时间 {self.elapsed:.3f} s**\n\n"
            f"实际 TCP 误差：**{a[0]:.4f} mm / {a[1]:.4f}°**\n\n"
            f"同点开环参考：{a[2]:.4f} mm / {a[3]:.4f}°\n\n"
            f"实际 RMS：{rms[0]:.4f} mm / {rms[1]:.4f}°；最大位置误差 {self.maxima[0]:.4f} mm\n\n"
            f"开环参考 RMS：{rms[2]:.4f} mm / {rms[3]:.4f}°\n\n"
            f"测量误差：{r['measured_errors'][0]:.4f} mm / {r['measured_errors'][1]:.4f}°；限幅 {self.saturated} 次")

    def update(self):
        now=time.monotonic()
        if now<self._next_ui:return
        self._next_ui=now+.15
        self.comparison.update_ui()
        execution=self.sim.execution
        self.constraint_ui.value=execution.mode_ui.value
        self.speed_ui.value=execution.speed_mm_s
        self.run_button.label="暂停本轮执行" if execution.playing else ("继续本轮执行" if execution.paused else "开始本轮执行")
        if self.sim.model.tcp_spec is not None:
            nominal=RobotKinematics(self.sim.model).pose(self.sim.rail,self.sim.arm)
            actual=self.sim.model.tcp_transform
            p,r=pose_error(actual,nominal)
            self.error_status.content=(f"{'已启用实际模型偏差' if self.errors['enabled'] else '理想参数'} · 同一关节指令\n\n"
                                       f"TCP 位置差 **{p:.4f} mm**，姿态差 **{r:.4f}°**")
        show=self.active and self.settings["show_traces"] and bool(self.records)
        self.reference.visible=show;self.measurement.visible=show
        if self.records:
            last=self.records[-1]
            self.reference.position=last["desired"][:3,3];self.reference.wxyz=matrix_to_wxyz(last["desired"][:3,:3])
            self.measurement.position=last["measured"][:3,3]
            records=list(self.records);stride=max(1,len(records)//1500);points=records[::stride]
            if points[-1] is not records[-1]:points.append(records[-1])
            for key,handle in self.traces.items():
                handle.visible=show and len(points)>1
                if handle.visible:
                    xyz=np.asarray([r[key][:3,3] for r in points],np.float32)
                    handle.points=np.stack([xyz[:-1],xyz[1:]],axis=1)
            self.chart.content=self._chart(records)
        else:
            for handle in self.traces.values():handle.visible=False

    def _chart(self,records):
        items=records[::max(1,len(records)//240)]
        if items[-1] is not records[-1]:items.append(records[-1])
        start=items[0]["time_s"];span=max(1e-6,items[-1]["time_s"]-start)
        panels=[]
        for index,label in ((0,"位置误差 / mm"),(1,"姿态误差 / °")):
            top=max(.001,max(max(r["errors"][index],r["errors"][index+2]) for r in items))*1.12
            lines=[]
            for offset,color in ((2,"#8c98a4"),(0,"#e25032")):
                pts=" ".join(f'{38+290*(r["time_s"]-start)/span:.2f},{130-100*r["errors"][index+offset]/top:.2f}' for r in items)
                lines.append(f'<polyline fill="none" stroke="{color}" stroke-width="1.8" points="{pts}"/>')
            panels.append(f'<svg viewBox="0 0 350 158" style="width:100%;background:#fafcfe"><text x="12" y="17" font-size="12">{label}</text><path d="M38 28V130H330" fill="none" stroke="#cad2db"/><text x="3" y="36" font-size="10">{top:.3g}</text><text x="22" y="133" font-size="10">0</text>'+''.join(lines)+f'<text x="38" y="149" font-size="10">{start:.2f}s</text><text x="284" y="149" font-size="10">{items[-1]["time_s"]:.2f}s</text></svg>')
        return '<div style="font:12px sans-serif;color:#344354">红：实际误差　灰：同点开环参考</div>'+''.join(panels)

    def export(self):
        if not self.records:raise ValueError("还没有闭环或开环观测记录")
        path=Path(self.export_ui.value.strip().strip('"')).expanduser().resolve()
        if path.suffix.lower()!=".csv":raise ValueError("闭环记录文件应为 .csv")
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open("w",encoding="utf-8-sig",newline="") as f:
            writer=csv.writer(f);writer.writerow(trace_fields())
            for r in self.records:
                writer.writerow(trace_row(r))
        metadata=dict(source="simulated_world_tcp",controller=CONTROLLER_LABELS[self.run_settings["mode"]],
                      controller_id=self.run_settings["mode"],controller_source=CONTROLLER_SOURCES[self.run_settings["mode"]],
                      settings=self.run_settings,robot_parameter_errors=self.run_errors,constraint=self.run_mode,
                      samples_total=self.count,samples_exported=len(self.records),
                      dropped_oldest_samples=self.count-len(self.records),
                      rms_actual_mm_deg=np.sqrt(self.sums[:2]/self.count).tolist(),
                      rms_open_loop_reference_mm_deg=np.sqrt(self.sums[2:]/self.count).tolist(),
                      baseline="same path sample, uncorrected nominal joint command through identical plant")
        path.with_suffix(".json").write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding="utf-8")
        self.sim.feedback.content=f"已导出闭环记录：{path}（附参数与统计 JSON）"
