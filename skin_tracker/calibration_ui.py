"""System calibration workflow. MATLAB runs in an isolated process, never in render()."""
from __future__ import annotations

import copy
from pathlib import Path
import time

import numpy as np

from .calibration import (METHODS,SELECTIONS,validate_calibration,make_dataset,scene_fingerprint,
    observation_world_points,CalibrationJob,read_json,result_html,parameter_html,export_report)
from .config import atomic_json
from .menu_layout import menu_folder,menu_help


FIELDS=[('candidates','候选位姿数',10,1000,1),('selected','优选位姿数',10,1000,1),
        ('validation','独立验证位姿数',10,1000,1),('seed','标定随机种子',0,2**32-1,1),
        ('noise_position_mm','标定测量平移噪声 σ / mm',0,10,.001),
        ('noise_rotation_deg','标定测量旋转噪声 σ / °',0,5,.001),
        ('iterations','标定 LM 迭代上限',1,500,1),('exchange_passes','位姿交换次数上限',0,100,1),
        ('characteristic_length_mm','标定特征长度 / mm',1,10000,10),
        ('d_retention','D 信息保留比例',.001,1,.001),('conditional_lambda','条件信息权重 λ',0,100,.01),
        ('icoa_population','ICOA 种群数',4,200,1),('icoa_iterations','ICOA 迭代上限',1,2000,1)]
NOISE={'论文 SE(3) 左乘噪声':'left_se3','位置与姿态独立噪声':'independent'}


class SystemCalibration:
    def __init__(self,sim):
        self.sim=sim;self.settings=validate_calibration(sim.config.get('system_calibration'))
        self.data=None;self.job=None;self.result=None;self.directory=None;self._next_tick=0.;self._stamp=None
        self.preview_ids=None
        if self.settings['last_result']:
            path=Path(self.settings['last_result'])
            self.result=read_json(path/'result.json');self.directory=path if self.result else None
        self.gui()
        self.cloud=sim.server.scene.add_point_cloud('/calibration/candidates',np.zeros((1,3)),np.array([[35,145,225]],np.uint8),point_size=.009,visible=False)
        self.selected_cloud=sim.server.scene.add_point_cloud('/calibration/selected',np.zeros((1,3)),np.array([[238,152,29]],np.uint8),point_size=.015,visible=False)
        self.update_results()
        if self.result:self.status.content='已读取历史标定结果，对应当时的场景快照。'

    @property
    def active(self):return self.job is not None and not self.job.done

    def gui(self):
        sim=self.sim;g=sim.server.gui;s=self.settings
        with menu_folder(sim,'系统参数标定',expand_by_default=True):
            self.method=g.add_dropdown('标定方法',list(METHODS),initial_value=next(k for k,v in METHODS.items() if v==s['method']))
            self.selection=g.add_dropdown('标定位姿优选方法',list(SELECTIONS),initial_value=next(k for k,v in SELECTIONS.items() if v==s['selection']))
            self.fields={}
            for key,label,lo,hi,step in FIELDS[:4]:
                self.fields[key]=g.add_number(label,s[key],min=lo,max=hi,step=step)
            sim.button('生成标定测量数据','cal:generate')
            self.start=sim.button('执行系统标定','cal:run',color='teal')
            self.compare_methods=sim.button('对比全部标定方法','cal:methods')
            self.compare_selections=sim.button('对比全部位姿优选','cal:selections')
            self.stop_button=sim.button('停止标定计算','cal:stop',disabled=True)
            self.progress=g.add_progress_bar(0.)
            self.status=g.add_markdown('选择方法并生成仿真测量，或直接执行标定。')
            g.add_markdown('初始化使用全部候选测量；入选位姿用于后续拟合。候选池仅按关节限位采样。')
            self.result_choice=sim.watch(g.add_dropdown('标定结果条目',['暂无结果']),'cal:result_select')
            self.preview=g.add_number('标定位姿预览序号',1,min=1,max=1000,step=1)
            sim.button('定位到标定位姿','cal:preview')
            self.show=sim.watch(g.add_checkbox('显示标定候选点',True),'cal:show')
            sim.button('导出标定报告','cal:export')
            self.table=g.add_html('')
            self.details=g.add_html('')
            menu_help(sim,'A(q)X=YB：A 为基座到法兰，X 为法兰到 STS 固定参考系，Y 为基座到跟踪仪测量系。STS 采用两轴零位的光学参考，仿真测量视为已完成主动靶标两轴补偿。')
            menu_help(sim,'候选池在当前关节角附近按限位采样，未做碰撞或遮挡筛选。AX=YB 初始化使用全部候选测量；优选数是后续拟合预算。独立验证集不参与初始化、选姿或求解。标定结果不覆盖物理真值或原始 URDF。')
            with g.add_folder('标定求解与算法来源',expand_by_default=False):
                for key,label,lo,hi,step in FIELDS[6:]:self.fields[key]=g.add_number(label,s[key],min=lo,max=hi,step=step)
                self.source=g.add_text('标定算法工程目录',s['source_root'])
                self.matlab=g.add_text('MATLAB 可执行文件',s['matlab_path'])
        with menu_folder(sim,'标定测量与手眼误差',expand_by_default=True):
            self.noise=g.add_dropdown('标定测量噪声模型',list(NOISE),initial_value=next(k for k,v in NOISE.items() if v==s['noise_model']))
            for key,label,lo,hi,step in FIELDS[4:6]:self.fields[key]=g.add_number(label,s[key],min=lo,max=hi,step=step)
            self.vectors={}
            for key,label in (('x_translation_mm','实际手眼 X 平移偏差 / mm'),('x_rotation_deg','实际手眼 X 转角偏差 / °'),
                              ('y_translation_mm','实际测量系 Y 平移偏差 / mm'),('y_rotation_deg','实际测量系 Y 转角偏差 / °')):
                self.vectors[key]=g.add_vector3(label,tuple(s[key]),step=.01)
            self.ranges=[g.add_number(f'A{i+1} 标定采样半宽 / °',s['sample_half_range_deg'][i],min=.1,max=360.,step=1.) for i in range(6)]
            sim.button('应用标定测量设置','cal:settings')
            g.add_markdown('机器人几何误差请在“标定 → 机器人参数偏差”中设置；与闭环模块共用实际模型。')
            menu_help(sim,'X/Y 偏差右乘在名义变换后，仅作用于合成标定测量，单位 mm / 固定轴 XYZ °。不会移动 STS 网格。SE(3) 左乘噪声沿用论文：旋转噪声会耦合观测点位置；选择独立噪声可直接指定光学中心坐标噪声。')

    def read_settings(self):
        s=copy.deepcopy(self.settings)
        s.update({k:h.value for k,h in self.fields.items()})
        s.update({k:list(h.value) for k,h in self.vectors.items()})
        s.update(method=METHODS[self.method.value],selection=SELECTIONS[self.selection.value],noise_model=NOISE[self.noise.value],
            source_root=self.source.value.strip().strip('"'),matlab_path=self.matlab.value.strip().strip('"'),sample_half_range_deg=[h.value for h in self.ranges])
        return validate_calibration(s)

    def store_settings(self):
        self.sim.config['system_calibration']=copy.deepcopy(self.settings)

    def generate(self):
        if self.active:raise ValueError('请先停止当前标定计算')
        self.settings=self.read_settings()
        self.data=make_dataset(self.sim,self.settings);self.preview_ids=None
        self.cloud.points=observation_world_points(self.data)
        self.cloud.colors=np.tile(np.array([[35,145,225]],np.uint8),(len(self.cloud.points),1))
        self.cloud.visible=self.show.value;self.selected_cloud.visible=False
        self.store_settings()
        self.status.content=f"已生成 {self.settings['candidates']} 个候选和 {self.settings['validation']} 个独立验证位姿。导轨固定 {self.data['rail']:.3f} m。"

    def run(self,kind):
        if self.active:raise ValueError('标定正在计算')
        self.sim.stop();self.sim.execution.manual_stop('进入系统参数标定，请重新规划后执行。');self.sim.tcp_drag.manual_stop()
        current=self.read_settings()
        # Reuse a pool for fair comparisons; changed scene/settings require regeneration.
        old={k:v for k,v in (self.data['settings'] if self.data else {}).items() if k not in ('method','selection','last_result')}
        new={k:v for k,v in current.items() if k not in ('method','selection','last_result')}
        if self.data is None or self.data['fingerprint']!=scene_fingerprint(self.sim) or old!=new:self.generate()
        self.settings=current;self.data['settings']=copy.deepcopy(current)
        self.job=CalibrationJob(self.data,kind);self.directory=self.job.directory;self.result=None;self._stamp=None
        self.settings['last_result']=str(self.directory);self.store_settings()
        self.start.disabled=self.compare_methods.disabled=self.compare_selections.disabled=True
        self.stop_button.disabled=False;self.progress.value=0.;self.progress.animated=True
        self.status.content='正在启动 MATLAB，执行原始标定 / 优选算法。'
        self.sim.persist_settings('标定设置已保存')
        self.update_results()

    def before_action(self,action):
        # A worker owns a frozen dataset; a changed physical scene cancels it.
        changing=action in {'load','robot_base_apply','target_mount','receiver_axis','tracker','tracker_axis',
            'loop:apply_errors','loop:example','loop:ideal','rail','station','go_station','play','timeline','reset','robot_zero',
            'exec:play','loop:play','compare:start','paths:goto','paths:move'} or action.startswith(('joint:','drag:'))
        if changing:
            if self.active:self.cancel('场景或机器人状态改变，已中止标定')
            self.cloud.visible=False;self.selected_cloud.visible=False
            self.data=None;self.preview_ids=None

    def cancel(self,message='用户停止标定计算'):
        if self.active:
            self.job.cancel();self.job.poll()
            self.result=read_json(self.directory/'result.json',dict(rows=[]))
            self.result['status']='cancelled';atomic_json(self.result,self.directory/'result.json')
            export_report(self.directory,self.result)
            self.status.content=message+'；已完成条目保留，剩余方法未完成。'
        self.finish_controls();self.update_results()

    def finish_controls(self):
        self.start.disabled=self.compare_methods.disabled=self.compare_selections.disabled=False
        self.stop_button.disabled=True;self.progress.animated=False

    def tick(self):
        if time.monotonic()<self._next_tick:return
        self._next_tick=time.monotonic()+.3
        self.table.visible=self.sim.menu.settings['mode']!='compact'
        self.details.visible=self.table.visible
        if not self.active:return
        code=self.job.poll();p=read_json(self.directory/'progress.json',{})
        if p:
            self.progress.value=p['finished']/max(1,p['total'])
            self.status.content=f"已完成 {p['finished']} / {p['total']}：{p['message']}"
        path=self.directory/'result.json'
        if path.exists() and path.stat().st_mtime_ns!=self._stamp:
            result=read_json(path)
            if result is not None:
                self.result=result;self._stamp=path.stat().st_mtime_ns;self.update_results()
        if code is not None:
            self.finish_controls()
            if code!=0:
                raw=(self.directory/'matlab.log').read_bytes()
                try:log=raw.decode('utf-8')[-2200:]
                except UnicodeDecodeError:log=raw.decode('gb18030',errors='replace')[-2200:]
                self.status.content='MATLAB 计算失败，日志：\n\n'+log
                self.result=self.result or dict(rows=[]);self.result['status']='failed'
                atomic_json(self.result,path)
            else:
                rows=self.rows();failed=sum(r['status']!='complete' for r in rows)
                self.status.content=f'标定计算结束：{len(rows)-failed} 项完成，{failed} 项失败。可导出报告。'
                self.progress.value=1.
            if self.result:export_report(self.directory,self.result)
            self.update_results()

    def rows(self):
        rows=(self.result or {}).get('rows',[])
        return [rows] if isinstance(rows,dict) else rows

    def update_results(self):
        self.result_html=result_html(self.result);self.table.content=self.result_html
        self.entries={f"{i+1} · {next((k for k,v in METHODS.items() if v==r['method']),r['method'])} · {next((k for k,v in SELECTIONS.items() if v==r['selection']),r['selection'])}":r for i,r in enumerate(self.rows())}
        options=list(self.entries) or ['暂无结果'];old=self.result_choice.value
        self.result_choice.options=options;self.result_choice.value=old if old in options else options[-1]
        self.select_result()

    def select_result(self):
        row=self.entries.get(self.result_choice.value)
        self.parameter_html=parameter_html(row);self.details.content=self.parameter_html
        self.preview_ids=None
        if row and row.get('selected_ids') and self.data is not None:
            # Old result rows must never index a newly generated pool.
            request=read_json(self.directory/'request.json',{}) if self.directory else {}
            npz=self.directory/'dataset.npz' if self.directory else None
            if request.get('scene_fingerprint')==self.data['fingerprint'] and npz and npz.is_file():
                with np.load(npz) as saved:
                    same=np.array_equal(saved['qCalControllerDeg'],self.data['arrays']['qCalControllerDeg'])
                if same:self.preview_ids=np.asarray(row['selected_ids'],int).reshape(-1)-1
        if self.preview_ids is not None:
            points=observation_world_points(self.data)[self.preview_ids];self.selected_cloud.points=points
            self.selected_cloud.colors=np.tile(np.array([[238,152,29]],np.uint8),(len(points),1))
        if hasattr(self,'selected_cloud'):self.selected_cloud.visible=self.show.value and self.preview_ids is not None

    def dispatch(self,action,value):
        key=action.removeprefix('cal:')
        if key=='generate':self.generate();self.sim.persist_settings('标定数据设置已应用')
        elif key in ('run','methods','selections'):self.run('single' if key=='run' else key)
        elif key=='stop':self.cancel()
        elif key=='settings':
            if self.active:self.cancel('标定测量设置改变')
            self.settings=self.read_settings();self.store_settings();self.data=None;self.preview_ids=None
            self.cloud.visible=self.selected_cloud.visible=False
            self.sim.persist_settings('标定测量与手眼误差已应用')
        elif key=='show':
            self.cloud.visible=bool(value) and self.data is not None
            self.selected_cloud.visible=bool(value) and self.preview_ids is not None
        elif key=='result_select':self.select_result()
        elif key=='preview':
            if self.active:raise ValueError('请等待或停止标定计算后再预览机器人位姿')
            if self.data is None:raise ValueError('请先生成当前场景的标定数据')
            index=int(self.preview.value)-1;ids=self.preview_ids
            size=len(ids) if ids is not None else len(self.data['arrays']['qCal'])
            if not 0<=index<size:raise ValueError(f'预览序号应为 1～{size}')
            self.sim.stop();self.sim.execution.manual_stop();self.sim.tcp_drag.manual_stop()
            self.sim.rail=self.data['rail'];self.sim.arm=self.data['arrays']['qCalControllerDeg'][index if ids is None else ids[index]].copy()
            self.sim.phase='标定位姿预览';self.sim.dirty=True
        elif key=='export':
            if not self.result:raise ValueError('尚无标定结果')
            export_report(self.directory,self.result)
            if value is not None and hasattr(value,'send_file_download'):
                value.send_file_download('system_calibration_report.html',(self.directory/'report.html').read_bytes())
            self.sim.feedback.content=f'标定报告、逐点验证 CSV、参数 JSON / MAT：`{self.directory}`'

    def close(self):
        if self.active:self.cancel('场景关闭，标定已停止')
