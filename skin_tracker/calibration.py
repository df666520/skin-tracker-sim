"""Scene-grounded calibration data and isolated execution of the user's MATLAB methods.

All transforms sent to MATLAB use mm, rotations use rad, twists are [v; w].
Truth is used ONLY to synthesize observations and score held-out predictions.
The fitting code receives nominal geometry, encoder angles and observations.
"""
from __future__ import annotations

import copy
import csv
import hashlib
import html
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
import uuid
import warnings

import numpy as np
from scipy.io import savemat
from scipy.linalg import expm
from scipy.spatial.transform import Rotation

from .config import ROOT, atomic_json
from .trajectory import RobotKinematics
from .closed_loop import skew

METHODS={"未标定":"uncalibrated","仅手眼标定":"handeye_only",
         "手眼后运动学标定":"handeye_then_kinematics","MDH-ICOA（位姿 / 固定 Y）":"mdh_pose_icoa",
         "PoE 运动学与手眼同步标定":"poe_joint"}
SELECTIONS={"随机位姿":"random","D 最优贪心":"d_opt_greedy","D 最优交换":"d_opt_exchange",
            "条件信息（加权）":"conditional","条件信息（无权）":"conditional_unweighted",
            "弱谱优选":"weak_spectrum","Mitchell DETMAX":"mitchell","Jia 离散优选":"jia"}
_bundled_source = ROOT/"vendor/robot_calibration"
DEFAULTS=dict(source_root=str(_bundled_source if _bundled_source.is_dir() else ROOT.parent/"robot calibration"),
    matlab_path=r"D:\Program Files\MATLAB\R2026a\bin\matlab.exe",
    method="poe_joint",selection="weak_spectrum",seed=42,candidates=80,selected=30,validation=40,
    iterations=50,exchange_passes=5,icoa_population=40,icoa_iterations=200,
    noise_position_mm=.02,noise_rotation_deg=.002,noise_model="left_se3",
    x_translation_mm=[0.,0.,0.],x_rotation_deg=[0.,0.,0.],
    y_translation_mm=[0.,0.,0.],y_rotation_deg=[0.,0.,0.],
    characteristic_length_mm=1000.,d_retention=.98,conditional_lambda=.1,
    sample_half_range_deg=[70.,25.,50.,90.,60.,90.],last_result="")


def validate_calibration(value=None):
    if value is None:value={}
    if not isinstance(value,dict) or set(value)-set(DEFAULTS):
        raise ValueError("system_calibration 包含未知选项")
    s=copy.deepcopy(DEFAULTS);s.update(copy.deepcopy(value))
    for key,choices in (("method",METHODS.values()),("selection",SELECTIONS.values()),
                        ("noise_model",("left_se3","independent"))):
        if s[key] not in choices:raise ValueError(f"无效标定设置：{key}")
    for key,lo,hi in (("seed",0,2**32-1),("candidates",10,1000),("selected",10,1000),
        ("validation",10,1000),("iterations",1,500),("exchange_passes",0,100),
        ("icoa_population",4,200),("icoa_iterations",1,2000)):
        v=s[key]
        if isinstance(v,bool) or not isinstance(v,(int,float)) or not np.isfinite(v) or int(v)!=v or not lo<=v<=hi:
            raise ValueError(f"{key} 必须为 {lo}～{hi} 的整数")
        s[key]=int(v)
    if s['selected']>s['candidates']:raise ValueError("入选数不能超过候选数")
    for key,lo,hi in (("noise_position_mm",0,10),("noise_rotation_deg",0,5),
        ("characteristic_length_mm",1,10000),("d_retention",.001,1),("conditional_lambda",0,100)):
        v=s[key]
        if isinstance(v,bool) or not isinstance(v,(int,float)) or not np.isfinite(v) or not lo<=v<=hi:
            raise ValueError(f"{key} 必须在 {lo}～{hi} 内")
    for key,n,limit in (("x_translation_mm",3,100),("y_translation_mm",3,100),
        ("x_rotation_deg",3,10),("y_rotation_deg",3,10),("sample_half_range_deg",6,360)):
        a=np.asarray(s[key],float)
        if a.shape!=(n,) or not np.isfinite(a).all() or np.any(np.abs(a)>limit):
            raise ValueError(f"{key} 需要 {n} 个有限数值，绝对值不超过 {limit}")
        if key=="sample_half_range_deg" and np.any(a<=0):raise ValueError("各轴采样半宽必须为正")
        s[key]=a.tolist()
    for key in ("source_root","matlab_path","last_result"):
        if not isinstance(s[key],str):raise ValueError(f"{key} 必须是路径字符串")
    return s


def pose_mm(translation,angles):
    T=np.eye(4);T[:3,:3]=Rotation.from_euler('xyz',angles,degrees=True).as_matrix()
    T[:3,3]=translation
    return T


def mm(T):
    T=np.array(T,copy=True);T[:3,3]*=1000;return T


def flange_kinematics(model,nominal):
    flange=model.config.get('robot_metadata',{}).get('flange_link','flange')
    proxy=copy.copy(model)
    proxy.config=copy.deepcopy(model.config)
    proxy.set_tcp(dict(parent_link=flange,xyz_m=[0.,0.,0.],rpy_deg=[0.,0.,0.]))
    return RobotKinematics(proxy,nominal=nominal),flange


def extract_poe(kin,rail,qref,base_world):
    T=np.eye(4);p=np.zeros((3,6));w=np.zeros((3,6));inv=np.linalg.inv(base_world)
    for origin,index,axis,_,_ in kin._chain:
        T=T@origin
        if index<0:T[:3,3]+=T[:3,:3]@(axis*rail)
        else:
            local=inv@T;p[:,index]=local[:3,3]*1000;w[:,index]=local[:3,:3]@axis
            T[:3,:3]=T[:3,:3]@Rotation.from_rotvec(axis*np.deg2rad(qref[index])).as_matrix()
    return np.vstack((np.cross(p.T,w.T).T,w)),mm(inv@T@kin._tip)


def poe_poses(xi,M,q):
    poses=np.repeat(np.eye(4)[None],len(q),axis=0)
    for j in range(6):
        w=xi[3:,j];p=np.cross(w,xi[:3,j]);W=skew(w)
        theta=q[:,j];R=np.eye(3)+np.sin(theta)[:,None,None]*W+(1-np.cos(theta))[:,None,None]*(W@W)
        E=np.repeat(np.eye(4)[None],len(q),axis=0);E[:,:3,:3]=R;E[:,:3,3]=p-np.einsum('nij,j->ni',R,p)
        poses=poses@E
    return poses@M


def scene_fingerprint(sim):
    c=sim.config
    fields={k:c.get(k) for k in ('robot_urdf','arm_joints','robot_base_rpy_deg','robot_parameter_errors','rail_installation',
                                'attached_target','tracker_mechanism')}
    fields.update(rail=float(sim.rail),tracker=np.asarray(sim.tracker).tolist())
    # Head angles and colors do not change the rigid calibration frames.
    for key in ('attached_target','tracker_mechanism'):
        if fields.get(key):fields[key]={k:v for k,v in fields[key].items() if k not in ('appearance','initial_joint_deg','auto_aim')}
    return hashlib.sha256(json.dumps(fields,sort_keys=True).encode()).hexdigest()


def make_dataset(sim,settings):
    s=validate_calibration(settings);model=sim.model
    nominal,flange=flange_kinematics(model,True);plant,_=flange_kinematics(model,False)
    base_link=(model.urdf.joint_map[model.base_joint].child if model.base_joint else
               model.urdf.joint_map[model.config['arm_joints'][0]].parent)
    base=model.transform(base_link).copy();rail=float(sim.rail);ref=model.reference_zero_deg()
    xi,M=extract_poe(nominal,rail,ref,base);actual_xi,actual_M=extract_poe(plant,rail,ref,base)
    if model.optics is None:raise ValueError("系统标定需要已配置光学坐标系的 STS")
    parent=model.config['attached_target']['parent_link']
    X=mm(np.linalg.inv(model.transform(flange))@model.transform(parent)@model.optics.pose(np.eye(4),[0.,0.]))
    tracker=np.eye(4);tracker[:3,3]=sim.tracker
    Y=mm(np.linalg.inv(base)@tracker)
    Xtrue=X@pose_mm(s['x_translation_mm'],s['x_rotation_deg'])
    Ytrue=Y@pose_mm(s['y_translation_mm'],s['y_rotation_deg'])
    rng=np.random.default_rng(s['seed']);center=np.asarray(sim.arm,float)
    half=np.asarray(s['sample_half_range_deg']);lo=np.maximum(np.rad2deg(nominal.lower_rad),center-half)
    hi=np.minimum(np.rad2deg(nominal.upper_rad),center+half)
    if np.any(hi-lo<1.):raise ValueError("候选关节范围过窄，无法形成充分激励")
    qdeg=rng.uniform(lo,hi,(s['candidates'],6));valdeg=rng.uniform(lo,hi,(s['validation'],6))
    q=np.deg2rad(qdeg-ref);qval=np.deg2rad(valdeg-ref)
    A=poe_poses(xi,M,q);At=poe_poses(actual_xi,actual_M,q);Av=poe_poses(actual_xi,actual_M,qval)
    # Contract checks protect mm/m, joint signs, and controller-zero conversions.
    for i in (0,len(q)-1):
        if not np.allclose(mm(np.linalg.inv(base)@plant.pose(rail,qdeg[i])),At[i],atol=1e-8):
            raise ValueError("URDF 与标定 PoE 运动学坐标转换不一致")
    truth=np.linalg.inv(Ytrue)@At@Xtrue;validation=np.linalg.inv(Ytrue)@Av@Xtrue
    measured=truth.copy()
    noise=rng.normal(size=(len(q),6))*np.array([s['noise_position_mm']]*3+[np.deg2rad(s['noise_rotation_deg'])]*3)
    for i,e in enumerate(noise):
        if s['noise_model']=='left_se3':
            H=np.zeros((4,4));H[:3,:3]=skew(e[3:]);H[:3,3]=e[:3];measured[i]=expm(H)@truth[i]
        else:
            measured[i,:3,3]+=e[:3];measured[i,:3,:3]=Rotation.from_rotvec(e[3:]).as_matrix()@truth[i,:3,:3]
    arrays=dict(xi_nom=xi,xi_true=actual_xi,M_fixed=M,M_true=actual_M,X_nom=X,Y_nom=Y,X_true=Xtrue,Y_true=Ytrue,
        qCal=q,qVal=qval,qCalControllerDeg=qdeg,qValControllerDeg=valdeg,q_reference_deg=ref,
        Acal=A,Bcal_true=truth,Bcal_meas=measured,Bval_true=validation,base_world=base)
    return dict(arrays=arrays,settings=s,rail=rail,fingerprint=scene_fingerprint(sim),scene=copy.deepcopy(sim.config))


def observation_world_points(data):
    a=data['arrays'];world=a['base_world'].copy();world[:3,3]*=1000
    return (world@a['Y_true']@a['Bcal_true'])[:,:3,3]/1000


DEPENDENCIES=('compared_method','KR300_joint_handeye_simulation','KR300_method_comparison',
    'KR300_method_comparison/KR300_lambda_strategy_validation_v6','KR300_HTM_simulation_full/POE2DH',
    'compared_method_pose_selection','compared_method_pose_selection/KR300_Literature_Comparison')


def prepare_run(data,kind):
    if kind not in ('single','methods','selections'):raise ValueError('未知标定实验类型')
    s=data['settings'];root=Path(s['source_root']);exe=Path(s['matlab_path'])
    if not exe.is_file():raise ValueError(f"找不到 MATLAB：{exe}")
    source=root/'KR300_joint_handeye_simulation/runJointHandeyeCase.m'
    for path in (source,root/'compared_method/runPoseICOACase.m',root/'compared_method/estimateNominalAXYB.m',
                 root/'compared_method_pose_selection/selectWeakSpectrumPoseSet.m'):
        if not path.is_file():raise ValueError(f"标定源代码不完整：{path}")
    original=source.read_text(encoding='utf-8-sig')
    marker='function printEvaluation(ev, fmt)'
    if marker not in original or 'function [xi_est,xi_x_est,Y_est,history] = solveCalibrationByMode' not in original:
        raise ValueError('原算法接口已变化，请更新标定适配器后再运行')
    directory=ROOT/'outputs/system_calibration'/(time.strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:8])
    directory.mkdir(parents=True)
    wrapper=Path(__file__).with_name('calibration_bridge.m').read_text(encoding='utf-8')
    (directory/'sceneCalibrationBridge.m').write_text(wrapper+'\n'+original[original.index(marker):],encoding='utf-8')
    hashes={}
    # Snapshot the .m dependencies so a run cannot mix edits to external code.
    for relative in DEPENDENCIES:
        src=root/relative;dest=directory/'source'/relative;dest.mkdir(parents=True,exist_ok=True)
        for p in src.glob('*.m'):
            shutil.copy2(p,dest/p.name);hashes[str(p.relative_to(root))]=hashlib.sha256(p.read_bytes()).hexdigest()
    # The source DH converter uses an absolute 1e-12 orthogonality check even
    # after millimetre-scale adjoint transforms. Project roundoff only; keep
    # the source untouched and record this adapter in the experiment manifest.
    conversion=directory/'source/KR300_HTM_simulation_full/POE2DH/POE2DH_Joint.m'
    content=conversion.read_text(encoding='utf-8-sig')
    needle="if abs(norm(w)-1)>DELTA"
    if needle not in content:raise ValueError('POE2DH 接口已变化，无法进行浮点一致性检查')
    guard="""% Scene adapter: remove floating-point screw-pitch residue only.
if abs(norm(w)-1)<1e-10 && abs(w'*v)<1e-10*max(1,norm(v))
    w=w/norm(w);v=v-w*(w'*v);
    [~,pivot]=max(abs(w));other=setdiff(1:3,pivot);
    v(pivot)=-sum(w(other).*v(other))/w(pivot);
end
"""
    conversion.write_text(content.replace(needle,guard+needle,1),encoding='utf-8')
    arrays={k:(v.transpose(1,2,0) if v.ndim==3 else v) for k,v in data['arrays'].items()}
    savemat(directory/'dataset.mat',arrays)
    np.savez_compressed(directory/'dataset.npz',**data['arrays'])
    jobs=([dict(method=m,selection=s['selection']) for m in METHODS.values()] if kind=='methods' else
          [dict(method=s['method'],selection=p) for p in SELECTIONS.values()] if kind=='selections' else
          [dict(method='uncalibrated',selection=s['selection']),dict(method=s['method'],selection=s['selection'])])
    jobs=list({(j['method'],j['selection']):j for j in jobs}.values())
    request=dict(settings=s,jobs=jobs,source_hashes=hashes,scene_fingerprint=data['fingerprint'],rail_m=data['rail'],
        executed_source_hashes={str(p.relative_to(directory)):hashlib.sha256(p.read_bytes()).hexdigest()
                                for p in directory.rglob('*.m')},
        adapters=['scene URDF to base-frame PoE, mm/rad and reference-angle conversion',
                  'POE2DH_Joint roundoff-only unit-axis / zero-pitch projection; original source untouched'],
        protocol={'unit':'mm/rad','equation':'A(q) X = Y B',
            'measurement_frame':'STS optical reference at zero gimbal angles, after ideal gimbal compensation',
            'initialization':'AX=YB uses ALL candidate measured poses, validation never used',
            'validation':'independently sampled poses, noise-free observation origin distance + rotation angle',
            'gauge':'M_fixed held nominal; effective X can absorb home/tool errors; do not claim unique encoder offsets',
            'feasibility':'joint limits only; no collision or optical feasibility filtering',
            'plant':'same applied URDF geometric errors as scene; X/Y offsets affect synthetic measurements only'})
    atomic_json(request,directory/'request.json');atomic_json(data['scene'],directory/'scene.json')
    for key,qkey in (('candidates','qCalControllerDeg'),('validation','qValControllerDeg')):
        with (directory/(key+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.writer(f);w.writerow(['id',*[f'A{i}_deg' for i in range(1,7)]]);w.writerows([i+1,*row] for i,row in enumerate(data['arrays'][qkey]))
    return directory


class CalibrationJob:
    def __init__(self,data,kind):
        self.directory=prepare_run(data,kind);self.done=False;self.cancelled=False;self.log=None
        expression="addpath('"+str(self.directory).replace("'","''")+"'); sceneCalibrationBridge('"+str(self.directory).replace("'","''")+"')"
        self.log=(self.directory/'matlab.log').open('w',encoding='utf-8')
        try:
            self.process=subprocess.Popen([data['settings']['matlab_path'],'-batch',expression],cwd=self.directory,
                stdout=self.log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
        except Exception:
            self.log.close();raise

    def poll(self):
        code=self.process.poll()
        if code is not None and not self.done:self.done=True;self.log.close()
        return code

    def cancel(self):
        if self.process.poll() is None:
            if os.name=='nt':subprocess.run(['taskkill','/PID',str(self.process.pid),'/T','/F'],capture_output=True,creationflags=subprocess.CREATE_NO_WINDOW,timeout=10)
            else:self.process.terminate()
            self.process.wait(timeout=5)
        self.cancelled=True
        self.poll()


def read_json(path,default=None):
    try:return json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError,ValueError):return default


def result_html(result):
    rows=result.get('rows',[]) if result else []
    if isinstance(rows,dict):rows=[rows]
    if not rows:return '<p>生成测量数据后运行标定，结果将在这里显示。</p>'
    inverse_methods={v:k for k,v in METHODS.items()};inverse_selection={v:k for k,v in SELECTIONS.items()}
    def fmt(x):return '—' if x is None else f'{x:.4g}'
    table='<table style="width:100%;font-size:11px;border-collapse:collapse"><tr><th>方法 / 优选</th><th>位置 RMS / mm</th><th>姿态 RMS / °</th></tr>'
    for r in rows:
        label=inverse_methods.get(r['method'],r['method'])+' / '+inverse_selection.get(r['selection'],r['selection'])
        status={'complete':'已完成','failed':'失败','cancelled':'已停止'}.get(r.get('status'),r.get('status',''))
        table+='<tr style="border-top:1px solid #dce3ea"><td>'+html.escape(label)+'<br>'+html.escape(status)+'</td><td>'+fmt(r.get('rms_position_mm'))+'</td><td>'+fmt(r.get('rms_rotation_deg'))+'</td></tr>'
    table+='</table>'
    valid=[r for r in rows if r.get('position_errors_mm')]
    if valid:
        maximum=max(max(r['position_errors_mm']) for r in valid) or 1
        colors=['#84929f','#147bb8','#eb8d23','#8c55be','#12957e','#dc4459','#373c66','#b0a021']
        table+=f'<p>独立验证点位置误差（上限 {maximum:.3g} mm）</p><svg viewBox="0 0 320 130" style="width:100%;background:#f4f7fa">'
        for i,r in enumerate(valid):
            v=r['position_errors_mm'];points=' '.join(f'{10+300*j/max(1,len(v)-1):.2f},{120-110*y/maximum:.2f}' for j,y in enumerate(v))
            table+=f'<polyline points="{points}" fill="none" stroke="{colors[i%len(colors)]}" stroke-width="1.5"/>'
        table+='</svg>'
        for i,r in enumerate(valid):table+=f'<div style="font-size:10px;color:{colors[i%len(colors)]}">'+html.escape(inverse_methods.get(r['method'],r['method'])+' / '+inverse_selection.get(r['selection'],r['selection']))+'</div>'
    return table


def export_report(directory,result):
    directory=Path(directory)
    rows=result.get('rows',[]);rows=[rows] if isinstance(rows,dict) else rows
    report='<!doctype html><meta charset="utf-8"><title>系统参数标定</title><main style="max-width:1050px;margin:32px auto;font-family:sans-serif"><h1>机器人系统参数标定</h1>'+result_html(result)
    report+='<p>位置误差为独立验证集的观测靶标原点距离；不是 SE(3) 残差平移项。验证真值不参与拟合。初始化使用全部候选测量，入选数只代表后续拟合预算。未筛选碰撞与遮挡。</p>'
    report+='<p>固定名义 M 的辨识规范下，X 为等效手眼参数，可能吸收末端零位几何误差；关节轴的辨识结果不等同于唯一的连杆尺寸和编码器零偏。原始 URDF 与实际模型不由标定结果覆盖。</p></main>'
    for row in rows:report+='<section style="max-width:1050px;margin:32px auto;font-family:sans-serif">'+parameter_html(row)+'</section>'
    (directory/'report.html').write_text(report,encoding='utf-8')
    keys=['method','selection','status','mean_position_mm','rms_position_mm','max_position_mm','rms_rotation_deg','max_rotation_deg','fit_seconds','rank','parameters','identifiability','stop_reason','error']
    with (directory/'summary.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,keys,extrasaction='ignore');w.writeheader();w.writerows(rows)
    for i,r in enumerate(rows):
        if not r.get('position_errors_mm'):continue
        with (directory/f'validation_{i+1}.csv').open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.writer(f);w.writerow(['validation_id','position_mm','rotation_deg'])
            w.writerows(zip(range(1,len(r['position_errors_mm'])+1),r['position_errors_mm'],r['rotation_errors_deg']))


def parameter_html(row):
    if not row:return ''
    text='<h4>当前结果参数</h4>'
    if row.get('error'):return text+'<p>'+html.escape(row['error'])+'</p>'
    rank=row.get('rank');rank='—' if rank is None or rank==[] else rank
    reason={'step_tolerance':'增量收敛','cost_tolerance':'代价收敛','no_descending_step':'未找到下降步',
            'iteration_budget':'达到迭代上限','ICOA iteration budget':'达到 ICOA 迭代预算',
            'closed_form_or_baseline':'闭式解 / 基线'}.get(row.get('stop_reason'),str(row.get('stop_reason','')))
    text+='<p>停止条件：'+html.escape(reason)+f"；辨识秩 {rank} / {row.get('parameters','—')}</p>"
    if row.get('identifiability')=='rank_deficient':text+='<p>当前数据秩不足，参数不可唯一辨识；请增加关节激励或调整采样范围。</p>'
    text+='<p>固定名义 M：X 为等效手眼参数，可能吸收末端几何误差。</p>'
    for key in ('X_est','Y_est'):
        if key in row:
            T=np.asarray(row[key])
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                rpy=Rotation.from_matrix(T[:3,:3]).as_euler('xyz',degrees=True)
            text+=f'<b>{key}</b><p>XYZ / mm：'+', '.join(f'{v:.4f}' for v in T[:3,3])+'<br>RxRyRz / °：'+', '.join(f'{v:.5f}' for v in rpy)+('（一组等效欧拉角）' if caught else '')+'</p>'
    if 'xi_est' in row:
        xi=np.array(row['xi_est']);text+='<table style="font-size:10px;width:100%"><tr><th>轴</th><th>轴线上最近点 / mm</th><th>单位方向</th></tr>'
        for i in range(6):
            w=xi[3:,i];p=np.cross(w,xi[:3,i])/np.dot(w,w)
            text+=f'<tr><td>A{i+1}</td><td>'+', '.join(f'{v:.2f}' for v in p)+'</td><td>'+', '.join(f'{v:.5f}' for v in w)+'</td></tr>'
        text+='</table>'
    if 'Q_est' in row:
        text+='<p>MDH 参数列：α / rad、a / mm、θ / rad、d / mm、扩展参数</p><pre style="font-size:10px">'+html.escape(np.array2string(np.array(row['Q_est']),precision=5))+'</pre>'
    return text
