"""Physical/nominal separation, Lie-group math, and feedback convergence."""
import copy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from numpy.testing import assert_allclose
import pytest
from scipy.linalg import expm
from scipy.spatial.transform import Rotation

from skin_tracker.closed_loop import (LieASMC,SimulatedPoseSensor,validate_settings,
    skew,se3_log,inverse,adjoint,right_jacobian,pose_error,reference_at,
    LieSMC,TaskSpacePI,DifferentialIKP,make_controller,FEEDBACK_MODES)
from skin_tracker.config import KR300_CONFIG,load_config,save_config
from skin_tracker.model import WorkcellModel
from skin_tracker.robot_errors import example_errors,validate_robot_errors
from skin_tracker.trajectory import RobotKinematics
from skin_tracker.closed_loop_ui import ClosedLoopModule


def hat(xi):
    result=np.zeros((4,4));result[:3,:3]=skew(xi[3:]);result[:3,3]=xi[:3]
    return result


@pytest.fixture(scope="module")
def model():
    cfg=load_config(KR300_CONFIG)
    cfg["tool_tcp"]={"parent_link":"flange","xyz_m":[.265,0.,-.4],"rpy_deg":[0.,0.,0.]}
    return WorkcellModel(cfg)


def test_se3_log_and_right_jacobian_include_translation_coupling():
    for xi in ([.3,-.2,.5,.4,-.6,.2],[.001,-.002,.003,1e-8,-1e-8,2e-8],[1.,2.,-3.,2.7,.2,-.1]):
        xi=np.array(xi);T=expm(hat(xi))
        assert_allclose(se3_log(T),xi,atol=2e-13)
        assert_allclose(inverse(T)@T,np.eye(4),atol=1e-14)
        eps=1e-7
        numerical=np.column_stack([(se3_log(T@expm(hat(np.eye(6)[i]*eps)))-
                                    se3_log(T@expm(hat(-np.eye(6)[i]*eps))))/(2*eps) for i in range(6)])
        assert_allclose(numerical@right_jacobian(xi),np.eye(6),atol=3e-8)
        delta=np.array([.2,.4,-.3,.1,-.1,.2])
        assert_allclose(hat(adjoint(T)@delta),T@hat(delta)@inverse(T),atol=1e-13)


def test_physical_error_changes_fk_but_not_nominal_planner_or_source(model):
    model.set_parameter_errors(None)
    nominal=RobotKinematics(model);rail=.9;q=np.array([-53.,-64.,80.,3.,-50.,6.])
    expected=nominal.pose(rail,q)
    source=Path(model.config["robot_urdf"]);before=source.read_bytes()
    model.set_parameter_errors(example_errors())
    assert_allclose(RobotKinematics(model).pose(rail,q),expected,atol=1e-14)
    actual=RobotKinematics(model,nominal=False).pose(rail,q)
    model.update(rail,q)
    assert_allclose(model.tcp_transform,actual,atol=1e-12)
    assert pose_error(actual,expected)[0]>.1
    model.set_parameter_errors(example_errors())
    assert_allclose(RobotKinematics(model,nominal=False).pose(rail,q),actual,atol=1e-14)
    model.set_parameter_errors(None);model.update(rail,q)
    assert_allclose(model.tcp_transform,expected,atol=1e-12)
    assert source.read_bytes()==before


@pytest.mark.parametrize("key,value",[("zero_deg",[.02,0,0,0,0,0]),
    ("origin_mm",[[.2,0,0]]+[[0,0,0]]*5),("tilt_deg",[[0,.02,0]]+[[0,0,0]]*5)])
def test_each_error_kind_is_pose_dependent_not_a_display_offset(model,key,value):
    settings=validate_robot_errors({"enabled":True,key:value})
    model.set_parameter_errors(settings)
    nominal=RobotKinematics(model);plant=RobotKinematics(model,nominal=False)
    q=np.array([-53.,-64.,80.,3.,-50.,6.]);q2=q+[70,20,-40,15,0,20]
    error1=plant.pose(.9,q)@inverse(nominal.pose(.9,q))
    assert np.linalg.norm(error1-np.eye(4))>1e-6
    if key!="origin_mm":
        # General fixed joint errors create a trajectory-dependent TCP offset.
        delta1=plant.pose(.9,q)[:3,3]-nominal.pose(.9,q)[:3,3]
        delta2=plant.pose(.9,q2)[:3,3]-nominal.pose(.9,q2)[:3,3]
        assert np.linalg.norm(delta1-delta2)>1e-5


def test_lie_asmc_reduces_all_six_dof_errors_using_nominal_jacobian(model):
    model.set_parameter_errors(example_errors())
    nominal=RobotKinematics(model);plant=RobotKinematics(model,nominal=False)
    qref=np.array([-53.,-64.,80.,3.,-50.,6.]);q=qref.copy();rail=.9;dt=.004
    desired=nominal.pose(rail,qref)
    settings=validate_settings({"respect_optical":False})
    controller=LieASMC(nominal,settings);sensor=SimulatedPoseSensor(plant,settings)
    initial=pose_error(plant.pose(rail,q),desired)
    for _ in range(750):
        q,_=controller.step(rail,q,sensor.read(rail,q),desired,desired,qref,dt)
    final=pose_error(plant.pose(rail,q),desired)
    assert final[0]<.002 and final[0]<initial[0]*.01,(initial,final)
    assert final[1]<.001 and final[1]<initial[1]*.01,(initial,final)
    assert not np.allclose(q,qref,atol=1e-3)
    assert np.all(controller.gains>=controller.k0)


@pytest.mark.parametrize("mode",sorted(FEEDBACK_MODES))
@pytest.mark.parametrize("noise_mm",[0.,.05])
def test_moving_reference_feedforward_and_feedback_reduce_rms(model,mode,noise_mm):
    model.set_parameter_errors(example_errors())
    nominal=RobotKinematics(model);plant=RobotKinematics(model,nominal=False)
    settings=validate_settings({"mode":mode,"respect_optical":False,
                                "noise_position_mm":noise_mm,
                                "noise_rotation_deg":.005 if noise_mm else 0.})
    controller=make_controller(nominal,settings);sensor=SimulatedPoseSensor(plant,settings)
    start=np.array([-53.,-64.,80.,3.,-50.,6.]);q=start.copy();rail=.9;dt=.004
    observed=[];baseline=[]
    for k in range(750):
        qref=start+np.array([1.,-.4,.2,.5,-.6,.3])*(k*dt)
        qnext=qref+np.array([1.,-.4,.2,.5,-.6,.3])*dt
        Td=nominal.pose(rail,qref);Tnext=nominal.pose(rail,qnext)
        q,_=controller.step(rail,q,sensor.read(rail,q),Td,Tnext,qnext,dt)
        observed.append(pose_error(plant.pose(rail,q),Tnext))
        baseline.append(pose_error(plant.pose(rail,qnext),Tnext))
    rms=np.sqrt(np.mean(np.asarray(observed)[250:]**2,axis=0))
    base=np.sqrt(np.mean(np.asarray(baseline)[250:]**2,axis=0))
    assert np.all(rms<base*.05),(rms,base)


def test_sensor_noise_is_reproducible_and_does_not_move_plant(model):
    model.set_parameter_errors(example_errors());plant=RobotKinematics(model,nominal=False)
    settings=validate_settings({"noise_position_mm":.02,"noise_rotation_deg":.005})
    a=SimulatedPoseSensor(plant,settings);b=SimulatedPoseSensor(plant,settings)
    q=[-53,-64,80,3,-50,6];truth=plant.pose(.9,q)
    first=a.read(.9,q);assert_allclose(first,b.read(.9,q))
    assert not np.array_equal(first,a.read(.9,q))
    assert_allclose(plant.pose(.9,q),truth)
    a.settings={**settings,"measurement_valid":False}
    with pytest.raises(ValueError,match="无效"):a.read(.9,q)


def test_reference_uses_path_xyz_and_respects_orientation_modes(model):
    model.set_parameter_errors(None);nominal=RobotKinematics(model)
    q=np.array([-53,-64,80,3,-50,6.]);T=nominal.pose(.9,q)
    rotations=np.stack([T[:3,:3],T[:3,:3]@Rotation.from_euler('z',90,degrees=True).as_matrix()])
    plan=SimpleNamespace(rail_m=.9,distance_m=np.array([0.,.01]),arm_deg=np.stack([q,q]),
                         points_world=np.stack([T[:3,3],T[:3,3]+[.01,0,0]]),rotations_world=rotations)
    for mode in ('position','normal','pose'):
        _,reference=reference_at(plan,nominal,.005,mode)
        assert_allclose(reference[:3,3],T[:3,3]+[.005,0,0])
        if mode in ('position','normal'):assert_allclose(reference[:3,:3],T[:3,:3],atol=1e-12)
        else:assert_allclose(reference[:3,:3],T[:3,:3]@Rotation.from_euler('z',45,degrees=True).as_matrix(),atol=1e-12)


@pytest.mark.parametrize("mode",sorted(FEEDBACK_MODES))
def test_velocity_limits_and_correction_limit(model,mode):
    model.set_parameter_errors(None);nominal=RobotKinematics(model)
    q=np.array([-53,-64,80,3,-50,6.]);T=nominal.pose(.9,q);target=T.copy();target[0,3]+=.1
    settings=validate_settings({'mode':mode,'joint_speed_deg_s':1.,'joint_step_deg':.002})
    controller=make_controller(nominal,settings)
    updated,info=controller.step(.9,q,T,target,target,q,.004)
    assert np.max(abs(updated-q))<=.002+1e-12 and info['saturated']
    strict=make_controller(nominal,validate_settings({'mode':mode,'correction_limit_deg':.01}))
    with pytest.raises(ValueError,match="累计关节修正"):
        strict.step(.9,q,T,target,target,q+1.,.004)


def test_normal_interpolation_is_independent_of_endpoint_roll(model):
    nominal=RobotKinematics(model);q=np.array([-53,-64,80,3,-50,6.])
    T=nominal.pose(.9,q)
    a=T[:3,:3];b=a@Rotation.from_euler('y',60,degrees=True).as_matrix()@Rotation.from_euler('z',90,degrees=True).as_matrix()
    plan=SimpleNamespace(rail_m=.9,distance_m=np.array([0.,.01]),arm_deg=np.stack([q,q]),
                         points_world=np.stack([T[:3,3],T[:3,3]+[.01,0,0]]),rotations_world=np.stack([a,b]))
    _,reference=reference_at(plan,nominal,.005,'normal')
    expected=a@Rotation.from_euler('y',30,degrees=True).as_matrix()[:,2]
    assert_allclose(reference[:3,2],expected,atol=1e-12)


@pytest.mark.parametrize("mode",sorted(FEEDBACK_MODES))
def test_settings_roundtrip_and_invalid_settings_rejected(tmp_path,mode):
    cfg=load_config(KR300_CONFIG);cfg['robot_parameter_errors']=example_errors()
    cfg['closed_loop']=validate_settings({'mode':mode,'noise_position_mm':.02})
    loaded=load_config(save_config(cfg,tmp_path/'scene.json'))
    assert loaded['closed_loop']==cfg['closed_loop']
    assert loaded['robot_parameter_errors']==cfg['robot_parameter_errors']
    for bad in ({'period_ms':0},{'gamma':float('nan')},{'measurement_valid':1},{'noise_seed':True},
                {'pi_position_ki_s2':-1},{'ik_rotation_kp_s':float('inf')},{'mode':'pid'},
                {'pi_integral_position_mm_s':True}):
        with pytest.raises(ValueError):validate_settings(bad)
    for bad in ({'zero_deg':[True]*6},{'tilt_deg':[[0]*3]*5},{'origin_mm':[[21]*3]*6}):
        with pytest.raises(ValueError):validate_robot_errors(bad)


@pytest.mark.parametrize("mode",sorted(FEEDBACK_MODES))
def test_reference_speed_budget_checks_velocity_and_increment_limits(mode):
    module=ClosedLoopModule.__new__(ClosedLoopModule)
    module.settings=validate_settings({'mode':mode})
    module.max_ref_slope=100.
    execution=SimpleNamespace(speed_mm_s=500.)
    with pytest.raises(ValueError,match='405.00 mm/s'):
        module._check_reference_speed(execution)
    execution.speed_mm_s=300.;module._check_reference_speed(execution)
    module.settings['period_ms']=50.
    with pytest.raises(ValueError,match='36.00 mm/s'):
        module._check_reference_speed(execution)


def test_optical_measurement_validity_rejects_missing_stale_or_blocked_feedback(monkeypatch):
    module=ClosedLoopModule.__new__(ClosedLoopModule)
    module.settings=validate_settings({'mode':'lie_asmc'})
    detector=SimpleNamespace(settings={'occlusion':True,'frequency_hz':5.},result=None)
    module.sim=SimpleNamespace(detection=detector)
    monkeypatch.setattr('skin_tracker.closed_loop_ui.time.monotonic',lambda:10.)
    assert module.measurement_problem() is not None
    detector.result=dict(sampled=10.,aligned=True,obstruction=SimpleNamespace(blocked=False))
    assert module.measurement_problem() is None
    detector.result['sampled']=8.
    assert '过期' in module.measurement_problem()
    detector.result['sampled']=10.;detector.result['obstruction'].blocked=True
    assert '遮挡' in module.measurement_problem()
    detector.result['obstruction'].blocked=False;detector.result['aligned']=False
    assert '未对准' in module.measurement_problem()
    module.settings['respect_optical']=False
    assert module.measurement_problem() is None
    module.settings['measurement_valid']=False
    assert module.measurement_problem() is not None


def test_fixed_lie_smc_equals_zero_adaptation_but_keeps_gains_fixed(model):
    nominal=RobotKinematics(model);q=np.array([-53.,-64.,80.,3.,-50.,6.])
    settings=validate_settings({'gamma':0.})
    fixed=LieSMC(nominal,settings);adaptive=LieASMC(nominal,settings)
    measured=nominal.pose(.9,q);desired=measured.copy();desired[:3,3]+=[.002,-.001,.003]
    for _ in range(8):
        q_fixed,info=fixed.step(.9,q,measured,desired,desired,q,.004)
        q_adaptive,_=adaptive.step(.9,q,measured,desired,desired,q,.004)
        assert_allclose(q_fixed,q_adaptive,atol=1e-14)
        assert_allclose(info['gains'],fixed.k0,atol=0)
        q=q_fixed;measured=nominal.pose(.9,q)
    assert make_controller(nominal,{'mode':'open_loop'}) is None
    assert make_controller(nominal,{'mode':'off'}) is None


def test_ik_p_uses_world_rotation_error_and_pi_uses_body_adjoint(model,monkeypatch):
    nominal=RobotKinematics(model);q=np.array([-53.,-64.,80.,3.,-50.,6.]);dt=.004
    measured=nominal.pose(.9,q)
    desired=measured@expm(hat(np.array([.001,-.002,.003,.02,-.01,.03])))
    nxt=desired@expm(hat(np.array([.01,.02,0.,.1,-.2,.3])*dt))
    settings=validate_settings()
    captured=[]
    def command(rail,q,velocity,ref,dt):
        captured.append(velocity.copy());return q.copy(),False
    for cls in (DifferentialIKP,TaskSpacePI):
        controller=cls(nominal,settings);monkeypatch.setattr(controller,'_command',command)
        controller.step(.9,q,measured,desired,nxt,q,dt)
    error=np.r_[desired[:3,3]-measured[:3,3],Rotation.from_matrix(desired[:3,:3]@measured[:3,:3].T).as_rotvec()]
    ff=np.r_[(nxt[:3,3]-desired[:3,3])/dt,Rotation.from_matrix(nxt[:3,:3]@desired[:3,:3].T).as_rotvec()/dt]
    assert_allclose(captured[0],ff+8*error,atol=1e-12)
    body=adjoint(inverse(measured)@desired)@se3_log(inverse(desired)@nxt)/dt+8*se3_log(inverse(measured)@desired)
    spatial=adjoint(measured)@body
    assert_allclose(captured[1],np.r_[spatial[:3]-skew(measured[:3,3])@spatial[3:],spatial[3:]],atol=1e-12)


def test_pi_integral_is_bounded_frozen_on_limits_and_reset_per_run(model):
    nominal=RobotKinematics(model);q=np.array([-53.,-64.,80.,3.,-50.,6.])
    T=nominal.pose(.9,q);target=T.copy();target[0,3]+=.001
    settings=validate_settings({'mode':'task_pi','pi_integral_position_mm_s':.01})
    controller=make_controller(nominal,settings)
    for _ in range(20):controller.step(.9,q,T,target,target,q,.004)
    assert np.linalg.norm(controller.integral)>0
    assert np.all(abs(controller.integral)<=controller.integral_limit)
    before=controller.integral.copy()
    target[0,3]+=1.
    _,info=controller.step(.9,q,T,target,target,q,.004)
    assert info['saturated'];assert_allclose(controller.integral,before,atol=0)
    with pytest.raises(ValueError,match='累计关节修正'):
        controller.step(.9,q,T,target,target,q+10,.004)
    assert_allclose(controller.integral,before,atol=0)
    assert_allclose(make_controller(nominal,settings).integral,np.zeros(6),atol=0)
