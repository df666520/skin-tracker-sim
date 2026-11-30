"""Online kinematic feedback controllers with a shared nominal DLS interface.

Lie-ASMC retains thesis (3.6), (3.17), (3.20); Lie-SMC freezes its gains.
IK-P is a generic decoupled baseline; task-space PI follows Modern Robotics
11.3. Neither is labeled as the paper reference [27]'s fuzzy PID controller.

Twists are [v, omega] in m/s and rad/s. T maps TCP to world. The controller
receives only measured TCP poses and NOMINAL kinematics. Physical parameters
belong exclusively to the simulated sensor/plant. A 4 ms integration period
is simulated time, not a real-time hardware/RSI driver.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation


DEFAULTS=dict(mode="off",period_ms=4.,position_gain_mm_s=20.,rotation_gain_deg_s=4.,
              position_boundary_mm=1.,rotation_boundary_deg=.2,gamma=5.,decay=2.,
              damping=.001,joint_speed_deg_s=45.,joint_step_deg=.2,correction_limit_deg=5.,
              noise_position_mm=0.,noise_rotation_deg=0.,noise_seed=20261129,
              measurement_valid=True,respect_optical=True,show_traces=True,
              ik_position_kp_s=8.,ik_rotation_kp_s=8.,
              pi_position_kp_s=8.,pi_rotation_kp_s=8.,
              pi_position_ki_s2=2.,pi_rotation_ki_s2=2.,
              pi_integral_position_mm_s=5.,pi_integral_rotation_deg_s=1.)

CONTROLLER_LABELS={"off":"关闭闭环模块","open_loop":"开环观测",
                   "lie_asmc":"Lie-ASMC 闭环","lie_smc":"Lie-SMC 固定增益",
                   "ik_p":"微分 IK-P 闭环","task_pi":"任务空间 PI 闭环"}
CONTROLLER_SOURCES={
    "off":"disabled", "open_loop":"uncorrected nominal joint reference",
    "lie_asmc":"existing thesis implementation, eq. 3.6/3.17/3.20",
    "lie_smc":"paper Sec. IV-B2, A3 fixed-gain ablation; existing Lie-ASMC with K=K0",
    "ik_p":"decoupled task-space feedforward + P with nominal DLS IK; generic baseline, not paper reference [27]",
    "task_pi":"Modern Robotics Sec. 11.3 task-space feedforward + PI; bounded integral and saturation freeze added"}
FEEDBACK_MODES=frozenset(CONTROLLER_LABELS)-{"off","open_loop"}


def validate_settings(value=None):
    if value is None:value={}
    if not isinstance(value,dict) or set(value)-set(DEFAULTS):
        raise ValueError("closed_loop 包含未知选项")
    result={**DEFAULTS,**value}
    if result["mode"] not in CONTROLLER_LABELS:
        raise ValueError("未知闭环控制方法")
    for key in ("measurement_valid","respect_optical","show_traces"):
        if not isinstance(result[key],bool):raise ValueError(f"{key} 必须为布尔值")
    limits={"period_ms":(1,50),"position_gain_mm_s":(.01,500),"rotation_gain_deg_s":(.01,90),
            "position_boundary_mm":(.001,20),"rotation_boundary_deg":(.001,10),
            "gamma":(0,100),"decay":(.01,100),"damping":(.000001,.1),
            "joint_speed_deg_s":(.1,60),"joint_step_deg":(.001,2),"correction_limit_deg":(.01,20),
            "noise_position_mm":(0,5),"noise_rotation_deg":(0,2),
            "ik_position_kp_s":(.01,100),"ik_rotation_kp_s":(.01,100),
            "pi_position_kp_s":(.01,100),"pi_rotation_kp_s":(.01,100),
            "pi_position_ki_s2":(0,100),"pi_rotation_ki_s2":(0,100),
            "pi_integral_position_mm_s":(0,100),"pi_integral_rotation_deg_s":(0,30)}
    for key,(low,high) in limits.items():
        x=result[key]
        if isinstance(x,bool) or not isinstance(x,(int,float)) or not np.isfinite(x) or not low<=x<=high:
            raise ValueError(f"{key} 必须在 {low:g}..{high:g} 内")
        result[key]=float(x)
    seed=result["noise_seed"]
    if isinstance(seed,bool) or not isinstance(seed,int) or not 0<=seed<=2**32-1:
        raise ValueError("noise_seed 必须为 0..2^32-1 的整数")
    return result


def skew(v):
    x,y,z=v
    return np.array([[0.,-z,y],[z,0.,-x],[-y,x,0.]])


def inverse(T):
    result=np.eye(4);result[:3,:3]=T[:3,:3].T
    result[:3,3]=-result[:3,:3]@T[:3,3]
    return result


def se3_log(T):
    w=Rotation.from_matrix(T[:3,:3]).as_rotvec()
    theta=np.linalg.norm(w);a=skew(w)
    coefficient=(1/12+theta**2/720) if theta<1e-4 else (1-.5*theta/np.tan(.5*theta))/theta**2
    v=(np.eye(3)-.5*a+coefficient*(a@a))@T[:3,3]
    return np.r_[v,w]


def adjoint(T):
    R=T[:3,:3]
    return np.block([[R,skew(T[:3,3])@R],[np.zeros((3,3)),R]])


def right_jacobian(xi):
    """J_r(xi)=sum((-ad_xi)^n/(n+1)!), including translation/rotation coupling."""
    a=np.block([[skew(xi[3:]),skew(xi[:3])],[np.zeros((3,3)),skew(xi[3:])]])
    result=np.eye(6);term=np.eye(6)
    for n in range(1,40):
        term=term@(-a)/(n+1)
        result+=term
        if np.max(np.abs(term))<1e-16:break
    return result


def pose_error(actual,desired):
    return (float(np.linalg.norm(actual[:3,3]-desired[:3,3])*1000),
            float(np.rad2deg(np.linalg.norm(Rotation.from_matrix(actual[:3,:3].T@desired[:3,:3]).as_rotvec()))))


class SimulatedPoseSensor:
    """Already transformed to world TCP, as a calibrated STS interface would be.

    Optical-head articulation is not misinterpreted as flange orientation.
    Fixed geometric bias comes from the plant; Gaussian sensor noise is drawn
    independently on each sample and is never added to the physical geometry.
    """
    def __init__(self,plant,settings):
        self.plant=plant;self.settings=settings
        self.rng=np.random.default_rng(settings["noise_seed"])

    def read(self,rail,q):
        if not self.settings["measurement_valid"]:
            raise ValueError("测量数据无效")
        measured=self.plant.pose(rail,q).copy()
        measured[:3,3]+=self.rng.normal(0,self.settings["noise_position_mm"]/1000,3)
        noise=self.rng.normal(0,np.deg2rad(self.settings["noise_rotation_deg"]),3)
        measured[:3,:3]=measured[:3,:3]@Rotation.from_rotvec(noise).as_matrix()
        return measured


class VelocityController:
    """Common nominal differential IK and actuator guards, no plant access."""
    def __init__(self,nominal,settings):
        self.nominal=nominal;self.settings=validate_settings(settings)

    def _validate_step(self,q,measured,desired,desired_next,nominal_next,dt):
        if not np.isfinite(dt) or dt<=0:raise ValueError("闭环时间步必须为正数")
        for pose in (measured,desired,desired_next):
            if np.shape(pose)!=(4,4) or not np.isfinite(pose).all():raise ValueError("测量与参考位姿必须有效")
        for joints in (q,nominal_next):
            if np.shape(joints)!=(6,) or not np.isfinite(joints).all():raise ValueError("关节指令必须为六个有限数值")

    def _spatial_velocity(self,rail,q,twist):
        p=self.nominal.pose(rail,q)[:3,3]
        return np.r_[twist[:3]-skew(p)@twist[3:],twist[3:]]

    def _command(self,rail,q,velocity,nominal_next,dt):
        jac=self.nominal.jacobian(rail,q)
        weights=np.array([1.,1.,1.,.3,.3,.3])
        A=weights[:,None]*jac;b=weights*velocity
        dq=A.T@np.linalg.solve(A@A.T+self.settings["damping"]**2*np.eye(6),b)
        increment=np.rad2deg(dq)*dt
        limit=min(self.settings["joint_step_deg"],self.settings["joint_speed_deg_s"]*dt)
        bounded=np.clip(increment,-limit,limit)
        lower=np.rad2deg(self.nominal.lower_rad);upper=np.rad2deg(self.nominal.upper_rad)
        command=np.clip(np.asarray(q)+bounded,lower,upper)
        if not np.isfinite(command).all():raise ValueError("控制器产生了无效关节指令，已暂停")
        if np.max(np.abs(command-np.asarray(nominal_next)))>self.settings["correction_limit_deg"]:
            raise ValueError("累计关节修正达到上限，已暂停；请检查偏差、参考轨迹与控制参数")
        saturated=bool(np.any(abs(increment-bounded)>1e-12) or np.any(abs(command-(np.asarray(q)+bounded))>1e-12))
        return command,saturated


class LieASMC(VelocityController):
    adaptive=True

    def __init__(self,nominal,settings):
        super().__init__(nominal,settings)
        s=self.settings
        self.k0=np.r_[np.full(3,s["position_gain_mm_s"]/1000),np.full(3,np.deg2rad(s["rotation_gain_deg_s"]))]
        self.gains=self.k0.copy()
        self.boundary=np.r_[np.full(3,s["position_boundary_mm"]/1000),np.full(3,np.deg2rad(s["rotation_boundary_deg"]))]

    def step(self,rail,q,measured,desired,desired_next,nominal_next,dt):
        self._validate_step(q,measured,desired,desired_next,nominal_next,dt)
        xi=se3_log(inverse(measured)@desired)
        tanh=np.tanh(xi/self.boundary)
        feedback=adjoint(desired)@right_jacobian(xi)@(self.gains*tanh)
        feedforward=se3_log(desired_next@inverse(desired))/dt
        twist=feedforward+feedback
        # The existing nominal Jacobian returns TCP-origin linear velocity.
        # Convert the world spatial twist (v,w) to (p_dot,w), then use DLS.
        command,saturated=self._command(rail,q,self._spatial_velocity(rail,q,twist),nominal_next,dt)
        # Equation (3.20). An engineering ceiling bounds gains under persistent
        # invalid/unreachable references; it is separate from the thesis law.
        if self.adaptive:
            rate=self.settings["gamma"]*xi*tanh-self.settings["decay"]*(self.gains-self.k0)
            self.gains=np.clip(self.gains+dt*rate,self.k0,10*self.k0)
        return command,dict(xi=xi,gains=self.gains.copy(),saturated=saturated)


class LieSMC(LieASMC):
    """Paper A3: freeze K at K0, preserving the validated Lie-ASMC geometry."""
    adaptive=False


class DifferentialIKP(VelocityController):
    """World-frame, decoupled position/rotation P feedback + feedforward.

    A generic resolved-rate baseline, NOT a reproduction of the fuzzy PID in
    the paper's reference [27]. Orientation uses Log(Rd Rm^T), not Euler deltas.
    """
    def step(self,rail,q,measured,desired,desired_next,nominal_next,dt):
        self._validate_step(q,measured,desired,desired_next,nominal_next,dt)
        error=np.r_[desired[:3,3]-measured[:3,3],
                    Rotation.from_matrix(desired[:3,:3]@measured[:3,:3].T).as_rotvec()]
        feedforward=np.r_[(desired_next[:3,3]-desired[:3,3])/dt,
            Rotation.from_matrix(desired_next[:3,:3]@desired[:3,:3].T).as_rotvec()/dt]
        kp=np.repeat([self.settings["ik_position_kp_s"],self.settings["ik_rotation_kp_s"]],3)
        command,saturated=self._command(rail,q,feedforward+kp*error,nominal_next,dt)
        return command,dict(error_world=error,saturated=saturated)


class TaskSpacePI(VelocityController):
    """Modern Robotics 11.3: Vb=Ad(Tm^-1 Td)Vd+Kp*xi+Ki*integral(xi).

    Textbook body-error component integration, explicit Euler. Engineering
    additions: integral bounds and freeze on actuator saturation. State is
    committed only after all command guards succeed.
    """
    def __init__(self,nominal,settings):
        super().__init__(nominal,settings)
        self.integral=np.zeros(6)
        s=self.settings
        self.kp=np.repeat([s["pi_position_kp_s"],s["pi_rotation_kp_s"]],3)
        self.ki=np.repeat([s["pi_position_ki_s2"],s["pi_rotation_ki_s2"]],3)
        self.integral_limit=np.repeat([s["pi_integral_position_mm_s"]/1000,
                                     np.deg2rad(s["pi_integral_rotation_deg_s"])],3)

    def step(self,rail,q,measured,desired,desired_next,nominal_next,dt):
        self._validate_step(q,measured,desired,desired_next,nominal_next,dt)
        error_pose=inverse(measured)@desired;xi=se3_log(error_pose)
        desired_body=se3_log(inverse(desired)@desired_next)/dt
        body=adjoint(error_pose)@desired_body+self.kp*xi+self.ki*self.integral
        spatial=adjoint(measured)@body
        command,saturated=self._command(rail,q,self._spatial_velocity(rail,q,spatial),nominal_next,dt)
        if not saturated:
            self.integral=np.clip(self.integral+xi*dt,-self.integral_limit,self.integral_limit)
            self.integral[self.ki==0]=0.
        return command,dict(xi=xi,integral=self.integral.copy(),saturated=saturated)


def make_controller(nominal,settings):
    settings=validate_settings(settings)
    cls={"lie_asmc":LieASMC,"lie_smc":LieSMC,"ik_p":DifferentialIKP,"task_pi":TaskSpacePI}.get(settings["mode"])
    return None if cls is None else cls(nominal,settings)


def reference_at(plan,nominal,distance,mode):
    """Return command feedforward q and an actual path reference, not FK truth.

    Position-only plans borrow the planner's nominal orientation. Normal-mode
    plans borrow its free roll and align +Z to the interpolated normal. Pose
    mode preserves the supplied path frame. All modes use the path XYZ.
    """
    right=min(int(np.searchsorted(plan.distance_m,distance,side="right")),len(plan.distance_m)-1)
    left=max(0,right-1);span=plan.distance_m[right]-plan.distance_m[left]
    alpha=0. if span==0 else float(np.clip((distance-plan.distance_m[left])/span,0,1))
    q=plan.arm_deg[left]+alpha*(plan.arm_deg[right]-plan.arm_deg[left])
    T=nominal.pose(plan.rail_m,q)
    T[:3,3]=plan.points_world[left]+alpha*(plan.points_world[right]-plan.points_world[left])
    a,b=plan.rotations_world[left],plan.rotations_world[right]
    R=a@Rotation.from_rotvec(Rotation.from_matrix(a.T@b).as_rotvec()*alpha).as_matrix()
    if mode=="pose":T[:3,:3]=R
    elif mode=="normal":
        # Interpolate the normal on its shortest spherical arc, independently
        # of the arbitrary roll stored in endpoint frames (as the planner does).
        arc=np.cross(a[:,2],b[:,2]);s=np.linalg.norm(arc);c=np.clip(a[:,2]@b[:,2],-1,1)
        rv=(arc/s*np.arctan2(s,c) if s>1e-10 else a[:,0]*np.pi if c<0 else np.zeros(3))
        z0=T[:3,2].copy();z1=Rotation.from_rotvec(rv*alpha).as_matrix()@a[:,2]
        cross=np.cross(z0,z1);sine=np.linalg.norm(cross);cosine=np.clip(z0@z1,-1,1)
        if sine>1e-12:
            T[:3,:3]=Rotation.from_rotvec(cross/sine*np.arctan2(sine,cosine)).as_matrix()@T[:3,:3]
        elif cosine<0:
            T[:3,:3]=Rotation.from_rotvec(T[:3,0]*np.pi).as_matrix()@T[:3,:3]
    return q,T
