"""Fixed physical parameter perturbations, independent of nominal planning.

Each joint uses O_actual = O_nominal @ Delta(xyz, rpy) @ Rot(axis, zero).
xyz/rpy are expressed in the nominal joint-origin frame, before joint motion.
The original URDF file and all encoder command values remain unchanged.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation


def validate_robot_errors(value=None):
    if value is None:
        value={}
    keys={"enabled","zero_deg","origin_mm","tilt_deg"}
    if not isinstance(value,dict) or set(value)-keys:
        raise ValueError("robot_parameter_errors 包含未知选项")
    enabled=value.get("enabled",False)
    if not isinstance(enabled,bool):
        raise ValueError("参数偏差 enabled 必须为布尔值")
    result={"enabled":enabled}
    for key,shape,limit in (("zero_deg",(6,),5.),("origin_mm",(6,3),20.),("tilt_deg",(6,3),5.)):
        raw=value.get(key,np.zeros(shape))
        a=np.asarray(raw)
        if a.dtype.kind not in "iuf" or a.shape!=shape:
            raise ValueError(f"{key} 必须是 {shape} 的数值数组")
        a=a.astype(float)
        if not np.isfinite(a).all() or np.any(np.abs(a)>limit):
            raise ValueError(f"{key} 各分量必须在 ±{limit:g} 内")
        result[key]=a.tolist()
    return result


def perturb_origin(origin,axis,zero_deg,xyz_mm,rpy_deg):
    delta=np.eye(4)
    axis=np.asarray(axis,float);axis=axis/np.linalg.norm(axis)
    delta[:3,:3]=Rotation.from_euler("xyz",rpy_deg,degrees=True).as_matrix() @ Rotation.from_rotvec(axis*np.deg2rad(zero_deg)).as_matrix()
    delta[:3,3]=np.asarray(xyz_mm,float)/1000.
    return np.asarray(origin,float) @ delta


def example_errors():
    """Small, repeatable illustrative errors; not identified robot parameters."""
    rng=np.random.default_rng(20261129)
    return validate_robot_errors(dict(enabled=True,
        zero_deg=np.round(rng.uniform(-.04,.04,6),5),
        origin_mm=np.round(rng.uniform(-.25,.25,(6,3)),4),
        tilt_deg=np.round(rng.uniform(-.015,.015,(6,3)),5)))
