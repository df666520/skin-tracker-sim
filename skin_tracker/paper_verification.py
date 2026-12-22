"""A cross-process key for physical collision results on the raw paper grid."""
from hashlib import blake2b
from importlib.metadata import PackageNotFoundError, version
from inspect import getsource
import json
import marshal
from pathlib import Path
import platform
import sys

import numpy as np
import scipy
import trimesh
import yourdfpy
from yourdfpy import URDF

from . import (attachment, collision, cutting_contact, model,
               multistation_engine as engine, multistation_geometry as geometry,
               multistation_paper, multistation_posture, tracker, trajectory)


# Keep the original callables alive. A replacement may read mutable state that
# neither its source text nor the frozen geometry describes.
_ROUTINES = (
    (multistation_paper._PaperScene, "_measure _candidate _evaluate"),
    (engine._Planner, "sample paper_sample setup_safety solve_ik"),
    (model.WorkcellModel, "transform update tcp_transform"),
    (attachment.AttachedMechanism, "update world_transform _world_from_root joint_limits"),
    (tracker.TrackerModel, "parent_transform"),
    (geometry._FrozenGeometry, "__call__"),
    (geometry._SafetyCheck, "__init__ __call__"),
    (geometry, "_frame CollisionChecker CuttingContact"),
    (collision, "_prepare _contained _validated_poses"),
    (collision.CollisionChecker, "__init__ check _active_pairs"),
    (cutting_contact.CuttingContact, "__init__ filter"),
    (URDF, "get_transform update_cfg"),
    (trimesh.Trimesh, "contains submesh"),
    (trimesh.graph, "connected_components"),
)
_ORIGINALS = tuple((owner, name, getattr(owner, name))
                   for owner, names in _ROUTINES for name in names.split())
_FCL = collision.fcl
_FCL_CALLS = tuple((name, getattr(_FCL, name, None)) for name in ("collide", "distance"))


def _known_implementation():
    if _FCL is None or collision.fcl is not _FCL:
        return False
    if any(getattr(_FCL, name, None) is not fn or getattr(fn, "__module__", None) != "fcl.fcl"
           for name, fn in _FCL_CALLS):
        return False
    for owner, name, original in _ORIGINALS:
        if getattr(owner, name, None) is not original:
            return False
        # Also catch external callbacks installed before the first cache lookup.
        fn = original.fget if isinstance(original, property) else original
        if not getattr(fn, "__module__", "").startswith((__package__ + ".", "yourdfpy.", "trimesh.")):
            return False
    return True


def _standard(obj, cls):
    """Reject subclasses and per-instance method overrides."""
    if type(obj) is not cls or any(callable(getattr(cls, name, None)) for name in vars(obj)):
        raise TypeError("not a standard planner component")


def _encode(value):
    if isinstance(value, np.ndarray) and value.dtype.kind in "biuf":
        return (value.dtype.str, value.shape, value.tobytes().hex())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError("unsupported verification input")


def _record(digest, *values):
    data = json.dumps(values, default=_encode, sort_keys=True, separators=(",", ":")).encode()
    digest.update(len(data).to_bytes(8, "little"))
    digest.update(data)


def _urdf(robot):
    """Include resolved joints, even fixed branches outside the arm/TCP chain."""
    _standard(robot, URDF)
    joints = []
    for j in robot.robot.joints:
        joints.append((j.name, j.parent, j.child, j.type, j.axis, j.origin,
                       None if j.limit is None else (j.limit.lower, j.limit.upper),
                       None if j.mimic is None else vars(j.mimic),
                       robot.get_transform(j.child, j.parent)))
    return robot.base_link, robot.actuated_joint_names, robot.cfg, joints


def _mechanism(mechanism):
    if mechanism is None:
        return None
    _standard(mechanism, attachment.AttachedMechanism)
    return (mechanism.parent_link, mechanism.joint_names, mechanism.mount_transform,
            _urdf(mechanism.urdf))


def _mount(config, key):
    spec = config.get(key)
    if not spec:
        return None
    return tuple(spec.get(name) for name in ("parent_link", "joint_names", "mount_xyz_m",
                                             "mount_rpy_deg", "initial_joint_deg"))


def _workcell(digest, planner):
    _standard(planner, engine._Planner)
    _standard(planner.kin, trajectory.RobotKinematics)
    cell = planner.model
    _standard(cell, model.WorkcellModel)
    device = cell.tracker_device
    if device is not None:
        _standard(device, tracker.TrackerModel)
    if planner.safety is not None or planner.settings["solver_mode"] != "mdg_paper":
        raise ValueError("expected a fresh paper coordinator")
    if (planner.cached_cut_jacobian.__wrapped__.__code__ not in
            multistation_posture.cut_jacobian_cache.__code__.co_consts):
        raise TypeError("custom posture evaluator")
    # The mounted parts are rigidly held at their initial angles. An absent
    # mechanism and a mechanism with two zero angles are physically distinct.
    _record(digest, planner.optical_seed, _mechanism(cell.attachment),
            None if device is None else (device.parent_transform, _mechanism(device.mechanism)))
    # Also guard the mechanical inputs used by newly spawned workers. Optical
    # calibration and receiver-axis choices do not participate in paper cuts.
    _record(digest, _mount(planner.config, "attached_target"), _mount(planner.config, "tracker_mechanism"),
            planner.config.get("tracker_position_m") if device is not None else None)
    fields = ("rail_joint", "arm_joints", "target_yaw_joint", "target_pitch_joint", "tool_link")
    _record(digest, [planner.config.get(name) for name in fields],
            [cell.config.get(name) for name in fields], cell._rail_limits,
            cell.tcp_spec, cell._tcp_local, _urdf(cell.urdf))


def _geometry(digest, factory):
    _standard(factory, geometry._FrozenGeometry)
    if (factory.check_beam is not False or type(factory.objects) is not tuple
            or type(factory.exclusions) is not tuple or type(factory.offsets) is not dict):
        raise ValueError("expected a frozen paper collision snapshot")
    # Detection settings configure the optical ray, which is off for paper cuts.
    _record(digest, factory.workpiece_clearance_mm, factory.check_beam,
            factory.exclusions, len(factory.objects))
    for obj in factory.objects:
        _standard(obj, collision.CollisionObject)
        _standard(obj.mesh, trimesh.Trimesh)
        # Moving objects are posed from the link-local offset on every check.
        # Their initial viewer pose never enters the physical collision query.
        pose = factory.offsets[obj.id] if obj.link else obj.transform
        _record(digest, obj.id, obj.label, obj.category, obj.link, obj.enabled, pose)
        for data in (obj.mesh.vertices, obj.mesh.faces):
            array = np.ascontiguousarray(data)
            if array.dtype.kind not in "iuf":
                raise TypeError("invalid mesh")
            _record(digest, array.shape, array.dtype.str)
            digest.update(memoryview(array).cast("B"))


def _implementation(digest):
    # Trimesh may select a different ray backend for the containment check.
    packages = {}
    for name in ("networkx", "rtree", "embreex", "pyembree"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    _record(digest, sys.implementation.name, tuple(sys.version_info), sys.platform, platform.machine(),
            np.__version__, scipy.__version__, yourdfpy.__version__, trimesh.__version__,
            _FCL.__version__, trimesh.ray.has_embree, packages)
    _record(digest, cutting_contact._KR300_TOOL, cutting_contact._TOOL, cutting_contact._SKIN,
            sorted(cutting_contact._PAIR), sorted(geometry.TIP_CONTACT_PHASES),
            attachment._LIMIT_TOL, model._LIMIT_TOL)
    # The coordinator can still be running an older implementation after an
    # edit while freshly spawned workers read the new source. Cover both.
    # Marshal format 2 does not encode interpreter-specific shared references.
    for _, _, original in _ORIGINALS:
        fn = original.fget if isinstance(original, property) else original
        if hasattr(fn, "__code__"):
            digest.update(blake2b(marshal.dumps(fn.__code__, 2)).digest())
    for module in (model, attachment, geometry, collision, cutting_contact):
        digest.update(blake2b(Path(module.__file__).read_bytes()).digest())
    for fn in (engine._Planner.sample, engine._Planner.paper_sample, engine._Planner.setup_safety,
               tracker.TrackerModel.parent_transform.fget, multistation_paper._PaperScene._candidate,
               multistation_paper._PaperScene._evaluate):
        _record(digest, getsource(fn))


def verification_key(planner, factory, raw_key):
    """Identify only collision outcomes for individual raw-grid addresses.

    Posture limits, forces, edge speeds and search settings are applied separately.
    Call before installing a checker. Return None for unrecognized callbacks.
    """
    try:
        if (type(raw_key) is not bytes or not raw_key or type(factory) is not geometry._FrozenGeometry
                or not _known_implementation()):
            return None
        digest = blake2b(digest_size=32, person=b"paper-contact-v1")
        _record(digest, raw_key.hex())
        _implementation(digest)
        _workcell(digest, planner)
        _geometry(digest, factory)
        return digest.digest()
    except (AttributeError, KeyError, OSError, TypeError, ValueError, OverflowError, RecursionError):
        return None
