"""Freeze scene geometry on the simulator thread, evaluate it on a private model."""
from dataclasses import dataclass, replace
from numbers import Real

import numpy as np

from .attachment import AttachedMechanism
from .collision import CollisionChecker
from .cutting_contact import CuttingContact, TIP_CONTACT_PHASES
from .detection import optical_obstacles, validate_detection
from .scene_geometry import SceneGeometry
from .visibility import check_occlusion


def validate_workpiece_clearance_mm(value):
    if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value) or value < 0:
        raise ValueError("工件安全距离必须是有限的非负毫米数")
    return float(value)


def _workpiece_clearance_pairs(objects, model):
    # The imported workpiece slot replaces the demo panel as a whole. Fixture
    # bodies and the demo support structure remain physical collision geometry.
    available = {obj.id for obj in objects if obj.enabled}
    workpieces = available & {"workpiece:0", "external:workpiece"}
    if not workpieces:
        workpieces = available & {"/assets/workpiece/demo/panel"}
    if not workpieces:
        raise ValueError("当前场景缺少工件网格，无法校验工件安全距离")

    moving = []
    for obj in objects:
        if obj.category != "robot":
            continue
        if obj.link and obj.link.startswith("robot:"):
            if model.config["rail_joint"] not in model._ancestors(obj.link.removeprefix("robot:")):
                continue  # Fixed rail and world links have no transfer motion.
        moving.append(obj.id)
    return [(link, workpiece) for link in moving for workpiece in workpieces]


def _frame(model, link, roots=None):
    kind, name = link.split(":", 1)
    if kind == "robot":
        return model.transform(name)
    if kind == "sts":
        mechanism = model.attachment
    elif kind == "tracker":
        mechanism = model.tracker_device.mechanism
    else:
        raise ValueError(f"未知的规划几何坐标系 {link}")
    if roots is None or kind not in roots:
        parent = (model.transform(mechanism.parent_link) if kind == "sts"
                  else model.tracker_device.parent_transform)
        transform = mechanism.world_transform
        if roots is None or getattr(transform, "__func__", None) is not AttachedMechanism.world_transform:
            return transform(parent, name)
        roots[kind] = transform(parent)
    return mechanism._world_from_root(roots[kind], name)


@dataclass
class _FrozenGeometry:
    objects: tuple
    exclusions: tuple
    offsets: dict
    settings: dict
    workpiece_clearance_mm: float = 0.
    check_beam: bool = True

    def __call__(self, model):
        return _SafetyCheck(model, self)


def paper_collision_factory(factory):
    """Keep every physical mesh and clearance rule, skipping only the optical ray."""
    if isinstance(factory, _FrozenGeometry):
        return replace(factory, check_beam=False)
    return factory


def capture_safety(sim):
    """Copy posed meshes; no Viser handles or live transform closures cross threads."""
    inventory = SceneGeometry(sim)
    objects = tuple(replace(obj, transform=obj.transform.copy(),
                            mesh=obj.mesh.copy(include_cache=False)) for obj in inventory.objects)
    offsets = {}
    references = {}
    for obj in objects:
        if obj.link is not None:
            if obj.link not in references:
                references[obj.link] = np.linalg.inv(_frame(sim.model, obj.link))
            offsets[obj.id] = references[obj.link] @ obj.transform
    return _FrozenGeometry(objects, tuple(inventory.exclude_pairs), offsets,
                           validate_detection(sim.detection.settings))


class _SafetyCheck:
    def __init__(self, model, snapshot):
        self.model = model
        self.objects = [replace(obj, transform=obj.transform.copy()) for obj in snapshot.objects]
        self.moving = {}
        for obj in self.objects:
            if obj.link:
                self.moving.setdefault(obj.link, []).append((obj, snapshot.offsets[obj.id]))
        self.workpiece_clearance_mm = validate_workpiece_clearance_mm(snapshot.workpiece_clearance_mm)
        pairs = _workpiece_clearance_pairs(self.objects, model) if self.workpiece_clearance_mm else ()
        self.checker = CollisionChecker(self.objects, exclude_pairs=snapshot.exclusions,
                                       clearance_pairs=pairs, clearance_m=self.workpiece_clearance_mm / 1000.)
        self.settings = snapshot.settings
        self.obstacles = None
        if snapshot.check_beam:
            self.obstacles, _ = optical_obstacles(self.objects, self.settings["optical_windows_transmit"])
        self.cutting_contact = CuttingContact(self.objects)

    def __call__(self, start_world, end_world, phase):
        if phase not in {"cut", "lead", "transfer"}:
            raise ValueError("未知的规划运动阶段")
        # A new sample can change both heads and the rail. Never retain roots across calls.
        roots = {}
        for link, parts in self.moving.items():
            frame = _frame(self.model, link, roots)
            for obj, offset in parts:
                obj.transform = frame @ offset
        report = self.checker.check(check_clearance=phase == "transfer")
        if phase in TIP_CONTACT_PHASES:
            report = self.cutting_contact.filter(report, self.objects)
        for contact in report.contacts:
            if contact.kind != "clearance":
                return f"碰撞：{contact.label_a} / {contact.label_b}"
        if report.contacts:
            closest = min(report.contacts, key=lambda contact: contact.distance_m)
            return (f"工件安全距离不足：{closest.label_a} / {closest.label_b}，"
                    f"当前网格净距 {closest.distance_m * 1000:.2f} mm，"
                    f"须大于 {self.workpiece_clearance_mm:g} mm")
        if self.obstacles is None:
            return None
        hit = check_occlusion(start_world, end_world, self.obstacles,
                              start_margin_m=self.settings["start_margin_mm"] / 1000.,
                              end_margin_m=self.settings["end_margin_mm"] / 1000.)
        if hit.blocked:
            return f"光路遮挡：{hit.label}"
        return None
