"""Shared scaling controls for imported static meshes and the skin/fixture CAD."""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .menu_layout import menu_folder, menu_help
from .mesh_scaling import PIVOTS, validate_scaling

SLOTS = {"rail_fixed":"导轨固定部分", "carriage":"滑台附加模型",
         "tracker_body":"跟踪仪机身", "tracker_head":"跟踪仪转动头", "workpiece":"工件"}


class ModelScaling:
    def __init__(self, sim):
        self.sim = sim
        self.options = {}
        gui = sim.server.gui
        with menu_folder(sim,"模型缩放"):
            menu_help(sim,"选择蒙皮、单个夹具或已载入的外部模型。最终各轴比例＝整体比例 × XYZ 比例；"
                "1 为原尺寸。XYZ 沿模型局部轴，蒙皮与夹具沿平台装配轴（随平台旋转）。"
                "每次应用均从原网格计算，不累乘。整体装配缩放叠加在各部件缩放之后；"
                "整体建议使用底面中心保持底部高度。缩放同步影响碰撞、断光检测及轨迹，应用后须重新规划。")
            self.target = sim.watch(gui.add_dropdown("缩放对象",["暂无可缩放模型"]),"scale:target")
            self.uniform = gui.add_number("整体比例",1.,min=.001,max=1000.,step=.05)
            self.xyz = gui.add_vector3("分轴比例 X / Y / Z",(1.,1.,1.),min=(.001,)*3,max=(1000.,)*3,step=.05)
            self.pivot = gui.add_dropdown("缩放中心",list(PIVOTS))
            self.expand = gui.add_checkbox("自动扩大平台以覆盖夹具",True)
            self.apply_button = sim.button("应用模型缩放","scale:apply")
            self.reset_button = sim.button("恢复所选对象原比例","scale:reset")
            self.info = gui.add_markdown("")
        self.sync_options()

    def sync_options(self):
        old = self.options.get(self.target.value)
        self.options = {}
        assembly = self.sim.scene.workpiece_assembly
        if assembly is not None:
            self.options["蒙皮与夹具整体"] = ("workpiece","assembly")
            self.options["蒙皮"] = ("workpiece","skin")
            for index, path in enumerate(assembly.spec["fixture_meshes"],1):
                self.options[f"夹具 {index} · {Path(path).stem}"] = ("workpiece",f"fixture_{index}")
        for slot, spec in self.sim.config.get("meshes",{}).items():
            if slot in self.sim.scene.external_meshes:
                self.options[f"外部模型 · {SLOTS.get(slot,slot)} · {Path(spec['path']).stem}"] = ("external",slot)
        self.target.options = list(self.options) or ["暂无可缩放模型"]
        self.target.value = next((k for k,v in self.options.items() if v==old),self.target.options[0])
        for handle in (self.target,self.uniform,self.xyz,self.pivot,self.apply_button,self.reset_button):
            handle.disabled = not bool(self.options)
        self.sync_selection()

    def sync_selection(self):
        selection = self.options.get(self.target.value)
        if selection is None:
            self.info.content = "请先导入外部模型，或读取包含蒙皮与夹具的场景。"
            self.expand.visible = False
            return
        kind,key = selection
        assembly = self.sim.scene.workpiece_assembly
        if kind == "workpiece":
            value = assembly.spec.get("scaling",{}).get(key,{"pivot":"bottom_center"} if key=="assembly" else {})
            bounds = (assembly.prepared.bounds if key=="assembly" else
                      assembly.prepared.meshes[0 if key=="skin" else int(key.split("_")[1])].bounds)
        else:
            spec = self.sim.config["meshes"][key]
            value = spec.get("scaling")
            mesh = self.sim.scene.external_meshes[key]
            rotation = Rotation.from_euler("xyz",spec.get("rpy_deg",[0,0,0]),degrees=True).as_matrix()
            points = (mesh.vertices-spec.get("xyz",[0,0,0])) @ rotation
            bounds = np.array([points.min(axis=0),points.max(axis=0)])
        value = validate_scaling(value)
        self.uniform.value = value["uniform"]
        self.xyz.value = tuple(value["xyz"])
        self.pivot.value = next(label for label,key in PIVOTS.items() if key==value["pivot"])
        self.expand.visible = kind=="workpiece"
        dimensions = np.diff(bounds,axis=0)[0]*1000
        self.info.content = ("当前尺寸 X × Y × Z：**"+" × ".join(f"{v:.2f}" for v in dimensions)+" mm**。\n\n"
                             "坐标轴："+("平台装配局部轴" if kind=="workpiece" else "导入模型局部轴")+"。")

    def dispatch(self, action, value=None):
        if action=="scale:target":
            self.sync_selection()
            return
        if action not in {"scale:apply","scale:reset"}:
            return
        selection = self.options.get(self.target.value)
        if selection is None:
            raise ValueError("请先选择可缩放模型")
        settings = validate_scaling({"uniform":1. if action=="scale:reset" else self.uniform.value,
            "xyz":[1.,1.,1.] if action=="scale:reset" else list(self.xyz.value),"pivot":PIVOTS[self.pivot.value]})
        kind,key = selection
        if kind=="workpiece":
            assembly = self.sim.scene.workpiece_assembly
            candidate = copy.deepcopy(assembly.spec)
            candidate.setdefault("scaling",{})[key] = settings
            assembly.set_scaling(candidate,expand_platform=self.expand.value)
            self.sim.config["workpiece_setup"] = copy.deepcopy(assembly.spec)
            self.sim.platform_size_ui.value = tuple(assembly.spec["platform_size_m"])
        else:
            candidate = copy.deepcopy(self.sim.config["meshes"][key])
            candidate["scaling"] = settings
            self.sim.scene.import_mesh(key,candidate)
            self.sim.config["meshes"][key] = candidate
        self.sim.stop()
        self.sim.tcp_drag.manual_stop()
        self.sim.execution.invalidate("模型尺寸已更新，请重新规划轨迹。")
        self.sim.geometry.set_pick(None)
        self.sim.geometry.update()
        self.sim.detection.invalidate()
        self.sync_selection()
        self.sim.dirty = True
        self.sim.persist_settings("模型缩放已应用，请重新规划轨迹")
