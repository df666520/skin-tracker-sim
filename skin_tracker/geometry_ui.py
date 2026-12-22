"""Flange-relative numeric TCP setup and real CAD boundary acquisition."""
from __future__ import annotations

from .menu_layout import menu_folder, menu_help

import copy
import csv
import hashlib
import json
from pathlib import Path
import uuid

import numpy as np
from scipy.spatial.transform import Rotation

from .cad_topology import load_topology, load_picker_mesh, nearest_polyline, resample_polyline
from .config import ROOT
from .geometry_state import validate_workbench
from .kinematics import matrix_to_wxyz
from .tool_geometry import ray_mesh_hit
from .path_pose import build_path_definition, path_poses


CAD_LABELS = {"plane":"平面", "cylinder":"圆柱面", "circle":"圆弧", "line":"直线",
              "cone":"圆锥面", "bspline":"样条", "bezier":"贝塞尔曲线"}
DEFINITIONS = {"1 · 位置 XYZ":"position", "2 · 位置＋法向":"normal", "3 · 完整位姿":"pose"}


def transform_points(matrix, points):
    return np.asarray(points) @ matrix[:3, :3].T + matrix[:3, 3]


def _segments(points):
    points = np.asarray(points, dtype=np.float32)
    return np.stack((points[:-1], points[1:]), axis=1)


class GeometryWorkbench:
    def __init__(self, sim):
        self.sim, self.server = sim, sim.server
        self.targets = {k:v for k,v in sim.scene.geometry_targets().items() if k == "skin"}
        self.topologies, self.pickers = {}, {}
        for target, path in sim.config.get("geometry_assets", {}).items():
            if target != "skin":
                continue
            if target not in self.targets:
                raise ValueError(f"当前场景没有可拾取的 {target} 模型")
            topology = load_topology(path)
            mesh_path = self.targets[target].get("mesh_path")
            if mesh_path and hashlib.sha256(Path(mesh_path).read_bytes()).hexdigest() != topology["source"]["mesh_sha256"]:
                raise ValueError(f"{target} 的 CAD 拓扑与显示网格不匹配")
            self.topologies[target] = topology
            self.pickers[target] = load_picker_mesh(path, topology)
        self.parent = sim.model.tcp_reference_link
        self.state = validate_workbench(sim.config.get("geometry_workbench") or {
            "parent_link": self.parent, "features": [], "paths": []})
        self.active_pick = None
        self.snapshots = {}
        self.boundary = None
        self.path_map = {}
        self.boundary_entries = {}
        scene = self.server.scene
        self.skin_root = scene.add_frame("/geometry/skin", show_axes=False)
        self.boundary_line = scene.add_line_segments("/geometry/skin/boundary", np.zeros((1,2,3),np.float32),
            (255,178,37), thickness=4., thickness_units="screen", visible=False)
        self.path_line = scene.add_line_segments("/geometry/skin/path", np.zeros((1,2,3),np.float32),
            (184,65,213), thickness=3., thickness_units="screen", visible=False)
        self.path_marker = scene.add_icosphere("/geometry/skin/sample", radius=.005, color=(255,53,110), visible=False)
        self.path_normal = scene.add_line_segments("/geometry/skin/normal",np.zeros((1,2,3),np.float32),
            (255,127,30),thickness=3.,thickness_units="screen",visible=False)
        self.path_frame = scene.add_frame("/geometry/skin/pose",axes_length=.065,axes_radius=.0015,visible=False)
        self.gui()
        self.sync_paths()
        self.sync_tcp()
        self.sync_boundary_entries()
        for key, target in self.targets.items():
            if key not in self.topologies:
                continue
            def click(event, target_key=key):
                if self.active_pick != target_key or event.client_id is None:
                    return
                snapshot = self.snapshots.get(target_key)
                if snapshot is not None:
                    sim.events.put(("geo:pick", (target_key, event.ray_origin,
                        event.ray_direction, copy.deepcopy(snapshot))))
            target["handle"].on_click(click)
        self.update()

    def button(self, label, action, **kwargs):
        return self.sim.button(label, "geo:"+action, **kwargs)

    def watch(self, handle, action):
        return self.sim.watch(handle, "geo:"+action)

    def gui(self):
        g = self.server.gui
        with menu_folder(self.sim,"TCP 与刀具", expand_by_default=True):
            menu_help(self.sim,f"TCP 位姿以机器人末端法兰 **{self.parent}** 为参考。")
            self.tcp_xyz = g.add_vector3("位置 X / Y / Z · mm", (0.,0.,0.), step=.1)
            self.tcp_rpy = g.add_vector3("欧拉角 Rx / Ry / Rz · °", (0.,0.,0.), step=.1)
            menu_help(self.sim,"采用固定轴 XYZ 欧拉角，旋转矩阵为 **Rz(rz) · Ry(ry) · Rx(rx)**。位置表示 TCP 原点在法兰坐标系中的坐标。")
            self.button("应用 TCP 位姿", "tcp_apply")
            self.button("清除 TCP 定义", "tcp_clear")
            menu_help(self.sim,"应用或清除 TCP 后自动保存当前场景；常规启动会恢复最近保存或读取的场景。")
            self.tool_visible = self.watch(g.add_checkbox("显示末端刀具", bool(self.sim.config.get("tool_visible",True))), "tool_visible")
            self.sim.button("刀具近景", "tool_closeup")
            self.tcp_status = g.add_markdown("")
        if "skin" in self.topologies:
            with menu_folder(self.sim,"蒙皮边界与轨迹", expand_by_default=False):
                self.boundary_kind = self.watch(g.add_dropdown("边界类型", ["面的外轮廓", "单条 CAD 边"]), "boundary_kind")
                self.boundary_choice = self.watch(g.add_dropdown("CAD 边界", ["暂无边界"]), "boundary_select")
                self.snap_mm = g.add_number("边界捕捉距离 / mm", 5., min=.01, max=100., step=1.)
                self.button("开始蒙皮边界拾取", "pick_skin")
                self.button("结束边界拾取", "pick_stop")
                self.sim.button("蒙皮近景", "workpiece_closeup")
                self.boundary_status = g.add_markdown("可点击蒙皮选择所在面的外轮廓，或在下拉列表中直接选择。")
                self.path_name = g.add_text("轨迹名称", "蒙皮边界")
                self.definition_ui = self.watch(g.add_dropdown("轨迹点定义",list(DEFINITIONS)),"path_definition")
                self.normal_faces = {f"{f['id']} · {CAD_LABELS.get(f['surface']['kind'],f['surface']['kind'])} · {f['area_m2']:.6f} m²":f
                    for f in self.topologies["skin"]["faces"]}
                upper_face = max(self.topologies["skin"]["faces"],key=lambda f:
                    (f["area_m2"] > .5*max(p["area_m2"] for p in self.topologies["skin"]["faces"]),
                     transform_points(self.targets["skin"]["source_to_local"],np.mean(f["bounds_m"],axis=0))[2]))
                normal_default = next(k for k,v in self.normal_faces.items() if v["id"]==upper_face["id"])
                self.normal_face_ui = g.add_dropdown("法向参考面",list(self.normal_faces),initial_value=normal_default,disabled=True)
                menu_help(self.sim,"位置＋法向：保存 CAD 面朝外法向。完整位姿：Z 沿法向、X 沿路径切向、Y=Z×X。单条边需指定相邻参考面；面外轮廓使用该面。")
                self.spacing_mm = g.add_number("最大采样间距 / mm", 5., min=.1, max=500., step=1.)
                self.reverse = g.add_checkbox("反转轨迹方向", False)
                self.button("从所选边界生成轨迹", "path_build")
                self.path_choice = self.watch(g.add_dropdown("已保存轨迹", ["暂无轨迹"]), "path_select")
                self.button("更新所选轨迹的点定义","path_redefine")
                self.preview = self.watch(g.add_slider("轨迹点预览 / %", 0.,100.,.1,0.), "path_preview")
                self.path_status = g.add_markdown("")
                self.button("删除选中轨迹", "path_remove")
                self.export_path = g.add_text("轨迹导出文件", str(ROOT/"outputs"/"machining_path.json"))
                self.button("导出轨迹 JSON / CSV", "path_export")
                menu_help(self.sim,"黄色为所选 CAD 边界，紫色为轨迹，红点为预览点；橙线表示法向，RGB 表示路径点坐标系。生成轨迹后，在“轨迹执行”中求解并播放机器人运动。")

    def persist(self):
        self.state = validate_workbench(self.state)
        self.sim.config["geometry_workbench"] = copy.deepcopy(self.state)

    @staticmethod
    def choices(handle, mapping, fallback, preferred=None):
        old = handle.value
        options = list(mapping) or [fallback]
        handle.options = options
        handle.value = preferred if preferred in options else old if old in options else options[0]

    def sync_tcp(self):
        spec = self.sim.model.tcp_spec
        if spec:
            if spec["parent_link"] == self.parent:
                # Keep the user's Euler representation, including e.g. 270 degrees.
                xyz, rpy = spec["xyz_m"], spec["rpy_deg"]
            else:
                # Old scenes can use another rigid tool link. Re-express the same
                # physical TCP in the flange frame before exposing it for editing.
                matrix = np.linalg.inv(self.sim.model.transform(self.parent)) @ self.sim.model.tcp_transform
                xyz = matrix[:3,3].tolist()
                rpy = Rotation.from_matrix(matrix[:3,:3]).as_euler("xyz",degrees=True).tolist()
                normalized = self.sim.model.set_tcp({"parent_link":self.parent,"xyz_m":xyz,"rpy_deg":rpy})
                self.sim.config["tool_tcp"] = copy.deepcopy(normalized)
            self.tcp_xyz.value = tuple(np.asarray(xyz)*1000)
            self.tcp_rpy.value = tuple(rpy)
        else:
            self.tcp_xyz.value = (0.,0.,0.)
            self.tcp_rpy.value = (0.,0.,0.)
        self.tcp_status.content = ("**TCP 已定义**，可修改位姿后点击“应用 TCP 位姿”。" if spec else "**尚未定义 TCP**。输入相对法兰的位姿后点击“应用 TCP 位姿”。")

    def apply_tcp(self, point, rpy):
        spec = self.sim.model.set_tcp({"parent_link":self.parent, "xyz_m":list(point), "rpy_deg":list(rpy)})
        self.sim.config["tool_tcp"] = copy.deepcopy(spec)
        self.sync_tcp()
        self.sim.feedback.content = "TCP 相对法兰的位姿已更新。"

    def sync_boundary_entries(self):
        if "skin" not in self.topologies:
            return
        topo = self.topologies["skin"]
        preferred = None
        if self.boundary_kind.value == "面的外轮廓":
            self.boundary_entries = {f"{f['id']} · {CAD_LABELS.get(f['surface']['kind'],f['surface']['kind'])} · {f['area_m2']:.6f} m²":
                {"id":f["id"], **f["outer_wire"]} for f in topo["faces"] if f.get("outer_wire") and len(f["outer_wire"]["points_m"])>=2}
            # Start with the upper broad skin face, rather than a 2 mm side wall.
            if self.boundary_choice.value not in self.boundary_entries:
                maximum = max(f["area_m2"] for f in topo["faces"])
                broad = [f for f in topo["faces"] if f["area_m2"] >= maximum*.5]
                transform = self.targets["skin"]["source_to_local"]
                face = max(broad,key=lambda f:transform_points(transform,np.mean(f["bounds_m"],axis=0))[2])
                preferred = next((k for k,v in self.boundary_entries.items() if v["id"]==face["id"]),None)
        else:
            self.boundary_entries = {f"{e['id']} · {CAD_LABELS.get(e['kind'],e['kind'])} · {e['length_m']*1000:.2f} mm":e
                for e in topo["edges"] if len(e["points_m"])>=2}
        self.choices(self.boundary_choice, self.boundary_entries, "暂无边界",preferred)
        self.select_boundary()

    def select_boundary(self):
        self.boundary = self.boundary_entries.get(self.boundary_choice.value)
        self.boundary_line.visible = self.boundary is not None
        if self.boundary:
            points = transform_points(self.skin_local_transform(), self.boundary["points_m"])
            self.boundary_line.points = _segments(points)
            length = np.linalg.norm(np.diff(points,axis=0),axis=1).sum()
            self.boundary_status.content = f"已选 **{self.boundary['id']}** · {'闭合' if self.boundary['closed'] else '开放'} · 长度约 **{length*1000:.2f} mm**。"

    def hide_boundary_highlight(self):
        """Leave the CAD controls intact while previewing a saved toolpath."""
        self.active_pick = None
        self.boundary_line.visible = False
        if "skin" in self.topologies:
            self.boundary_status.content = "边界拾取已关闭。"

    def sync_paths(self, selected=None):
        if "skin" not in self.topologies:
            return
        self.path_map = {f"{p['name']} · {p['id']}":p for p in self.state["paths"]}
        preferred = next((k for k,v in self.path_map.items() if v["id"]==selected),None)
        self.choices(self.path_choice,self.path_map,"暂无轨迹",preferred)
        self.draw_path()

    def remove_path(self, identifier):
        """Delete by stable ID, independent of which UI currently owns selection."""
        if not any(path["id"]==identifier for path in self.state["paths"]):
            raise ValueError("轨迹已不存在，请重新选择")
        self.state["paths"] = [path for path in self.state["paths"] if path["id"]!=identifier]
        self.persist()
        self.sync_paths()

    def replace_path(self, edited):
        """Validate an edited path before publishing it. Keep other path identities stable."""
        identifier = edited["id"]
        index = next((i for i, path in enumerate(self.state["paths"]) if path["id"] == identifier), None)
        if index is None:
            raise ValueError("轨迹已不存在，请重新选择")
        checked = validate_workbench({"parent_link": self.state["parent_link"], "paths": [edited]})
        self.state["paths"][index] = checked["paths"][0]
        self.sim.config["geometry_workbench"] = copy.deepcopy(self.state)
        self.sync_paths(identifier)

    def draw_path(self):
        if "skin" not in self.topologies:
            return
        path = self.path_map.get(self.path_choice.value)
        self.path_line.visible = self.path_marker.visible = path is not None
        self.path_normal.visible = self.path_frame.visible = False
        if path:
            points = transform_points(self.skin_local_transform(), path["points_m"])
            self.path_line.points = _segments(points)
            index = round(self.preview.value/100*(len(points)-1))
            self.path_marker.position = points[index]
            definition = path.get("definition","position")
            if definition in {"normal","pose"}:
                _, rotations = path_poses(path,self.skin_local_transform())
                self.path_normal.points = _segments([points[index],points[index]+rotations[index,:,2]*.08])
                self.path_normal.visible = True
                if definition == "pose":
                    self.path_frame.position = points[index]
                    self.path_frame.wxyz = matrix_to_wxyz(rotations[index])
                    self.path_frame.visible = True
            label = next(k for k,v in DEFINITIONS.items() if v==definition)
            self.path_status.content = f"**{label}** · **{len(points)} 个轨迹点** · 第 **{index+1}** 点 · 总长 **{np.linalg.norm(np.diff(points,axis=0),axis=1).sum()*1000:.2f} mm**。"
        else:
            self.path_status.content = "尚未生成轨迹。"

    def set_pick(self, target):
        if target not in (None,"skin"):
            raise ValueError("当前仅支持蒙皮边界拾取；TCP 请直接输入相对法兰的位姿")
        self.sim.stop()
        self.active_pick = target
        if "skin" in self.topologies:
            if target == "skin" and not self.boundary_line.visible:
                self.select_boundary()
            self.boundary_status.content = ("**正在拾取**：单击蒙皮，选中边界将显示为黄色轮廓。"
                if target == "skin" else "边界拾取已关闭。")

    def pick(self, payload):
        key, origin, direction, snapshot = payload
        if key != "skin" or self.active_pick != key:
            return
        world_from_raw = snapshot["world_transform"] @ snapshot["source_to_local"]
        raw_from_world = np.linalg.inv(world_from_raw)
        picker, topo = self.pickers[key], self.topologies[key]
        hit = ray_mesh_hit(picker["vertices_m"], picker["triangles"],
            transform_points(raw_from_world,origin),raw_from_world[:3,:3]@np.asarray(direction))
        if hit is None:
            raise ValueError("未命中蒙皮，请放大模型后重试")
        face = topo["faces"][int(picker["face_indices"][hit.triangle_index])]
        if self.boundary_kind.value == "面的外轮廓":
            identifier = face["id"]
        else:
            ids = set(face["outer_wire"]["edge_ids"])
            for wire in face.get("inner_wires",[]):
                ids.update(wire["edge_ids"])
            edges = [e for e in topo["edges"] if e["id"] in ids and len(e["points_m"])>=2]
            # Snapping distance is measured in actual world metres, including
            # anisotropic scaling, rather than the original CAD dimensions.
            edges = [{**e,"points_m":transform_points(world_from_raw,e["points_m"])} for e in edges]
            edge, nearest = self.nearest_edge(edges,transform_points(world_from_raw,hit.point))
            if nearest["distance_m"] > self.snap_mm.value/1000:
                raise ValueError("请靠近边界点击，或增大本面板中的边界捕捉距离")
            identifier = edge["id"]
        self.boundary_choice.value = next(k for k,v in self.boundary_entries.items() if v["id"]==identifier)
        self.select_boundary()

    @staticmethod
    def nearest_edge(edges, point):
        if not edges:
            raise ValueError("当前面没有符合类型的边，请选择另一面或捕捉类型")
        candidates = [(e,nearest_polyline(e["points_m"],point,closed=e["closed"])) for e in edges]
        return min(candidates,key=lambda pair:pair[1]["distance_m"])

    def export(self):
        path = self.path_map.get(self.path_choice.value)
        if path is None:
            raise ValueError("请先生成并选择一条轨迹")
        target = self.sim.scene.geometry_targets()["skin"]
        transform = target["world_transform"] @ target["source_to_local"]
        points = np.asarray(path["points_m"])
        world = transform_points(transform,points)
        definition = path.get("definition","position")
        extra = {}
        csv_header, csv_extra = [], [[] for _ in points]
        if definition in {"normal","pose"}:
            _, rotations = path_poses(path,transform)
            world_normals = rotations[:,:,2]
            extra["world_normals"] = world_normals.tolist()
            csv_header += ["world_nx","world_ny","world_nz"]
            csv_extra = world_normals.tolist()
            if definition == "pose":
                angles = Rotation.from_matrix(rotations).as_euler("xyz",degrees=True)
                extra["world_rpy_deg"] = angles.tolist()
                csv_header += ["world_rx_deg","world_ry_deg","world_rz_deg"]
                csv_extra = np.column_stack((world_normals,angles)).tolist()
        output = Path(self.export_path.value.strip().strip('"')).expanduser()
        if not output.is_absolute():
            output = ROOT/output
        if output.suffix.lower() not in {".json",".csv"}:
            raise ValueError("轨迹导出文件扩展名应为 .json 或 .csv")
        output.parent.mkdir(parents=True,exist_ok=True)
        if output.suffix.lower() == ".json":
            data = {"schema_version":2,"unit":"m", "path":path,"definition":definition,
                "source_cad_to_world":transform.tolist(),"world_points_m":world.tolist(),
                "tool_tcp":self.sim.model.tcp_spec, **extra,
                "note":"World data is an export-time snapshot. Path definitions are geometric targets; inverse kinematics is prepared separately in the simulator."}
            output.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding="utf-8")
        else:
            with output.open("w",newline="",encoding="utf-8-sig") as stream:
                writer = csv.writer(stream)
                writer.writerow(["index","cad_x_m","cad_y_m","cad_z_m","world_x_m","world_y_m","world_z_m",*csv_header])
                writer.writerows([i,*a,*b,*c] for i,(a,b,c) in enumerate(zip(points,world,csv_extra)))
        self.sim.feedback.content = f"轨迹已导出：`{output}`。世界坐标对应本次导出时的平台布局。"

    def definition_data(self, points, boundary_id):
        definition = DEFINITIONS[self.definition_ui.value]
        reference = boundary_id
        topology = self.topologies["skin"]
        faces = {f["id"]:f for f in topology["faces"]}
        if definition != "position" and boundary_id not in faces:
            face = self.normal_faces[self.normal_face_ui.value]
            ids = set(face["outer_wire"]["edge_ids"])
            for wire in face.get("inner_wires",[]):
                ids.update(wire["edge_ids"])
            if boundary_id not in ids:
                raise ValueError("所选法向参考面不与该 CAD 边相邻，请选择相邻面")
            reference = face["id"]
        extras = build_path_definition(points,reference,topology,definition)
        if definition != "position":
            extras["normal_reference_face"] = reference
        return extras

    def dispatch(self, action, value):
        action = action.removeprefix("geo:")
        if action in {"pick_skin","pick_stop"}:
            self.set_pick("skin" if action == "pick_skin" else None)
        elif action == "pick":
            self.pick(value)
        elif action == "tcp_apply":
            self.apply_tcp(np.asarray(self.tcp_xyz.value)/1000,self.tcp_rpy.value)
        elif action == "tcp_clear":
            self.sim.model.set_tcp(None)
            self.sim.config.pop("tool_tcp",None)
            self.sync_tcp()
        elif action == "tool_visible":
            if not isinstance(value,bool):
                raise ValueError("刀具显示选项必须为布尔值")
            self.sim.scene.set_tool_visible(value)
            self.sim.config["tool_visible"] = value
            self.tool_visible.value = value
        elif action == "boundary_kind":
            self.sync_boundary_entries()
        elif action == "boundary_select":
            self.select_boundary()
        elif action == "path_definition":
            self.normal_face_ui.disabled = DEFINITIONS[self.definition_ui.value] == "position"
        elif action == "path_redefine":
            selected = self.path_map.get(self.path_choice.value)
            if selected is None:
                raise ValueError("请先在已保存轨迹中选择一条轨迹")
            extras = self.definition_data(selected["points_m"],selected["source_boundary"])
            candidate = copy.deepcopy(self.state)
            path = next(p for p in candidate["paths"] if p["id"]==selected["id"])
            for field in ("normals_m","rpy_deg","rotations","normal_reference_face","orientation_edit"):
                path.pop(field,None)
            path.update(extras)
            self.state = validate_workbench(candidate)
            self.persist();self.sync_paths(path["id"])
            self.sim.feedback.content = "所选轨迹的点定义已更新，可在“轨迹执行”中重新求解。"
        elif action == "path_build":
            if self.boundary is None:
                raise ValueError("请先选择 CAD 边界")
            source = np.asarray(self.boundary["points_m"])
            if self.reverse.value:
                source = source[::-1]
            matrix = self.skin_local_transform()
            displayed = transform_points(matrix,source)
            sampled = resample_polyline(displayed,self.spacing_mm.value/1000,closed=self.boundary["closed"],max_points=200000)
            points = transform_points(np.linalg.inv(matrix),sampled)
            path = {"id":"p_"+uuid.uuid4().hex[:8],"name":self.path_name.value.strip() or "蒙皮边界",
                "target":"skin","coordinate_frame":"source_cad","points_m":points.tolist(),
                "closed":bool(self.boundary["closed"]),"spacing_m":self.spacing_mm.value/1000,
                "mesh_sha256":self.topologies["skin"]["source"]["mesh_sha256"],
                "source_boundary":self.boundary["id"],"reversed":bool(self.reverse.value)}
            path.update(self.definition_data(points,self.boundary["id"]))
            candidate = copy.deepcopy(self.state)
            candidate["paths"].append(path)
            self.state = validate_workbench(candidate)
            self.persist(); self.sync_paths(path["id"])
        elif action in {"path_select","path_preview"}:
            self.draw_path()
        elif action == "path_remove":
            selected = self.path_map.get(self.path_choice.value)
            if selected:
                self.remove_path(selected["id"])
        elif action == "path_export":
            self.export()

    def skin_local_transform(self):
        target = self.sim.scene.geometry_targets().get("skin")
        return np.eye(4) if target is None else target["source_to_local"]

    def update(self):
        targets = {k:v for k,v in self.sim.scene.geometry_targets().items() if k == "skin"}
        self.snapshots = {key:{"world_transform":target["world_transform"].copy(),
            "source_to_local":target["source_to_local"].copy()} for key,target in targets.items()}
        if "skin" in targets:
            matrix = targets["skin"]["world_transform"]
            self.skin_root.position = matrix[:3,3]
            self.skin_root.wxyz = matrix_to_wxyz(matrix[:3,:3])
            self.skin_root.visible = self.sim.skin_ui.value
            local = targets["skin"]["source_to_local"]
            if not np.array_equal(getattr(self,"_drawn_skin_transform",None),local):
                self._drawn_skin_transform = local.copy()
                self.targets = targets
                if self.boundary_line.visible:
                    self.select_boundary()
                self.draw_path()
