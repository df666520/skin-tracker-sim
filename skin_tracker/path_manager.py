"""Paged trajectory tree and cancellable, bounded joint-space point positioning."""
from __future__ import annotations

import hashlib
import html
import json
from pathlib import Path
import threading
import uuid
import warnings

import numpy as np
from scipy.spatial.transform import Rotation

from .execution import _json_default
from .kinematics import matrix_to_wxyz
from .menu_layout import menu_folder, menu_help
from .path_orientation_ui import PathOrientationEditor
from .path_pose import path_poses
from .trajectory import RobotKinematics, _orientation_error

DEFINITIONS = {"position":"位置", "normal":"位置＋法向", "pose":"完整位姿"}
PAGE_SIZE = 50
COMMANDS = {"toggle", "select", "goto", "page"}


def point_target(path, index, world, reference=None):
    """Transform only the requested point, including scaled CAD normals/frames."""
    if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < len(path["points_m"]):
        raise ValueError("轨迹点号超出范围，请重新选择")
    # path_poses validates a path of at least two points; duplicating this point
    # avoids transforming/transporting up to 200000 unrelated point frames.
    sample = {key: value for key,value in path.items()
              if key not in {"points_m","normals_m","rpy_deg","rotations"}}
    for key in ("points_m","normals_m","rpy_deg","rotations"):
        if key in path:
            sample[key] = [path[key][index], path[key][index]]
    points, rotations = path_poses(sample,world,fixed_rotation=reference)
    result = np.eye(4)
    result[:3,3], result[:3,:3] = points[0], rotations[0]
    return result, path.get("definition","position")


def _solve_point(kin, target, rail, seed, mode, events, job, cancel):
    """Detached worker: never mutate the simulator, GUI, or scene."""
    try:
        result = kin.solve(target,rail,seed,constraint=mode,multi_seed=True,
                           max_nfev=180,cancel_event=cancel)
        events.put(("paths:result",{"job":job,"result":result}))
    except Exception as exc:
        events.put(("paths:error",{"job":job,"message":str(exc)}))


class PathManager:
    def __init__(self, sim):
        self.sim = sim
        self.session = uuid.uuid4().hex
        self.selected = None
        self.expanded, self.pages = set(), {}
        self.stage = "idle"
        self._job = self._cancel = self._thread = self._snapshot = None
        self._signature = None
        self._last_command = None
        self._check_elapsed = 0.
        self._elapsed = self._duration = 0.
        self.speed = 15.
        scene = sim.server.scene
        self.marker = scene.add_icosphere("/path_manager/point",radius=.007,color=(20,150,240),visible=False)
        self.frame = scene.add_frame("/path_manager/frame",axes_length=.065,axes_radius=.0015,visible=False)
        self.label = scene.add_label("/path_manager/label","",visible=False)
        gui = sim.server.gui
        with menu_folder(sim,"轨迹管理",expand_by_default=True):
            self.bridge = gui.add_text("轨迹管理操作通道","")
            @self.bridge.on_update
            async def capture(event):
                if event.client_id is None:
                    return
                try:
                    raw = event.target.value
                    if len(raw)>4096:return
                    message = json.loads(raw)
                    if (not isinstance(message,dict) or message.get("session")!=self.session
                            or message.get("op") not in COMMANDS):return
                    sim.events.put(("paths:"+message["op"],message))
                except (ValueError,TypeError):
                    return
            self.orientation = PathOrientationEditor(self)
            self.tree = gui.add_html("")
            self.point_ui = gui.add_number("管理点号",1,min=1,max=200000,step=1)
            sim.button("查看指定轨迹点","paths:locate")
            self.move_button = sim.button("移动到选中点","paths:move")
            self.stop_button = sim.button("停止点位定位","paths:stop",disabled=True)
            self.delete_button = sim.button("删除当前轨迹","paths:delete",disabled=True,
                hint="删除所选整条轨迹及其全部点位，并保存当前场景")
            self.speed_ui = sim.watch(gui.add_number("点位关节速度 / °/s",self.speed,min=.1,max=60.,step=1.),"paths:speed")
            self.status = gui.add_markdown("展开轨迹，单击预览点位，双击定位机器人。")
            self.details = gui.add_markdown("尚未选择轨迹点。")
            menu_help(sim,"双击点位或按 Enter 按该轨迹定义求解：位置、位置＋法向或完整位姿。"
                "导轨保持当前站位，使用当前仿真机器人（含已应用参数偏差）与 TCP 求解。"
                "未找到满足关节限位和容差的解时保持当前位置。定位为限速关节空间运动，"
                "不保证 TCP 沿直线接近；启用碰撞暂停时沿用检测面板的离散检测，不自动避障。")
        self._css = Path(__file__).with_suffix(".css").read_text(encoding="utf-8")
        self._script = Path(__file__).with_suffix(".js").read_text(encoding="utf-8")
        self.update()
        for client in sim.server.get_clients().values():
            self.install(client)

    @property
    def active(self):
        return self.stage in {"solving","moving"}

    def install(self, client):
        from viser import _messages
        client._websock_connection.queue_message(_messages.RunJavascriptMessage(source=self._script))

    def path(self, identifier):
        for path in self.sim.geometry.state["paths"]:
            if path["id"]==identifier:return path
        raise ValueError("轨迹已不存在，请刷新列表后重新选择")

    def world(self, path):
        target = self.sim.scene.geometry_targets().get(path.get("target","skin"))
        if target is None:raise ValueError("当前没有对应的蒙皮模型")
        topology = self.sim.geometry.topologies.get(path.get("target","skin"))
        if topology and path.get("mesh_sha256")!=topology["source"]["mesh_sha256"]:
            raise ValueError("轨迹与蒙皮模型不匹配，请重新提取")
        return target["world_transform"] @ target["source_to_local"]

    def _fingerprint(self, identifier, index):
        path = self.path(identifier)
        target, mode = point_target(path,index,self.world(path))
        data = {"target":target,"mode":mode,"model":id(self.sim.model),"tcp":self.sim.model.tcp_spec,
                "robot":{k:self.sim.config.get(k) for k in ("robot_urdf","arm_joints","rail_joint",
                    "rail_limits_m","robot_base_rpy_deg","robot_parameter_errors","rail_installation")}}
        return hashlib.sha256(json.dumps(data,sort_keys=True,default=_json_default).encode()).hexdigest()

    def _report(self, text, *, feedback=False):
        self.status.content = text
        self.stop_button.disabled = not self.active
        if feedback:self.sim.feedback.content = text

    def stop(self, reason="点位定位已停止，机器人保持当前位置。"):
        if self._cancel is not None:self._cancel.set()
        self._job = None
        self.stage = "idle"
        self._report(reason)

    def close(self):
        self.stop()

    def replace_orientation(self, edited, *, restored):
        """Publish a full-path edit and discard plans tied to the previous tool frames."""
        if self.selected is None or self.selected[0] != edited["id"]:
            raise ValueError("轨迹已变化，请重新设置姿态。")
        self.sim.geometry.replace_path(edited)
        self.stop()
        self._snapshot = self._last_command = None
        self.sim.execution.invalidate("轨迹姿态已更改，请重新规划。")
        self.select(*self.selected)
        for name in ("multistation", "mdp_tests"):
            panel = getattr(self.sim, name, None)
            if panel is not None:
                panel.on_path_edited(edited["id"])
        message = "已恢复整条轨迹的原始姿态" if restored else "已更新整条轨迹的姿态"
        self._report(message + "，刀位坐标未改变。")
        self.sim.persist_settings(message)

    def delete_selected(self):
        if self.selected is None:
            raise ValueError("请先点开要删除的轨迹，或选择该轨迹的任一点位")
        identifier = self.selected[0]
        path = self.path(identifier)
        message = f"已删除轨迹「{path['name']}」及其 {len(path['points_m'])} 个点位"
        self.stop()
        self.sim.execution.invalidate("轨迹已删除，请选择轨迹并重新规划。")
        self.sim.geometry.remove_path(identifier)
        self.selected = None
        self._snapshot = self._last_command = None
        self.expanded.discard(identifier)
        self.pages.pop(identifier,None)
        self.point_ui.value = 1
        self._signature = None
        self.update()
        self._report(message+"。")
        self.sim.persist_settings(message)

    def before_action(self, action):
        if self.orientation.previewing and action in {
                "menu:mode", "menu:command", "menu:section", "menu:left_page", "menu:open_transfer",
                "geo:path_select", "geo:path_preview", "geo:path_redefine", "geo:path_remove",
                "multi:start", "multi:path", "multi:ik", "multi:diagnose", "multi:play", "multi:full_play",
                "mdptest:start",
                "exec:plan", "exec:play", "workpiece_layout", "scale:apply", "scale:reset"}:
            self.orientation.reset(self.orientation.path)
            self.update()
        if not self.active:return
        allowed = (action.startswith(("menu:","paths:","color_")) or action in {
            "save","overview","closeup","tracker_closeup","robot_closeup","tool_closeup","workpiece_closeup",
            "tracking_annotations","display","axes","beam","target_bracket","show_workpiece","drag",
            "geo:path_export","geo:path_preview","geo:tool_visible","detect:result","detect:error",
            "exec:progress","exec:done","exec:error","loop:export","loop:joint","loop:show_traces",
            "scale:target","cal:result","cal:error"})
        if not allowed:self.stop("其他操作改变了定位条件，已停止点位定位。")

    def select(self, identifier, index, *, reveal=False):
        path = self.path(identifier)
        point_target(path,index,self.world(path))  # Validate before changing selection.
        if self.active and self.selected!=(identifier,index):
            self.stop("已选择另一点位，停止当前定位。")
        elif self.selected != (identifier, index):
            self.stage = "idle"
            self._report("展开轨迹，单击预览点位，双击定位机器人。")
        self.selected = (identifier,index)
        if reveal:
            self.expanded = {identifier}
            self.pages[identifier] = index // PAGE_SIZE
            self._signature = None
        self.marker.color = (20,150,240)
        self.point_ui.value = index+1
        geometry = self.sim.geometry
        key = next(k for k,p in geometry.path_map.items() if p["id"]==identifier)
        if geometry.path_choice.value!=key:
            self.sim.execution.invalidate("所选轨迹已改变，请重新规划。")
        geometry.path_choice.value = key
        geometry.preview.value = 100.*index/(len(path["points_m"])-1)
        geometry.draw_path()
        self._show_point()
        menu=getattr(self.sim,"menu",None)
        if menu is not None and menu.settings["mode"]=="compact" and menu.settings["inspector_page"]!="轨迹":
            menu.dispatch("menu:inspector","轨迹")

    def _show_point(self):
        if self.selected is None:
            if self.orientation.path is not None:
                self.orientation.reset(None)
            self.marker.visible = self.frame.visible = self.label.visible = False
            self.details.content = "尚未选择轨迹点。"
            return
        path = self.path(self.selected[0]);index = self.selected[1]
        world = self.world(path)
        target,mode = point_target(path,index,world)
        preview = self.orientation.preview(path, index, world, bool(self.sim.skin_ui.value))
        if preview is not None:
            target[:3,:3] = preview
            mode = "pose"
        xyz = target[:3,3]*1000
        self.marker.position = self.frame.position = target[:3,3]
        self.frame.wxyz = matrix_to_wxyz(target[:3,:3])
        self.frame.axes_length = .135 if preview is not None else .065
        self.frame.axes_radius = .0035 if preview is not None else .0015
        self.label.position = target[:3,3]+[0,0,.17 if preview is not None else .025]
        name = path["name"]
        english = getattr(self.sim, "config", {}).get("menu_layout", {}).get("language") == "en"
        if name == "蒙皮边界" and english:
            name = "Skin boundary"
        suffix = (" · Preview" if english else " · 预览") if preview is not None else ""
        self.label.text = f"{name} · P{index+1:04d}{suffix}"
        self.marker.visible = self.label.visible = bool(self.sim.skin_ui.value)
        self.frame.visible = mode!="position" and bool(self.sim.skin_ui.value)
        text = f"**{path['name']} · P{index+1:04d}** · {DEFINITIONS[mode]}\n\n世界 XYZ / mm："+", ".join(f"{v:.3f}" for v in xyz)
        if mode!="position":
            text += "\n\n世界法向："+", ".join(f"{v:.5f}" for v in target[:3,2])
        if mode=="pose":
            with warnings.catch_warnings():
                warnings.simplefilter("ignore",UserWarning)
                angles = Rotation.from_matrix(target[:3,:3]).as_euler("xyz",degrees=True)
            text += "\n\n世界等效 Rx / Ry / Rz · °："+", ".join(f"{v:.3f}" for v in angles)
        self.details.content = ("预览中，尚未应用\n\n" if preview is not None else "") + text

    def begin(self, identifier, index):
        if self.orientation.previewing and self.selected and self.selected[0] == identifier:
            raise ValueError("请先应用姿态或取消预览，再进行点位定位。")
        path = self.path(identifier)
        kin = RobotKinematics(self.sim.model,nominal=False)
        seed = np.asarray(self.sim.arm,dtype=float).copy();rail = float(self.sim.rail)
        target,mode = point_target(path,index,self.world(path),kin.pose(rail,seed)[:3,:3])
        fingerprint = self._fingerprint(identifier,index)
        self.stop()
        self.sim.stop()
        self.sim.tcp_drag.manual_stop("已切换到轨迹点定位。")
        self.sim.execution.invalidate("已切换到轨迹点定位，请重新规划后执行整条轨迹。")
        self.sim.geometry.set_pick(None)
        self.select(identifier,index)
        self._snapshot = dict(path=identifier,index=index,name=path["name"],fingerprint=fingerprint,
                              rail=rail,seed=seed,target=target,mode=mode,kin=kin)
        self._last_command = seed.copy()
        self._job = uuid.uuid4().hex
        self._cancel = threading.Event()
        self.stage = "solving"
        self._report(f"正在求解 {path['name']} · P{index+1:04d}（{DEFINITIONS[mode]}），导轨 {rail:.3f} m。")
        self._thread = threading.Thread(target=_solve_point,daemon=True,name="point-positioning-ik",
            args=(kin,target,rail,seed,mode,self.sim.events,self._job,self._cancel))
        self._thread.start()

    def _valid(self):
        snap = self._snapshot
        if snap is None:return False
        try:
            return (abs(self.sim.rail-snap["rail"])<1e-9
                and np.allclose(self.sim.arm,self._last_command,atol=1e-8,rtol=0)
                and self._fingerprint(snap["path"],snap["index"])==snap["fingerprint"])
        except (ValueError,KeyError,IndexError):return False

    def _accept(self, payload):
        if payload.get("job")!=self._job or self.stage!="solving":return
        if not self._valid():
            self.stop("定位条件或机器人状态已改变，已丢弃过期逆解。")
            return
        result = payload["result"]
        snap = self._snapshot
        self._job = None
        if not result.success or result.cancelled:
            self.stage = "failed"
            self.marker.color = (235,55,65)
            detail = f"位置残差 {result.position_error_m*1000:.3f} mm"
            if snap["mode"]!="position":detail+=f"，{'法向' if snap['mode']=='normal' else '姿态'}残差 {result.orientation_error_deg:.3f}°"
            self._report(f"无法到达 {snap['name']} · P{snap['index']+1:04d}：当前站位与关节限位下未找到满足容差的解。"
                         f"{detail}。机器人保持当前位置。",feedback=True)
            return
        goal = np.asarray(result.arm_deg,dtype=float)
        # Revalidate the worker's joint bounds and achieved pose before movement.
        actual = snap["kin"].pose(snap["rail"],goal)
        if (goal.shape!=(6,) or not np.isfinite(goal).all()
                or np.linalg.norm(actual[:3,3]-snap["target"][:3,3])>.0002+1e-9
                or _orientation_error(actual[:3,:3],snap["target"][:3,:3],snap["mode"])>.2+1e-9):
            raise ValueError("点位逆解输出未通过位置、方向与限位复核")
        self._goal = goal.copy()
        self._duration = max(.2,1.5*float(np.max(np.abs(goal-snap["seed"]))) / self.speed)
        self._elapsed = self._check_elapsed = 0.
        self.stage = "moving"
        self._residual = f"位置残差 {result.position_error_m*1000:.3f} mm"
        if snap["mode"]!="position":self._residual+=f"，方向残差 {result.orientation_error_deg:.3f}°"
        self._report("点位可达，正在进行限速关节空间定位。"+self._residual+"。")

    def tick(self, dt):
        if not self.active:return False
        if not np.isfinite(dt) or dt<0:raise ValueError("定位时间步必须为有限非负数")
        if not self._valid():
            self.stop("定位条件或机器人状态已改变，已停止点位定位。")
            return False
        if self.stage!="moving":return False
        snap = self._snapshot
        self._elapsed = min(self._elapsed+dt,self._duration)
        u = self._elapsed/self._duration
        blend = u*u*(3-2*u)
        self.sim.arm = snap["seed"]+blend*(self._goal-snap["seed"])
        self._last_command = self.sim.arm.copy()
        self.sim.dirty = True
        self.sim.phase = f"点位定位 P{snap['index']+1:04d} · {100*u:.0f}%"
        if u>=1:
            self.sim.arm = self._goal.copy()
            self.stage = "complete"
            self.sim.phase = "轨迹点定位完成"
            self._report(f"已到达 {snap['name']} · P{snap['index']+1:04d}。{self._residual}。",feedback=True)
        return True

    def dispatch(self, action, value=None):
        op = action.removeprefix("paths:")
        if op in COMMANDS and (not isinstance(value,dict) or value.get("session")!=self.session):return
        try:
            if op in {"result","error"}:
                if not isinstance(value,dict) or value.get("job")!=self._job:return
                if op=="result":self._accept(value)
                else:self.stop("点位求解失败："+value["message"])
            elif op=="stop":self.stop()
            elif op.startswith("orientation_"):
                self.orientation.dispatch(op)
            elif op=="delete":self.delete_selected()
            elif op=="speed":
                speed = float(value)
                if not np.isfinite(speed) or not .1<=speed<=60:raise ValueError("点位速度应在 0.1～60 °/s 内")
                if self.active:self.stop("点位速度已更改，请重新双击点位。")
                self.speed = speed
            elif op in {"move","locate"}:
                if self.selected is None:raise ValueError("请先展开轨迹并选择点位")
                identifier = self.selected[0]
                if op=="move":self.begin(identifier,self.selected[1])
                else:
                    index = int(self.point_ui.value)-1
                    if index+1!=self.point_ui.value:raise ValueError("点号必须是整数")
                    self.select(identifier,index)
                    self.expanded.add(identifier);self.pages[identifier]=index//PAGE_SIZE
                    self._signature=None
            elif op=="toggle":
                identifier = value.get("path");self.path(identifier)
                if identifier in self.expanded:self.expanded.remove(identifier)
                else:
                    self.expanded.add(identifier)
                    if self.selected is None or self.selected[0]!=identifier:self.select(identifier,0)
                self._signature=None
            elif op=="page":
                identifier=value.get("path");path=self.path(identifier);page=value.get("page")
                if isinstance(page,bool) or not isinstance(page,int) or not 0<=page<=(len(path["points_m"])-1)//PAGE_SIZE:
                    raise ValueError("页码超出范围")
                self.pages[identifier]=page;self._signature=None
            elif op in {"select","goto"}:
                if op=="select":self.select(value.get("path"),value.get("index"))
                else:self.begin(value.get("path"),value.get("index"))
            self.update()
        except Exception as exc:
            if op.startswith("orientation_"):
                self.orientation.reset(self.path(self.selected[0]) if self.selected else None)
                self.update()
            if op in {"goto","move","result","error"}:self.stop()
            self._report("点位操作未完成："+str(exc),feedback=True)

    def update(self):
        paths = self.sim.geometry.state["paths"]
        ids = {p["id"] for p in paths}
        self.expanded.intersection_update(ids)
        if self.selected and (self.selected[0] not in ids or self.selected[1]>=len(self.path(self.selected[0])["points_m"])):
            self.stop("选中的轨迹点已被删除。")
            self.selected=None
        signature = tuple((id(p),p["id"],len(p["points_m"]),self.world(p).tobytes()) for p in paths)
        if signature!=self._signature:
            self._signature=signature
            self._draw_tree(paths)
        self.delete_button.disabled = self.selected is None
        if self.selected is not None:
            path = self.path(self.selected[0])
            self.delete_button.hint = f"删除整条轨迹：{path['name']}（{len(path['points_m'])} 个点位）"
        self._show_point()
        self.move_button.disabled = self.selected is None or self.orientation.previewing

    def _draw_tree(self, paths):
        escape = lambda s:html.escape(str(s),quote=True)
        bridge = self.bridge._impl.uuid
        chunks=[f'<style>{self._css}\n.mantine-Flex-root:has(label[for="{bridge}"]){{display:none!important}}</style>',
            f'<div id="skin-path-manager" data-bridge="{bridge}" data-session="{self.session}">',
            f'<div class="path-tree-caption">{len(paths)} 条轨迹 · 世界坐标 / mm</div>']
        if not paths:chunks.append('<p class="path-empty">暂无轨迹，请先提取蒙皮边界并生成轨迹。</p>')
        for path in paths:
            identifier=path["id"];count=len(path["points_m"]);opened=identifier in self.expanded
            mode=path.get("definition","position")
            attrs=f'data-path-id="{escape(identifier)}"'
            chunks.append(f'<section class="path-tree-group"><button type="button" class="path-tree-title" data-path-action="toggle" {attrs} aria-expanded="{str(opened).lower()}">'
                f'<span>{"▾" if opened else "▸"} {escape(path["name"])} · {escape(identifier)}</span><small>{count} 点 · {DEFINITIONS[mode]}</small></button>')
            if opened:
                page=min(self.pages.get(identifier,0),(count-1)//PAGE_SIZE);self.pages[identifier]=page
                start=page*PAGE_SIZE;end=min(count,start+PAGE_SIZE)
                points=np.asarray(path["points_m"][start:end]);world=self.world(path)
                points=(points@world[:3,:3].T+world[:3,3])*1000
                chunks.append('<div class="path-point-head"><span>点号</span><span>X / Y / Z</span></div><div class="path-point-list">')
                for index,point in enumerate(points,start):
                    xyz=" / ".join(f"{v:.2f}" for v in point)
                    selected=self.selected==(identifier,index)
                    chunks.append(f'<button type="button" class="path-point-row" data-path-action="select" {attrs} data-point-index="{index}" aria-label="{escape(path["name"])} 点 {index+1}" aria-pressed="{str(selected).lower()}" title="双击定位 · {escape(xyz)} mm">'
                        f'<b>P{index+1:04d}</b><span>{xyz}</span></button>')
                chunks.append('</div><div class="path-pagination">')
                for label,number in (("上一页",page-1),("下一页",page+1)):
                    disabled=number<0 or number>(count-1)//PAGE_SIZE
                    chunks.append(f'<button type="button" data-path-action="page" {attrs} data-page="{number}" {"disabled" if disabled else ""}>{label}</button>')
                chunks.append(f'<span>{start+1}–{end} / {count}</span></div>')
            chunks.append('</section>')
        chunks.append('<div class="path-client-status" role="status"></div></div>')
        self.tree.content="".join(chunks)
