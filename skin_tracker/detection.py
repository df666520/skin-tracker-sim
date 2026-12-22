"""Sampled, asynchronous collision and finite optical-line diagnostics."""
from __future__ import annotations

from .menu_layout import menu_folder, menu_help

from dataclasses import replace
import hashlib
import threading
import time
import numpy as np
import trimesh

from .collision import CollisionChecker
from .cutting_contact import CuttingContact, TIP_CONTACT_PHASES
from .scene_geometry import SceneGeometry
from .visibility import check_occlusion


DEFAULTS=dict(collision=True,occlusion=True,markers=True,pause_on_collision=False,
              frequency_hz=5.,start_margin_mm=2.,end_margin_mm=2.,optical_windows_transmit=True)

# Audited circular optical windows in the supplied STS and Radian CAD. Require
# exact local geometry as well as ID: another imported model can reuse part IDs.
OPTICAL_WINDOWS={
    "sts:p0019":"dff07c76a65858055dc676366957e9124c9529428742d2129471a192d9c08e3e",
    "tracker:p0024":"6b7c8e61d1741c24e48308731bb2e38d5b544195f8bab88647774ff4b7f5ea87",
}


def optical_obstacles(objects,windows_transmit):
    obstacles=[]; windows=[]
    for obj in objects:
        if windows_transmit and obj.id in OPTICAL_WINDOWS:
            digest=hashlib.sha256(np.asarray(obj.mesh.vertices,dtype="<f8").tobytes()+
                                  np.asarray(obj.mesh.faces,dtype="<i8").tobytes()).hexdigest()
            if digest==OPTICAL_WINDOWS[obj.id]:
                windows.append(obj.id)
                continue
        obstacles.append(obj)
    return obstacles,windows


def validate_detection(value):
    if value is None: value={}
    if not isinstance(value,dict) or set(value)-set(DEFAULTS):
        raise ValueError("detection 包含未知选项")
    result={**DEFAULTS,**value}
    for key in ("collision","occlusion","markers","pause_on_collision","optical_windows_transmit"):
        if not isinstance(result[key],bool): raise ValueError(f"detection.{key} 必须为布尔值")
    for key,low,high in (("frequency_hz",1,15),("start_margin_mm",0,200),("end_margin_mm",0,200)):
        x=result[key]
        if isinstance(x,bool) or not isinstance(x,(int,float)) or not np.isfinite(x) or not low<=x<=high:
            raise ValueError(f"detection.{key} 应在 {low}..{high} 范围内")
    return result


def _replay_token(sim):
    transfer = getattr(sim, "transfer_planning", None)
    if transfer is not None and transfer.playing:
        return transfer.motion_token
    multi = getattr(getattr(sim, "multistation", None), "playback", None)
    return multi.motion_token if multi is not None and multi.active else None


def _worker(events,token,objects,exclusions,checker,settings,start,end,aligned,sampled,
            playback_token=None, sample_phase=None, cutting_contact=None):
    try:
        if settings["collision"] and checker is None:
            checker=CollisionChecker(objects,exclude_pairs=exclusions)
        report=checker.check({o.id:o.transform for o in objects}) if settings["collision"] else None
        if report and report.colliding and sample_phase in TIP_CONTACT_PHASES:
            if cutting_contact is None:
                cutting_contact=CuttingContact(objects)
            report=cutting_contact.filter(report,objects)
        obstacles,windows=optical_obstacles(objects,settings.get("optical_windows_transmit",True))
        obstruction=check_occlusion(start,end,obstacles,
            start_margin_m=settings["start_margin_mm"]/1000.,
            end_margin_m=settings["end_margin_mm"]/1000.) if settings["occlusion"] else None
        events.put(("detect:result",dict(token=token,checker=checker,report=report,
            obstruction=obstruction,objects=objects,aligned=aligned,sampled=sampled,windows=windows,
            playback_token=playback_token,cutting_contact=cutting_contact)))
    except Exception as exc:
        events.put(("detect:error",dict(token=token,playback_token=playback_token,message=str(exc))))


class DetectionController:
    def __init__(self,sim):
        self.sim=sim
        self.settings=validate_detection(sim.config.get("detection"))
        sim.config["detection"]=self.settings.copy()
        self.inventory=None; self.checker=None; self._fingerprint=None
        self.cutting_contact=None
        self._token=object(); self._pending=False; self._busy=None; self._next=0.; self._closed=False
        self.result=None
        g=sim.server.gui; s=sim.server.scene
        with menu_folder(sim,"碰撞与断光检测",expand_by_default=True):
            for key,label in (("collision","启用碰撞检测"),("occlusion","启用光路遮挡检测"),
                              ("markers","显示检测标记"),("pause_on_collision","检出碰撞后暂停自动运动")):
                sim.watch(g.add_checkbox(label,self.settings[key]),"detect:"+key)
            sim.watch(g.add_slider("检测频率 / Hz",1.,15.,1.,self.settings["frequency_hz"]),"detect:frequency_hz")
            menu_help(sim,"红框：碰撞部件；红点：最先遮光位置。隐藏显示的零件仍参与检测。\n\n按离散状态采样；暂停发生在检出后，不是连续碰撞避障。")
            with g.add_folder("光学端点设置",expand_by_default=False):
                sim.watch(g.add_checkbox("已核查光学窗口透光",self.settings["optical_windows_transmit"]),"detect:optical_windows_transmit")
                menu_help(sim,"当前 STS p0019 与 Radian p0024 为已核查的光学窗口，仅在几何指纹匹配时透光；仍参与碰撞检测。其余零件均按不透明处理。")
                sim.watch(g.add_number("出光端排除长度 / mm",self.settings["start_margin_mm"],min=0.,max=200.,step=1.),"detect:start_margin_mm")
                sim.watch(g.add_number("接收端排除长度 / mm",self.settings["end_margin_mm"],min=0.,max=200.,step=1.),"detect:end_margin_mm")
                menu_help(sim,"跳过光心附近指定长度，以处理光心位于光学窗口内部的情况；范围内的障碍也会被忽略，请按模型核对。")
            self.collision_status=g.add_markdown("碰撞检测准备中…")
            self.optical_status=g.add_markdown("光路检测准备中…")
        self.boxes=s.add_line_segments("/detection/collisions",np.zeros((1,2,3),np.float32),
            (255,45,65),thickness=2.,thickness_units="screen",visible=False)
        self.hit=s.add_icosphere("/detection/obstruction",radius=.009,color=(255,45,65),visible=False)
        self.hit_label=s.add_label("/detection/obstruction_label","",visible=False,font_screen_scale=.75)

    def close(self):
        self._closed=True; self._token=object()

    def invalidate(self):
        self._token=object(); self.checker=None; self.inventory=None
        self.cutting_contact=None
        self.result=None; self._next=0.
        self._clear_marks()

    def _clear_marks(self):
        self.boxes.visible=False; self.hit.visible=False; self.hit_label.visible=False

    def dispatch(self,action,value):
        key=action.split(":",1)[1]
        if key in {"result","error"}:
            if value["token"] is self._busy:
                self._pending=False; self._busy=None
            if value["token"] is not self._token or self._closed: return
            playback=getattr(getattr(self.sim,"multistation",None),"playback",None)
            active_playback=playback is not None and playback.active
            if value.get("playback_token") is not _replay_token(self.sim):
                return
            if key=="error":
                self.result=None; self._clear_marks()
                self.collision_status.content="**检测失败：** "+value["message"]
                self.optical_status.content="检测不可用；不能据此判断通光。"
                self._next=time.monotonic()+2.
                return
            self.checker=value["checker"]; self.result=value
            self.cutting_contact=value.get("cutting_contact")
            self._present()
            transfer = getattr(self.sim, "transfer_planning", None)
            if transfer is not None and transfer.playing:
                reason = None
                if value["report"] and value["report"].colliding:
                    pair = value["report"].contacts[0]
                    reason = f"检测到碰撞：{pair.label_a} / {pair.label_b}"
                elif value["obstruction"] and value["obstruction"].blocked:
                    reason = f"光路被遮挡：{value['obstruction'].label}"
                elif not value["aligned"]:
                    reason = "光学对准已丢失"
                if reason:
                    transfer.stop_playback(reason)
                    self.sim.feedback.content = "转移回放已停止，" + reason
                return
            if value["report"] and value["report"].colliding and self.settings["pause_on_collision"]:
                sim=self.sim
                if active_playback:
                    if not playback.paused:
                        pairs=" / ".join(f"{p.label_a} ↔ {p.label_b}" for p in value["report"].contacts[:3])
                        playback.pause(f"多站位仿真因碰撞暂停，{pairs}")
                        sim.feedback.content=playback.status
                    return
                manager=getattr(sim,"path_manager",None)
                moving=sim.playing or sim.entry is not None or sim.transfer is not None or sim.execution.playing or sim.tcp_drag.enabled or (manager is not None and manager.active)
                if moving:
                    station=sim.transfer is not None
                    label=getattr(sim,"_station_target_label","所选站位")
                    sim.stop(); sim.execution.pause(); sim.tcp_drag.manual_stop("检测到碰撞，已暂停 TCP 随动。")
                    if manager is not None and manager.active:manager.stop("检测到碰撞，已停止点位定位。")
                    pairs="；".join(f"{p.label_a} ↔ {p.label_b}" for p in value["report"].contacts[:3])
                    sim.feedback.content=(f"前往 {label} 已中止（导轨 {sim.rail:.3f} m）。" if station else "")+f"**检测到碰撞，自动运动已暂停：{pairs}。** 请调整关节或目标位置后再启动。"
                    if station:sim.phase="站位移动因碰撞中止"
            return
        if key not in DEFAULTS: raise ValueError("未知检测选项")
        self.settings=validate_detection({**self.settings,key:value})
        self.sim.config["detection"]=self.settings.copy()
        self._token=object(); self._next=0.
        self.result=None; self._clear_marks()
        if not self.settings["collision"]: self.collision_status.content="碰撞检测已关闭。"
        if not self.settings["occlusion"]: self.optical_status.content="光路遮挡检测已关闭；绿色连线只表示几何对准。"

    def tick(self):
        if self._closed or self._pending or time.monotonic()<self._next: return
        if not (self.settings["collision"] or self.settings["occlusion"]): return
        if self.inventory is None or self.inventory.fingerprint()!=self._fingerprint:
            self.inventory=SceneGeometry(self.sim)
            self._fingerprint=self.inventory.fingerprint()
            self.checker=None
            self.cutting_contact=None
        objects=[replace(o,transform=o.transform.copy()) for o in self.inventory.update()]
        sim=self.sim
        start=sim.scene.tracker_center(); end=sim.scene.target_center()
        aim=getattr(sim,"last_aim",None); tracker_aim=getattr(sim,"last_tracker_aim",None)
        aligned=bool(aim and aim.reachable and (not sim.model.tracker_device or (tracker_aim and tracker_aim.reachable)))
        now=time.monotonic(); self._next=now+1/self.settings["frequency_hz"]; self._pending=True
        self._busy=self._token
        playback=getattr(getattr(sim,"multistation",None),"playback",None)
        replay=playback is not None and playback.active
        threading.Thread(target=_worker,args=(sim.events,self._token,objects,self.inventory.exclude_pairs,
            self.checker,self.settings.copy(),start,end,aligned,now,
            _replay_token(sim),playback.sample_phase if replay else None,
            self.cutting_contact),daemon=True).start()

    def _present(self):
        result=self.result
        if result is None: return
        report=result["report"]; obstruction=result["obstruction"]
        if report is not None:
            pairs=report.contacts
            objects={o.id:o for o in result["objects"]}
            self_pairs=[p for p in pairs if objects[p.id_a].category==objects[p.id_b].category=="robot"]
            env_pairs=[p for p in pairs if p not in self_pairs]
            text=(f"**发现碰撞：自碰撞 {len(self_pairs)} 对 / 环境碰撞 {len(env_pairs)} 对**" if pairs
                  else "**本次采样未检出碰撞**")
            text+="\n\n"+"\n\n".join(f"• {p.label_a} ↔ {p.label_b}" for p in pairs[:8])
            if len(pairs)>8: text+=f"\n\n另有 {len(pairs)-8} 对。"
            text+=f"\n\nFCL 原网格 · {report.elapsed_s*1000:.0f} ms / 次"
            if report.warnings: text+="\n\n部分 CAD 网格不封闭：仍检测表面相交，内部包含判断仅适用于封闭部分。"
            self.collision_status.content=text
            segments=[]
            for identifier in {x for p in pairs for x in (p.id_a,p.id_b)}:
                obj=objects[identifier]
                corners=trimesh.transform_points(trimesh.bounds.corners(obj.mesh.bounds),obj.transform)
                # Box corners have a deterministic binary ordering.
                for i in range(8):
                    for axis in (1,2,4):
                        j=i^axis
                        if i<j: segments.append([corners[i],corners[j]])
            self.boxes.visible=bool(segments) and self.settings["markers"]
            if segments: self.boxes.points=np.asarray(segments,np.float32)
        else:
            self.boxes.visible=False
        if obstruction is not None:
            if obstruction.blocked:
                self.optical_status.content=f"**断光：光路被遮挡**\n\n{obstruction.label} · 距出光中心 {obstruction.distance_m*1000:.1f} mm"
                self.hit.position=obstruction.point_world
                self.hit_label.position=np.asarray(obstruction.point_world)+[0,0,.025]
                self.hit_label.text="遮挡："+str(obstruction.label)
            elif result["aligned"]:
                self.optical_status.content="**通光：本次采样无遮挡且双方几何对准**"
            else:
                self.optical_status.content="**本次采样无遮挡，但双方尚未完全对准**"
            self.optical_status.content+=f"\n\n端点排除：出光 {self.settings['start_margin_mm']:g} mm / 接收 {self.settings['end_margin_mm']:g} mm"
            self.optical_status.content+=f" · 透光窗口 {len(result.get('windows',[]))} 个"
            matched=set(result.get("windows",[]))
            if self.settings["optical_windows_transmit"] and any(o.id in OPTICAL_WINDOWS and o.id not in matched for o in result["objects"]):
                self.optical_status.content+="\n\n部分窗口几何指纹未匹配，已按不透明物体检测。"
        self.update_visuals()

    def update_visuals(self):
        obstruction=self.result["obstruction"] if self.result else None
        blocked=obstruction is not None and obstruction.blocked
        self.hit.visible=self.hit_label.visible=bool(blocked and self.settings["markers"] and self.sim.scene.beam.visible)
        if blocked:
            self.sim.scene.beam.colors=np.array([255,45,65],dtype=np.uint8)
