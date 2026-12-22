"""Interactive viewer. UI events are serialized onto the simulation loop."""
from __future__ import annotations

import copy
from html import escape
import math
from pathlib import Path
from queue import SimpleQueue, Empty
import time
import traceback

import numpy as np
import viser

from .config import ROOT, MESH_SLOTS, load_config, save_config, startup_config, session_file, remember_scene
from .kinematics import AimSolution, solve_aim, aiming_rotation
from .attached_aim import solve_attached_aim, evaluate_attached_aim
from .tracker import aim_tracking_pair
from .model import WorkcellModel
from .motion import demo_state
from .scene import WorkcellScene, load_asset, load_mount_plate
from .workpiece import validate_setup, prepare_setup
from .geometry_state import validate_geometry_config
from .geometry_ui import GeometryWorkbench
from .execution import ExecutionController
from .tcp_drag import TCPDragController
from .detection import DetectionController, validate_detection
from .menu_layout import MenuLayout, validate_menu_layout, menu_folder, menu_help
from .closed_loop_ui import ClosedLoopModule
from .calibration_ui import SystemCalibration
from .scaling_ui import ModelScaling
from .path_manager import PathManager
from .multistation_ui import MultiStationPlanner
from .mdp_experiment_ui import MDPExperimentPanel
from .transfer_ui import TransferPlanningUI
from .stations import station_labels, next_station_name, added_station, removed_station

SLOT_LABELS = {"导轨固定部分": "rail_fixed", "滑台附加模型": "carriage",
               "跟踪仪机身": "tracker_body", "跟踪仪转动头": "tracker_head", "蒙皮 / 夹具": "workpiece"}


def _default_scene_path(config, attached=False, tracker_device=False):
    filename = config.get("default_save_filename")
    if filename is None:
        filename = ("saved_tracking_scene.json" if tracker_device else
                    "saved_sts_scene.json" if attached else "saved_scene.json")
    if (not isinstance(filename, str) or not filename or filename != filename.strip()
            or any(char in filename for char in '/\\:<>"|?*')
            or any(ord(char) < 32 for char in filename)
            or Path(filename).name != filename or Path(filename).suffix.lower() != ".json"
            or filename.split(".")[0].upper() in {"CON", "PRN", "AUX", "NUL",
                *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}):
        raise ValueError("default_save_filename 必须是 configs 目录内的 JSON 文件名，不能包含路径")
    return ROOT / "configs" / filename


class Simulator:
    def __init__(self, config_path=None, host="127.0.0.1", port=8080):
        self._session_file = session_file(port)
        config_path = startup_config(self._session_file) if config_path is None else config_path
        config = load_config(config_path)
        _default_scene_path(config, config.get("attached_target"), config.get("tracker_mechanism"))
        if config.get("workpiece_setup") is not None:
            prepare_setup(config["workpiece_setup"])
        model = WorkcellModel(config)
        validate_geometry_config(config, model)
        validate_detection(config.get("detection"))
        validate_menu_layout(config.get("menu_layout"))
        self.events = SimpleQueue()
        self.server = viser.ViserServer(host=host, port=port, label=config["title"])
        self.server.initial_camera.position = (8., -9., 6.3)
        self.server.initial_camera.look_at = (2.1, .4, 1.)
        self.server.initial_camera.up_direction = (0.,0.,1.)
        self.server.initial_camera.fov = np.deg2rad(45)
        self.config_path = Path(config_path).resolve()
        self.build(config, model)
        @self.server.on_client_connect
        def connected(client):
            self.initial_camera(client)
            self.path_manager.install(client)

    def initial_camera(self, client):
        view = self.config.get("initial_view")
        if ((view=="tracker" and not self.config["show_laser_tracker"])
                or (view=="target" and not self.config["show_sts"])):
            view="overview"
        if view == "overview":
            self.scene.camera(client)
        elif view == "workpiece":
            self.scene.camera(client, workpiece_close=True)
        elif view in ("robot", "tool", "target", "tracker"):
            self.scene.camera(client, robot_close=view == "robot", tool_close=view == "tool",
                              close=view == "target", tracker_close=view == "tracker")
        else:
            self.scene.camera(client, close=self.model.attachment is not None and self.config["show_sts"],
                              tracker_close=self.model.tracker_device is not None and self.config["show_laser_tracker"])

    def build(self, config, model):
        config=copy.deepcopy(config)
        if model.attachment:
            config["attached_target"]=copy.deepcopy(model.attachment.spec)
        if model.tracker_device:
            config["tracker_mechanism"]=copy.deepcopy(model.tracker_device.spec)
        self.config, self.model = config, model
        if model.base_rpy_deg is not None:
            self.config["robot_base_rpy_deg"] = model.base_rpy_deg.tolist()
        if model.rail_installation is not None:
            self.config["rail_installation"] = copy.deepcopy(model.rail_installation)
        self.rail = float(config["initial_rail_m"])
        self.arm = np.array(config["initial_arm_deg"], dtype=float)
        self.home = self.arm.copy()
        self.demo_limits = [tuple(None if x is None else float(np.rad2deg(x)) for x in self.model.joint_limits(name)) for name in config["arm_joints"]]
        self.tracker = np.array(config["tracker_position_m"], dtype=float)
        self.yaw, self.pitch = np.deg2rad(config.get("initial_target_deg", [0,0]))
        self.auto = config.get("auto_aim", True)
        if model.attachment is not None:
            self.yaw, self.pitch = np.deg2rad(config["attached_target"]["initial_joint_deg"])
            self.auto = bool(self.auto and model.optics and model.optics.axis is not None)
        self.playing = False
        self.transfer = None
        self.entry = None
        self.progress = 0.0
        self.speed = 1.0
        self.phase = "手动控制"
        self.dirty = True
        self.scene = WorkcellScene(self.server, model, config)
        assembly=getattr(self.scene,"workpiece_assembly",None)
        if assembly is not None:
            self.config["workpiece_setup"]=copy.deepcopy(assembly.spec)
        self.menu = MenuLayout(self)
        self.gui()
        self.geometry = GeometryWorkbench(self)
        self.execution = ExecutionController(self)
        self.tcp_drag = TCPDragController(self)
        self.detection = DetectionController(self)
        self.closed_loop = ClosedLoopModule(self)
        self.calibration = SystemCalibration(self)
        self.scaling = ModelScaling(self)
        self.path_manager = PathManager(self)
        self.multistation = MultiStationPlanner(self)
        self.mdp_tests = MDPExperimentPanel(self)
        self.transfer_planning = TransferPlanningUI(self)
        self.menu.finish()
        self.scene.gizmo.on_update(lambda e: self.events.put(("tracker", np.array(e.target.position))) if e.client_id is not None else None)
        self.render()
        if config.get("initial_view") is not None:
            for client in self.server.get_clients().values():
                self.initial_camera(client)

    def watch(self, handle, event):
        handle.on_update(lambda e: self.events.put((event, copy.deepcopy(e.target.value))) if e.client_id is not None else None)
        return handle

    def button(self, label, action, **kwargs):
        h = self.server.gui.add_button(label, **kwargs)
        h.on_click(lambda e: self.events.put((action, e.client)))
        return h

    def gui(self):
        g=self.server.gui
        g.configure_theme(control_layout="collapsible", control_width="medium", dark_mode=False,
                          brand_color=(18,151,137), show_share_button=False)
        g.set_panel_label("SKIN / TRACKER LAB")
        attached = self.model.attachment
        optics = self.model.optics
        tracker_device = self.model.tracker_device
        workpiece_setup = self.config.get("workpiece_setup")
        self.tracker_view_controls=[]
        self.target_view_controls=[]
        robot_metadata = self.config.get("robot_metadata", {})
        can_aim = attached is None or (optics is not None and optics.axis is not None)
        menu_help(self,"**机器人多站位加工 · 交互原型**\n\n1P 导轨 · 6R 机器人 · 2R 主动靶标\n\n" +
                       ("已加载配置的 STS · 几何跟踪 / 碰撞与光路检测" if optics else
                        "已加载配置的 STS · 两轴手动控制" if attached else "示意机构 / 几何对准 / 光路检测"))
        if robot_metadata.get("name"):
            menu_help(self,f"**{robot_metadata['name']}** · 已含刀具装配" +
                           ("\n\n可在“TCP 与刀具”中设置相对法兰的 TCP 位姿。"
                            if self.config.get("tool_link") == "tool_assembly" else ""))
        self.status=g.add_markdown("")
        with menu_folder(self,"运动与站位"):
            self.play_button=self.button("播放演示", "play", color="teal")
            self.button("复位", "reset")
            self.timeline=self.watch(g.add_slider("演示进度 %",0.,100.,.1,0.),"timeline")
            self.watch(g.add_slider("播放速度",.25,2.,.25,1.),"speed")
            labels=station_labels(self.config)
            self.station_labels=labels
            self.station=self.watch(g.add_dropdown("前往站位",labels),"station")
            self.button("前往所选站位", "go_station")
            self.button("停止站位移动", "station_stop")
            self.station_delete_button=self.button("删除所选站位","station_delete")
            self.station_delete_note=g.add_html("",visible=False)
            self.station_cancel_button=self.button("取消删除","station_delete_cancel",visible=False)
            self.station_confirm_button=self.button("确认删除","station_delete_confirm",color="red",visible=False)
            self._show_station_delete()
            lo,hi=self.config["rail_limits_m"]
            self.rail_ui=self.watch(g.add_slider("导轨位置 / m",lo,hi,.001,self.rail),"rail")
            self.station_name_ui=g.add_text("新站位名称",next_station_name(self.config))
            self.station_position_ui=g.add_number("新站位导轨位置 / mm",self.rail*1000,step=.1)
            self.button("取滑台当前位置","station_capture")
            self.button("添加站位","station_add")
            menu_help(self,"输入站位名称和导轨局部读数，也可先取滑台当前位置，再点击添加。新增站位自动排序、显示并保存；添加本身不移动机器人。")
        with menu_folder(self,"机器人关节", expand_by_default=False):
            self.button("关节回零位", "robot_zero")
            zero = self.model.reference_zero_deg()
            g.add_markdown("参考零位 / °：" + " / ".join(f"{x:g}" for x in zero))
            self.arm_ui=[]
            joint_labels = robot_metadata.get("joint_labels")
            if (not isinstance(joint_labels, (list, tuple)) or len(joint_labels) != 6
                    or not all(isinstance(label, str) and label.strip() for label in joint_labels)):
                joint_labels = [f"J{i+1}" for i in range(6)]
            if robot_metadata.get("name"):
                menu_help(self,"六轴沿用旧工程的角度定义，可直接输入原界面数值，无需换算。")
            for i,name in enumerate(self.config["arm_joints"]):
                lo,hi=self.model.joint_limits(name)
                lo=-180. if lo is None else float(np.rad2deg(lo))
                hi=180. if hi is None else float(np.rad2deg(hi))
                self.arm_ui.append(self.watch(g.add_slider(f"{joint_labels[i]} / °",lo,hi,.1,float(self.arm[i])),f"joint:{i}"))
        with menu_folder(self,"机器人基座安装", expand_by_default=False):
            available = self.model.base_joint is not None
            angles = self.model.base_rpy_deg if available else [0.,0.,0.]
            self.base_rpy_ui = g.add_vector3("基座安装角 Rx / Ry / Rz · °", tuple(angles), step=1., disabled=not available)
            self.button("应用基座角度", "robot_base_apply", disabled=not available)
            menu_help(self,"相对滑台采用固定轴 XYZ 欧拉角：Rz · Ry · Rx。水平转向调整 Rz；安装中心与高度保持原值。应用后自动保存场景，并使旧轨迹规划失效。")
        if self.model.rail_installation is not None:
            with menu_folder(self,"导轨安装",expand_by_default=False):
                spec=self.model.rail_installation
                self.rail_xyz_ui=[g.add_number(f"零位安装中心 {axis} / mm",float(value)*1000,step=.1)
                                  for axis,value in zip("XYZ",spec["xyz_m"])]
                self.rail_rpy_ui=[g.add_number(f"导轨安装角 R{axis} / °",float(value),step=.1)
                                  for axis,value in zip("xyz",spec["rpy_deg"])]
                self.button("应用导轨安装","rail_install_apply")
                menu_help(self,"位置是导轨读数为 0 时的滑台上安装面中心在世界坐标系中的位置。固定轴 XYZ 欧拉角，Rz=0 沿世界 +X，Rz=180 沿世界 −X。修改后整套导轨、机器人和站位标记同步移动，工件与跟踪仪保持各自安装位置；自动保存并使旧轨迹规划失效。")
        with menu_folder(self,"STS 主动靶标" if tracker_device else "主动靶标与跟踪仪",
                          expand_by_default=tracker_device is None):
            if optics:
                source=optics.spec.get("source",{})
                menu_help(self,f"光学中心：**{source.get('center_feature_name','已定义交点')}**；参考坐标：**{source.get('frame_feature_name','已定义坐标系')}**。随靶标头运动。")
                self.receiver_axis_ui=self.watch(g.add_dropdown("接收方向（光心朝外）",["待指定","+X","-X","+Y","-Y","+Z","-Z"],
                    initial_value=optics.axis or "待指定"),"receiver_axis")
                confirmed=source.get("confirmed_receiver_axis")
                menu_help(self,"橙色箭头从光心指向接收侧，应朝向跟踪仪。" +
                    (f"STS 的 {confirmed} 接收方向已确认；选轴仍可随场景保存。" if confirmed else
                     "初始 +Y 根据模型开口推定；可用六向标签核对并切换，再保存场景。"))
            self.auto_ui=self.watch(g.add_checkbox("靶标自动对准",self.auto,disabled=not can_aim),"auto")
            if attached and not optics:
                menu_help(self,"已保留编辑器定义的轴线、部件与父子关系。\n\n光学中心与接收方向尚未指定，当前使用两轴手动控制。")
            if tracker_device is None:
                self.tracker_ui=self.watch(g.add_vector3("跟踪仪光学中心 / m",tuple(self.tracker),step=.01),"tracker")
                self.drag_ui=self.watch(g.add_checkbox("拖动跟踪仪",False),"drag")
            yl,yu=attached.joint_limits(0) if attached else self.model.joint_limits(self.config["target_yaw_joint"])
            self.yaw_ui=self.watch(g.add_number("靶标方位 / °",float(np.rad2deg(self.yaw)),
                min=None if yl is None else float(np.rad2deg(yl)),max=None if yu is None else float(np.rad2deg(yu)),
                step=.1,disabled=self.auto),"yaw")
            lo,hi=self.config["target_pitch_limits_deg"]
            if attached:
                lo,hi=[None if x is None else float(np.rad2deg(x)) for x in attached.joint_limits(1)]
            self.pitch_ui=self.watch(g.add_number("靶标俯仰 / °",float(np.rad2deg(self.pitch)),min=lo,max=hi,step=.1,disabled=self.auto),"pitch")
            if attached:
                self.yaw_ui.label=f"STS 轴1 · {attached.joint_labels[0]} / °"
                self.pitch_ui.label=f"STS 轴2 · {attached.joint_labels[1]} / °"
                self.zero_ui=self.button("STS 两轴回零", "target_zero",disabled=self.auto)
            self.axes_ui=self.watch(g.add_checkbox("显示转轴与光学坐标" if optics else "显示 STS 坐标与转轴" if attached else "显示靶标坐标与接收轴",
                self.config["show_tracking_annotations"]),"tracking_annotations")
            can_show_beam=attached is None or optics is not None
            self.beam_ui=self.watch(g.add_checkbox("显示光路连线",can_show_beam and self.config["show_laser_beam"],
                disabled=not can_show_beam),"show_laser_beam")
        if tracker_device:
            with menu_folder(self,"激光跟踪仪 · Radian Pro"):
                menu_help(self,"已载入配置的基座和两个转动组。出光中心使用交点“特征_2”，方向参考使用坐标系“特征_3”。")
                self.tracker_axis_ui=self.watch(g.add_dropdown("跟踪仪出光方向",["待指定","+X","-X","+Y","-Y","+Z","-Z"],
                    initial_value=tracker_device.optics.axis or "待指定"),"tracker_axis")
                menu_help(self,"初始 +Y 按模型镜头开口朝向设置，可对照蓝色出光箭头切换。")
                self.tracker_auto_ui=self.watch(g.add_checkbox("跟踪仪自动跟随 STS",tracker_device.auto_aim,
                    disabled=tracker_device.optics.axis is None),"tracker_auto")
                self.tracker_ui=self.watch(g.add_vector3("跟踪仪参考位置 / m",tuple(self.tracker),step=.01),"tracker")
                self.drag_ui=self.watch(g.add_checkbox("拖动跟踪仪",False),"drag")
                menu_help(self,"参考位置是零位光心的世界坐标。移动时整台跟踪仪随动；跟踪时底座保持固定。")
                self.tracker_joint_ui=[]
                for i,label in enumerate(tracker_device.mechanism.joint_labels):
                    lo,hi=tracker_device.mechanism.joint_limits(i)
                    self.tracker_joint_ui.append(self.watch(g.add_number(f"跟踪仪轴{i+1} · {label} / °",
                        float(np.rad2deg(tracker_device.angles[i])),step=.1,
                        min=None if lo is None else float(np.rad2deg(lo)),
                        max=None if hi is None else float(np.rad2deg(hi)),
                        disabled=tracker_device.auto_aim),f"tracker_joint:{i}"))
                self.tracker_zero_ui=self.button("跟踪仪两轴回零","tracker_zero",disabled=tracker_device.auto_aim)
                self.tracker_view_controls.append(self.button("跟踪仪近景","tracker_closeup"))
        if attached:
            with menu_folder(self,"STS 末端安装", expand_by_default=False):
                spec=self.config["attached_target"]
                menu_help(self,f"安装在机器人 **{spec['parent_link']}**，随导轨和六轴机器人运动。\n\n以下为 CAD 原点相对法兰的位姿；当前安装为可调整的演示位置。")
                if spec.get("mount_plate"):
                    dims=spec["mount_plate"]["size_m"]
                    description=("肩部侧置支架，托板" if spec["mount_plate"].get("mesh_path") else "连接板")
                    menu_help(self,f"{description}：**{dims[0]*1000:g} × {dims[1]*1000:g} × {dims[2]*1000:g} mm**。支架随主轴固定，STS 安装位姿仍以法兰为参考。")
                self.mount_xyz=g.add_vector3("安装平移 XYZ / m",tuple(spec["mount_xyz_m"]),step=.001)
                self.mount_rpy=g.add_vector3("安装旋转 XYZ / °",tuple(spec["mount_rpy_deg"]),step=1.)
                self.button("应用安装位姿", "target_mount")
                self.watch(g.add_checkbox("显示连接板" if spec.get("mount_plate") else "显示演示支架",
                    bool(spec.get("demo_bracket",False))),"target_bracket")
                self.target_view_controls.append(self.button("查看末端 STS", "closeup"))
        self.tracker_view_controls.append(self.drag_ui)
        if workpiece_setup is not None:
            with menu_folder(self,"蒙皮、夹具与平台"):
                self.platform_height_ui=g.add_number("平台高度 / mm",
                    float(workpiece_setup["platform_height_m"])*1000.,min=10.,step=10.)
                self.platform_size_ui=g.add_vector2("平台长宽 / m",
                    tuple(workpiece_setup["platform_size_m"]),min=(.01,.01),step=.01)
                self.platform_xy_ui=g.add_vector2("平台中心 XY / m",
                    tuple(workpiece_setup["platform_xy_m"]),step=.01)
                self.platform_yaw_ui=g.add_number("平面转角 / °",
                    float(workpiece_setup["platform_yaw_deg"]),step=1.)
                self.button("应用平台布局","workpiece_layout")
                self.button("工件近景","workpiece_closeup")
                menu_help(self,"平台底面贴地，蒙皮和夹具随平台高度整体升降。调整位置与转角后，点击“应用平台布局”；布局随场景保存。")
        with menu_folder(self,"视角与显示", expand_by_default=False):
            self.button("整体视角", "overview")
            self.button("机器人近景", "robot_closeup")
            self.tool_close_ui=self.button("刀具近景", "tool_closeup")
            self.target_view_controls.append(self.button("靶标近景", "closeup"))
            if tracker_device:
                self.tracker_view_controls.append(self.button("跟踪仪近景", "tracker_closeup"))
            self.skin_ui=self.watch(g.add_checkbox("显示蒙皮、夹具与平台" if workpiece_setup is not None else "显示蒙皮与夹具",True),"display")
            self.view_tracker_ui=self.watch(g.add_checkbox("显示激光跟踪仪",self.config["show_laser_tracker"]),"show_laser_tracker")
            self.view_sts_ui=self.watch(g.add_checkbox("显示 STS 靶标" if attached else "显示双轴靶标",
                self.config["show_sts"]),"show_sts")
            self.view_beam_ui=self.watch(g.add_checkbox("显示激光光束",self.beam_ui.value,
                disabled=not can_show_beam),"show_laser_beam")
            self._sync_measurement_views()
            self.view_axes_ui=self.watch(g.add_checkbox("显示测量坐标与标注",
                self.axes_ui.value,
                hint="STS 转轴、六向轴标签、光学中心、安装基准、接收方向，以及跟踪仪光学坐标与标注。"),"tracking_annotations")
            menu_help(self,"鼠标左键旋转 · 滚轮缩放 · 右键平移\n\n" +
                           ("青色/紫色：STS 两个转轴；RGB：光学坐标；橙色箭头：所选接收方向；绿色光路：几何对准。" if optics else
                            "青色：STS 轴1；紫色：STS 轴2。" if attached else "绿色线：几何对准；橙色短线：实际接收轴。"))
        appearance_views=getattr(self.scene,"appearance_views",{})
        if appearance_views:
            with menu_folder(self,"模型配色", expand_by_default=False):
                self.color_model=self.watch(g.add_dropdown("模型",list(appearance_views)),"color_model")
                self.color_scope=self.watch(g.add_dropdown("范围",["运动组","单个部件"]),"color_scope")
                self.color_part=self.watch(g.add_dropdown("部位",["暂无可配色部位"]),"color_part")
                self.color_rgb=g.add_rgb("颜色",(180,180,180))
                self.color_apply=self.button("应用配色","color_apply")
                self.color_reset=self.button("恢复推荐配色","color_reset")
                self.color_pick=g.add_checkbox("点击模型选部件",False)
                menu_help(self,"先选模型和部位，再选颜色并应用。整组配色会统一该组所有部件；恢复推荐配色仅作用于当前模型。颜色随场景保存。")
            self.sync_color_parts()
            for label,view in appearance_views.items():
                def picked(part_id,event,model_label=label,pick_control=self.color_pick):
                    if pick_control.value and event.client_id is not None:
                        self.events.put(("color_pick",(model_label,part_id)))
                view.on_part_click(picked)
        with menu_folder(self,"外部模型", expand_by_default=False):
            mesh_labels=[label for label,slot in SLOT_LABELS.items()
                         if (tracker_device is None or slot not in ("tracker_body","tracker_head"))
                         and (workpiece_setup is None or slot!="workpiece")]
            self.mesh_slot=self.watch(g.add_dropdown("替换位置",mesh_labels),"mesh_slot")
            self.mesh_path=g.add_text("模型文件", "", hint="运行服务器本机的 STL / OBJ / GLB / glTF / PLY 文件路径")
            self.mesh_scale=g.add_number("长度缩放",1.,min=.000001,step=.001)
            self.mesh_xyz=g.add_vector3("局部平移 / m",(0.,0.,0.),step=.01)
            self.mesh_rpy=g.add_vector3("局部旋转 XYZ / °",(0.,0.,0.),step=1.)
            self.button("载入 / 更新模型", "import_mesh")
            self.button("恢复此处示意模型", "remove_mesh")
            menu_help(self,"毫米模型通常设缩放 0.001。导轨固定件与滑台分开导入；滑台附加模型随机器人移动。整套机器人请通过场景 JSON 指定 URDF。")
        with menu_folder(self,"场景保存与读取", expand_by_default=False):
            source = getattr(self,"config_path",None)
            templates = {ROOT/"configs"/name for name in ("default.json","sts_scene.json","tracking_scene.json","kr300_scene.json")}
            destination = source if source is not None and source not in templates else _default_scene_path(self.config, attached, tracker_device)
            self.scene_path=g.add_text("场景 JSON", str(destination))
            self.button("保存当前场景", "save")
            self.button("读取场景", "load")
        self.feedback=g.add_markdown("场景已读取。")

    def _sync_measurement_views(self):
        """Avoid focusing on an empty scene or dragging an invisible tracker."""
        for control in self.tracker_view_controls:
            control.disabled=not self.view_tracker_ui.value
        for control in self.target_view_controls:
            control.disabled=not self.view_sts_ui.value
        self.tool_close_ui.label="刀具与 STS" if self.model.attachment and self.view_sts_ui.value else "刀具近景"
        if not self.view_tracker_ui.value:
            self.drag_ui.value=False
            self.scene.gizmo.visible=False

    def stop(self):
        self.playing=False
        self.transfer=None
        self.entry=None
        self.play_button.label="播放演示"

    def start_station(self):
        label=self.station.value
        index=self.station_labels.index(label)
        target=float(self.config["stations_m"][index])
        self.stop()
        if abs(self.rail-target)<1e-9:
            self.phase=f"已在 {label}"
            self.feedback.content=f"已在 {label}，无需移动。"
            return
        self.transfer=(time.monotonic(),self.rail,target)
        self._station_target_label=label
        self.phase=f"移动至 {label}"
        self.feedback.content=f"正在前往 {label}；碰撞检测暂停启用时，检出碰撞将中止移动。"

    def add_station(self):
        positions,names,index=added_station(self.config,self.station_name_ui.value,
                                           float(self.station_position_ui.value)/1000)
        self._apply_stations(positions,names,index)
        self.phase="站位已添加 · 手动控制"
        self.persist_settings(f"已添加 {self.station_labels[index]}，点击“前往所选站位”可移动至该站位")

    def _show_station_delete(self, client=None, label=None):
        confirming=label is not None
        self._pending_station_delete=(client,label) if confirming else None
        minimum=len(self.station_labels)<=2
        self.station_delete_button.visible=not confirming
        self.station_delete_button.disabled=minimum
        self.station_cancel_button.visible=self.station_confirm_button.visible=confirming
        if confirming:
            self.station_delete_note.content=(
                '<div class="skin-station-prompt"><span>即将删除站位</span> '
                f'<strong>{escape(label)}</strong><br>确认后将自动保存场景。</div>')
        else:
            self.station_delete_note.content="至少需要保留两个站位。" if minimum else ""
        self.station_delete_note.visible=confirming or minimum

    def _apply_stations(self, positions, names, index):
        # Stop a demo before changing its station sequence. No robot pose is changed.
        self.stop()
        self.progress=0.
        self.config.update(stations_m=positions,station_names=names)
        self.station_labels=station_labels(self.config)
        self.station.options=self.station_labels
        self.station.value=self.station_labels[index]
        self._show_station_delete()
        self.scene.refresh_stations(self.config)
        self.station_name_ui.value=next_station_name(self.config)
        for panel in (getattr(self,"multistation",None),getattr(self,"mdp_tests",None)):
            if panel is not None:
                panel.update(force=True)

    def advance_station(self, now):
        started,source,target=self.transfer
        u=min(1.,max(0.,(now-started)/2.2)); blend=u*u*(3-2*u)
        self.rail=float(target if u>=1 else source+(target-source)*blend)
        self.dirty=True
        if u>=1:
            self.transfer=None
            self.phase="已到站 · 手动控制"
            self.feedback.content=f"已到达 {self._station_target_label}。"

    def set_auto(self, enabled):
        optics=self.model.optics
        available=self.model.attachment is None or (optics is not None and optics.axis is not None)
        self.auto=bool(enabled and available)
        self.auto_ui.disabled=not available
        self.auto_ui.value=self.auto
        self.yaw_ui.disabled=self.auto
        self.pitch_ui.disabled=self.auto
        if self.model.attachment:
            self.zero_ui.disabled=self.auto

    def sync_tracker_controls(self):
        device=self.model.tracker_device
        self.tracker_auto_ui.disabled=device.optics.axis is None
        self.tracker_auto_ui.value=device.auto_aim
        for handle in self.tracker_joint_ui:
            handle.disabled=device.auto_aim
        self.tracker_zero_ui.disabled=device.auto_aim

    def color_selection(self):
        views=getattr(getattr(self,"scene",None),"appearance_views",{})
        view=views.get(self.color_model.value)
        scope="group" if self.color_scope.value=="运动组" else "part"
        part_id=self.color_part_ids.get(self.color_part.value)
        return view,scope,part_id

    def sync_color_parts(self, selected_id=None):
        views=getattr(self.scene,"appearance_views",{})
        view=views.get(self.color_model.value)
        entries=[] if view is None else view.groups if self.color_scope.value=="运动组" else view.parts
        self.color_part_ids={f"{entry['label']} · {entry['id']}":entry["id"] for entry in entries}
        choices=list(self.color_part_ids) or ["暂无可配色部位"]
        self.color_part.options=choices
        self.color_part.value=next((label for label,part_id in self.color_part_ids.items()
                                   if part_id==selected_id),choices[0])
        self.color_part.disabled=not entries
        self.color_rgb.disabled=not entries
        self.color_apply.disabled=not entries
        self.color_reset.disabled=view is None
        self.sync_color_picker()

    def sync_color_picker(self):
        view,scope,part_id=self.color_selection()
        if view is not None and part_id is not None:
            self.color_rgb.value=tuple(int(channel) for channel in view.get_color(scope,part_id))

    def save_current_scene(self):
        data=copy.deepcopy(self.config)
        data.update(initial_rail_m=self.rail,initial_arm_deg=self.arm.tolist(),
                    tracker_position_m=self.tracker.tolist(),initial_target_deg=np.rad2deg([self.yaw,self.pitch]).tolist(),auto_aim=self.auto)
        if self.model.attachment:
            data["initial_target_deg"]=[0.,0.]
            data["attached_target"]["initial_joint_deg"]=np.rad2deg([self.yaw,self.pitch]).tolist()
        if self.model.tracker_device:
            data["tracker_mechanism"]=copy.deepcopy(self.model.tracker_device.spec)
        scene=getattr(self,"scene",None)
        assembly=getattr(scene,"workpiece_assembly",None)
        if getattr(scene,"tool_visible",None) is not None:
            data["tool_visible"]=scene.tool_visible
        if self.model.tcp_spec is not None:
            data["tool_tcp"]=self.model.tcp_spec
        else:
            data.pop("tool_tcp",None)
        if assembly is not None:
            data["workpiece_setup"]=copy.deepcopy(assembly.spec)
        for view in getattr(scene,"appearance_views",{}).values():
            if view is getattr(scene,"rail_view",None):
                data["rail_appearance"]=copy.deepcopy(view.appearance)
            spec_key=("attached_target" if view is getattr(scene,"attached_robot",None) else
                      "tracker_mechanism" if view is getattr(scene,"tracker_robot",None) else None)
            if spec_key is not None and data.get(spec_key) is not None:
                data[spec_key]["appearance"]=copy.deepcopy(view.appearance)
        path=save_config(data,self.scene_path.value)
        self.config_path=path
        if getattr(self,"_session_file",None) is not None:
            remember_scene(path,self._session_file)
        return path

    def persist_settings(self, message):
        self.dirty=True
        try:
            path=self.save_current_scene()
        except (OSError,ValueError) as exc:
            self.feedback.content=f"{message}，但自动保存失败：{exc}。请检查场景 JSON 路径后保存。"
        else:
            self.feedback.content=f"{message}。已自动保存：`{path}`；下次常规启动自动恢复。"

    def dispatch(self, action, value):
        # Visibility changes must not interrupt positioning, planning or playback.
        if action in {"show_laser_tracker","show_sts","show_laser_beam","tracking_annotations"}:
            visible=bool(value)
            if action=="show_laser_tracker":
                self.view_tracker_ui.value=visible
                self._sync_measurement_views()
            elif action=="show_sts":
                self.view_sts_ui.value=visible
                self._sync_measurement_views()
            elif action=="show_laser_beam":
                self.beam_ui.value=self.view_beam_ui.value=visible
            else:
                self.axes_ui.value=self.view_axes_ui.value=visible
            key="show_tracking_annotations" if action=="tracking_annotations" else action
            self.config[key]=visible
            self.dirty=True
            return
        # Opening or dismissing the prompt must not stop a running motion or experiment.
        if action=="station_delete":
            if len(self.station_labels)>2 and self.station.value in self.station_labels:
                self._show_station_delete(value,self.station.value)
            return
        if action=="station_delete_cancel":
            self._show_station_delete()
            return
        if action=="station_delete_confirm":
            pending=self._pending_station_delete
            self._show_station_delete()
            if pending is None or pending[0] is not value or pending[1]!=self.station.value:
                return
            value=pending[1]  # Carry the confirmed label through the normal scene-edit hooks.
        elif getattr(self,"_pending_station_delete",None) is not None and (
                action in {"station","station_add","go_station","load"} or
                action.startswith("menu:") and action!="menu:language"):
            self._show_station_delete()
        transfer_planning = getattr(self, "transfer_planning", None)
        if transfer_planning is not None:
            transfer_planning.before_action(action)
            if action.startswith("transfer_plan:"):
                transfer_planning.dispatch(action, value)
                return
        if action.startswith(("multi:", "mdptest:")):
            manager = getattr(self, "path_manager", None)
            if getattr(getattr(manager, "orientation", None), "previewing", False):
                manager.before_action(action)
        if action.startswith("multi:"):
            self.multistation.dispatch(action, value)
            return
        if action.startswith("mdptest:"):
            self.mdp_tests.dispatch(action, value)
            return
        comparison=getattr(getattr(self,"closed_loop",None),"comparison",None)
        if comparison is not None and comparison.before_action(action,value):return
        calibration=getattr(self,"calibration",None)
        if calibration is not None:calibration.before_action(action)
        manager=getattr(self,"path_manager",None)
        if manager is not None:manager.before_action(action)
        geometry=getattr(self,"geometry",None)
        execution=getattr(self,"execution",None)
        tcp_drag=getattr(self,"tcp_drag",None)
        motion_action=(action in {"play","reset","timeline","go_station","station_stop","rail","robot_zero","robot_base_apply","rail_install_apply"}
                       or action.startswith("joint:"))
        playback=getattr(getattr(self,"multistation",None),"playback",None)
        if playback is not None and playback.active and (motion_action or
                action.startswith("tracker_joint:") or action in {
                    "load","station_add","station_delete_confirm","tracker","tracker_auto","tracker_axis","tracker_zero",
                    "auto","receiver_axis","yaw","pitch","target_zero","target_mount",
                    "workpiece_layout","import_mesh","remove_mesh","scale:apply","scale:reset",
                    "geo:tcp_apply","geo:tcp_clear","geo:path_remove","geo:path_redefine",
                    "paths:delete","paths:goto","paths:move","paths:orientation_apply","paths:orientation_restore",
                    "exec:plan","exec:play",
                    "drag:enable","loop:plan","loop:play","loop:apply_errors","loop:ideal","loop:example",
                    "cal:generate","cal:preview","cal:run","cal:methods","cal:selections","compare:start"}):
            playback.stop("已切换操作，多站位仿真停止。")
        if execution is not None and motion_action:
            execution.manual_stop()
        if tcp_drag is not None and (motion_action or action in {
                "exec:plan","exec:play","geo:tcp_apply","geo:tcp_clear","geo:pick_skin"}):
            tcp_drag.manual_stop()
        if geometry is not None and geometry.active_pick is not None and (
                motion_action):
            geometry.set_pick(None)
        if action.startswith("menu:"):
            self.menu.dispatch(action,value)
        elif action.startswith("paths:"):
            self.path_manager.dispatch(action,value)
        elif action.startswith("scale:"):
            self.scaling.dispatch(action,value)
        elif action.startswith("cal:"):
            self.calibration.dispatch(action,value)
        elif action.startswith("compare:"):
            self.closed_loop.comparison.dispatch(action,value)
        elif action.startswith("loop:"):
            self.closed_loop.dispatch(action,value)
        elif action.startswith("drag:"):
            self.tcp_drag.dispatch(action,value)
        elif action.startswith("detect:"):
            self.detection.dispatch(action,value)
        elif action.startswith("exec:"):
            if action in {"exec:plan","exec:play"}:
                self.stop()
                if geometry is not None:
                    geometry.set_pick(None)
            self.execution.dispatch(action,value)
        elif action.startswith("geo:"):
            self.geometry.dispatch(action,value)
            if execution is not None and action in {
                    "geo:tcp_apply","geo:tcp_clear","geo:path_build","geo:path_redefine",
                    "geo:path_remove","geo:path_select"}:
                execution.invalidate("TCP 或轨迹已更新，请重新规划。")
            elif execution is not None and action=="geo:pick_skin":
                execution.manual_stop("已切换到边界拾取，请重新规划后执行。")
            if action in {"geo:tcp_apply","geo:tcp_clear","geo:tool_visible"}:
                self.persist_settings("TCP 定义已清除" if action=="geo:tcp_clear" else
                                      "刀具显示设置已更新" if action=="geo:tool_visible" else "TCP 位姿已应用")
        elif action=="play":
            if self.playing:
                self.stop()
            else:
                self.playing=True
                self.transfer=None
                if self.progress>=1: self.progress=0.
                target_r,target_q,_=demo_state(self.progress,self.config["stations_m"],self.home,self.demo_limits)
                self.entry=(time.monotonic(),self.rail,self.arm.copy(),target_r,target_q)
                self.play_button.label="暂停演示"
        elif action=="reset":
            self.stop(); self.progress=0.; self.rail=self.config["initial_rail_m"]
            self.arm=self.home.copy(); self.phase="手动控制"
            if self.model.attachment:
                self.yaw,self.pitch=np.deg2rad(self.config["attached_target"]["initial_joint_deg"])
        elif action=="robot_zero":
            zero = self.model.reference_zero_deg()
            self.stop(); self.arm=zero; self.phase="关节参考零位"
            self.feedback.content="已回到机器人参考零位："+" / ".join(f"{x:g}°" for x in zero)+"。导轨位置保持不变。"
        elif action=="robot_base_apply":
            self.stop()
            self.model.set_base_orientation(self.base_rpy_ui.value)
            self.config["robot_base_rpy_deg"] = self.model.base_rpy_deg.tolist()
            self.phase="手动控制"
            if getattr(self,"detection",None) is not None:
                self.detection.invalidate()
            self.persist_settings("基座安装角已应用，执行轨迹需要重新规划")
        elif action=="rail_install_apply":
            from .rail_setup import validate_installation
            spec=validate_installation(dict(xyz_m=[h.value/1000 for h in self.rail_xyz_ui],
                                             rpy_deg=[h.value for h in self.rail_rpy_ui]))
            self.stop()
            self.model.set_rail_installation(spec)
            self.config["rail_installation"]=copy.deepcopy(spec)
            if execution is not None:execution.invalidate("导轨安装已改变，请重新规划。")
            if getattr(self,"detection",None) is not None:self.detection.invalidate()
            self.phase="手动控制"
            self.persist_settings("导轨安装已应用，执行轨迹需要重新规划")
        elif action=="timeline":
            self.stop(); self.progress=float(value)/100
            self.rail,self.arm,self.phase=demo_state(self.progress,self.config["stations_m"],self.home,self.demo_limits)
        elif action=="station":
            if value not in self.station_labels:
                return
            self.station.value=value
            self.feedback.content=f"已选择 {value}，点击“前往所选站位”开始移动。"
        elif action=="station_capture":
            self.station_position_ui.value=float(self.rail)*1000
            self.feedback.content=f"已取滑台当前位置 {self.rail*1000:.3f} mm，点击“添加站位”保存。"
        elif action=="station_add":
            self.add_station()
        elif action=="station_delete_confirm":
            self._apply_stations(*removed_station(self.config,value))
            self.phase="站位已删除 · 手动控制"
            self.persist_settings(f"已删除站位 {value}，导轨位置保持不变")
        elif action=="go_station":
            self.start_station()
        elif action=="station_stop":
            self.stop()
            self.phase="站位移动已停止"
            self.feedback.content=f"已停止站位移动，当前导轨读数 {self.rail:.3f} m。"
        elif action=="rail":
            self.stop(); self.rail=float(value); self.phase="手动控制"
        elif action.startswith("joint:"):
            self.stop(); self.arm[int(action.split(":")[1])]=float(value); self.phase="手动控制"
        elif action=="tracker":
            candidate=np.asarray(value,dtype=float)
            if candidate.shape!=(3,) or not np.all(np.isfinite(candidate)):
                raise ValueError("跟踪仪位置必须为三个有限数值")
            self.tracker=candidate
            if self.model.tracker_device:
                self.model.tracker_device.set_position(candidate)
            self.scene.gizmo.position=candidate
        elif action=="tracker_auto":
            self.model.tracker_device.auto_aim=bool(value) and self.model.tracker_device.optics.axis is not None
            self.sync_tracker_controls()
        elif action=="tracker_axis":
            self.model.tracker_device.set_axis(None if value=="待指定" else value)
            self.sync_tracker_controls()
            self.feedback.content=f"跟踪仪出光方向已设为 **{value}**。"
        elif action=="tracker_zero" or action.startswith("tracker_joint:"):
            device=self.model.tracker_device
            candidate=device.angles
            if action=="tracker_zero": candidate[:]=0.
            else: candidate[int(action.split(":")[1])]=np.deg2rad(float(value))
            device.update(candidate)
        elif action=="speed": self.speed=float(value)
        elif action=="auto":
            self.set_auto(value)
        elif action=="receiver_axis":
            self.model.optics.set_axis(None if value=="待指定" else value)
            self.config["attached_target"]["optical"]=copy.deepcopy(self.model.optics.spec)
            self.model.attachment.spec["optical"]=copy.deepcopy(self.model.optics.spec)
            self.set_auto(self.auto)
            self.feedback.content=f"接收方向已设为 **{value}**。可核对橙色箭头后保存场景。"
        elif action in ("yaw", "pitch", "target_zero"):
            candidate=np.array([self.yaw,self.pitch])
            if action=="target_zero": candidate[:]=0
            else: candidate[0 if action=="yaw" else 1]=np.deg2rad(float(value))
            if self.model.attachment:
                self.model.attachment.update(candidate)
            self.yaw,self.pitch=candidate
        elif action=="target_mount":
            self.model.attachment.set_mount(self.mount_xyz.value,self.mount_rpy.value)
            self.config["attached_target"].update(mount_xyz_m=list(self.mount_xyz.value),mount_rpy_deg=list(self.mount_rpy.value))
            self.feedback.content="STS 安装位姿已更新，可通过“保存当前场景”保存。"
        elif action=="target_bracket":
            self.config["attached_target"]["demo_bracket"]=bool(value)
        elif action=="workpiece_layout":
            if self.config.get("workpiece_setup") is None:
                raise ValueError("当前场景未配置蒙皮、夹具与平台")
            candidate=copy.deepcopy(self.config["workpiece_setup"])
            candidate.update(platform_height_m=float(self.platform_height_ui.value)/1000.,
                platform_size_m=list(self.platform_size_ui.value),
                platform_xy_m=list(self.platform_xy_ui.value),
                platform_yaw_deg=float(self.platform_yaw_ui.value))
            validate_setup(candidate)
            self.scene.set_workpiece_layout(candidate)
            if execution is not None:
                execution.invalidate("平台布局已更新，请重新规划。")
            self.config["workpiece_setup"]=copy.deepcopy(self.scene.workpiece_assembly.spec)
            applied=self.config["workpiece_setup"]
            self.platform_height_ui.value=float(applied["platform_height_m"])*1000.
            self.platform_size_ui.value=tuple(applied["platform_size_m"])
            self.platform_xy_ui.value=tuple(applied["platform_xy_m"])
            self.platform_yaw_ui.value=float(applied["platform_yaw_deg"])
            self.feedback.content=f"平台布局已更新，高度 **{applied['platform_height_m']*1000:g} mm**，可保存当前场景。"
        elif action=="workpiece_closeup":
            if value is not None:
                self.scene.camera(value,workpiece_close=True)
        elif action=="drag": self.scene.gizmo.visible=self.config["show_laser_tracker"] and bool(value)
        elif action in ("overview","closeup","tracker_closeup","robot_closeup","tool_closeup"):
            if value is not None:
                self.scene.camera(value, close=action=="closeup",tracker_close=action=="tracker_closeup",
                                  robot_close=action=="robot_closeup",tool_close=action=="tool_closeup")
        elif action in ("color_model","color_scope"):
            if action=="color_model": self.color_model.value=value
            else: self.color_scope.value=value
            self.sync_color_parts()
        elif action=="color_part":
            if value in self.color_part_ids:
                self.color_part.value=value
                self.sync_color_picker()
        elif action=="color_pick":
            model_label,part_id=value
            view=getattr(self.scene,"appearance_views",{}).get(model_label)
            if view is not None and any(part["id"]==part_id for part in view.parts):
                self.color_model.value=model_label
                self.color_scope.value="单个部件"
                self.sync_color_parts(part_id)
                self.feedback.content=f"已选中 **{model_label} · {self.color_part.value}**，可选择颜色并应用。"
        elif action=="color_apply":
            view,scope,part_id=self.color_selection()
            if view is not None and part_id is not None:
                view.set_color(scope,part_id,tuple(int(channel) for channel in self.color_rgb.value))
                self.sync_color_picker()
                self.persist_settings(f"已更新 {self.color_model.value} · {self.color_part.value} 的配色")
        elif action=="color_reset":
            view,_,_=self.color_selection()
            if view is not None:
                view.reset_colors()
                self.sync_color_picker()
                self.persist_settings(f"已恢复 {self.color_model.value} 的推荐配色")
        elif action=="mesh_slot":
            spec=self.config["meshes"].get(SLOT_LABELS[value],{})
            self.mesh_path.value=spec.get("path","")
            self.mesh_scale.value=spec.get("scale",1.)
            self.mesh_xyz.value=tuple(spec.get("xyz",[0,0,0]))
            self.mesh_rpy.value=tuple(spec.get("rpy_deg",[0,0,0]))
        elif action=="import_mesh":
            slot=SLOT_LABELS[self.mesh_slot.value]
            if slot=="workpiece" and self.config.get("workpiece_setup") is not None:
                raise ValueError("请在“蒙皮、夹具与平台”面板调整当前工件布局")
            if not self.mesh_path.value.strip(): raise ValueError("请输入本机模型文件路径")
            path=(ROOT/Path(self.mesh_path.value.strip().strip('"'))).resolve()
            spec={"path":str(path),"scale":self.mesh_scale.value,"xyz":list(self.mesh_xyz.value),"rpy_deg":list(self.mesh_rpy.value)}
            previous=self.config["meshes"].get(slot,{})
            if previous.get("path")==str(path) and "scaling" in previous:
                spec["scaling"]=copy.deepcopy(previous["scaling"])
            self.scene.import_mesh(slot,spec)
            self.config["meshes"][slot]=spec
            self.feedback.content=f"已载入 **{path.name}**。"
        elif action=="remove_mesh":
            slot=SLOT_LABELS[self.mesh_slot.value]
            if slot=="workpiece" and self.config.get("workpiece_setup") is not None:
                raise ValueError("请在“蒙皮、夹具与平台”面板调整当前工件布局")
            self.scene.remove_mesh(slot); self.config["meshes"].pop(slot,None)
            self.feedback.content="已恢复此处示意模型。"
        elif action=="save":
            path=self.save_current_scene()
            self.feedback.content=f"已保存场景：`{path}`"
        elif action=="load":
            path=Path(self.scene_path.value)
            data=load_config(path)
            _default_scene_path(data, data.get("attached_target"), data.get("tracker_mechanism"))
            model=WorkcellModel(data)
            validate_geometry_config(data, model)
            validate_detection(data.get("detection"))
            validate_menu_layout(data.get("menu_layout"))
            for spec in data["meshes"].values(): load_asset(spec)
            plate=(data.get("attached_target") or {}).get("mount_plate")
            if plate is not None: load_mount_plate(plate)
            if data.get("workpiece_setup") is not None:
                prepare_setup(data["workpiece_setup"])
            self.stop()
            if tcp_drag is not None:
                tcp_drag.manual_stop()
            if getattr(self,"detection",None) is not None:
                self.detection.close()
            if calibration is not None:calibration.close()
            if manager is not None:manager.close()
            if getattr(self,"multistation",None) is not None:
                self.multistation.close()
            if getattr(self,"mdp_tests",None) is not None:
                self.mdp_tests.close()
            if transfer_planning is not None:
                transfer_planning.close()
            if execution is not None:
                execution.invalidate("正在读取场景。")
            with self.server.atomic():
                self.server.scene.reset(); self.server.gui.reset()
                self.config_path=path.resolve()
                self.build(data,model)
                self.scene_path.value=str(path.resolve())
            if getattr(self,"_session_file",None) is not None:
                remember_scene(path,self._session_file)
            self.feedback.content="场景已读取。"
        if action in {"import_mesh","remove_mesh"} and getattr(self,"scaling",None) is not None:
            self.scaling.sync_options()
        if action in {"workpiece_layout","import_mesh","remove_mesh","target_mount"} and getattr(self,"detection",None) is not None:
            self.detection.invalidate()
        self.dirty=True

    def render(self):
        attached=self.model.attachment
        tracker_device=self.model.tracker_device
        playback=getattr(getattr(self,"multistation",None),"playback",None)
        transfer_planning = getattr(self, "transfer_planning", None)
        recorded = ((playback is not None and playback.use_recorded_angles)
                    or (transfer_planning is not None and transfer_planning.use_recorded_angles))
        if tracker_device:
            tracker_device.set_position(self.tracker)
        self.model.update(self.rail,self.arm,*( [0.,0.] if attached else [self.yaw,self.pitch]))
        if attached:
            attached.update([self.yaw,self.pitch])
        T=self.model.mount_transform
        aim=None
        tracker_aim=None
        message=""
        try:
            if attached:
                optics=self.model.optics
                if optics and tracker_device:
                    parent=self.model.transform(attached.parent_link)
                    if recorded:
                        angles=[self.yaw,self.pitch]
                        aim=evaluate_attached_aim(optics,parent,tracker_device.optical_center,angles)
                        tracker_aim=tracker_device.evaluate(optics.pose(parent,angles)[:3,3])
                    else:
                        aim,tracker_aim=aim_tracking_pair(optics,parent,tracker_device,
                            [self.yaw,self.pitch],sts_auto=self.auto)
                    values=dict(zip(attached.urdf.actuated_joint_names,attached.cfg))
                    self.yaw,self.pitch=[values[name] for name in attached.joint_names]
                elif optics and optics.axis is not None:
                    parent=self.model.transform(attached.parent_link)
                    if self.auto:
                        aim=solve_attached_aim(optics,parent,self.tracker,[self.yaw,self.pitch])
                        self.yaw,self.pitch=aim.yaw,aim.pitch
                        attached.update([self.yaw,self.pitch])
                    else:
                        aim=evaluate_attached_aim(optics,parent,self.tracker,[self.yaw,self.pitch])
            else:
                # The old ideal target has a joint-independent optical centre.
                if tracker_device:
                    if tracker_device.auto_aim:
                        tracker_device.aim_at(T[:3,3])
                    tracker_aim=tracker_device.evaluate(T[:3,3])
                tracker_point=tracker_device.optical_center if tracker_device else self.tracker
                if self.auto:
                    aim=solve_aim(T,tracker_point,self.yaw,
                                  yaw_limits=self.model.joint_limits(self.config["target_yaw_joint"]) if self.model.joint_limits(self.config["target_yaw_joint"])[0] is not None else None,
                                  pitch_limits=tuple(np.deg2rad(self.config["target_pitch_limits_deg"])))
                    self.yaw,self.pitch=aim.yaw,aim.pitch
                else:
                    desired=tracker_point-T[:3,3]
                    if np.linalg.norm(desired)<1e-10: raise ValueError("跟踪仪与靶标中心重合")
                    desired=desired/np.linalg.norm(desired)
                    actual=T[:3,:3]@aiming_rotation(self.yaw,self.pitch)[:,0]
                    error=float(np.rad2deg(np.arctan2(np.linalg.norm(np.cross(desired,actual)),np.dot(desired,actual))))
                    aim=AimSolution(self.yaw,self.pitch,error,error<1e-5,actual)
        except ValueError as exc:
            message=f"方向未定义：{exc}"
        self.last_aim,self.last_tracker_aim=aim,tracker_aim
        cfg=self.model.update(self.rail,self.arm,*( [0.,0.] if attached else [self.yaw,self.pitch]))
        with self.server.atomic():
            self.scene.update(cfg,self.tracker,aim,self.axes_ui.value,self.beam_ui.value,self.skin_ui.value,
                              tracker_aim=tracker_aim)
            geometry=getattr(self,"geometry",None)
            if geometry is not None:
                geometry.update()
            if getattr(self,"path_manager",None) is not None:
                self.path_manager.update()
            self.rail_ui.value=self.rail
            for ui,q in zip(self.arm_ui,self.arm): ui.value=float(q)
            self.timeline.value=self.progress*100
            self.tracker_ui.value=tuple(self.tracker)
            self.yaw_ui.value=float(np.rad2deg(self.yaw))
            self.pitch_ui.value=float(np.rad2deg(self.pitch))
            if tracker_device:
                for ui,q in zip(self.tracker_joint_ui,tracker_device.angles):
                    ui.value=float(np.rad2deg(q))
            state="几何对准" if aim and aim.reachable else "未对准 / 超出范围"
            if tracker_device:
                state="双方几何对准" if aim and aim.reachable and tracker_aim and tracker_aim.reachable else "未完全对准"
            if aim is None: state="方向未定义"
            err=f"{aim.error_deg:.6f}°" if aim else "—"
            self.status.content=f"**{state}** · 偏差 **{err}**\n\n{self.phase} · 导轨 **{self.rail:.3f} m**" + (f"\n\n{message}" if message else "")
            if attached and (self.model.optics is None or self.model.optics.axis is None):
                self.status.content=f"**STS 已安装 · 两轴手动控制**\n\n{self.phase} · 导轨 **{self.rail:.3f} m**"
                if self.model.optics:
                    self.status.content+="\n\n选择接收方向后可开启自动对准。"
            elif attached:
                mode="规划回放" if recorded else ("自动" if self.auto else "手动")
                self.status.content+=f"\n\nSTS {mode} · 接收方向 **{self.model.optics.axis}**（按当前选轴计算）"
            if tracker_device:
                tracker_error=f"{tracker_aim.error_deg:.6f}°" if tracker_aim else "方向未定义"
                mode="规划回放" if recorded else ("自动" if tracker_device.auto_aim else "手动")
                self.status.content+=f"\n\n跟踪仪 {mode} · 出光 **{tracker_device.optics.axis or '待指定'}** · 偏差 **{tracker_error}**"
            if getattr(self,"tcp_drag",None) is not None:
                self.tcp_drag.update()
            if getattr(self,"detection",None) is not None:
                self.detection.update_visuals()
            if getattr(self,"closed_loop",None) is not None:
                self.closed_loop.update()
                try:self.calibration.tick()
                except Exception as exc:
                    self.calibration.close()
                    self.feedback.content="标定状态更新失败："+str(exc)
                    traceback.print_exc()
            if getattr(self,"menu",None) is not None:
                self.menu.update()
        self.dirty=False

    def run(self):
        previous=time.monotonic()
        try:
            while True:
                now=time.monotonic(); dt=min(now-previous,.1); previous=now
                for _ in range(200):
                    try: action,value=self.events.get_nowait()
                    except Empty: break
                    try: self.dispatch(action,value)
                    except Exception as exc:
                        self.feedback.content=f"**操作未完成：** {exc}"
                        traceback.print_exc()
                executing=False
                try:
                    executing=self.transfer_planning.tick(dt)
                    if not executing:
                        executing=self.multistation.playback.tick(dt)
                    if not executing:
                        executing=self.path_manager.tick(dt)
                    if not executing:
                        executing=self.tcp_drag.tick(dt)
                    if not executing:
                        executing=self.execution.tick(dt)
                except Exception as exc:
                    if self.transfer_planning.playing:
                        self.transfer_planning.stop_playback("转移路径回放中断："+str(exc))
                    if self.multistation.playback.active:
                        self.multistation.playback.stop("多站位仿真中断："+str(exc))
                    self.path_manager.stop("点位定位中断："+str(exc))
                    self.execution.invalidate("轨迹执行中断："+str(exc))
                    self.tcp_drag.manual_stop("TCP 随动中断："+str(exc))
                    self.feedback.content=f"**轨迹执行中断：** {exc}"
                    traceback.print_exc()
                if executing:
                    pass
                elif self.entry:
                    started,source_r,source_q,target_r,target_q=self.entry
                    u=min(1.,(now-started)/1.2); blend=u*u*(3-2*u)
                    self.rail=source_r+(target_r-source_r)*blend
                    self.arm=source_q+(target_q-source_q)*blend
                    self.phase="平滑进入演示"; self.dirty=True
                    if u>=1: self.entry=None
                elif self.playing:
                    self.progress=min(1.,self.progress+dt*self.speed/36.)
                    self.rail,self.arm,self.phase=demo_state(self.progress,self.config["stations_m"],self.home,self.demo_limits)
                    self.dirty=True
                    if self.progress>=1: self.stop()
                elif self.transfer:
                    self.advance_station(now)
                if self.dirty:
                    try: self.render()
                    except Exception as exc:
                        self.stop(); self.dirty=False
                        if self.transfer_planning.playing:
                            self.transfer_planning.stop_playback("场景更新失败，转移路径回放已停止。")
                        if self.multistation.playback.active:
                            self.multistation.playback.stop("场景更新失败，多站位仿真已停止。")
                        self.path_manager.stop("场景更新失败，点位定位已停止。")
                        self.execution.invalidate("状态更新失败，执行已停止。")
                        self.tcp_drag.manual_stop("状态更新失败，随动已停止。")
                        self.feedback.content=f"**状态更新失败：** {exc}"
                        traceback.print_exc()
                try:
                    self.detection.tick()
                except Exception as exc:
                    self.detection.close()
                    self.feedback.content=f"**检测启动失败：** {exc}"
                    traceback.print_exc()
                try:self.closed_loop.comparison.tick()
                except Exception as exc:self.closed_loop.comparison.emergency_stop(exc)
                self.closed_loop.update()
                self.multistation.update()
                self.mdp_tests.update()
                self.menu.update()
                time.sleep(1/30)
        except KeyboardInterrupt:
            pass
        finally:
            self.transfer_planning.close()
            self.multistation.close()
            self.mdp_tests.close()
            self.path_manager.close()
            self.calibration.close()
            self.execution.cancel_planning()
            self.detection.close()
            self.server.stop()
