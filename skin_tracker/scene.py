"""Viser scene rendering; all geometry is driven by the same kinematic state."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation
from viser.extras import ViserUrdf

from .config import MESH_SLOTS, validate_mesh_spec, validate_mount_plate
from .kinematics import matrix_to_wxyz, solve_aim, aiming_rotation
from .appearance import MechanismView
from .workpiece import WorkpieceAssembly
from .mesh_scaling import scaling_matrix
from .stations import station_labels


def quat_xyz(degrees):
    return matrix_to_wxyz(Rotation.from_euler("xyz", degrees, degrees=True).as_matrix())


def scaled_asset_scene(spec):
    """Bake local shape scaling into the scene graph; preserve materials/instances."""
    validate_mesh_spec(spec)
    scene = trimesh.load_scene(spec["path"])
    if not scene.geometry:
        raise ValueError("模型文件中没有可显示的网格")
    scene.apply_transform(scaling_matrix(scene.bounds, spec.get("scaling")))
    return scene


def load_asset(spec):
    """Preserve scene transforms/materials by exporting a loaded scene as GLB."""
    scene = scaled_asset_scene(spec)
    return scene.export(file_type="glb")


def load_mount_plate(spec):
    """Load a local bracket mesh, or the legacy rectangular mounting plate."""
    validate_mount_plate(spec)
    mesh = (trimesh.load_scene(spec["mesh_path"]).to_mesh() if "mesh_path" in spec
            else trimesh.creation.box(extents=spec["size_m"]))
    if not len(mesh.faces) or not np.isfinite(mesh.vertices).all():
        raise ValueError("连接支架没有有效三角网格")
    mesh.visual.vertex_colors = [*spec.get("color", [170,184,200]), 255]
    return mesh


class WorkcellScene:
    def __init__(self, server, model, config):
        self.server, self.model, self.config = server, model, config
        # Physical meshes are retained independently of display visibility.
        self.physical_meshes = {}
        self.external_meshes = {}
        tracker_device=getattr(model,"tracker_device",None)
        if tracker_device is not None and {"tracker_body","tracker_head"}.intersection(config.get("meshes",{})):
            raise ValueError("已启用真实跟踪仪，不能同时使用 tracker_body / tracker_head 静态替换模型")
        if config.get("workpiece_setup") and "workpiece" in config.get("meshes",{}):
            raise ValueError("加工平台装配不能同时使用 workpiece 静态替换插槽")
        s = server.scene
        s.set_up_direction("+z")
        s.world_axes.visible = False
        s.add_grid("/floor", width=13, height=10, cell_size=.25, section_size=1,
                   position=(2, 0, -.035), cell_color=(184, 192, 201),
                   section_color=(140, 153, 170), plane_color=(229, 234, 239),
                   plane_opacity=1, shadow_opacity=.22)
        s.add_light_directional("/key", color=(255, 240, 220), intensity=2.1,
                                position=(3,-4,8), wxyz=quat_xyz([25,-25,-20]), cast_shadow=True)
        self.robot = ViserUrdf(server, model.urdf, root_node_name="/robot")
        self.appearance_views = {}
        self.rail_view = None
        if model.config.get("rail_metadata",{}).get("integrated"):
            from .rail_setup import RailView
            self.rail_view = RailView(server, model, config.get("rail_appearance"))
            RailView.replace_merged_visuals(self.robot, model)
            self.appearance_views["导轨与滑台"] = self.rail_view
        self.attached_robot = None
        if model.attachment:
            self.attached_root=s.add_frame("/sts",show_axes=False,visible=config.get("show_sts",False))
            self.attached_robot=MechanismView(server,model.attachment,root_node_name="/sts",
                appearance=config["attached_target"].get("appearance"),kind="sts")
            self.appearance_views["STS 主动靶标"]=self.attached_robot
            self.bracket_root=s.add_frame("/sts_bracket",show_axes=False,visible=False)
            plate=config["attached_target"].get("mount_plate")
            if plate is not None:
                # Parent is the flange, not the STS CAD root or a moving head.
                # Changing the STS installation therefore cannot move the plate.
                mesh=load_mount_plate(plate)
                self.mount_plate=s.add_mesh_trimesh("/sts_bracket/mount_plate",mesh,
                    position=tuple(plate["xyz_m"]),
                    wxyz=quat_xyz(plate.get("rpy_deg",[0,0,0])))
            else:
                for index,(xyz,dims) in enumerate((
                    ((-.01,0,.09),(.06,.10,.02)),
                    ((-.055,0,.11),(.11,.07,.02)),
                    ((-.10,0,.155),(.035,.06,.08)),
                    ((-.10,0,.195),(.11,.11,.01)),
                )):
                    self._box(f"/sts_bracket/part{index}",dims,xyz,(99,113,130))
            self.joint_axes=[]
            for index,color in enumerate(((20,190,191),(190,80,220))):
                self.joint_axes.append(s.add_line_segments(f"/sts_axis_{index}",
                    np.zeros((1,2,3),dtype=np.float32),color,thickness=3.,thickness_units="screen",visible=False))
        self.slots = {}
        self.placeholder = {}
        self.external = {}
        for slot in MESH_SLOTS:
            self.slots[slot] = s.add_frame(f"/assets/{slot}", show_axes=False)
            self.placeholder[slot] = s.add_frame(f"/assets/{slot}/demo", show_axes=False)
        self._rail()
        self.workpiece_assembly = None
        if config.get("workpiece_setup"):
            self.workpiece_assembly = WorkpieceAssembly(server, config["workpiece_setup"])
            self.placeholder["workpiece"].visible = False
        else:
            self._skin()
        self.tracker_robot=None
        if tracker_device is None:
            self._tracker()
        else:
            # This root belongs to the world, not to the robot or the moving head.
            self.tracker_root=s.add_frame("/laser_tracker",show_axes=False,visible=config.get("show_laser_tracker",False))
            self.tracker_robot=MechanismView(server,tracker_device.mechanism,
                root_node_name="/laser_tracker",appearance=config["tracker_mechanism"].get("appearance"),kind="tracker")
            self.appearance_views["Radian Pro 跟踪仪"]=self.tracker_robot
            for slot in ("tracker_body","tracker_head"):
                self.slots[slot].visible=False
                self.placeholder[slot].visible=False
            self._tracker_support(tracker_device)
        self.beam = s.add_line_segments("/tracking/beam", np.zeros((1,2,3), dtype=np.float32),
                                        (27,191,173), thickness=2.5, thickness_units="screen",visible=False)
        self.axis = s.add_line_segments("/tracking/receiver_axis", np.zeros((1,2,3), dtype=np.float32),
                                        (246,165,42), thickness=4, thickness_units="screen",visible=False)
        self.center = s.add_icosphere("/tracking/center", radius=.004, color=(253,224,71),visible=False)
        self.mount_frame = s.add_frame("/tracking/mount_axes", axes_length=.22, axes_radius=.005, visible=False)
        self.mount_label = s.add_label("/tracking/mount_label", "STS 安装基准", font_screen_scale=.65, visible=False)
        # The assembly mount and the user's optical reference are distinct frames.
        # Optical children use local coordinates, so all six signs follow its FK.
        self.optical_frame = s.add_frame("/tracking/optical_axes", axes_length=.075,
                                         axes_radius=.0015, visible=False)
        negative_points = np.stack((np.zeros((3, 3)), -.075*np.eye(3)), axis=1).astype(np.float32)
        negative_colors = np.array([[[205,70,70]]*2, [[55,175,85]]*2, [[70,110,220]]*2], dtype=np.uint8)
        self.optical_negative_axes = s.add_line_segments("/tracking/optical_axes/negative",
                negative_points, negative_colors, thickness=1.8, thickness_units="screen", visible=False)
        self.optical_axis_labels = {}
        for index, letter in enumerate("XYZ"):
            for sign, multiplier in (("+", 1.), ("-", -1.)):
                axis_name = sign+letter
                position = np.zeros(3)
                position[index] = multiplier*.095
                suffix = ("positive_" if multiplier > 0 else "negative_")+letter.lower()
                self.optical_axis_labels[axis_name] = s.add_label(
                    f"/tracking/optical_axes/{suffix}", axis_name,
                    position=position, font_screen_scale=.72, anchor="center-center", visible=False)
        self.receiver_arrow = s.add_arrows("/tracking/receiver_arrow",
                points=np.array([[[0.,0.,0.],[.16,0.,0.]]], dtype=np.float32), colors=(246,165,42),
                shaft_radius=.0018, head_radius=.006, head_length=.018, visible=False)
        self.receiver_label = s.add_label("/tracking/receiver_label", "当前接收轴",
                                          font_screen_scale=.75, anchor="center-center", visible=False)
        self.tcp_frame=s.add_frame("/tool_tcp/frame",axes_length=.045,
                                   axes_radius=.0012,visible=False)
        self.tcp_marker=s.add_icosphere("/tool_tcp/origin",radius=.003,
                                        color=(211,71,186),visible=False)
        self.tcp_label=s.add_label("/tool_tcp/label","TCP",font_screen_scale=.7,visible=False)
        self.target_label = s.add_label("/tracking/label", "STS · 2R" if model.attachment else "2-AXIS TARGET", font_screen_scale=.8,visible=False)
        self.tracker_label = s.add_label("/tracker_label", "RADIAN PRO" if tracker_device is not None else "LASER TRACKER", font_screen_scale=.85,visible=False)
        self.tracker_center_marker=s.add_icosphere("/tracker_optical/center",radius=.004,
                                                   color=(253,224,71),visible=False)
        self.tracker_optical_frame=s.add_frame("/tracker_optical/axes",axes_length=.09,
                                               axes_radius=.0015,visible=False)
        self.tracker_emitter_arrow=s.add_arrows("/tracker_optical/emitter_arrow",
                points=np.array([[[0.,0.,0.],[.18,0.,0.]]],dtype=np.float32),colors=(50,125,240),
                shaft_radius=.0018,head_radius=.006,head_length=.018,visible=False)
        self.tracker_emitter_label=s.add_label("/tracker_optical/emitter_label","跟踪仪出光轴",
                                               font_screen_scale=.75,anchor="center-center",visible=False)
        self.gizmo = s.add_transform_controls("/tracker_move", scale=.5, disable_rotations=True,
                        position=tuple(config["tracker_position_m"]), visible=False)
        for slot, spec in config.get("meshes", {}).items():
            self.import_mesh(slot, spec)
        self._tool_geometry_target=self._prepare_tool_geometry_target()
        self._tool_handles,self._target_handles=self._collect_visual_handles()
        self.set_tool_visible(config.get("tool_visible",True))
        self._update_measurement_visibility()

    def _collect_visual_handles(self):
        """Keep the tool and the legacy URDF target independently switchable."""
        joints=list(self.model.urdf.joint_map.values())
        excluded={self.config["target_mount_link"]}
        for name in (self.config["target_yaw_joint"],self.config["target_pitch_joint"]):
            excluded.add(self.model.urdf.joint_map[name].child)
        while True:
            children={joint.child for joint in joints if joint.parent in excluded}
            if children <= excluded:
                break
            excluded.update(children)
        protected={self.model.tcp_reference_link}
        if "flange" in self.model.urdf.link_map:
            protected.add("flange")
        for name in self.config["arm_joints"]:
            joint=self.model.urdf.joint_map[name]
            protected.update((joint.parent,joint.child))
        selected={self.config["tool_link"]}-excluded
        while True:
            children={joint.child for joint in joints
                      if joint.type=="fixed" and joint.parent in selected and joint.child not in excluded}
            if children <= selected:
                break
            selected.update(children)
        selected-=protected
        visual_scene=self.model.urdf.scene
        tool,target=[],[]
        for node,handle in zip(visual_scene.geometry,self.robot._meshes):
            link=visual_scene.graph.transforms.parents.get(node)
            if link in selected:
                tool.append(handle)
            elif link in excluded:
                target.append(handle)
        return tool,target

    def _update_measurement_visibility(self):
        show_sts=self.config.get("show_sts",False)
        if self.model.attachment:
            self.attached_root.visible=show_sts
            self.bracket_root.visible=show_sts and bool(self.config["attached_target"].get("demo_bracket",False))
        else:
            for handle in getattr(self,"_target_handles",()):
                handle.visible=show_sts
        show_tracker=self.config.get("show_laser_tracker",False)
        if self.tracker_robot is not None:
            self.tracker_root.visible=show_tracker
        else:
            for slot in ("tracker_body","tracker_head"):
                self.slots[slot].visible=show_tracker
        if not show_tracker:
            self.gizmo.visible=False

    def set_tool_visible(self, visible):
        """Show/hide only tool visuals, preserving robot/STS/TCP poses and frames."""
        if not isinstance(visible,bool):
            raise ValueError("tool_visible 必须为 true 或 false")
        for handle in self._tool_handles:
            handle.visible=visible
        self._tool_visible=visible
        self.config["tool_visible"]=visible

    @property
    def tool_visible(self):
        return self._tool_visible

    def _prepare_tool_geometry_target(self):
        """Reuse the rendered tool mesh and its click handle; add no overlay.

        ViserUrdf 1.1.1 creates one handle per visual-scene geometry entry, in
        that entry order, and bakes each visual origin into its displayed mesh.
        The configured KR300 tool has one visual in tool_assembly. A legacy
        tool_link with no dedicated visual is not offered as a picking target.
        """
        visual_scene=self.model.urdf.scene
        link=self.config["tool_link"]
        handles=getattr(self.robot,"_meshes",())
        records=[]
        for (node,mesh),handle in zip(visual_scene.geometry.items(),handles):
            if visual_scene.graph.transforms.parents.get(node)!=link:
                continue
            local=self.model.urdf.get_transform(node,link).copy()
            picking_mesh=mesh.copy()
            picking_mesh.apply_transform(local)
            records.append({"mesh":picking_mesh,"handle":handle,
                            "source_to_local":local,"frame_link":link})
        # A single source is required for an unambiguous source-to-local map
        # and mesh topology. Do not silently select one of several visuals.
        if len(records)!=1:
            return None
        record=records[0]
        record["mesh_path"]=None
        visuals=self.model.urdf.link_map[link].visuals
        if len(visuals)==1 and visuals[0].geometry.mesh is not None:
            filename=visuals[0].geometry.mesh.filename
            candidate=Path(self.config["robot_urdf"]).parent / filename
            if candidate.is_file():
                record["mesh_path"]=str(candidate.resolve())
        return record

    def geometry_targets(self):
        """Return available tool/skin picking data with current world poses.

        Meshes and handles are shared read-only references. Matrices are fresh
        copies: source_to_local maps the original metre mesh coordinates into
        the returned mesh, and world_transform maps that local mesh to world.
        Call again after robot motion or a platform layout change. No UI or
        click callbacks are installed by this method.
        """
        targets={}
        if self._tool_geometry_target is not None:
            target=dict(self._tool_geometry_target)
            target["source_to_local"]=target["source_to_local"].copy()
            target["world_transform"]=self.model.transform(target["frame_link"])
            targets["tool"]=target
        assembly=self.workpiece_assembly
        if assembly is not None:
            spec=assembly.spec
            source_to_local=assembly.prepared.source_to_local[0].copy()
            world=np.eye(4)
            world[:3,:3]=Rotation.from_euler("z",spec["platform_yaw_deg"],degrees=True).as_matrix()
            world[:3,3]=[*spec["platform_xy_m"],spec["platform_height_m"]]
            targets["skin"]={"mesh":assembly.prepared.meshes[0],"handle":assembly.mesh_handles[0],
                "world_transform":world,"source_to_local":source_to_local,
                "mesh_path":spec["skin_mesh"],"frame_link":None}
        return targets

    def _box(self, name, dims, xyz, color):
        mesh=trimesh.creation.box(extents=dims)
        mesh.apply_translation(xyz)
        self.physical_meshes[name]=mesh
        return self.server.scene.add_box(name, dimensions=dims, position=xyz, color=color)

    def _cylinder(self, name, radius, height, position, color, rpy=(0,0,0)):
        mesh=trimesh.creation.cylinder(radius=radius, height=height, sections=24)
        mesh.visual.vertex_colors = [*color,255]
        physical=mesh.copy()
        transform=np.eye(4)
        transform[:3,:3]=Rotation.from_euler("xyz",rpy,degrees=True).as_matrix()
        transform[:3,3]=position
        physical.apply_transform(transform)
        self.physical_meshes[name]=physical
        return self.server.scene.add_mesh_trimesh(name, mesh, position=position, wxyz=quat_xyz(rpy))

    def _rail(self):
        self.station_root = self.server.scene.add_frame("/stations", show_axes=False)
        p="/assets/rail_fixed/demo"
        lo, hi=self.config["rail_limits_m"]
        mid=(lo+hi)/2
        length=hi-lo+.9
        imported=self.config.get("rail_metadata",{}).get("integrated",False)
        if not imported:
            self._box(p+"/bed",(length,.9,.16),(mid,0,.12),(55,67,83))
            for i,y in enumerate([-.245,.245]):
                self._box(p+f"/track{i}",(length-.16,.09,.095),(mid,y,.245),(156,170,185))
            for i,x in enumerate(np.linspace(lo-.2,hi+.2,10)):
                self._box(p+f"/foot{i}",(.14,1.03,.12),(float(x),0,.015),(84,94,109))
        self.refresh_stations(self.config)

    def refresh_stations(self, config):
        for handle in getattr(self,"station_handles",[]):
            handle.remove()
        for name in list(self.physical_meshes):
            if name.startswith("/stations/"):
                del self.physical_meshes[name]
        self.station_handles=[]
        z=config.get("rail_metadata",{}).get("station_mark_z_m",.209)
        for i,(x,label) in enumerate(zip(config["stations_m"],station_labels(config))):
            self.station_handles.append(self._box(f"/stations/{i}/mark",(.025,.9,.008),(x,0,z),(26,180,163)))
            self.station_handles.append(self.server.scene.add_label(f"/stations/{i}/label",label,
                        position=(x,-.57,.15), font_screen_scale=.8))

    def _skin(self):
        p="/assets/workpiece/demo"
        xs=np.linspace(-.35,4.75,40)
        zs=np.linspace(.75,2.1,14)
        vertices=np.array([[x,2.32+.16*((z-1.4)/.7)**2,z] for z in zs for x in xs])
        faces=[]
        for j in range(len(zs)-1):
            for i in range(len(xs)-1):
                a=j*len(xs)+i; b=a+1; c=a+len(xs); d=c+1
                faces.extend([[a,c,b],[b,c,d]])
        self.skin=self.server.scene.add_mesh_simple(p+"/panel", vertices=vertices,
                            faces=np.array(faces), color=(124,166,190), side="double",
                            opacity=.92, flat_shading=False)
        self.physical_meshes[p+"/panel"]=trimesh.Trimesh(vertices=vertices,faces=faces,process=False)
        for i,x in enumerate([-.35,1.35,3.05,4.75]):
            self._box(p+f"/support{i}",(.07,.08,2.1),(x,2.55,1.03),(66,80,95))
            self._box(p+f"/foot{i}",(.55,.55,.08),(x,2.55,.01),(66,80,95))
        self._box(p+"/crossbar",(5.2,.07,.07),(2.2,2.55,.7),(66,80,95))

    def set_workpiece_layout(self, spec):
        if self.workpiece_assembly is None:
            raise ValueError("当前场景未配置加工平台装配")
        self.workpiece_assembly.set_layout(spec)

    def _tracker(self):
        p="/assets/tracker_body/demo"
        self._cylinder(p+"/housing",.14,.33,(0,0,-.24),(222,228,234))
        self._cylinder(p+"/collar",.155,.065,(0,0,-.09),(38,51,66))
        self._cylinder(p+"/post",.035,.55,(0,0,-.67),(76,89,105))
        for i,angle in enumerate([0,120,240]):
            r=np.deg2rad(angle)
            a=np.array([0.,0.,-.7]); b=np.array([.45*np.cos(r),.45*np.sin(r),-1.55])
            mesh=trimesh.creation.cylinder(radius=.024, segment=[a,b],sections=12)
            mesh.visual.vertex_colors=[63,76,92,255]
            self.physical_meshes[p+f"/leg{i}"]=mesh
            self.server.scene.add_mesh_trimesh(p+f"/leg{i}",mesh)
        p="/assets/tracker_head/demo"
        self._cylinder(p+"/head",.12,.22,(-.04,0,0),(38,51,66),rpy=(0,90,0))
        self._cylinder(p+"/rim",.09,.025,(.075,0,0),(23,171,158),rpy=(0,90,0))
        self._cylinder(p+"/lens",.065,.028,(.09,0,0),(20,35,49),rpy=(0,90,0))

    def _tracker_support(self, device):
        """Illustrative tripod under the measured Radian base, not a calibrated mount.

        With the configured Rx(90deg) CAD mounting, the fixed base bottom is
        0.25214401717 m below the zero-pose optical anchor. This support is a
        separate world-level assembly and never inherits either head joint.
        """
        self.tracker_support_root=self.server.scene.add_frame("/laser_tracker_support",show_axes=False,visible=False)
        support=device.spec.get("metadata",{}).get("base_support",{})
        xy=np.asarray(support.get("axis_center_xy_m",[0,-.000000999963]),dtype=float)
        self._support_top_z=float(support.get("base_bottom_z_m",-.25214401717))
        self._support_thickness=float(support.get("suggested_plate_thickness_m",.012))
        plate_radius=float(support.get("suggested_plate_radius_m",.075))
        if (xy.shape!=(2,) or not np.all(np.isfinite(xy))
                or not np.all(np.isfinite([self._support_top_z,self._support_thickness,plate_radius]))
                or self._support_thickness<=0 or plate_radius<=0):
            raise ValueError("跟踪仪示意支撑参数必须包含有效中心坐标、正半径与正厚度")
        self._support_x,self._support_y=xy
        self._support_anchor_height=None
        self._cylinder("/laser_tracker_support/plate",plate_radius,self._support_thickness,
                       (self._support_x,self._support_y,self._support_top_z-self._support_thickness/2),(82,96,113))
        self._update_tracker_support(device)

    def _update_tracker_support(self, device):
        anchor=np.asarray(device.position,dtype=float)
        self.tracker_support_root.position=anchor
        bottom_z=self._support_top_z-self._support_thickness
        height_above_ground=anchor[2]+bottom_z-.02
        # The support is a physical obstacle even when hidden in the viewport.
        supported=bool(device.spec.get("demo_support",True)) and height_above_ground>.08
        self.tracker_support_root.visible=self.config.get("show_laser_tracker",False) and supported
        if not supported or self._support_anchor_height==float(anchor[2]):
            return
        self._support_anchor_height=float(anchor[2])
        column_bottom=np.array([self._support_x,self._support_y,bottom_z-min(.55,height_above_ground*.4)])
        column_top=np.array([self._support_x,self._support_y,bottom_z])
        segments=[("post",column_bottom,column_top,.027)]
        spread=min(.4,max(.16,height_above_ground*.3))
        for index,angle in enumerate([0,120,240]):
            radians=np.deg2rad(angle)
            foot=np.array([self._support_x+spread*np.cos(radians),self._support_y+spread*np.sin(radians),.02-anchor[2]])
            segments.append((f"leg{index}",column_bottom,foot,.022))
        for name,start,end,radius in segments:
            mesh=trimesh.creation.cylinder(radius=radius,segment=[start,end],sections=16)
            mesh.visual.vertex_colors=[63,76,92,255]
            self.physical_meshes[f"/laser_tracker_support/{name}"]=mesh
            self.server.scene.add_mesh_trimesh(f"/laser_tracker_support/{name}",mesh)

    def import_mesh(self, slot, spec):
        self._check_tracker_slot(slot)
        asset=scaled_asset_scene(spec)  # Validate/load before replacing the existing mesh.
        data=asset.export(file_type="glb")
        physical=asset.to_mesh()
        physical.apply_scale(spec.get("scale",1))
        transform=np.eye(4)
        transform[:3,:3]=Rotation.from_euler("xyz",spec.get("rpy_deg",[0,0,0]),degrees=True).as_matrix()
        transform[:3,3]=spec.get("xyz",[0,0,0])
        physical.apply_transform(transform)
        handle=self.server.scene.add_glb(f"/assets/{slot}/external", data,
                    scale=spec.get("scale",1), position=spec.get("xyz",[0,0,0]),
                    wxyz=quat_xyz(spec.get("rpy_deg",[0,0,0])))
        self.external[slot]=handle
        self.external_meshes[slot]=physical
        self.placeholder[slot].visible=False

    def remove_mesh(self, slot):
        self._check_tracker_slot(slot)
        if slot in self.external:
            self.external.pop(slot).remove()
        self.external_meshes.pop(slot,None)
        self.placeholder[slot].visible=True

    def _check_tracker_slot(self, slot):
        if slot == "rail_fixed" and self.config.get("rail_metadata",{}).get("integrated"):
            raise ValueError("导轨已包含在机构 URDF 中，不能再叠加静态导轨模型")
        if slot == "workpiece" and self.workpiece_assembly is not None:
            raise ValueError("蒙皮与夹具已由加工平台装配控制，请在平台布局中调整")
        if getattr(self.model,"tracker_device",None) is not None and slot in ("tracker_body","tracker_head"):
            raise ValueError("真实跟踪仪已由独立 URDF 控制，不能通过静态模型插槽替换或恢复其机身/转动头")

    def update(self, joint_config, tracker, aim, show_axes=None, show_beam=None, show_skin=True, tracker_aim=None):
        self._update_measurement_visibility()
        if show_axes is None:
            show_axes=self.config.get("show_tracking_annotations",False)
        if show_beam is None:
            show_beam=self.config.get("show_laser_beam",False)
        target_axes=show_axes and self.config.get("show_sts",False)
        tracker_axes=show_axes and self.config.get("show_laser_tracker",False)
        self.robot.update_cfg(joint_config)
        if getattr(self,"rail_view",None) is not None:
            self.rail_view.update_cfg(joint_config)
            delta=self.model.rail_world_delta
            self.station_root.position=delta[:3,3]
            self.station_root.wxyz=matrix_to_wxyz(delta[:3,:3])
        tcp=self.model.tcp_transform
        self.tcp_frame.visible=tcp is not None
        self.tcp_marker.visible=tcp is not None
        self.tcp_label.visible=tcp is not None
        if tcp is not None:
            self.tcp_frame.position=tcp[:3,3]
            self.tcp_frame.wxyz=matrix_to_wxyz(tcp[:3,:3])
            self.tcp_marker.position=tcp[:3,3]
            self.tcp_label.position=tcp[:3,3]+np.array([0,0,.025])
        T=self.model.mount_transform
        center=T[:3,3]
        attached=self.model.attachment
        optics=getattr(self.model,"optics",None) if attached else None
        optical_pose=None
        receiver_direction=None
        if attached:
            parent=self.model.transform(self.config["attached_target"]["parent_link"])
            self.bracket_root.position=parent[:3,3]
            self.bracket_root.wxyz=matrix_to_wxyz(parent[:3,:3])
            T=attached.world_transform(parent)
            self.attached_root.position=T[:3,3]
            self.attached_root.wxyz=matrix_to_wxyz(T[:3,:3])
            self.attached_robot.update_cfg(attached.cfg)
            if optics is not None:
                optical_pose=optics.pose(parent)
                center=optical_pose[:3,3]
                if optics.axis is not None:
                    receiver_direction=np.asarray(optics.direction(parent),dtype=float)
            else:
                center=self.target_center()
            for handle,name in zip(self.joint_axes,attached.joint_names):
                joint=attached.urdf.joint_map[name]
                joint_pose=attached.world_transform(parent,joint.child)
                axis=joint_pose[:3,:3]@joint.axis
                axis=axis/np.linalg.norm(axis)
                point=joint_pose[:3,3]
                handle.points=np.array([[point-.10*axis,point+.10*axis]],dtype=np.float32)
                handle.visible=target_axes
        self.center.position=center
        self.center.visible=target_axes and (attached is None or optics is not None)
        self.mount_frame.position=T[:3,3]
        self.mount_frame.wxyz=matrix_to_wxyz(T[:3,:3])
        if attached:
            self.mount_frame.axes_length=.08
        self.mount_frame.visible=target_axes
        self.mount_label.position=T[:3,3]+np.array([0,0,.10])
        self.mount_label.visible=target_axes and attached is not None
        optical_axes_visible=target_axes and optical_pose is not None
        self.optical_frame.visible=optical_axes_visible
        self.optical_negative_axes.visible=optical_axes_visible
        for label in self.optical_axis_labels.values():
            label.visible=optical_axes_visible
        if optical_pose is not None:
            self.optical_frame.position=optical_pose[:3,3]
            self.optical_frame.wxyz=matrix_to_wxyz(optical_pose[:3,:3])
        self.receiver_arrow.visible=target_axes and receiver_direction is not None
        self.receiver_label.visible=self.receiver_arrow.visible
        english = self.config.get("menu_layout", {}).get("language") == "en"
        self.mount_label.text = "STS mounting datum" if english else "STS 安装基准"
        if receiver_direction is not None:
            self.receiver_arrow.points=np.array([[center,center+.16*receiver_direction]],dtype=np.float32)
            self.receiver_label.position=center+.185*receiver_direction
            self.receiver_label.text=("Receiver axis " if english else "当前接收轴 ") + str(optics.axis)
        self.target_label.text=(("STS optical center" if english else "STS 光学中心") if optics is not None
                                else ("STS · 2R" if attached else "2-AXIS TARGET"))
        self.target_label.position=center+np.array([0,0,.14 if attached else .19])
        self.target_label.visible=target_axes
        tracker_device=getattr(self.model,"tracker_device",None)
        tracker_center=np.asarray(tracker,dtype=float)
        self.tracker_center_marker.visible=False
        self.tracker_optical_frame.visible=False
        self.tracker_emitter_arrow.visible=False
        self.tracker_emitter_label.visible=False
        if tracker_device is not None:
            tracker_root=tracker_device.root_transform
            self.tracker_root.position=tracker_root[:3,3]
            self.tracker_root.wxyz=matrix_to_wxyz(tracker_root[:3,:3])
            self.tracker_robot.update_cfg(tracker_device.mechanism.cfg)
            self._update_tracker_support(tracker_device)
            tracker_center=np.asarray(tracker_device.optical_center,dtype=float)
            tracker_optical_pose=tracker_device.optics.pose(tracker_device.parent_transform)
            self.tracker_center_marker.position=tracker_center
            self.tracker_center_marker.visible=tracker_axes
            self.tracker_optical_frame.position=tracker_optical_pose[:3,3]
            self.tracker_optical_frame.wxyz=matrix_to_wxyz(tracker_optical_pose[:3,:3])
            self.tracker_optical_frame.visible=tracker_axes
            if tracker_device.optics.axis is not None:
                emission=np.asarray(tracker_device.optics.direction(tracker_device.parent_transform),dtype=float)
                self.tracker_emitter_arrow.points=np.array([[tracker_center,tracker_center+.18*emission]],dtype=np.float32)
                self.tracker_emitter_arrow.visible=tracker_axes
                self.tracker_emitter_label.position=tracker_center+.205*emission
                self.tracker_emitter_label.text=("Emitter axis " if english else "跟踪仪出光轴 ") + str(tracker_device.optics.axis)
                self.tracker_emitter_label.visible=tracker_axes
            self.gizmo.position=tuple(tracker_device.position)
        else:
            self.slots["tracker_body"].position=tracker_center
            self.slots["tracker_head"].position=tracker_center
            tracker_T=np.eye(4); tracker_T[:3,3]=tracker_center
            try:
                display_aim=solve_aim(tracker_T,center)
                self.slots["tracker_head"].wxyz=matrix_to_wxyz(aiming_rotation(display_aim.yaw,display_aim.pitch))
            except ValueError:
                pass
        self.tracker_label.position=tracker_center+np.array([0,0,.3])
        self.tracker_label.visible=tracker_axes
        carriage=self.model.transform(self.config["carriage_link"])
        self.slots["carriage"].position=carriage[:3,3]
        self.slots["carriage"].wxyz=matrix_to_wxyz(carriage[:3,:3])
        self.slots["workpiece"].visible=show_skin
        self.beam.points=np.array([[tracker_center,center]],dtype=np.float32)
        aligned=bool(aim is not None and aim.reachable)
        if tracker_device is not None:
            aligned=aligned and tracker_aim is not None and tracker_aim.reachable
        # Keep the uniform RGB layout used at creation; switching to per-vertex
        # colors at runtime can leave a stale material shader in Viser's client.
        self.beam.colors=np.array([27,191,173] if aligned else [244,99,71],dtype=np.uint8)
        self.beam.visible=show_beam and (attached is None or optics is not None)
        if aim and attached is None:
            self.axis.points=np.array([[center,center+.32*aim.direction_world]],dtype=np.float32)
        self.axis.visible=target_axes and aim is not None and attached is None

    def target_center(self):
        attached=self.model.attachment
        if attached:
            parent=self.model.transform(self.config["attached_target"]["parent_link"])
            optics=getattr(self.model,"optics",None)
            if optics is not None:
                return optics.pose(parent)[:3,3].copy()
            T=attached.world_transform(parent)
            local=attached.urdf.scene.bounds.mean(axis=0)
            return T[:3,:3]@local+T[:3,3]
        return self.model.mount_transform[:3,3]

    def tracker_center(self):
        device=getattr(self.model,"tracker_device",None)
        if device is not None:
            return np.asarray(device.optical_center,dtype=float).copy()
        return np.asarray(self.slots["tracker_body"].position,dtype=float).copy()

    def camera(self, client, close=False, tracker_close=False, robot_close=False, tool_close=False, workpiece_close=False):
        metadata = self.config.get("robot_metadata", {})
        if workpiece_close and self.workpiece_assembly is not None:
            bounds = self.workpiece_assembly.world_bounds()
            center = bounds.mean(axis=0)
            radius = max(.5, float(np.linalg.norm(bounds[1]-bounds[0])/2))
            offset = np.array([1.1,-1.6,1.5])
            offset /= np.linalg.norm(offset)
            client.camera.position = tuple(center + offset * radius * 1.1 / np.sin(np.deg2rad(22.5)))
            client.camera.look_at = tuple(center)
        elif robot_close:
            base_link = metadata.get("base_link", "robot_base")
            if base_link not in self.model.urdf.link_map:
                base_link = self.config["carriage_link"]
            base = self.model.transform(base_link)
            flange_link = metadata.get("flange_link", self.config.get("attached_target", {}).get("parent_link", "flange"))
            if flange_link not in self.model.urdf.link_map:
                flange_link = self.config["tool_link"]
            points = [base[:3, 3], self.model.transform(flange_link)[:3, 3],
                      self.model.transform(self.config["tool_link"])[:3, 3]]
            points.extend(self.model.transform(self.model.urdf.joint_map[name].child)[:3, 3]
                          for name in self.config["arm_joints"])
            points = np.asarray(points)
            center = (points.min(axis=0) + points.max(axis=0)) / 2
            radius = max(.7, float(np.max(np.linalg.norm(points-center, axis=1))) + .35)
            offset = base[:3, :3] @ np.array([1., -1., .65])
            offset /= np.linalg.norm(offset)
            client.camera.position = tuple(center + offset * radius / np.sin(np.deg2rad(22.5)))
            client.camera.look_at = tuple(center)
        elif tool_close:
            flange_link = metadata.get("flange_link", self.config.get("attached_target", {}).get("parent_link", "flange"))
            if flange_link not in self.model.urdf.link_map:
                flange_link = self.config["tool_link"]
            flange = self.model.transform(flange_link)
            center = flange[:3, 3]
            distance = 1.2
            if self.model.attachment and self.config.get("show_sts",False):
                target = self.target_center()
                # Include the STS when it is mounted above a tall spindle.
                distance += float(np.linalg.norm(target-center))
                center = (center+target)/2
            offset = flange[:3, :3] @ np.array([1., -1., .7])
            offset *= distance / np.linalg.norm(offset)
            client.camera.position = tuple(center + offset)
            client.camera.look_at = tuple(center)
        elif tracker_close:
            center=self.tracker_center()
            client.camera.position=tuple(center+np.array([.5,.65,.28]))
            client.camera.look_at=tuple(center)
        elif close:
            center=self.target_center()
            offset=[.42,-.55,.3] if self.model.attachment else [.9,-1.1,.55]
            client.camera.position=tuple(center+np.array(offset))
            client.camera.look_at=tuple(center)
        else:
            client.camera.position=(8.0,-9.0,6.3)
            client.camera.look_at=(2.1,.4,1.0)
        client.camera.up_direction=(0.,0.,1.)
        client.camera.fov=np.deg2rad(45)
