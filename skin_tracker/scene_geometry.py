"""Physical geometry shared by collision and optical visibility checks.

Uses the same meshes/transforms as the renderer. Hiding a visual is not removal
of a physical object. Kinematic neighbours and fixed assemblies are excluded
only from collision pairs, never from optical obstruction tests.
"""
from __future__ import annotations

import itertools
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

from .collision import CollisionObject
from .scene import load_mount_plate


def translation(xyz):
    result=np.eye(4)
    result[:3,3]=xyz
    return result


class SceneGeometry:
    def __init__(self, sim):
        self.sim=sim
        self.objects=[]
        self._poses={}
        self._fixed=[]
        self._adjacent=[]
        self._collect()
        self.exclude_pairs=self._exclusions()
        self.update()

    def add(self, identifier, label, mesh, pose, category="environment", link=None):
        obj=CollisionObject(identifier,label,mesh,np.eye(4),category,link)
        self.objects.append(obj)
        self._poses[identifier]=pose
        return obj

    def _urdf(self, urdf, prefix, category, world_pose, labels=None):
        scene=urdf.scene
        grouped={}
        for node in scene.graph.nodes_geometry:
            parent=node
            while parent not in urdf.link_map:
                parent=scene.graph.transforms.parents[parent]
            local,key=scene.graph.get(node,frame_from=parent)
            mesh=scene.geometry[key].copy()
            mesh.apply_transform(local)
            grouped.setdefault(parent,[]).append(mesh)
        for link,meshes in grouped.items():
            self.add(prefix+link,(labels or {}).get(link,link),
                trimesh.util.concatenate(meshes),lambda link=link:world_pose(link),
                category,prefix+link)
        self._joints(urdf,prefix)

    def _joints(self, urdf, prefix):
        for joint in urdf.robot.joints:
            pair=(prefix+joint.parent,prefix+joint.child)
            (self._fixed if joint.type=="fixed" else self._adjacent).append(pair)

    def _mechanism(self, view, prefix, category, world_pose):
        for group,records in view.geometry_records.items():
            for part in records:
                mesh=trimesh.Trimesh(vertices=part["vertices"],faces=part["faces"],process=True)
                self.add(prefix+part["id"],("STS · " if prefix=="sts:" else "跟踪仪 · ")+part["label"],
                    mesh,lambda group=group:world_pose(group),category,prefix+group)
        self._joints(view.urdf,prefix)

    def _collect(self):
        sim=self.sim; scene=sim.scene; model=sim.model
        cfg=sim.config
        labels={"robot_base":"机器人底座","carriage":"导轨滑台",
                "rail_base":"导轨固定部分","rail_slide":"导轨滑台",
                cfg["tool_link"]:"电主轴及刀具",**{f"arm_link_{i}":f"机器人连杆 {i}" for i in range(1,7)}}
        self._urdf(model.urdf,"robot:","robot",model.transform,labels)
        if cfg.get("rail_metadata",{}).get("integrated"):
            # The rail is anchored to the floor. Keep it as an obstacle for the
            # arm and beam, without reporting its intended floor contact.
            for obj in self.objects:
                if obj.link == "robot:rail_base":
                    obj.category = "environment"
        if model.attachment:
            attached=model.attachment
            parent=lambda:model.transform(attached.parent_link)
            self._mechanism(scene.attached_robot,"sts:","robot",
                            lambda link:attached.world_transform(parent(),link))
            self._fixed.append(("robot:"+attached.parent_link,"sts:"+attached.urdf.base_link))
            plate=cfg["attached_target"].get("mount_plate")
            if plate:
                mesh=load_mount_plate(plate)
                local=translation(plate["xyz_m"])
                local[:3,:3]=Rotation.from_euler("xyz",plate.get("rpy_deg",[0,0,0]),degrees=True).as_matrix()
                mesh.apply_transform(local)
                self.add("bracket","STS 连接支架",mesh,parent,"robot","robot:"+attached.parent_link)
        if model.tracker_device:
            device=model.tracker_device
            self._mechanism(scene.tracker_robot,"tracker:","environment",
                lambda link:device.mechanism.world_transform(device.parent_transform,link))
        assembly=scene.workpiece_assembly
        if assembly:
            def workpiece_pose():
                spec=assembly.spec
                result=translation([*spec["platform_xy_m"],spec["platform_height_m"]])
                result[:3,:3]=Rotation.from_euler("z",spec["platform_yaw_deg"],degrees=True).as_matrix()
                return result
            for index,mesh in enumerate(assembly.prepared.meshes):
                label="蒙皮" if index==0 else ("曲面支撑" if index==4 else f"夹具 {index}")
                self.add(f"workpiece:{index}",label,mesh,workpiece_pose)
            spec=assembly.spec
            platform=trimesh.creation.box(extents=[*spec["platform_size_m"],spec["platform_height_m"]])
            platform.apply_translation([0,0,-spec["platform_height_m"]/2])
            self.add("platform","加工平台",platform,workpiece_pose)
        for slot,mesh in scene.external_meshes.items():
            self.add("external:"+slot,"外部模型 · "+slot,mesh,
                     lambda slot=slot:self._slot_pose(slot),
                     "robot" if slot=="carriage" else "environment",
                     "robot:"+cfg["carriage_link"] if slot=="carriage" else "robot:rail_base" if slot=="rail_fixed" else None)
        for name,mesh in scene.physical_meshes.items():
            if name.startswith("/stations/"):
                continue  # station paint is not a solid obstacle
            if name.startswith("/assets/"):
                slot=name.split("/")[2]
                if slot in scene.external_meshes:
                    continue
                pose=lambda slot=slot:self._slot_pose(slot)
                category="robot" if slot=="carriage" else "environment"
                link="robot:rail_base" if slot=="rail_fixed" else "robot:"+cfg["carriage_link"] if slot=="carriage" else None
                label={"rail_fixed":"导轨","workpiece":"工件示意支架","tracker_body":"跟踪仪底座","tracker_head":"跟踪仪头部"}.get(slot,slot)
            elif name.startswith("/laser_tracker_support/"):
                pose=lambda:translation(sim.model.tracker_device.position)
                category="environment"; link=None; label="跟踪仪支架"
            elif name.startswith("/sts_bracket/"):
                pose=lambda:model.transform(model.attachment.parent_link)
                category="robot"; link="robot:"+model.attachment.parent_link; label="STS 支架"
            else:
                continue
            self.add(name,label+" · "+name.rsplit("/",1)[-1],mesh,pose,category,link)
        floor=trimesh.creation.box(extents=[100,100,.01])
        self.add("ground","地面",floor,lambda:translation([0,0,-.04]))

    def _slot_pose(self,slot):
        handle=self.sim.scene.slots[slot]
        result=translation(handle.position)
        wxyz=np.asarray(handle.wxyz)
        result[:3,:3]=Rotation.from_quat(wxyz[[1,2,3,0]]).as_matrix()
        return result

    def _exclusions(self):
        parent={}
        def find(x):
            parent.setdefault(x,x)
            if parent[x]!=x: parent[x]=find(parent[x])
            return parent[x]
        for a,b in self._fixed:
            parent[find(a)]=find(b)
        neighbours={frozenset((find(a),find(b))) for a,b in self._adjacent}
        excluded=[]
        for a,b in itertools.combinations(self.objects,2):
            if a.category!="robot" and b.category!="robot":
                excluded.append((a.id,b.id))
            elif a.link and b.link and (find(a.link)==find(b.link) or frozenset((find(a.link),find(b.link))) in neighbours):
                excluded.append((a.id,b.id))
        return excluded

    def update(self):
        for obj in self.objects:
            obj.transform=np.asarray(self._poses[obj.id](),dtype=float).copy()
        return self.objects

    def fingerprint(self):
        # Support meshes are regenerated when the tracker height changes.
        scene=self.sim.scene
        spec=scene.workpiece_assembly.spec if scene.workpiece_assembly else None
        return (tuple((k,id(v)) for k,v in scene.physical_meshes.items()),
                tuple((k,id(v)) for k,v in scene.external_meshes.items()),
                repr(spec),repr(self.sim.config.get("attached_target",{}).get("mount_plate")))
