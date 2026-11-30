"""Workbench integration without a Viser server or a network connection."""
import copy
import json
from contextlib import nullcontext
from queue import SimpleQueue
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.spatial.transform import Rotation

from skin_tracker.app import Simulator
from skin_tracker.config import DEFAULT_CONFIG, KR300_CONFIG, ROOT, load_config
from skin_tracker.geometry_state import validate_geometry_config
from skin_tracker.geometry_ui import GeometryWorkbench
from skin_tracker.model import WorkcellModel
from skin_tracker.tool_geometry import tcp_transform, validate_tcp


class Handle:
    def __init__(self, label="", value=None, **kwargs):
        self.label, self.value, self.content = label, value, label
        self.__dict__.update(kwargs)

    def on_click(self, callback):
        self.callback = callback

    def remove(self):
        self.removed = True


class FakeGui:
    def __init__(self):
        self.labels = []

    def add_folder(self, *args, **kwargs):
        self.labels.append(args[0])
        return nullcontext()

    def __getattr__(self, name):
        def add(label, *args, **kwargs):
            self.labels.append(label)
            value = kwargs.get("initial_value", args[3] if name == "add_slider" else args[0] if args else None)
            if name == "add_dropdown" and "initial_value" not in kwargs:
                value = args[0][0]
            return Handle(label, value, **{k:v for k,v in kwargs.items() if k != "initial_value"})
        return add


class FakeScene:
    def __getattr__(self, name):
        if not name.startswith("add_"):
            raise AttributeError(name)
        return lambda *args, **kwargs: Handle(**kwargs)


class ToolModel:
    def __init__(self, transform):
        self.parent_transform = transform.copy()
        self.tcp_spec = None
        self.tcp_reference_link = "flange"
        self.fixed_links = {"flange":np.eye(4), "tool_assembly":np.eye(4)}

    def transform(self, link):
        return self.parent_transform @ self.fixed_links[link]

    def set_tcp(self, spec):
        self.tcp_spec = None if spec is None else validate_tcp(spec)
        return copy.deepcopy(self.tcp_spec)

    @property
    def tcp_transform(self):
        return None if self.tcp_spec is None else self.transform(self.tcp_spec["parent_link"]) @ tcp_transform(self.tcp_spec)


def pose(xyz, rpy):
    result = np.eye(4)
    result[:3, :3] = Rotation.from_euler("xyz", rpy).as_matrix()
    result[:3, 3] = xyz
    return result


def workbench(config=None, targets=None, parent=None, model=None):
    parent = np.eye(4) if parent is None else parent
    config = {"tool_link":"tool_assembly", "attached_target":{"parent_link":"flange"}} if config is None else config
    gui = FakeGui()
    targets = {} if targets is None else targets
    model = ToolModel(parent) if model is None else model
    model.set_tcp(config.get("tool_tcp"))
    sim = SimpleNamespace(config=copy.deepcopy(config), model=model, events=SimpleQueue(), actions=[],
        server=SimpleNamespace(gui=gui, scene=FakeScene()),
        scene=SimpleNamespace(geometry_targets=lambda:targets, set_tool_visible=Mock()),
        skin_ui=Handle(value=True), feedback=Handle(), stop=Mock())
    def button(label, action, **kwargs):
        sim.actions.append(action)
        return gui.add_button(label, **kwargs)
    def watch(handle, action):
        sim.actions.append(action)
        return handle
    sim.button, sim.watch = button, watch
    return GeometryWorkbench(sim)


def test_legacy_scene_accepts_absent_and_null_optional_workbench():
    for config in ({"tool_link":"tcp"}, {"tool_link":"tcp", "geometry_workbench":None},
                   {"tool_link":"tcp", "attached_target":None, "tool_tcp":None}):
        wb = workbench(config)
        assert wb.parent == "flange"
        assert wb.state["features"] == wb.state["paths"] == []


def test_manual_tcp_ignores_archived_features_and_missing_legacy_tool_topology():
    config = load_config(DEFAULT_CONFIG)
    config["geometry_assets"] = {"tool":str(ROOT/"assets/no_longer_needed_tool_topology.json")}
    archived = [{"id":"old_1","name":"历史特征", "kind":"point", "point_m":[.1,.2,.3]}]
    config["geometry_workbench"] = {"parent_link":"obsolete_reference", "features":archived, "paths":[]}
    validate_geometry_config(config, WorkcellModel(config))
    wb = workbench(config)
    assert wb.parent == "flange"
    assert wb.state["features"] == archived
    assert not hasattr(wb,"feature_root")
    assert not {"geo:pick_tool","geo:frame_build","geo:feature_select", "geo:circle_points"}.intersection(wb.sim.actions)
    assert "geo:tcp_apply" in wb.sim.actions and "geo:tcp_clear" in wb.sim.actions


def test_manual_tcp_uses_mm_and_preserves_user_euler_values_exactly():
    wb = workbench()
    wb.tcp_xyz.value = (123.456,-25.,500.)
    wb.tcp_rpy.value = (180.,95.,-270.)
    wb.dispatch("tcp_apply",None)
    spec = wb.sim.model.tcp_spec
    assert spec["parent_link"] == "flange"
    assert_allclose(spec["xyz_m"],[.123456,-.025,.5],atol=1e-15)
    assert spec["rpy_deg"] == [180.,95.,-270.]
    assert_allclose(wb.tcp_xyz.value,[123.456,-25.,500.])
    assert tuple(wb.tcp_rpy.value) == (180.,95.,-270.)
    wb.sim.model.parent_transform = pose([2.,3.,4.],[.5,-.7,.9])
    wb.sync_tcp()
    assert tuple(wb.tcp_rpy.value) == (180.,95.,-270.)
    assert spec == wb.sim.config["tool_tcp"]


def test_legacy_fixed_parent_tcp_converts_to_flange_without_changing_world_pose():
    model = ToolModel(pose([1.,-.3,2.],[.4,-.1,.8]))
    model.fixed_links["tool_assembly"] = pose([.12,-.05,.3],[.2,.3,-.4])
    old_spec = {"parent_link":"tool_assembly","xyz_m":[.04,.02,-.3],"rpy_deg":[15.,-30.,40.]}
    expected = model.transform("tool_assembly") @ tcp_transform(old_spec)
    wb = workbench(config={"tool_link":"tool_assembly","tool_tcp":old_spec},model=model)
    assert wb.parent == "flange"
    displayed = {"parent_link":"flange","xyz_m":(np.asarray(wb.tcp_xyz.value)/1000).tolist(),
                 "rpy_deg":list(wb.tcp_rpy.value)}
    assert_allclose(model.transform("flange") @ tcp_transform(displayed),expected,atol=1e-13)
    wb.dispatch("tcp_apply",None)
    assert model.tcp_spec["parent_link"] == "flange"
    assert_allclose(model.tcp_transform,expected,atol=1e-13)


def test_invalid_manual_tcp_is_atomic_and_clear_removes_definition():
    wb = workbench()
    wb.apply_tcp([.1,.2,.3],[10,20,30])
    old_tcp, old_config = copy.deepcopy(wb.sim.model.tcp_spec), copy.deepcopy(wb.sim.config)
    wb.tcp_xyz.value = (float("nan"),0,0)
    with pytest.raises(ValueError):
        wb.dispatch("tcp_apply",None)
    assert wb.sim.model.tcp_spec == old_tcp
    assert wb.sim.config == old_config
    wb.dispatch("tcp_clear",None)
    assert wb.sim.model.tcp_spec is None
    assert wb.sim.config.get("tool_tcp") is None


def test_tool_visibility_only_changes_display_and_is_persisted():
    wb = workbench()
    wb.apply_tcp([.264,0,-.384],[180,0,0])
    old_tcp, old_world = copy.deepcopy(wb.sim.model.tcp_spec), wb.sim.model.tcp_transform.copy()
    for visible in (False,True):
        wb.dispatch("tool_visible",visible)
        assert wb.sim.config["tool_visible"] is visible
        wb.sim.scene.set_tool_visible.assert_called_with(visible)
        assert wb.sim.model.tcp_spec == old_tcp
        assert_allclose(wb.sim.model.tcp_transform,old_world)
    before = copy.deepcopy(wb.sim.config)
    with pytest.raises(ValueError):
        wb.dispatch("tool_visible","false")
    assert wb.sim.config == before


def test_skin_boundary_capture_and_path_still_work_without_tool_features():
    source_to_local = pose([0,0,.1300885714285782],[0,0,np.pi/2])
    world = pose([3.3,2.3,.5],[0,0,.2])
    target = {"world_transform":world.copy(), "source_to_local":source_to_local,
              "mesh_path":str(ROOT/"assets/skin_fixture_configured/meshes/skin.stl"), "handle":Handle()}
    config = {"tool_link":"tool_assembly", "geometry_assets":{
        "skin":str(ROOT/"assets/skin_fixture_configured/skin_topology.json")}}
    wb = workbench(config,targets={"skin":target})
    assert "边界捕捉距离 / mm" in wb.sim.server.gui.labels
    assert "geo:pick_skin" in wb.sim.actions
    assert "geo:pick_tool" not in wb.sim.actions
    assert wb.snap_mm.value == 5.
    wb.dispatch("pick_skin",None)
    raw_origin = np.array([0,0,.3])
    transform = world@source_to_local
    event = SimpleNamespace(client_id=1, ray_origin=transform[:3,:3]@raw_origin+transform[:3,3],
                            ray_direction=-transform[:3,2])
    target["handle"].callback(event)
    action, payload = wb.sim.events.get_nowait()
    # A queued click remains meaningful even if the platform pose changes.
    target["world_transform"] = pose([4.,1.8,.73],[0,0,-.4])
    wb.update()
    wb.dispatch(action,payload)
    assert wb.boundary["id"] == "f0002"
    wb.spacing_mm.value = 5.
    wb.dispatch("path_build",None)
    route = wb.state["paths"][0]
    points = np.asarray(route["points_m"])
    assert route["coordinate_frame"] == "source_cad" and route["closed"]
    assert_allclose(points[0],points[-1],atol=1e-12)
    assert np.max(np.linalg.norm(np.diff(points,axis=0),axis=1)) <= .005+1e-10
    assert np.max(np.abs(points[:,0])) <= .271
    assert np.max(np.abs(points[:,1])) <= .751
    before = copy.deepcopy(route)
    target["world_transform"] = pose([2.,3.,.9],[0,0,.8])
    wb.update()
    assert wb.state["paths"][0] == before
    # Only the rigid world pose belongs on the Viser frame. Registration and
    # shape scaling are baked into the line/marker vertices below that frame.
    assert_allclose(wb.skin_root.position,target["world_transform"][:3,3])
    assert_allclose(wb.path_marker.position,source_to_local[:3,:3]@points[0]+source_to_local[:3,3])
    with pytest.raises(ValueError):
        wb.set_pick("tool")


def geometry_scene():
    wb = workbench()
    wb.apply_tcp([.264,0,-.384],[180.,95.,-270.])
    config = load_config(DEFAULT_CONFIG)
    assets = load_config(KR300_CONFIG)
    config["workpiece_setup"] = assets["workpiece_setup"]
    config["workpiece_setup"].update(platform_height_m=.67, platform_yaw_deg=37.)
    topology_path = ROOT/"assets/skin_fixture_configured/skin_topology.json"
    topology = json.loads(topology_path.read_text(encoding="utf-8"))
    face = next(face for face in topology["faces"] if face["id"] == "f0002")
    config["geometry_assets"] = {"skin":str(topology_path)}
    wb.state["paths"].append({"id":"path_1","name":"蒙皮外轮廓",
        "target":"skin","coordinate_frame":"source_cad",
        "points_m":face["outer_wire"]["points_m"],"closed":True,"spacing_m":.005,
        "mesh_sha256":topology["source"]["mesh_sha256"],"source_boundary":face["id"]})
    wb.persist()
    config["geometry_workbench"] = copy.deepcopy(wb.state)
    config["tool_tcp"] = copy.deepcopy(wb.sim.model.tcp_spec)
    config["tool_visible"] = False
    return config


def test_actual_scene_save_and_reload_preserve_manual_tcp_visibility_and_cad_path(tmp_path):
    config = geometry_scene()
    config["tool_visible"] = True
    model = WorkcellModel(config)
    validate_geometry_config(config,model)
    before = copy.deepcopy(config)
    # Saving uses the active model/scene even when an old configuration copy
    # has not yet been refreshed by a UI callback.
    model.set_tcp({"parent_link":"flange","xyz_m":[.12,-.03,.4],"rpy_deg":[-180.,100.,360.]})
    sim = Simulator.__new__(Simulator)
    sim.config, sim.model = config, model
    sim.rail, sim.arm = config["initial_rail_m"], np.array(config["initial_arm_deg"])
    sim.tracker = np.array(config["tracker_position_m"])
    sim.yaw = sim.pitch = 0.
    sim.auto = True
    sim.scene = SimpleNamespace(appearance_views={},tool_visible=False)
    sim.scene_path = Handle(value=str(tmp_path/"new_folder"/"saved.json"))
    sim.feedback = Handle()
    sim.dispatch("save",None)
    restored = load_config(sim.scene_path.value)
    restored_model = WorkcellModel(restored)
    validate_geometry_config(restored,restored_model)
    assert restored["geometry_workbench"] == before["geometry_workbench"]
    assert restored["tool_tcp"] == model.tcp_spec
    assert restored["tool_visible"] is False
    assert_allclose(restored_model.tcp_transform,model.tcp_transform,atol=1e-13)
    assert config == before
    invalid = tmp_path/"existing.txt"
    invalid.write_text("keep this content",encoding="utf-8")
    sim.scene_path.value = str(invalid)
    with pytest.raises(ValueError):
        sim.dispatch("save",None)
    assert invalid.read_text(encoding="utf-8") == "keep this content"
    assert config == before


def test_mismatched_saved_path_fingerprint_keeps_running_scene_intact(tmp_path):
    config = geometry_scene()
    config["geometry_workbench"]["paths"][0]["mesh_sha256"] = "0"*64
    source = tmp_path/"wrong_path_asset.json"
    source.write_text(json.dumps(config),encoding="utf-8")
    sim = Simulator.__new__(Simulator)
    sim.scene_path = Handle(value=str(source))
    sim.server, sim.stop, sim.build = MagicMock(), Mock(), Mock()
    sim.feedback = Handle()
    with pytest.raises(ValueError, match="不匹配"):
        sim.dispatch("load",None)
    sim.stop.assert_not_called()
    sim.build.assert_not_called()
    sim.server.scene.reset.assert_not_called()
    sim.server.gui.reset.assert_not_called()
