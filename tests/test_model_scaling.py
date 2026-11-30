"""Physical scaling, CAD paths, material preservation, and scene persistence."""
import copy
import io
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import trimesh
from numpy.testing import assert_allclose
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree

from skin_tracker.config import DEFAULT_CONFIG, ROOT, load_config, save_config
from skin_tracker.mesh_scaling import scaling_matrix, validate_scaling
from skin_tracker.path_pose import path_poses
from skin_tracker.scaling_ui import ModelScaling
from skin_tracker.scene import WorkcellScene
from skin_tracker.workpiece import WorkpieceAssembly, prepare_setup, rescale_prepared
from tests.test_geometry_workbench import FakeGui, FakeScene, Handle, workbench


@pytest.fixture
def setup(tmp_path):
    paths = []
    for name, size, center in [("skin",[2.,1.,.1],[0,0,.55]),
                                ("fixture",[2.,1.,.5],[0,0,.25])]:
        mesh = trimesh.creation.box(size)
        mesh.apply_translation(center)
        path = tmp_path/(name+".stl")
        mesh.export(path)
        paths.append(str(path))
    return dict(skin_mesh=paths[0], fixture_meshes=paths[1:], platform_xy_m=[3.,2.],
                platform_size_m=[2.2,1.2], platform_height_m=.5, platform_yaw_deg=30.)


@pytest.mark.parametrize("spec",[{"uniform":0},{"xyz":[1,-1,1]}, {"xyz":[1,1]},
    {"uniform":float("inf")},{"xyz":[1,float("nan"),1]}, {"pivot":"unknown"}, {"uniform":True}])
def test_invalid_scale_rejected(spec):
    with pytest.raises(ValueError):
        validate_scaling(spec)


def test_individual_skin_scaling_is_absolute_and_preserves_fixtures_and_source(setup):
    original = prepare_setup(setup)
    candidate = copy.deepcopy(setup)
    candidate["scaling"] = {"skin":{"uniform":.5,"xyz":[1,2,3],"pivot":"center"}}
    scaled = rescale_prepared(original,candidate)
    assert_allclose(scaled.meshes[0].extents,original.meshes[0].extents*[.5,1.,1.5])
    assert_allclose(scaled.meshes[0].bounds.mean(axis=0),original.meshes[0].bounds.mean(axis=0))
    assert_allclose(scaled.meshes[1].vertices,original.meshes[1].vertices)
    repeated = rescale_prepared(scaled,candidate)
    assert_allclose(repeated.meshes[0].vertices,scaled.meshes[0].vertices)
    restored = rescale_prepared(scaled,setup)
    assert_allclose(restored.meshes[0].vertices,original.meshes[0].vertices)
    assert_allclose(prepare_setup(setup).meshes[0].vertices,original.meshes[0].vertices)


def test_assembly_bottom_pivot_keeps_contact_and_platform_expands_atomically(setup):
    assembly = WorkpieceAssembly(SimpleNamespace(scene=FakeScene()),setup)
    handle = assembly.mesh_handles[0]
    handle.on_click(Mock())
    callback = handle.callback
    before = copy.deepcopy(assembly.spec)
    vertices = handle.vertices.copy()
    candidate = copy.deepcopy(setup)
    candidate["scaling"] = {"assembly":{"uniform":2.,"xyz":[1,1.5,.7],"pivot":"bottom_center"}}
    with pytest.raises(ValueError,match="平台长宽"):
        assembly.set_scaling(candidate)
    assert assembly.spec == before
    assert_allclose(handle.vertices,vertices)
    assembly.set_scaling(candidate,expand_platform=True)
    assert assembly.mesh_handles[0] is handle and handle.callback is callback
    assert_allclose(assembly.prepared.fixture_bounds[0,2],0,atol=1e-7)
    assert_allclose(assembly.spec["platform_size_m"],[4.,3.],atol=1e-7)
    assert_allclose(handle.vertices,assembly.prepared.meshes[0].vertices)
    assert_allclose(assembly.content.position,[0,0,.5])
    assert_allclose(prepare_setup(assembly.spec).bounds,assembly.prepared.bounds)


def test_registered_source_affine_matches_mesh_and_saved_scene(setup,tmp_path):
    setup["skin_registration"]={"xyz_m":[.1,.2,.3],"rpy_deg":[0,0,20]}
    setup["platform_size_m"]=[10.,10.]
    setup["scaling"]={"skin":{"xyz":[1.3,.6,.9]},"assembly":{"uniform":1.2,"pivot":"bottom_center"}}
    prepared=prepare_setup(setup)
    mesh=trimesh.load_scene(setup["skin_mesh"]).to_mesh()
    mesh.apply_transform(prepared.source_to_local[0])
    assert_allclose(mesh.vertices,prepared.meshes[0].vertices,atol=1e-12)
    config=load_config(DEFAULT_CONFIG)
    config["workpiece_setup"]=setup
    config["meshes"]={"carriage":{"path":setup["skin_mesh"],"scale":.001,"scaling":{"xyz":[1,2,3]}}}
    saved=save_config(config,tmp_path/"scaled_scene.json")
    loaded=load_config(saved)
    assert loaded["workpiece_setup"]["scaling"]==setup["scaling"]
    assert loaded["meshes"]["carriage"]["scaling"]=={"xyz":[1,2,3]}
    assert_allclose(prepare_setup(loaded["workpiece_setup"]).bounds,prepared.bounds)


def test_external_nested_materials_visual_and_collision_geometry_match(tmp_path):
    mesh=trimesh.creation.box([100,200,300])
    mesh.visual=trimesh.visual.TextureVisuals(material=trimesh.visual.material.PBRMaterial(
        baseColorFactor=[80,140,200,255],metallicFactor=.2,roughnessFactor=.7))
    asset=trimesh.Scene()
    pose=np.eye(4);pose[:3,3]=[250,300,400]
    asset.add_geometry(mesh,node_name="part",transform=pose)
    pose=pose.copy();pose[0,3]+=180
    asset.add_geometry(mesh.copy(),node_name="second",transform=pose)
    path=tmp_path/"colored.glb";asset.export(path)
    spec={"path":str(path),"scale":.001,"xyz":[2,3,4],"rpy_deg":[20,30,40],
          "scaling":{"uniform":.5,"xyz":[1,2,3],"pivot":"bottom_center"}}
    scene=WorkcellScene.__new__(WorkcellScene)
    captured={}
    def add_glb(name,data,**kwargs):
        captured.update(data=data,**kwargs)
        return Handle()
    scene.server=SimpleNamespace(scene=SimpleNamespace(add_glb=add_glb))
    scene.model=SimpleNamespace(tracker_device=None)
    scene.workpiece_assembly=None
    scene.external={};scene.external_meshes={};scene.placeholder={"carriage":Handle()}
    scene.import_mesh("carriage",spec)
    visible=trimesh.load_scene(io.BytesIO(captured["data"]),file_type="glb")
    for geometry in visible.geometry.values():
        assert_allclose(geometry.visual.material.baseColorFactor,[80,140,200,255])
    expected=asset.copy();expected.apply_transform(scaling_matrix(asset.bounds,spec["scaling"]))
    assert_allclose(visible.bounds,expected.bounds,atol=1e-4)
    display=visible.to_mesh();display.apply_scale(captured["scale"])
    pose=np.eye(4);pose[:3,:3]=Rotation.from_euler("xyz",spec["rpy_deg"],degrees=True).as_matrix()
    pose[:3,3]=spec["xyz"];display.apply_transform(pose)
    physical=scene.external_meshes["carriage"]
    # GLB export may reorder scene instances; compare the actual surfaces.
    assert_allclose(cKDTree(physical.vertices).query(display.vertices)[0],0,atol=1e-6)
    assert_allclose(cKDTree(display.vertices).query(physical.vertices)[0],0,atol=1e-6)
    assert_allclose(cKDTree(physical.triangles_center).query(display.triangles_center)[0],0,atol=1e-6)


@pytest.mark.parametrize("mode",["position","normal","pose"])
def test_anisotropic_path_points_surface_normals_and_orthonormal_frames(mode):
    rotation=Rotation.from_euler("xyz",[25,30,15],degrees=True).as_matrix()
    points=np.array([[0,0,0],rotation[:,0]])
    path={"points_m":points,"definition":mode,"normals_m":[rotation[:,2]]*2,"rotations":[rotation]*2}
    affine=np.eye(4);affine[:3,:3]=Rotation.from_euler("z",.7).as_matrix()@np.diag([2.,.5,3.])
    affine[:3,3]=[2.,3.,4.]
    world,frames=path_poses(path,affine)
    assert_allclose(world,points@affine[:3,:3].T+affine[:3,3])
    assert_allclose(np.swapaxes(frames,1,2)@frames,np.tile(np.eye(3),(2,1,1)),atol=1e-12)
    assert_allclose(np.linalg.det(frames),1.,atol=1e-12)
    if mode!="position":
        tangent=world[1]-world[0]
        assert abs(frames[0,:,2]@tangent)<1e-12
        normal=np.linalg.solve(affine[:3,:3].T,rotation[:,2]);normal/=np.linalg.norm(normal)
        assert_allclose(frames[0,:,2],normal)
        if mode=="pose":assert_allclose(frames[0,:,0],tangent/np.linalg.norm(tangent))


def test_scaled_cad_preview_sampling_and_export_match_world(tmp_path):
    affine=scaling_matrix([[-1,-1,0],[1,1,1]],{"xyz":[2,.5,3]})
    target={"source_to_local":affine,"world_transform":np.eye(4),"handle":Handle(),
            "mesh_path":str(ROOT/"assets/skin_fixture_configured/meshes/skin.stl")}
    target["world_transform"][:3,3]=[2.,3.,.5]
    config={"tool_link":"tool_assembly","geometry_assets":{"skin":str(ROOT/"assets/skin_fixture_configured/skin_topology.json")}}
    wb=workbench(config,targets={"skin":target})
    wb.spacing_mm.value=5.
    wb.dispatch("path_build",None)
    wb.update()
    source=np.asarray(wb.state["paths"][0]["points_m"])
    displayed=source@affine[:3,:3].T+affine[:3,3]
    assert np.max(np.linalg.norm(np.diff(displayed,axis=0),axis=1))<=.005+1e-9
    assert_allclose(wb.path_line.points[:,0],displayed[:-1],atol=1e-7)
    assert_allclose(wb.path_marker.position,displayed[0])
    wb.export_path.value=str(tmp_path/"path.json");wb.export()
    import json
    saved=json.loads((tmp_path/"path.json").read_text(encoding="utf-8"))
    assert_allclose(saved["world_points_m"],displayed+[2.,3.,.5])


def test_ui_apply_reset_invalidates_motion_detection_and_persists(setup):
    assembly=WorkpieceAssembly(SimpleNamespace(scene=FakeScene()),setup)
    gui=FakeGui()
    sim=SimpleNamespace(server=SimpleNamespace(gui=gui),config={"workpiece_setup":setup,"meshes":{}},
        scene=SimpleNamespace(workpiece_assembly=assembly,external_meshes={}),platform_size_ui=Handle(),
        geometry=Mock(),execution=Mock(),tcp_drag=Mock(),detection=Mock(),stop=Mock(),persist_settings=Mock())
    sim.watch=lambda h,a:h
    sim.button=lambda label,action:gui.add_button(label)
    ui=ModelScaling(sim)
    ui.target.value="蒙皮";ui.dispatch("scale:target")
    original=assembly.prepared.meshes[0].extents.copy()
    ui.xyz.value=(2.,.5,1.);ui.dispatch("scale:apply")
    assert_allclose(assembly.prepared.meshes[0].extents,original*[2,.5,1])
    sim.execution.invalidate.assert_called_once()
    sim.detection.invalidate.assert_called_once()
    sim.persist_settings.assert_called_once()
    ui.dispatch("scale:reset")
    assert_allclose(assembly.prepared.meshes[0].extents,original)
