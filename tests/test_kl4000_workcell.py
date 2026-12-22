"""Imported rail geometry, mounting plane and robot frames must agree in FK."""
import copy
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
from numpy.testing import assert_allclose
import pytest
import trimesh
from yourdfpy import URDF
from skin_tracker.config import ROOT, load_config
from skin_tracker.model import WorkcellModel
from skin_tracker.scene import WorkcellScene
from skin_tracker.scene_geometry import SceneGeometry


@pytest.fixture(scope="module")
def cell():
    config = load_config(ROOT / "configs/kl4000_scene.json")
    config.pop("rail_installation", None)  # Frozen imported CAD installation.
    return WorkcellModel(config)


def test_native_rail_limits_and_exported_geometry_follow_the_same_motion(cell):
    imported = URDF.load(str(ROOT / "assets/kl4000_configured/mechanism.urdf"))
    assert cell.joint_limits("rail_joint") == (-1., 4.)
    assert imported.joint_map['group_joint_g002'].limit.lower == -1.
    fixed = cell.transform("rail_base").copy()
    for q in [-1., 0., .9, 1.7, 2.5, 3.3, 4.]:
        cell.update(q, cell.reference_zero_deg())
        imported.update_cfg({"group_joint_g002": q})
        assert_allclose(cell.transform("rail_base"), fixed)
        assert_allclose(cell.transform("rail_slide"), fixed @ imported.get_transform("g002"), atol=1e-12)
        mount = cell.transform("carriage")
        assert_allclose(mount, fixed @ imported.get_transform("robot_mount"), atol=1e-12)
        assert_allclose(mount[:3, 3], [q, 0, .65400034], atol=1e-7)
        assert_allclose(mount[:3, :3], np.eye(3), atol=1e-12)
    for invalid in [-1.001, 4.001]:
        with pytest.raises(ValueError):
            cell.update(invalid, cell.reference_zero_deg())


def test_base_bottom_sits_on_plate_and_installation_angle_does_not_rotate_slide(cell):
    cell.update(1.7, cell.reference_zero_deg())
    slide = cell.transform("rail_slide").copy()
    original = cell.base_rpy_deg.copy()
    try:
        for yaw in [0, 30, 90, -90, 180]:
            cell.set_base_orientation([0, 0, yaw])
            assert_allclose(cell.transform("rail_slide"), slide)
            base = trimesh.load_mesh(ROOT / 'assets/kr300_r2700_2/meshes/KR300_1.stl')
            # Every lowest base vertex must touch the carriage top plane.
            pts = base.vertices[abs(base.vertices[:, 2] - base.bounds[0, 2]) < 1e-9]
            world = pts @ cell.transform('robot_base')[:3, :3].T + cell.transform('robot_base')[:3, 3]
            assert_allclose(world[:, 2], cell.transform('carriage')[2, 3], atol=1e-10)
    finally:
        cell.set_base_orientation(original)


def test_robot_tcp_and_sts_are_unchanged_relative_to_robot_base(cell):
    old_config = copy.deepcopy(cell.config)
    old_config['robot_urdf'] = str(ROOT / 'assets/kr300_r2700_2/workcell.urdf')
    old_config['rail_limits_m'] = [0, 4.2]
    old = WorkcellModel(old_config)
    for q in [cell.reference_zero_deg(), np.array([-40., -65., 100., 20., -30., 5.])]:
        for m in [old, cell]:
            m.update(1.7, q)
        old_base = np.linalg.inv(old.transform('robot_base'))
        new_base = np.linalg.inv(cell.transform('robot_base'))
        for link in ['flange', 'tool_assembly', 'arm_link_6']:
            assert_allclose(old_base @ old.transform(link), new_base @ cell.transform(link), atol=1e-12)
        assert_allclose(old_base @ old.tcp_transform, new_base @ cell.tcp_transform, atol=1e-12)
        assert_allclose(old_base @ old.attachment.world_transform(old.transform('flange'), 'g001'),
                        new_base @ cell.attachment.world_transform(cell.transform('flange'), 'g001'), atol=1e-12)


def test_real_rail_is_an_obstacle_without_old_placeholder_or_floor_false_positive(cell):
    config = copy.deepcopy(cell.config)
    for key in ['attached_target', 'tracker_mechanism', 'workpiece_setup']:
        config.pop(key, None)
    model = WorkcellModel(config)
    scene = WorkcellScene.__new__(WorkcellScene)
    scene.config = config
    scene.model = model
    scene.workpiece_assembly = None
    scene.physical_meshes = {}
    scene.external_meshes = {}
    scene.server = NS(scene=NS(add_label=lambda *a, **kw: None, add_frame=lambda *a, **kw: NS()))
    names = []
    scene._box = lambda name, *a, **kw: names.append(name)
    scene._rail()
    assert all(name.startswith('/stations/') for name in names)
    with pytest.raises(ValueError):
        scene._check_tracker_slot('rail_fixed')
    inventory = SceneGeometry(NS(config=config, model=model, scene=scene))
    objects = {obj.id: obj for obj in inventory.objects}
    assert objects['robot:rail_base'].category == 'environment'
    assert objects['robot:rail_slide'].category == 'robot'
    excluded = {frozenset(pair) for pair in inventory.exclude_pairs}
    assert frozenset(['robot:rail_base', 'ground']) in excluded
    assert frozenset(['robot:rail_base', 'robot:rail_slide']) in excluded
    assert frozenset(['robot:rail_slide', 'robot:robot_base']) in excluded
    assert frozenset(['robot:rail_base', 'robot:tool_assembly']) not in excluded
    fixed = objects['robot:rail_base'].transform.copy()
    slide = objects['robot:rail_slide'].transform.copy()
    model.update(config['initial_rail_m']+.1, config['initial_arm_deg'])
    inventory.update()
    assert_allclose(objects['robot:rail_base'].transform, fixed)
    assert_allclose(objects['robot:rail_slide'].transform[:3, 3]-slide[:3, 3], [.1, 0, 0], atol=1e-12)
