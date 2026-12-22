"""Persistence and import regressions without starting a Viser server."""

import copy
import io
import json
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock
import xml.etree.ElementTree as ET

import numpy as np
import trimesh
from trimesh.visual.material import PBRMaterial
from trimesh.visual.texture import TextureVisuals

from skin_tracker.app import Simulator
from skin_tracker.config import DEFAULT_CONFIG, load_config, save_config
from skin_tracker.model import WorkcellModel
from skin_tracker.scene import load_asset


class ScenePersistenceTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="skin_tracker_config_")
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.source_directory = self.directory / "source"
        self.asset_directory = self.source_directory / "assets"
        self.asset_directory.mkdir(parents=True)
        self.config = load_config(DEFAULT_CONFIG)
        shutil.copyfile(self.config["robot_urdf"], self.asset_directory / "cell.urdf")
        self.config["robot_urdf"] = "assets/cell.urdf"
        self.config["meshes"] = {}

    def write_config(self, data, name="scene.json"):
        path = self.source_directory / name
        path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        return path

    def test_save_round_trip_keeps_pose_and_assets_in_another_directory(self):
        asset_path = self.asset_directory / "tracker.glb"
        trimesh.creation.box(extents=[0.12, 0.20, 0.30]).export(asset_path)
        self.config.update(
            title="已调整的工作站",
            initial_rail_m=2.5,
            initial_arm_deg=[90, -20, 5, 0, 20, 0],
            initial_target_deg=[397.5, -18.25],
            tracker_position_m=[1.2, -1.8, 1.73],
            auto_aim=False,
            meshes={
                "tracker_body": {
                    "path": "assets/tracker.glb",
                    "scale": 0.001,
                    "xyz": [0.02, -0.05, 0.11],
                    "rpy_deg": [15, -30, 90],
                }
            },
        )
        loaded = load_config(self.write_config(self.config))
        before_save = copy.deepcopy(loaded)
        original_model = WorkcellModel(loaded)

        destination = self.directory / "elsewhere" / "nested" / "saved.json"
        self.assertEqual(save_config(loaded, destination), destination.resolve())
        self.assertEqual(loaded, before_save, "Saving must not mutate the active scene")
        saved_json = json.loads(destination.read_text(encoding="utf-8"))
        self.assertTrue(Path(saved_json["robot_urdf"]).is_absolute())
        self.assertTrue(Path(saved_json["meshes"]["tracker_body"]["path"]).is_absolute())

        restored = load_config(destination)
        self.assertEqual(restored, loaded)
        restored_model = WorkcellModel(restored)
        np.testing.assert_allclose(restored_model.urdf.cfg, original_model.urdf.cfg)
        np.testing.assert_allclose(
            restored_model.transform(restored_model.optical_link),
            original_model.transform(original_model.optical_link),
        )
        np.testing.assert_allclose(
            restored_model.transform(restored["tool_link"]),
            original_model.transform(loaded["tool_link"]),
        )

    def test_transfer_clearance_is_validated_before_scene_rebuild(self):
        for value in (-1, True, "20", float("inf")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                load_config(self.write_config({**self.config, "transfer_workpiece_clearance_mm": value}))
        saved = self.write_config({**self.config, "transfer_workpiece_clearance_mm": 12.5})
        self.assertEqual(load_config(saved)["transfer_workpiece_clearance_mm"], 12.5)

    def test_bad_initial_target_angles_are_rejected_during_config_load(self):
        cases = (
            [0],
            [0, 0, 0],
            [float("nan"), 0],
            [0, float("inf")],
            [0, 180],
            [0, -90.1],
            ["not an angle", 0],
        )
        for angles in cases:
            with self.subTest(angles=angles):
                config = copy.deepcopy(self.config)
                config["initial_target_deg"] = angles
                with self.assertRaises(ValueError):
                    load_config(self.write_config(config))

    def test_initial_target_respects_scene_limits_and_boolean_mode(self):
        config = copy.deepcopy(self.config)
        config["target_pitch_limits_deg"] = [-30, 45]
        config["initial_target_deg"] = [0, 60]
        with self.assertRaisesRegex(ValueError, "初始靶标俯仰"):
            load_config(self.write_config(config))
        config["initial_target_deg"] = [0, 30]
        config["auto_aim"] = "false"
        with self.assertRaisesRegex(ValueError, "auto_aim"):
            load_config(self.write_config(config))

    def test_rejected_scene_preflight_leaves_existing_scene_and_gui_intact(self):
        """Exercise the actual Load action before its destructive reset boundary."""
        active_model = WorkcellModel(load_config(DEFAULT_CONFIG))
        original_joints = active_model.urdf.cfg.copy()
        original_optical_pose = active_model.transform(active_model.optical_link)

        limited_yaw_path = self.asset_directory / "limited_yaw.urdf"
        tree = ET.parse(self.asset_directory / "cell.urdf")
        yaw = tree.getroot().find("joint[@name='target_yaw']")
        yaw.set("type", "revolute")
        yaw.find("limit").attrib.update(lower="-1.0", upper="1.0")
        tree.write(limited_yaw_path, encoding="utf-8", xml_declaration=True)
        limited_yaw = copy.deepcopy(self.config)
        limited_yaw["robot_urdf"] = "assets/limited_yaw.urdf"
        limited_yaw["initial_target_deg"] = [90, 0]

        wrong_axis_path = self.asset_directory / "wrong_axis.urdf"
        tree = ET.parse(self.asset_directory / "cell.urdf")
        tree.getroot().find("joint[@name='target_pitch']/axis").set("xyz", "0 1 0")
        tree.write(wrong_axis_path, encoding="utf-8", xml_declaration=True)
        wrong_axis = copy.deepcopy(self.config)
        wrong_axis["robot_urdf"] = "assets/wrong_axis.urdf"

        bad_pitch = copy.deepcopy(self.config)
        bad_pitch["initial_target_deg"] = [0, 180]
        for name, candidate, message in (
            ("scene_pitch_limit", bad_pitch, "初始靶标俯仰"),
            ("physical_yaw_limit", limited_yaw, "target_yaw.*URDF"),
            ("target_axis_contract", wrong_axis, "axis.*-Y"),
        ):
            with self.subTest(case=name):
                # Bypass __init__: no listening socket, browser, or real server.
                simulator = Simulator.__new__(Simulator)
                simulator.server = Mock()
                simulator.scene_path = SimpleNamespace(value=str(self.write_config(candidate)))
                simulator.model = active_model
                simulator.stop = Mock()
                simulator.build = Mock()
                with self.assertRaisesRegex(ValueError, message):
                    simulator.dispatch("load", None)
                simulator.server.scene.reset.assert_not_called()
                simulator.server.gui.reset.assert_not_called()
                simulator.stop.assert_not_called()
                simulator.build.assert_not_called()
                self.assertIs(simulator.model, active_model)
                np.testing.assert_array_equal(active_model.urdf.cfg, original_joints)
                np.testing.assert_array_equal(
                    active_model.transform(active_model.optical_link), original_optical_pose
                )


class ExternalAssetTests(unittest.TestCase):
    def test_glb_import_preserves_nested_transforms_bounds_and_materials(self):
        body = trimesh.creation.box(extents=[0.2, 0.4, 0.6])
        body.visual = TextureVisuals(material=PBRMaterial(
            name="orange_metal", baseColorFactor=[230, 80, 30, 255],
            metallicFactor=0.7, roughnessFactor=0.25,
        ))
        insert = trimesh.creation.box(extents=[0.12, 0.18, 0.14])
        insert.visual = TextureVisuals(material=PBRMaterial(
            name="blue_insert", baseColorFactor=[20, 100, 220, 255],
            metallicFactor=0.1, roughnessFactor=0.8,
        ))
        parent_transform = trimesh.transformations.rotation_matrix(np.pi / 3, [0, 0, 1])
        parent_transform[:3, 3] = [2, -0.5, 1.2]
        child_transform = trimesh.transformations.translation_matrix([0.5, 0.4, 0.7])
        original = trimesh.Scene()
        original.add_geometry(body, geom_name="body_geometry", node_name="body",
                              transform=parent_transform)
        original.add_geometry(insert, geom_name="insert_geometry", node_name="insert",
                              parent_node_name="body", transform=child_transform)

        with tempfile.TemporaryDirectory(prefix="skin_tracker_asset_") as directory:
            source = Path(directory) / "nested.glb"
            original.export(source)
            payload = load_asset({
                "path": str(source), "scale": 0.001,
                "xyz": [10, 20, 30], "rpy_deg": [10, 20, 30],
            })
            restored = trimesh.load_scene(io.BytesIO(payload), file_type="glb")

        # Per-slot transforms belong to the renderer; the asset's own hierarchy
        # and dimensions must survive conversion without applying them twice.
        np.testing.assert_allclose(restored.bounds, original.bounds, atol=1e-6)
        for node in ("body", "insert"):
            with self.subTest(node=node):
                expected_transform, expected_geometry = original.graph.get(node)
                actual_transform, actual_geometry = restored.graph.get(node)
                np.testing.assert_allclose(actual_transform, expected_transform, atol=1e-6)
                expected = original.geometry[expected_geometry].visual.material
                actual = restored.geometry[actual_geometry].visual.material
                np.testing.assert_array_equal(actual.baseColorFactor, expected.baseColorFactor)
                self.assertAlmostEqual(actual.metallicFactor, expected.metallicFactor)
                self.assertAlmostEqual(actual.roughnessFactor, expected.roughnessFactor)


if __name__ == "__main__":
    unittest.main()
