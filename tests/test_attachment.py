"""The exported attachment remains an ordinary, independent URDF mechanism."""
from __future__ import annotations

import copy
from pathlib import Path
import tempfile
import unittest
import xml.etree.ElementTree as ET

import numpy as np
from numpy.testing import assert_allclose
from scipy.spatial.transform import Rotation

from skin_tracker.attachment import AttachedMechanism


FIXTURE = Path(__file__).resolve().parents[1] / "assets" / "sts_configured" / "mechanism.urdf"
NAMES = ["group_joint_g002", "group_joint_g003"]


def pose(xyz=(0, 0, 0), rpy=(0, 0, 0)):
    result = np.eye(4)
    result[:3, :3] = Rotation.from_euler("xyz", rpy).as_matrix()
    result[:3, 3] = xyz
    return result


def independent_fk(source, commands):
    """Evaluate the XML directly, independently of yourdfpy's scene graph."""
    root = ET.parse(source).getroot()
    children = {joint.find("child").get("link") for joint in root.findall("joint")}
    root_name = next(link.get("name") for link in root.findall("link") if link.get("name") not in children)
    transforms = {root_name: np.eye(4)}
    pending = list(root.findall("joint"))
    while pending:
        for joint in pending[:]:
            parent, child = joint.find("parent").get("link"), joint.find("child").get("link")
            if parent not in transforms:
                continue
            origin = joint.find("origin")
            xyz = [float(v) for v in origin.get("xyz", "0 0 0").split()] if origin is not None else [0, 0, 0]
            rpy = [float(v) for v in origin.get("rpy", "0 0 0").split()] if origin is not None else [0, 0, 0]
            motion = np.eye(4)
            if joint.get("type") != "fixed":
                axis_element = joint.find("axis")
                axis = np.array([float(v) for v in axis_element.get("xyz").split()])
                motion[:3, :3] = Rotation.from_rotvec(axis / np.linalg.norm(axis) * commands[joint.get("name")]).as_matrix()
            transforms[child] = transforms[parent] @ pose(xyz, rpy) @ motion
            pending.remove(joint)
    return transforms


SKEW_URDF = """<robot name="skew_attachment">
  <link name="base"/><link name="turntable"/><link name="head"/><link name="marker"/>
  <joint name="first" type="continuous">
    <parent link="base"/><child link="turntable"/>
    <origin xyz="0.12 -0.04 0.03" rpy="0.2 -0.1 0.3"/>
    <axis xyz="0 0 1"/>
  </joint>
  <joint name="second" type="revolute">
    <parent link="turntable"/><child link="head"/>
    <origin xyz="0.031 0.042 -0.015" rpy="-0.2 0.3 0.1"/>
    <axis xyz="0.6 0.8 0"/>
    <limit lower="-0.3" upper="0.7" effort="0" velocity="0"/>
  </joint>
  <joint name="marker_fixed" type="fixed">
    <parent link="base"/><child link="marker"/><origin xyz="0.1 0.2 0.3"/>
  </joint>
</robot>"""


class AttachmentTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.source = Path(self.temp.name) / "skew.urdf"
        self.source.write_text(SKEW_URDF, encoding="utf-8")

    def spec(self, *, real=False, **overrides):
        result = {"urdf": str(FIXTURE if real else self.source),
                  "parent_link": "flange", "joint_names": NAMES if real else ["first", "second"],
                  "mount_xyz_m": [0.05, -0.02, 0.13], "mount_rpy_deg": [10, 20, -30],
                  "initial_joint_deg": [0, 0]}
        result.update(overrides)
        return result

    def test_real_export_preserves_axes_origins_meshes_and_fk(self):
        mechanism = AttachedMechanism(self.spec(real=True))
        root = ET.parse(FIXTURE).getroot()
        for joint in root.findall("joint"):
            actual = mechanism.urdf.joint_map[joint.get("name")]
            origin = joint.find("origin")
            assert_allclose(actual.origin[:3, 3], [float(x) for x in origin.get("xyz").split()], atol=1e-14)
            if joint.get("type") != "fixed":
                assert_allclose(actual.axis, [float(x) for x in joint.find("axis").get("xyz").split()], atol=1e-14)
        self.assertEqual(mechanism.urdf.base_link, "cad_world")
        self.assertEqual(len(mechanism.urdf.scene.geometry), 3)
        mechanism.update([0.35, -0.42])
        expected = independent_fk(FIXTURE, dict(zip(NAMES, [0.35, -0.42])))
        for name, transform in expected.items():
            assert_allclose(mechanism.urdf.get_transform(name, "cad_world"), transform, atol=1e-12)

    def test_real_second_joint_independence_and_first_joint_inheritance(self):
        mechanism = AttachedMechanism(self.spec(real=True))
        original_middle = mechanism.urdf.get_transform("g002", "cad_world").copy()
        original_head = mechanism.urdf.get_transform("g003", "cad_world").copy()
        mechanism.update([0, 0.4])
        assert_allclose(mechanism.urdf.get_transform("g002", "cad_world"), original_middle)
        self.assertFalse(np.allclose(mechanism.urdf.get_transform("g003", "cad_world"), original_head))
        head_relative = mechanism.urdf.get_transform("g003", "g002").copy()
        mechanism.update([0.6, 0.4])
        self.assertFalse(np.allclose(mechanism.urdf.get_transform("g002", "cad_world"), original_middle))
        assert_allclose(mechanism.urdf.get_transform("g003", "g002"), head_relative, atol=1e-12)
        assert_allclose(mechanism.urdf.get_transform("g001", "cad_world"), np.eye(4), atol=1e-12)

    def test_command_order_is_independent_from_urdf_cfg_order(self):
        mechanism = AttachedMechanism(self.spec(joint_names=["second", "first"],
                                               joint_labels=["俯仰", "旋转"], initial_joint_deg=[20, -30]))
        self.assertEqual(mechanism.joint_labels, ["俯仰", "旋转"])
        self.assertEqual(mechanism.urdf.actuated_joint_names, ["first", "second"])
        assert_allclose(mechanism.cfg, np.deg2rad([-30, 20]))
        result = mechanism.update([0.25, 1.1])
        assert_allclose(result, [1.1, 0.25])
        result[:] = 100
        copied_cfg = mechanism.cfg
        copied_cfg[:] = 200
        assert_allclose(mechanism.cfg, [1.1, 0.25])
        self.assertEqual(mechanism.joint_limits(0), (-0.3, 0.7))
        self.assertEqual(mechanism.joint_limits(1), (None, None))

    def test_arbitrary_offset_axes_and_fixed_branch_need_no_optical_reference(self):
        mechanism = AttachedMechanism(self.spec())
        q = [4 * np.pi + 0.24, 0.32]
        mechanism.update(q)
        expected = independent_fk(self.source, dict(zip(["first", "second"], q)))
        for name, transform in expected.items():
            assert_allclose(mechanism.urdf.get_transform(name, "base"), transform, atol=1e-12)
        assert_allclose(mechanism.urdf.get_transform("marker", "base"), pose([0.1, 0.2, 0.3]))

    def test_world_mount_composes_with_original_fk_and_is_owned(self):
        spec = self.spec()
        mechanism = AttachedMechanism(spec)
        mechanism.update([0.35, 0.2])
        parent = pose([1.5, -2.0, 0.7], [0.2, -0.4, 0.7])
        mount = pose(spec["mount_xyz_m"], np.deg2rad(spec["mount_rpy_deg"]))
        head = independent_fk(self.source, {"first": 0.35, "second": 0.2})["head"]
        assert_allclose(mechanism.world_transform(parent), parent @ mount, atol=1e-12)
        assert_allclose(mechanism.world_transform(parent, "base"), parent @ mount, atol=1e-12)
        assert_allclose(mechanism.world_transform(parent, "head"), parent @ mount @ head, atol=1e-12)
        before_cfg = mechanism.cfg
        mechanism.set_mount([0.2, 0.4, -0.6], [-5, 40, 90])
        expected_mount = pose([0.2, 0.4, -0.6], np.deg2rad([-5, 40, 90]))
        assert_allclose(mechanism.world_transform(parent, "head"), parent @ expected_mount @ head, atol=1e-12)
        assert_allclose(mechanism.cfg, before_cfg)
        self.assertEqual(mechanism.spec["mount_xyz_m"], [0.2, 0.4, -0.6])
        self.assertEqual(spec["mount_xyz_m"], [0.05, -0.02, 0.13])
        returned = mechanism.mount_transform
        returned[:] = 0
        assert_allclose(mechanism.mount_transform, expected_mount)

    def test_invalid_second_angle_never_partially_updates_fk(self):
        mechanism = AttachedMechanism(self.spec())
        mechanism.update([0.3, 0.2])
        before_cfg = mechanism.cfg
        before_head = mechanism.urdf.get_transform("head", "base").copy()
        for invalid in ([0.5, 0.8], [np.nan, 0.2], [0.4, np.inf], [0.1], [0.1, 0.2, 0.3]):
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError):
                    mechanism.update(invalid)
                assert_allclose(mechanism.cfg, before_cfg)
                assert_allclose(mechanism.urdf.get_transform("head", "base"), before_head)
        mechanism.update([1, -0.3])
        assert_allclose(mechanism.cfg, [1, -0.3])
        mechanism.update([2, 0.7])
        assert_allclose(mechanism.cfg, [2, 0.7])

    def test_invalid_mount_preserves_spec_and_pose(self):
        mechanism = AttachedMechanism(self.spec())
        original_spec, original_mount = copy.deepcopy(mechanism.spec), mechanism.mount_transform
        for xyz, rpy in (([1, 2, 3], [0, np.nan, 0]), ([1, 2], [0, 0, 0]), ([0, np.inf, 0], [0, 0, 0])):
            with self.assertRaises(ValueError):
                mechanism.set_mount(xyz, rpy)
            self.assertEqual(mechanism.spec, original_spec)
            assert_allclose(mechanism.mount_transform, original_mount)
        for invalid_parent in (np.zeros((4, 4)), np.diag([2, 1, 1, 1]), np.diag([-1, 1, 1, 1])):
            with self.assertRaises(ValueError):
                mechanism.world_transform(invalid_parent)
        with self.assertRaises(ValueError):
            mechanism.world_transform(np.eye(4), "missing_link")

    def test_initial_limits_and_complete_two_joint_mapping_are_required(self):
        for overrides in ({"initial_joint_deg": [10, 100]}, {"initial_joint_deg": [0, np.nan]},
                          {"joint_names": ["first", "missing"]}, {"joint_names": ["first", "first"]},
                          {"urdf": "relative.urdf"}):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                AttachedMechanism(self.spec(**overrides))

    def test_malformed_trees_mimic_and_unsupported_degrees_of_freedom_are_rejected(self):
        changes = {
            "mimic": lambda r: ET.SubElement(r.find("joint"), "mimic", joint="second"),
            "disconnected": lambda r: ET.SubElement(r, "link", name="orphan"),
            "duplicate_link": lambda r: ET.SubElement(r, "link", name="head"),
            "unknown_parent": lambda r: r.find("joint/parent").set("link", "absent"),
            "closed_cycle": lambda r: r.find("joint/parent").set("link", "head"),
            "multiple_parents": lambda r: r.findall("joint")[2].find("child").set("link", "head"),
            "zero_axis": lambda r: r.find("joint/axis").set("xyz", "0 0 0"),
            "nan_origin": lambda r: r.find("joint/origin").set("xyz", "0 nan 0"),
            "inverted_limits": lambda r: r.findall("joint")[1].find("limit").set("lower", "1"),
            "prismatic": lambda r: r.findall("joint")[1].set("type", "prismatic"),
            "third_active_joint": lambda r: r.findall("joint")[2].set("type", "continuous"),
        }
        for label, change in changes.items():
            with self.subTest(label=label):
                root = ET.fromstring(SKEW_URDF)
                change(root)
                ET.ElementTree(root).write(self.source, encoding="utf-8")
                with self.assertRaises(ValueError):
                    AttachedMechanism(self.spec())

    def test_missing_local_mesh_is_reported_before_loading(self):
        root = ET.fromstring(SKEW_URDF)
        visual = ET.SubElement(root.find("link"), "visual")
        geometry = ET.SubElement(visual, "geometry")
        ET.SubElement(geometry, "mesh", filename="meshes/absent.stl")
        ET.ElementTree(root).write(self.source, encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "absent.stl"):
            AttachedMechanism(self.spec())


if __name__ == "__main__":
    unittest.main()
