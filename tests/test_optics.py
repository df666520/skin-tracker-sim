"""Optical references retain their offsets and move with the true URDF link."""

import copy
import json
from pathlib import Path
import tempfile
import unittest
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from skin_tracker.attachment import AttachedMechanism
from skin_tracker.optics import OpticalReference


ASSETS = Path(__file__).resolve().parents[1] / "assets" / "sts_configured"
NAMES = ["group_joint_g002", "group_joint_g003"]


def pose(xyz=(0, 0, 0), rpy=(0, 0, 0)):
    result = np.eye(4)
    result[:3, 3] = xyz
    result[:3, :3] = Rotation.from_euler("xyz", rpy).as_matrix()
    return result


def xml_fk(path, commands):
    """Independent XML traversal using scipy rotations, not the cached solver."""
    root = ET.parse(path).getroot()
    pending = list(root.findall("joint"))
    child_names = {joint.find("child").get("link") for joint in pending}
    root_name = next(link.get("name") for link in root.findall("link") if link.get("name") not in child_names)
    transforms = {root_name: np.eye(4)}
    while pending:
        progressed = False
        for joint in pending[:]:
            parent, child = joint.find("parent").get("link"), joint.find("child").get("link")
            if parent not in transforms:
                continue
            origin = joint.find("origin")
            xyz = [float(x) for x in origin.get("xyz", "0 0 0").split()] if origin is not None else [0, 0, 0]
            rpy = [float(x) for x in origin.get("rpy", "0 0 0").split()] if origin is not None else [0, 0, 0]
            motion = np.eye(4)
            if joint.get("type") != "fixed":
                axis = np.fromstring(joint.find("axis").get("xyz"), sep=" ")
                motion[:3, :3] = Rotation.from_rotvec(axis / np.linalg.norm(axis) * commands[joint.get("name")]).as_matrix()
            transforms[child] = transforms[parent] @ pose(xyz, rpy) @ motion
            pending.remove(joint)
            progressed = True
        if not progressed:
            raise AssertionError("Invalid test URDF tree")
    return transforms


OFFSET_URDF = """<robot name="offset_optics">
<link name="root"/><link name="first"/><link name="head"/><link name="receiver"/>
<joint name="yaw" type="continuous"><parent link="root"/><child link="first"/>
 <origin xyz="0.11 -0.07 0.04" rpy="0.3 -0.2 0.4"/><axis xyz="0 0 2"/></joint>
<joint name="tilt" type="revolute"><parent link="first"/><child link="head"/>
 <origin xyz="0.03 0.02 -0.01" rpy="-0.2 0.4 0.1"/><axis xyz="0.6 0.8 0"/>
 <limit lower="-3.14" upper="3.14" effort="0" velocity="0"/></joint>
<joint name="optical_adapter" type="fixed"><parent link="head"/><child link="receiver"/>
 <origin xyz="0.012 -0.013 0.014" rpy="0.2 0.1 -0.3"/></joint>
</robot>"""


class OpticalReferenceTests(unittest.TestCase):
    def real(self, axis="+Y", names=None):
        attachment = AttachedMechanism({
            "urdf": str(ASSETS / "mechanism.urdf"), "parent_link": "flange",
            "joint_names": names or NAMES,
            "mount_xyz_m": [.07, -.03, .2], "mount_rpy_deg": [15, -20, 35],
        })
        project = json.loads((ASSETS / "project.json").read_text(encoding="utf-8"))
        centre = next(feature for feature in project["features"] if feature["kind"] == "point")
        frame = next(feature for feature in project["features"] if feature["kind"] == "frame")
        spec = {"link": "g003", "center_cad_m": centre["point_m"],
                "frame_cad_rpy_deg": frame["rpy_deg"], "receiver_axis": axis,
                "source": {"centre_feature": centre["id"], "frame_feature": frame["id"]}}
        return attachment, spec

    def test_real_zero_pose_exactly_reproduces_confirmed_cad_centre_and_frame(self):
        attachment, spec = self.real()
        attachment.update([.7, -1.2])
        before = attachment.cfg.copy()
        optics = OpticalReference(attachment, spec)
        parent = pose([.4, -.2, .9], [.1, .7, -.3])
        cad_optical = pose(spec["center_cad_m"], np.deg2rad(spec["frame_cad_rpy_deg"]))
        np.testing.assert_allclose(optics.pose(parent, [0, 0]), parent @ attachment.mount_transform @ cad_optical, atol=1e-13)
        np.testing.assert_array_equal(attachment.cfg, before)

    def test_real_large_second_rotation_moves_small_optical_offset_and_axes(self):
        attachment, spec = self.real()
        attachment.set_mount([0, 0, 0], [0, 0, 0])
        optics = OpticalReference(attachment, spec)
        zero = optics.pose(np.eye(4), [0, 0])
        rotated = optics.pose(np.eye(4), [0, np.pi])
        # The confirmed point differs slightly from the mechanical joint line;
        # even this sub-micrometre eccentricity must be carried by link_2.
        self.assertGreater(np.linalg.norm(rotated[:3, 3] - zero[:3, 3]), 1e-7)
        self.assertLess(np.dot(optics.direction(np.eye(4), [0, 0]), optics.direction(np.eye(4), [0, np.pi])), -.999999)
        zero_head = xml_fk(ASSETS / "mechanism.urdf", dict(zip(NAMES, [0, 0])))["g003"]
        local = np.linalg.inv(zero_head) @ zero
        for angles in ([0, np.deg2rad(170)], [.8, np.deg2rad(-165)], [-1.2, 2.9]):
            expected = xml_fk(ASSETS / "mechanism.urdf", dict(zip(NAMES, angles)))["g003"] @ local
            np.testing.assert_allclose(optics.pose(np.eye(4), angles), expected, atol=1e-13)

    def test_current_cfg_maps_named_order_and_queries_never_mutate_attachment(self):
        attachment, spec = self.real(names=NAMES[::-1])
        optics = OpticalReference(attachment, spec)
        attachment.update([-.42, .73])
        before = attachment.cfg.copy()
        before_head = attachment.urdf.get_transform("g003", "cad_world").copy()
        np.testing.assert_allclose(optics.pose(np.eye(4)), optics.pose(np.eye(4), [-.42, .73]), atol=1e-13)
        for angles in ([1, 2], [-2, -.7], [.5, -1]):
            optics.pose(np.eye(4), angles)
            optics.direction(np.eye(4), angles)
        np.testing.assert_array_equal(attachment.cfg, before)
        np.testing.assert_array_equal(attachment.urdf.get_transform("g003", "cad_world"), before_head)

    def test_arbitrary_axes_origins_and_fixed_descendant_match_independent_fk(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "offset.urdf"
            source.write_text(OFFSET_URDF, encoding="utf-8")
            attachment = AttachedMechanism({"urdf": str(source), "joint_names": ["tilt", "yaw"],
                                            "mount_xyz_m": [.08, -.05, .09], "mount_rpy_deg": [23, -17, 42]})
            spec = {"link": "receiver", "center_cad_m": [.23, -.17, .19],
                    "frame_cad_rpy_deg": [23, 44, -58], "receiver_axis": "-X"}
            optics = OpticalReference(attachment, spec)
            cad_optical = pose(spec["center_cad_m"], np.deg2rad(spec["frame_cad_rpy_deg"]))
            zero = xml_fk(source, {"yaw": 0, "tilt": 0})["receiver"]
            local = np.linalg.inv(zero) @ cad_optical
            rng = np.random.default_rng(921)
            for _ in range(60):
                q = rng.uniform(-3, 3, 2)
                parent = pose(rng.uniform(-1, 1, 3), rng.uniform(-3, 3, 3))
                link = xml_fk(source, dict(zip(attachment.joint_names, q)))["receiver"]
                expected = parent @ attachment.mount_transform @ link @ local
                np.testing.assert_allclose(optics.pose(parent, q), expected, atol=2e-13)
                np.testing.assert_allclose(optics.direction(parent, q), -expected[:3, 0], atol=2e-13)

    def test_mount_edits_take_effect_without_rebuilding_cached_chain(self):
        attachment, spec = self.real()
        optics = OpticalReference(attachment, spec)
        attachment.set_mount([0, 0, 0], [0, 0, 0])
        root_pose = optics.pose(np.eye(4), [.3, .6])
        attachment.set_mount([.1, .2, .3], [30, -40, 70])
        np.testing.assert_allclose(optics.pose(np.eye(4), [.3, .6]), attachment.mount_transform @ root_pose, atol=1e-13)

    def test_axis_selection_validation_copies_and_unselected_pose(self):
        attachment, spec = self.real(axis=None)
        optics = OpticalReference(attachment, spec)
        self.assertIsNone(optics.axis)
        self.assertEqual(optics.pose(np.eye(4)).shape, (4, 4))
        with self.assertRaisesRegex(ValueError, "尚未选择"):
            optics.direction(np.eye(4))
        for name, index, sign in (("+X", 0, 1), ("-X", 0, -1), ("+Y", 1, 1), ("-Y", 1, -1), ("+Z", 2, 1), ("-Z", 2, -1)):
            optics.set_axis(name)
            self.assertEqual(optics.axis, name)
            self.assertEqual(optics.spec["receiver_axis"], name)
            np.testing.assert_allclose(optics.direction(np.eye(4)), sign * optics.pose(np.eye(4))[:3, index], atol=1e-13)
        axis_copy = optics.axis_vector
        axis_copy[:] = 0
        self.assertEqual(np.linalg.norm(optics.axis_vector), 1)
        saved = copy.deepcopy(optics.spec)
        with self.assertRaises(ValueError):
            optics.set_axis("Y")
        self.assertEqual(optics.spec, saved)
        self.assertIsNone(spec["receiver_axis"])

    def test_malformed_reference_parent_and_angles_are_rejected(self):
        attachment, spec = self.real()
        for changed in ({"link": "missing"}, {"center_cad_m": [0, 0]},
                        {"frame_cad_rpy_deg": [0, np.nan, 0]}, {"receiver_axis": "front"}):
            with self.assertRaises(ValueError):
                OpticalReference(attachment, {**spec, **changed})
        optics = OpticalReference(attachment, spec)
        with self.assertRaises(ValueError):
            optics.pose(np.diag([2, 1, 1, 1]))
        for angles in ([0], [0, np.inf]):
            with self.assertRaises(ValueError):
                optics.pose(np.eye(4), angles)


if __name__ == "__main__":
    unittest.main()
