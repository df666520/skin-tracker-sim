"""Preserve iPoint3D's raw joint convention and assembled CAD geometry.

The reference constants are frozen from the active legacy robot_machining.py
axes (1260), UI limits (289), and angle biases (167). Expected FK deliberately
does not read the generated URDF, builder, or external iPoint3D installation.
"""
from collections import Counter
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from skin_tracker.config import ROOT, load_config
from skin_tracker.model import WorkcellModel


POINTS_M = np.array([
    [0., 0., 0.], [.330, 0., .645], [.330, 0., 1.795],
    [0., 0., 1.910], [1.550, 0., 1.910], [0., 0., 1.910],
])
AXES = np.array([
    [0., 0., -1.], [0., 1., 0.], [0., 1., 0.],
    [-1., 0., 0.], [0., 1., 0.], [-1., 0., 0.],
])
BIAS_DEG = np.array([0., 90., -90., 0., 0., 0.])
CAD_RAW_DEG = np.array([0., -90., 90., 0., 0., 0.])
RAW_LIMITS_DEG = np.array([
    [-185., 185.], [-140., -5.], [-120., 168.],
    [-350., 350.], [-122.5, 122.5], [-350., 350.],
])


def rodrigues(axis, angle):
    x, y, z = axis
    skew = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
    return np.eye(3) + np.sin(angle) * skew + (1. - np.cos(angle)) * (skew @ skew)


def legacy_prefixes(raw_deg):
    """CAD-to-moving-CAD transforms, matching the old ordered world axes."""
    current = np.eye(4)
    prefixes = []
    for point, axis, angle in zip(POINTS_M, AXES, np.deg2rad(raw_deg + BIAS_DEG)):
        rotation = rodrigues(axis, angle)
        delta = np.eye(4)
        delta[:3, :3] = rotation
        delta[:3, 3] = point - rotation @ point
        current = current @ delta
        prefixes.append(current.copy())
    return prefixes


@pytest.fixture(scope="module")
def workcell():
    config = load_config(ROOT / "configs" / "kr300_scene.json")
    return WorkcellModel(config)


def mesh_pose_in_robot_base(model, link_name):
    link = model.urdf.link_map[link_name]
    assert len(link.visuals) == 1
    visual = link.visuals[0]
    assert visual.geometry.mesh is not None
    origin = np.eye(4) if visual.origin is None else visual.origin
    return np.linalg.inv(model.transform("robot_base")) @ model.transform(link_name) @ origin


def test_all_six_visual_prefixes_match_cad_pose_and_random_raw_angles(workcell):
    rng = np.random.default_rng(20261125)
    poses = [CAD_RAW_DEG, *rng.uniform(RAW_LIMITS_DEG[:, 0], RAW_LIMITS_DEG[:, 1], (32, 6))]
    for raw in poses:
        workcell.update(1.7, raw)
        expected = legacy_prefixes(raw)
        np.testing.assert_allclose(mesh_pose_in_robot_base(workcell, "robot_base"), np.eye(4), atol=1e-12)
        for index, transform in enumerate(expected, start=1):
            np.testing.assert_allclose(
                mesh_pose_in_robot_base(workcell, f"arm_link_{index}"), transform,
                atol=2e-12, rtol=0, err_msg=f"A1..A{index}, raw={raw}",
            )
        # The assembled tool must receive the same complete CAD transform;
        # this also detects an extra guessed flange/tool displacement.
        np.testing.assert_allclose(
            mesh_pose_in_robot_base(workcell, "tool_assembly"), expected[-1], atol=2e-12, rtol=0,
        )


def test_raw_limits_and_zero_offsets_are_preserved_exactly_once(workcell):
    previous = np.zeros(3)
    for index, (point, axis, bias, limits) in enumerate(zip(POINTS_M, AXES, BIAS_DEG, RAW_LIMITS_DEG), start=1):
        name = f"joint_{index}"
        joint = workcell.urdf.joint_map[name]
        assert joint.type == "revolute"
        np.testing.assert_allclose(joint.axis, axis, atol=1e-14)
        np.testing.assert_allclose(joint.origin[:3, 3], point - previous, atol=1e-14)
        np.testing.assert_allclose(joint.origin[:3, :3], rodrigues(axis, np.deg2rad(bias)), atol=1e-14)
        np.testing.assert_allclose(np.rad2deg(workcell.joint_limits(name)), limits, atol=1e-11)
        previous = point
        for bound in limits:
            raw = CAD_RAW_DEG.copy()
            raw[index - 1] = bound
            workcell.update(.9, raw)
        for invalid in (limits[0] - .01, limits[1] + .01):
            before = workcell.urdf.cfg.copy()
            raw = CAD_RAW_DEG.copy()
            raw[index - 1] = invalid
            with pytest.raises(ValueError, match="URDF"):
                workcell.update(.9, raw)
            np.testing.assert_array_equal(workcell.urdf.cfg, before)
    workcell.update(.9, CAD_RAW_DEG)
    for index in range(1, 7):
        np.testing.assert_allclose(mesh_pose_in_robot_base(workcell, f"arm_link_{index}"), np.eye(4), atol=1e-12)


def test_original_tool_is_rigid_to_flange_through_individual_axis_motion(workcell):
    workcell.update(.9, CAD_RAW_DEG)
    relative = np.linalg.inv(workcell.transform("flange")) @ workcell.transform("tool_assembly")
    base_inverse = np.linalg.inv(workcell.transform("robot_base"))
    cad_flange = base_inverse @ workcell.transform("flange")
    for index in range(6):
        raw = CAD_RAW_DEG.copy()
        raw[index] += 17.
        workcell.update(.9, raw)
        expected_flange = legacy_prefixes(raw)[-1] @ cad_flange
        np.testing.assert_allclose(base_inverse @ workcell.transform("flange"), expected_flange, atol=2e-12)
        np.testing.assert_allclose(
            np.linalg.inv(workcell.transform("flange")) @ workcell.transform("tool_assembly"),
            relative, atol=2e-12,
        )
        np.testing.assert_allclose(mesh_pose_in_robot_base(workcell, "tool_assembly"), legacy_prefixes(raw)[-1], atol=2e-12)


def test_real_sts_and_optical_frame_follow_each_of_the_six_raw_joints(workcell):
    target = workcell.attachment
    assert target is not None and workcell.optics is not None
    assert target.parent_link == "flange"
    target.update(np.deg2rad([23., -31.]))
    workcell.update(.9, CAD_RAW_DEG)
    base = workcell.transform("robot_base")
    inverse_base = np.linalg.inv(base)
    parent = workcell.transform("flange")
    cad_parts = {link: inverse_base @ target.world_transform(parent, link) for link in ("g001", "g002", "g003")}
    cad_optical = inverse_base @ workcell.optics.pose(parent)
    for index in range(6):
        raw = CAD_RAW_DEG.copy()
        raw[index] += 13.
        workcell.update(.9, raw)
        delta = legacy_prefixes(raw)[-1]
        parent = workcell.transform("flange")
        for link, cad_pose in cad_parts.items():
            np.testing.assert_allclose(target.world_transform(parent, link), base @ delta @ cad_pose, atol=2e-12)
        optical = workcell.optics.pose(parent)
        np.testing.assert_allclose(optical, base @ delta @ cad_optical, atol=2e-12)
        assert not np.allclose(optical, base @ cad_optical)
    np.testing.assert_allclose(target.cfg, np.deg2rad([23., -31.]), atol=1e-14)


def test_rail_translates_whole_robot_tool_and_sts_without_rotating_them(workcell):
    raw = np.array([23., -70., 45., 32., 24., -18.])
    workcell.update(.9, raw)
    links = ["robot_base", *(f"arm_link_{i}" for i in range(1, 7)), "flange", "tool_assembly"]
    old = {link: workcell.transform(link) for link in links}
    parent = old["flange"]
    sts = {link: workcell.attachment.world_transform(parent, link) for link in ("g001", "g002", "g003")}
    optical = workcell.optics.pose(parent)
    workcell.update(1.37, raw)
    delta = np.eye(4)
    delta[0, 3] = .47
    for link, transform in old.items():
        np.testing.assert_allclose(workcell.transform(link), delta @ transform, atol=2e-12)
    parent = workcell.transform("flange")
    for link, transform in sts.items():
        np.testing.assert_allclose(workcell.attachment.world_transform(parent, link), delta @ transform, atol=2e-12)
    np.testing.assert_allclose(workcell.optics.pose(parent), delta @ optical, atol=2e-12)


def test_real_tool_survives_sts_replacement_and_compatibility_branch_is_invisible(workcell):
    assert workcell.config["tool_link"] == "tool_assembly"
    source = ET.parse(workcell.config["robot_urdf"]).getroot()
    mesh_files = Counter(Path(mesh.get("filename")).name for mesh in source.findall("link/visual/geometry/mesh"))
    assert mesh_files == Counter([*(f"KR300_{i}.stl" for i in range(1, 8)), "tool_asm2.stl"])
    for name in ("target_mount", "target_yoke", "target_head"):
        assert not source.find(f"link[@name='{name}']").findall("visual")
        assert not workcell.urdf.link_map[name].visuals
    # Only the carriage uses primitive placeholders. In particular, no old
    # cylinder spindle, cutting tool, or target overlaps the actual CAD assets.
    for link in source.findall("link"):
        if link.get("name") != "carriage":
            assert all(visual.find("geometry/mesh") is not None for visual in link.findall("visual"))
    assert workcell.urdf.link_map["tool_assembly"].visuals
    assert {"rail_joint", *(f"joint_{i}" for i in range(1, 7))} <= workcell._ancestors("tool_assembly")
    assert "target_yaw" not in workcell._ancestors("tool_assembly")
    assert "target_pitch" not in workcell._ancestors("tool_assembly")
