"""Attach the configured KL4000 rail to the existing KR300 workcell.

The original exports are never modified. The mounting reference is measured
from the carriage's square top face (p0025), excluding its side cable carrier.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import shutil
import sys
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation
import trimesh

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from skin_tracker.config import load_config, save_config


def numbers(values):
    return " ".join(f"{v:.16g}" for v in values)


def origin(node, xyz, rpy=(0, 0, 0)):
    entry = node.find("origin")
    if entry is None:
        entry = ET.SubElement(node, "origin")
    entry.set("xyz", numbers(xyz))
    entry.set("rpy", numbers(rpy))


def build(source, scene, output):
    source, output = Path(source).resolve(), Path(output).resolve()
    if output.exists():
        raise ValueError("Output must be new; existing exports are not overwritten")
    config = load_config(scene)
    robot_source = Path(config["robot_urdf"])
    rail = ET.parse(source / "mechanism.urdf").getroot()
    slide_joint = rail.find("joint[@name='group_joint_g002']")
    assert slide_joint.get("type") == "prismatic"
    np.testing.assert_allclose(np.fromstring(slide_joint.find("axis").get("xyz"), sep=" "), [0, 1, 0])
    np.testing.assert_allclose(np.fromstring(rail.find("joint[@name='group_joint_g001']/origin").get("xyz"), sep=" "), 0)
    point = np.fromstring(slide_joint.find("origin").get("xyz"), sep=" ")
    plate = trimesh.load_mesh(source / "parts/p0025.stl")
    top = np.all(np.abs(plate.triangles[:, :, 2]) < 1e-5, axis=1)
    vertices = plate.triangles[top].reshape(-1, 3)
    bounds = np.array([vertices.min(axis=0), vertices.max(axis=0)])
    np.testing.assert_allclose(bounds[1, :2] - bounds[0, :2], [1.05, 1.05], atol=1e-5)
    center = bounds.mean(axis=0)
    fixed = trimesh.load_mesh(source / "meshes/g001.stl")
    ground_z = -.035  # Match the scene floor, not the underside of its collider.
    height = float(center[2] - fixed.bounds[0, 2] + ground_z)
    rotation = Rotation.from_euler("z", -90, degrees=True).as_matrix()
    translation = np.array([0, 0, height]) - rotation @ center
    limits = [float(slide_joint.find("limit").get(key)) for key in ("lower", "upper")]
    if not limits[0] <= config["initial_rail_m"] <= limits[1]:
        raise ValueError("Current carriage position lies outside the imported travel")
    if not all(limits[0] <= value <= limits[1] for value in config["stations_m"]):
        raise ValueError("Existing stations lie outside the imported travel")

    shutil.copytree(source, output)
    # Add an editable reference to the portable mechanism, in the CAD zero pose.
    project = json.loads((output / "project.json").read_text(encoding="utf-8"))
    frame = dict(name="robot_mount", group="g002", point_m=center.tolist(), rpy_deg=[0., 0., 90.])
    project["frames"] = [f for f in project["frames"] if f["name"] != frame["name"]] + [frame]
    (output / "project.json").write_text(json.dumps(project, ensure_ascii=False, indent=2), encoding="utf-8")
    ET.SubElement(rail, "link", name="robot_mount")
    mount = ET.SubElement(rail, "joint", name="frame_joint_robot_mount", type="fixed")
    ET.SubElement(mount, "parent", link="g002")
    ET.SubElement(mount, "child", link="robot_mount")
    origin(mount, center - point, (0, 0, np.pi / 2))
    ET.indent(rail, space="  ")
    ET.ElementTree(rail).write(output / "mechanism.urdf", encoding="utf-8", xml_declaration=True)

    robot = ET.parse(robot_source).getroot()
    robot.set("name", "kr300_on_configured_kl4000")
    # Retain the original robot meshes, calibration frames and tool geometry.
    for mesh in robot.findall(".//mesh"):
        path = (robot_source.parent / mesh.get("filename")).resolve()
        mesh.set("filename", Path(os.path.relpath(path, output)).as_posix())
    origin(robot.find("joint[@name='world_to_rail']"), translation, (0, 0, -np.pi / 2))
    base = robot.find("link[@name='rail_base']")
    base.append(copy.deepcopy(rail.find("link[@name='g001']/visual")))
    ET.SubElement(base.find("visual"), "material", name="charcoal")
    slide = copy.deepcopy(rail.find("link[@name='g002']"))
    slide.set("name", "rail_slide")
    ET.SubElement(slide.find("visual"), "material", name="steel")
    robot.append(slide)
    joint = robot.find("joint[@name='rail_joint']")
    joint.find("child").set("link", "rail_slide")
    origin(joint, point)
    joint.find("axis").set("xyz", "0 1 0")
    for key, value in zip(("lower", "upper"), limits):
        joint.find("limit").set(key, str(value))
    carriage = robot.find("link[@name='carriage']")
    for visual in list(carriage.findall("visual")):
        carriage.remove(visual)
    mounted = copy.deepcopy(mount)
    mounted.set("name", "slide_to_mount")
    mounted.find("parent").set("link", "rail_slide")
    mounted.find("child").set("link", "carriage")
    robot.append(mounted)
    # Robot CAD bottom is slightly below its origin; seat it on the top face.
    base_mesh = trimesh.load_mesh(robot_source.parent / "meshes/KR300_1.stl")
    origin(robot.find("joint[@name='carriage_to_base']"), [0, 0, -base_mesh.bounds[0, 2]])
    ET.indent(robot, space="  ")
    ET.ElementTree(robot).write(output / "workcell.urdf", encoding="utf-8", xml_declaration=True)
    metadata = dict(source_export=str(source), mount_frame=frame,
                    mount_method="Center of the 1050 mm square top face of p0025; not whole-group AABB",
                    mount_height_m=height, floor_z_m=ground_z, source_limits_m=limits,
                    source_axis=[0, 1, 0], world_axis=[1, 0, 0],
                    world_from_cad_xyz_m=translation.tolist(), world_from_cad_rpy_deg=[0, 0, -90],
                    source_joint="group_joint_g002", coordinate_offset_m=0., integrated=True,
                    station_mark_z_m=ground_z + .005)
    (output / "installation.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    config.update(robot_urdf=str(output / "workcell.urdf"), rail_limits_m=limits,
                  rail_metadata=metadata, default_save_filename="saved_kl4000_scene.json")
    for slot in ("rail_fixed", "carriage"):
        config.get("meshes", {}).pop(slot, None)
    destination = ROOT / "configs/kl4000_scene.json"
    def portable(value):
        if isinstance(value, dict):
            # Runtime report directories are not asset references resolved by
            # load_config; preserve them exactly for this local working scene.
            return {key: item if key == "last_result" else portable(item)
                    for key, item in value.items()}
        if isinstance(value, list):
            return [portable(item) for item in value]
        if isinstance(value, str):
            path = Path(value)
            if path.is_absolute() and path.is_relative_to(ROOT):
                return Path(os.path.relpath(path, destination.parent)).as_posix()
        return value
    return save_config(portable(config), destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "assets/kl4000_configured")
    args = parser.parse_args()
    print(build(args.source, args.scene, args.output))
