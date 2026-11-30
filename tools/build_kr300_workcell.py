"""Build the Viser workcell from the iPoint3D CAD-axis convention.

Run after convert_kr300_assets.py. Meshes stay in the common CAD assembly
frame (metres). URDF joint values are the old application's displayed A1..A6
angles, with its A2/A3 biases encoded in the joint origins exactly once.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "assets" / "kr300_r2700_2"
POINTS = [(0, 0, 0), (.330, 0, .645), (.330, 0, 1.795),
          (0, 0, 1.910), (1.550, 0, 1.910), (0, 0, 1.910)]
AXES = [(0, 0, -1), (0, 1, 0), (0, 1, 0),
        (-1, 0, 0), (0, 1, 0), (-1, 0, 0)]
BIAS = [0, 90, -90, 0, 0, 0]
LIMITS = [(-185, 185), (-140, -5), (-120, 168),
          (-350, 350), (-122.5, 122.5), (-350, 350)]


def numbers(values):
    return " ".join(f"{float(value):.16g}" for value in values)


def origin(parent, xyz=(0, 0, 0), rpy=(0, 0, 0)):
    return ET.SubElement(parent, "origin", xyz=numbers(xyz), rpy=numbers(rpy))


def joint(robot, name, parent, child, xyz=(0, 0, 0), rpy=(0, 0, 0),
          kind="fixed", axis=None, limits=None):
    element = ET.SubElement(robot, "joint", name=name, type=kind)
    ET.SubElement(element, "parent", link=parent)
    ET.SubElement(element, "child", link=child)
    origin(element, xyz, rpy)
    if axis is not None:
        ET.SubElement(element, "axis", xyz=numbers(axis))
    if limits is not None:
        # No effort/speed specification was supplied by the source application.
        # Zero placeholders are not used by this kinematic viewer.
        ET.SubElement(element, "limit", lower=f"{limits[0]:.16g}",
                      upper=f"{limits[1]:.16g}", effort="0", velocity="0")
    return element


def visual(link, name, geometry, material, xyz=(0, 0, 0)):
    element = ET.SubElement(link, "visual", name=name)
    origin(element, xyz)
    node = ET.SubElement(element, "geometry")
    tag, attributes = geometry
    ET.SubElement(node, tag, **attributes)
    ET.SubElement(element, "material", name=material)


def build(flange_x_m, base_bottom_m=0.0, carriage_width_m=1.05):
    meshes = [DEST / "meshes" / f"KR300_{index}.stl" for index in range(1, 8)]
    meshes.append(DEST / "meshes" / "tool_asm2.stl")
    for path in meshes:
        if not path.is_file():
            raise FileNotFoundError(f"Run convert_kr300_assets.py first: {path}")
    flange = (flange_x_m, 0, 1.910)
    robot = ET.Element("robot", name="kr300_r2700_2_on_rail")
    robot.append(ET.Comment(
        " Meshes: source CAD assembly in metres. Joint values: old UI A1..A6. "
        " CAD pose is [0,-90,90,0,0,0] deg; A2/A3 biases live in origins. "
        " Flange is a CAD mounting reference (+X outward), not a controller "
        " calibrated frame. Tool geometry is already assembled; TCP is unset. "))
    for name, color in {"kuka_orange": (.95, .34, .07, 1),
                        "charcoal": (.17, .20, .24, 1),
                        "steel": (.67, .72, .78, 1),
                        "tool_steel": (.48, .55, .61, 1)}.items():
        ET.SubElement(ET.SubElement(robot, "material", name=name),
                      "color", rgba=numbers(color))
    ET.SubElement(robot, "link", name="world")
    ET.SubElement(robot, "link", name="rail_base")
    joint(robot, "world_to_rail", "world", "rail_base")
    carriage = ET.SubElement(robot, "link", name="carriage")
    joint(robot, "rail_joint", "rail_base", "carriage", xyz=(0, 0, .38),
          kind="prismatic", axis=(1, 0, 0), limits=(0, 4.2))
    visual(carriage, "carriage_body", ("box", {"size": numbers((carriage_width_m, carriage_width_m, .18))}), "charcoal")
    visual(carriage, "mounting_plate", ("box", {"size": numbers((carriage_width_m, carriage_width_m, .03))}),
           "steel", xyz=(0, 0, .105))
    for label, y in (("left", .245), ("right", -.245)):
        visual(carriage, f"bearing_{label}", ("box", {"size": ".65 .12 .08"}),
               "steel", xyz=(0, y, -.12))
    base = ET.SubElement(robot, "link", name="robot_base")
    joint(robot, "carriage_to_base", "carriage", "robot_base", xyz=(0, 0, .12-base_bottom_m))
    visual(base, "KR300_1", ("mesh", {"filename": "meshes/KR300_1.stl"}), "charcoal")
    previous, previous_point = "robot_base", (0, 0, 0)
    for index, (point, axis, bias, limits) in enumerate(zip(POINTS, AXES, BIAS, LIMITS), start=1):
        name = f"arm_link_{index}"
        link = ET.SubElement(robot, "link", name=name)
        joint(robot, f"joint_{index}", previous, name,
              xyz=tuple(a-b for a, b in zip(point, previous_point)),
              rpy=(0, math.radians(bias), 0), kind="revolute", axis=axis,
              limits=tuple(math.radians(value) for value in limits))
        visual(link, f"KR300_{index+1}", ("mesh", {"filename": f"meshes/KR300_{index+1}.stl"}),
               "steel" if index == 6 else "kuka_orange",
               xyz=tuple(-value for value in point))
        previous, previous_point = name, point
    ET.SubElement(robot, "link", name="flange")
    joint(robot, "arm_to_flange", previous, "flange",
          xyz=tuple(a-b for a, b in zip(flange, POINTS[-1])))
    tool = ET.SubElement(robot, "link", name="tool_assembly")
    joint(robot, "flange_to_tool_assembly", "flange", "tool_assembly")
    visual(tool, "original_tool_asm2", ("mesh", {"filename": "meshes/tool_asm2.stl"}),
           "tool_steel", xyz=tuple(-value for value in flange))
    # Compatibility branch for the legacy ideal target. It is invisible and
    # separate from flange/tool, so the configured STS cannot hide the tool.
    for name in ("target_mount", "target_yoke", "target_head"):
        ET.SubElement(robot, "link", name=name)
    joint(robot, "flange_to_target_mount", "flange", "target_mount")
    joint(robot, "target_yaw", "target_mount", "target_yoke", kind="continuous", axis=(0, 0, 1))
    joint(robot, "target_pitch", "target_yoke", "target_head", kind="revolute", axis=(0, -1, 0),
          limits=(-math.pi/2, math.pi/2))
    ET.indent(robot, space="  ")
    path = DEST / "workcell.urdf"
    ET.ElementTree(robot).write(path, encoding="utf-8", xml_declaration=True)
    metadata = {
        "source": "D:/gpt/iPoint3D-suite/Robot_Machining/robot_machining.py",
        "source_sections": {"joint_bias": 167, "display_limits": 289, "active_axes": 1260,
                            "mesh_assignment": 982, "prefix_transform": 655},
        "points_cad_m": POINTS, "axes_cad": AXES, "joint_bias_deg": BIAS,
        "joint_limits_raw_deg": LIMITS, "cad_pose_raw_deg": [0, -90, 90, 0, 0, 0],
        "urdf_joint_values": "old application's displayed A1..A6 angles, in radians",
        "formula": "origin_i=T(p_i-p_prev)*R(axis_i,bias_i); visual_i=T(-p_i); q_i=raw",
        "flange_cad_xyz_m": flange, "flange_cad_rpy_deg": [0, 0, 0],
        "flange_status": "CAD mounting plane reference, +X outward; not controller calibration",
        "tool_status": "Original tool_asm2 assembly, rigid after all six axes; no extra guessed tool transform",
        "tcp_status": "unset: legacy application used interactive TCP picking; no persisted TCP was found",
        "base_bottom_cad_m": base_bottom_m,
        "mounting": "CAD base bottom sits on carriage plate at world z=0.5m",
        "limits_status": "copied from source UI; not independently certified device limits",
        "effort_velocity_status": "zero URDF placeholders; kinematic viewer only",
    }
    (DEST / "kinematics.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    print(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flange-x-m", type=float, required=True,
                        help="CAD flange mounting plane x, measured from KR300_7")
    parser.add_argument("--base-bottom-m", type=float, default=0.0)
    parser.add_argument("--carriage-width-m", type=float, default=1.05)
    args = parser.parse_args()
    build(args.flange_x_m, args.base_bottom_m, args.carriage_width_m)
