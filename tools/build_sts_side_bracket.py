"""Build the STS shoulder bracket as one clean, watertight CAD solid.

Run with D:/gpt/mechanism-editor/.venv/Scripts/python.exe. This script needs
cadquery-ocp-novtk, numpy, and trimesh. The original tool/STS assets are read-only.
Output vertices use metres relative to the tray centre. The scene places the
STL at that centre in the robot flange frame; no extra rotation is required.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path

import numpy as np
import trimesh


ROOT = Path(__file__).resolve().parents[1]
TRAY_CENTRE_M = np.array([0.5101827796995169, 0.0, 0.085])
PARAMETERS = {
    "coordinate_frame": "robot flange, +X outward and +Z upward",
    "tray_center_m": TRAY_CENTRE_M.tolist(),
    "tray_dimensions_m": [0.110, 0.110, 0.010],
    "shoulder_center_xy_m": [0.264, 0.0],
    "sector_inner_radius_m": 0.081,
    "sector_outer_radius_m": 0.099,
    "sector_angles_deg": [-60.0, 60.0],
    "sector_direction": "+X",
    "arm_x_range_m": [0.352, 0.4751827796995169],
    "arm_width_m": 0.030,
    "bottom_z_m": 0.080,
    "top_z_m": 0.090,
    "reference_spindle_radius_m": 0.080,
}


def shapes(shape, kind):
    from OCP.TopExp import TopExp
    from OCP.TopTools import TopTools_IndexedMapOfShape
    result = TopTools_IndexedMapOfShape()
    TopExp.MapShapes_s(shape, kind, result)
    return [result.FindKey(i) for i in range(1, result.Extent() + 1)]


def volume(shape):
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps
    properties = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, properties)
    return float(properties.Mass())


def boolean(operation, first, second):
    result = operation(first, second)
    result.Build()
    if not result.IsDone():
        raise RuntimeError("Bracket CAD boolean failed")
    result.SimplifyResult(True, True)
    return result.Shape()


def build_solid():
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
    from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain
    from OCP.TopAbs import TopAbs_SOLID
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt

    # Work in millimetres inside OCCT. The cutter extends above/below the
    # sector to avoid ambiguous coplanar end faces in the annulus boolean.
    start = math.radians(-60)
    sector_axes = gp_Ax2(gp_Pnt(264, 0, 80), gp_Dir(0, 0, 1),
                        gp_Dir(math.cos(start), math.sin(start), 0))
    sector = BRepPrimAPI_MakeCylinder(sector_axes, 99, 10, math.radians(120)).Shape()
    inner = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(264, 0, 79), gp_Dir(0, 0, 1)), 81, 12).Shape()
    sector = boolean(BRepAlgoAPI_Cut, sector, inner)
    arm_end = PARAMETERS["arm_x_range_m"][1] * 1000
    arm = BRepPrimAPI_MakeBox(gp_Pnt(352, -15, 80), arm_end - 352, 30, 10).Shape()
    tray_x = TRAY_CENTRE_M[0] * 1000
    tray = BRepPrimAPI_MakeBox(gp_Pnt(tray_x - 55, -55, 80), 110, 110, 10).Shape()
    combined = boolean(BRepAlgoAPI_Fuse, boolean(BRepAlgoAPI_Fuse, sector, arm), tray)
    cleanup = ShapeUpgrade_UnifySameDomain(combined, True, True, False)
    cleanup.Build()
    solid = cleanup.Shape()
    if not BRepCheck_Analyzer(solid).IsValid() or len(shapes(solid, TopAbs_SOLID)) != 1:
        raise RuntimeError("Bracket must be exactly one valid CAD solid")
    return solid


def mesh_solid(solid, deflection_mm, angle_rad):
    from OCP.BRep import BRep_Tool
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED
    from OCP.TopLoc import TopLoc_Location
    from OCP.TopoDS import TopoDS
    mesher = BRepMesh_IncrementalMesh(solid, deflection_mm, False, angle_rad, True)
    if not mesher.IsDone():
        raise RuntimeError("Bracket triangulation did not complete")
    vertices, triangles = [], []
    for shape in shapes(solid, TopAbs_FACE):
        face = TopoDS.Face_s(shape)
        placement = TopLoc_Location()
        triangulation = BRep_Tool.Triangulation_s(face, placement)
        if triangulation is None or triangulation.NbTriangles() == 0:
            raise RuntimeError("Bracket CAD face has no triangles; refusing to omit it")
        transform = placement.Transformation()
        offset = len(vertices)
        for i in range(1, triangulation.NbNodes() + 1):
            point = triangulation.Node(i).Transformed(transform)
            vertices.append(np.asarray(point.Coord()) * 0.001 - TRAY_CENTRE_M)
        for i in range(1, triangulation.NbTriangles() + 1):
            a, b, c = triangulation.Triangle(i).Get()
            if face.Orientation() == TopAbs_REVERSED:
                b, c = c, b
            triangles.append([offset + a - 1, offset + b - 1, offset + c - 1])
    return trimesh.Trimesh(vertices=vertices, faces=triangles, process=True)


def mesh_radial_clearance(mesh, spindle_radius_m):
    """Minimum distance to the spindle axis across mesh edges, not vertices."""
    xy = (mesh.vertices + TRAY_CENTRE_M)[:, :2] - [0.264, 0]
    edges = mesh.edges_unique
    start, end = xy[edges[:, 0]], xy[edges[:, 1]]
    delta = end - start
    length_squared = np.einsum("ij,ij->i", delta, delta)
    t = np.divide(-np.einsum("ij,ij->i", start, delta), length_squared,
                  out=np.zeros(len(delta)), where=length_squared > 1e-24)
    minimum_radius = float(np.linalg.norm(start + np.clip(t, 0, 1)[:, None] * delta, axis=1).min())
    # A projected triangle containing the axis would enter the cylinder even
    # if all its edges missed the centre. Reject that case explicitly.
    corners = xy[mesh.faces]
    a, b, c = corners[:, 0], corners[:, 1], corners[:, 2]
    cross = lambda first, second: first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0]
    signs = np.column_stack((cross(b - a, -a), cross(c - b, -b), cross(a - c, -c)))
    area = np.abs(cross(b - a, c - a))
    contains = (area > 1e-16) & ((signs >= -1e-16).all(axis=1) | (signs <= 1e-16).all(axis=1))
    if np.any(contains):
        minimum_radius = 0.0
    return minimum_radius - spindle_radius_m


def build(output_dir, deflection_mm=0.03, angle_rad=0.05):
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Common
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeCylinder
    from OCP.TopAbs import TopAbs_FACE, TopAbs_SHELL, TopAbs_SOLID
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt

    if not np.isfinite([deflection_mm, angle_rad]).all() or min(deflection_mm, angle_rad) <= 0:
        raise ValueError("Mesh tolerances must be finite and positive")
    solid = build_solid()
    cylinder = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(264, 0, 79), gp_Dir(0, 0, 1)), 80, 12).Shape()
    intersection = boolean(BRepAlgoAPI_Common, solid, cylinder)
    overlap_volume_mm3 = abs(volume(intersection))
    distance = BRepExtrema_DistShapeShape(solid, cylinder)
    distance.Perform()
    if not distance.IsDone() or overlap_volume_mm3 > 1e-6 or distance.Value() < 0.9999:
        raise RuntimeError("Bracket intersects or loses the 1 mm CAD clearance to the spindle")
    mesh = mesh_solid(solid, deflection_mm, angle_rad)
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    destination = output_dir / "sts_side_bracket.stl"
    temporary = destination.with_suffix(".stl.tmp")
    mesh.export(temporary, file_type="stl")
    reloaded = trimesh.load_mesh(temporary, file_type="stl", process=True)
    duplicate_count = len(reloaded.faces) - len(np.unique(np.sort(reloaded.faces, axis=1), axis=0))
    components = len(reloaded.split(only_watertight=False))
    clearance_m = mesh_radial_clearance(reloaded, 0.080)
    if (not reloaded.is_watertight or not reloaded.is_winding_consistent or reloaded.volume <= 0
            or components != 1 or duplicate_count != 0 or clearance_m <= 0):
        raise RuntimeError("Bracket STL failed watertightness, normals, connectivity, duplicate or clearance checks")
    temporary.replace(destination)
    metadata = {
        "schema_version": 1, "name": "STS side bracket on spindle shoulder",
        "construction": "annular sector + short arm + square tray, Boolean fused and unified into one CAD solid",
        "status": "visual mounting concept from specified dimensions; structural strength/fasteners not assessed",
        "parameters": PARAMETERS, "mesh_coordinate_unit": "m",
        "mesh_origin": "tray centre; local XYZ = flange XYZ - tray_center_m",
        "scene_position_m": TRAY_CENTRE_M.tolist(), "scene_rpy_deg": [0, 0, 0],
        "mesh_path": destination.name,
        "mesh_sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
        "bounds_local_m": reloaded.bounds.tolist(),
        "bounds_flange_m": (reloaded.bounds + TRAY_CENTRE_M).tolist(),
        "vertex_count": len(reloaded.vertices), "face_count": len(reloaded.faces),
        "tessellation": {"deflection_mm": deflection_mm, "angular_deflection_rad": angle_rad, "relative": False},
        "validation": {
            "cad_solid_count": len(shapes(solid, TopAbs_SOLID)),
            "cad_shell_count": len(shapes(solid, TopAbs_SHELL)),
            "cad_face_count": len(shapes(solid, TopAbs_FACE)),
            "cad_volume_m3": volume(solid) * 1e-9,
            "mesh_volume_m3": float(reloaded.volume),
            "mesh_connected_components": components, "watertight": bool(reloaded.is_watertight),
            "winding_consistent": bool(reloaded.is_winding_consistent),
            "positive_outward_volume": bool(reloaded.volume > 0),
            "duplicate_triangle_count": duplicate_count,
            "spindle_intersection_volume_m3": overlap_volume_mm3 * 1e-9,
            "cad_spindle_clearance_m": float(distance.Value()) * 0.001,
            "mesh_spindle_clearance_m": clearance_m,
            "reference_shoulder_contact_area_m2": math.radians(120) / 2 * (0.099**2 - 0.081**2),
        },
        "software": {name: importlib.metadata.version(name)
                     for name in ("cadquery-ocp-novtk", "numpy", "trimesh")},
    }
    metadata_path = output_dir / "sts_side_bracket.json"
    temporary_metadata = metadata_path.with_suffix(".json.tmp")
    temporary_metadata.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary_metadata.replace(metadata_path)
    print(json.dumps({"mesh": str(destination), "metadata": str(metadata_path),
                      "face_count": metadata["face_count"], "bounds_local_m": metadata["bounds_local_m"],
                      "validation": metadata["validation"]}, ensure_ascii=False, indent=2), flush=True)
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "assets" / "kr300_r2700_2")
    parser.add_argument("--deflection-mm", type=float, default=0.03)
    parser.add_argument("--angle-rad", type=float, default=0.05)
    args = parser.parse_args()
    build(args.output_dir, args.deflection_mm, args.angle_rad)


if __name__ == "__main__":
    main()
