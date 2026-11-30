"""Export the specified skin and four fixture components in their CAD frames.

Use D:/gpt/mechanism-editor/.venv/Scripts/python.exe. Dependencies are the same
as convert_kr300_assets.py (OCP, numpy, trimesh, shapely and mapbox-earcut).
The original STEP files are only read. Skin registration is explicit metadata,
not baked into its mesh; fixture meshes keep their common assembly coordinates.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
from pathlib import Path
import sys

import numpy as np
import trimesh

import convert_kr300_assets as cad


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = Path("D:/gpt/仿真布局/梁昊宇重画模型")
SKIN_NAME = "蒙皮加工件3.STEP"
ASSEMBLY_NAME = "三夹具蒙皮加工.STEP"
FIXTURE_COMPONENTS = {
    "装配体6": ("fixture_1", "fixture"),
    "夹具2": ("fixture_2", "fixture"),
    "夹具3": ("fixture_3", "fixture"),
    "空隙弧形台面3": ("support_insert", "curved_support_insert"),
}
EMBEDDED_SKIN_NAME = "蒙皮加工件4"


def topology(shape):
    from OCP.TopAbs import TopAbs_FACE, TopAbs_SHELL, TopAbs_SOLID
    return {name: len(cad.mapped_shapes(shape, kind)) for name, kind in
            (("solids", TopAbs_SOLID), ("shells", TopAbs_SHELL), ("faces", TopAbs_FACE))}


def label_name(label):
    from OCP.TDataStd import TDataStd_Name
    attribute = TDataStd_Name()
    return attribute.Get().ToExtString() if label.FindAttribute(TDataStd_Name.GetID_s(), attribute) else ""


def assembly_components(path):
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.STEPCAFControl import STEPCAFControl_Reader
    from OCP.TCollection import TCollection_ExtendedString
    from OCP.TDF import TDF_Label, TDF_LabelSequence
    from OCP.TDocStd import TDocStd_Document
    from OCP.XCAFDoc import XCAFDoc_DocumentTool
    reader = STEPCAFControl_Reader()
    if reader.ReadFile(str(path)) != IFSelect_RetDone:
        raise ValueError("Cannot read fixture STEP assembly")
    reader.ChangeReader().SetSystemLengthUnit(1.0)
    document = TDocStd_Document(TCollection_ExtendedString("skin_fixture_export"))
    if not reader.Transfer(document):
        raise ValueError("Cannot transfer named fixture STEP assembly")
    tool = XCAFDoc_DocumentTool.ShapeTool_s(document.Main())
    roots = TDF_LabelSequence()
    tool.GetFreeShapes(roots)
    if roots.Length() != 1:
        raise ValueError("Expected one fixture assembly root")
    root = roots.Value(1)
    parent_location = tool.GetShape_s(root).Location()
    children = TDF_LabelSequence()
    tool.GetComponents_s(root, children)
    result = []
    for index in range(1, children.Length() + 1):
        instance = children.Value(index)
        referred = TDF_Label()
        definition = referred if tool.GetReferredShape_s(instance, referred) else instance
        shape = tool.GetShape_s(instance).Moved(parent_location)
        result.append({"instance": label_name(instance), "name": label_name(definition), "shape": shape})
    expected = {*FIXTURE_COMPONENTS, EMBEDDED_SKIN_NAME}
    if len(result) != len(expected) or {item["name"] for item in result} != expected:
        raise ValueError("Fixture assembly contents changed; review component identities before excluding a skin")
    return result


def major_cylinder(shape):
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.GeomAbs import GeomAbs_Cylinder
    from OCP.TopAbs import TopAbs_FACE
    from OCP.TopoDS import TopoDS
    cylinders = []
    for item in cad.mapped_shapes(shape, TopAbs_FACE):
        surface = BRepAdaptor_Surface(TopoDS.Face_s(item), True)
        if surface.GetType() == GeomAbs_Cylinder:
            cylinder = surface.Cylinder()
            cylinders.append({"radius_m": float(cylinder.Radius()) * 0.001,
                              "point_m": np.array(cylinder.Axis().Location().Coord()) * 0.001,
                              "direction": np.array(cylinder.Axis().Direction().Coord())})
    if len(cylinders) != 2:
        raise ValueError("Expected two cylindrical skin surfaces (inner and outer)")
    cylinders.sort(key=lambda cylinder: -cylinder["radius_m"])
    return cylinders


def registration(source_skin, assembly_skin):
    source, target = major_cylinder(source_skin), major_cylinder(assembly_skin)
    source_bounds, target_bounds = cad.cad_bounds(source_skin), cad.cad_bounds(assembly_skin)
    if not np.allclose([c["radius_m"] for c in source], [c["radius_m"] for c in target], atol=1e-10, rtol=0):
        raise ValueError("Standalone skin and embedded skin have different cylinder radii")
    rotation = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    if np.linalg.norm(np.cross(rotation @ source[0]["direction"], target[0]["direction"])) > 1e-9:
        raise ValueError("Skin axis cannot be registered by the verified +90 degree Z rotation")
    axis_midpoints = []
    for cylinder, bounds in ((source[0], source_bounds), (target[0], target_bounds)):
        point, direction = cylinder["point_m"], cylinder["direction"]
        axis_midpoints.append(point + direction * np.dot(bounds.mean(axis=0) - point, direction))
    translation = axis_midpoints[1] - rotation @ axis_midpoints[0]
    matrix = np.eye(4)
    matrix[:3, :3], matrix[:3, 3] = rotation, translation
    source_length, target_length = np.ptp(source_bounds[:, 1]), np.ptp(target_bounds[:, 0])
    if abs(source_length - target_length) > 1e-9:
        raise ValueError("Skin lengths differ; axial-centre registration needs review")
    return {
        "xyz_m": translation.tolist(), "rpy_deg": [0., 0., 90.], "matrix": matrix.tolist(),
        "from_frame": "standalone_skin_source_CAD", "to_frame": "fixture_assembly_CAD",
        "method": "align equal-radius cylindrical axes and length midpoints while preserving CAD +Z",
        "status": "geometric registration, not measured workpiece calibration",
        "outer_radius_m": source[0]["radius_m"], "inner_radius_m": source[1]["radius_m"],
        "length_m": float(source_length),
        "standalone_width_m": float(np.ptp(source_bounds[:, 0])),
        "embedded_width_m": float(np.ptp(target_bounds[:, 1])),
        "width_difference_m": float(np.ptp(source_bounds[:, 0]) - np.ptp(target_bounds[:, 1])),
        "source_axis_midpoint_m": axis_midpoints[0].tolist(),
        "assembly_axis_midpoint_m": axis_midpoints[1].tolist(),
    }


def bottom_support_plane(shapes):
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.GeomAbs import GeomAbs_Plane
    from OCP.TopAbs import TopAbs_FACE
    from OCP.TopoDS import TopoDS
    levels = []
    for shape in shapes:
        for item in cad.mapped_shapes(shape, TopAbs_FACE):
            surface = BRepAdaptor_Surface(TopoDS.Face_s(item), True)
            if surface.GetType() == GeomAbs_Plane:
                plane = surface.Plane()
                if abs(plane.Axis().Direction().Z()) > 1 - 1e-10:
                    levels.append(plane.Location().Z() * 0.001)
    if not levels:
        raise ValueError("No horizontal fixture support plane was found")
    return float(min(levels))


def convert(source_dir, output_dir, skin_deflection_mm=0.05, fixture_deflection_mm=0.15, angle_rad=0.2):
    tolerances = np.array([skin_deflection_mm, fixture_deflection_mm, angle_rad])
    if not np.isfinite(tolerances).all() or np.any(tolerances <= 0):
        raise ValueError("Tessellation tolerances must be finite and positive")
    source_dir, output_dir = Path(source_dir).resolve(), Path(output_dir).resolve()
    skin_path, assembly_path = source_dir / SKIN_NAME, source_dir / ASSEMBLY_NAME
    source_hashes = {str(path): cad.sha256(path) for path in (skin_path, assembly_path)}
    source_skin, skin_units = cad.read_step(skin_path)
    source_assembly, assembly_units = cad.read_step(assembly_path)
    components = assembly_components(assembly_path)
    embedded = next(item for item in components if item["name"] == EMBEDDED_SKIN_NAME)
    fixtures = [item for item in components if item is not embedded]
    skin_registration = registration(source_skin, embedded["shape"])
    mesh_dir = output_dir / "meshes"
    mesh_dir.mkdir(parents=True, exist_ok=True)
    parts = []
    descriptions = [{"name": "蒙皮加工件3", "instance": None, "shape": source_skin,
                     "id": "skin", "role": "skin", "source": skin_path,
                     "coordinate_frame": "standalone_skin_source_CAD", "deflection_mm": skin_deflection_mm}]
    for component in fixtures:
        identifier, role = FIXTURE_COMPONENTS[component["name"]]
        descriptions.append({**component, "id": identifier, "role": role, "source": assembly_path,
                             "coordinate_frame": "fixture_assembly_CAD", "deflection_mm": fixture_deflection_mm})
    for description in descriptions:
        shape = description["shape"]
        mesh, face_count, omitted, recovered = cad.tessellate(shape, description["deflection_mm"], angle_rad)
        path = mesh_dir / f"{description['id']}.stl"
        temporary = path.with_suffix(".stl.tmp")
        mesh.export(temporary, file_type="stl")
        reloaded = trimesh.load_mesh(temporary, file_type="stl", process=False)
        if len(reloaded.faces) != len(mesh.faces) or not np.isfinite(reloaded.vertices).all():
            raise ValueError("Mesh round-trip validation failed")
        temporary.replace(path)
        parts.append({key: description[key] for key in ("id", "role", "name", "instance", "coordinate_frame", "deflection_mm")})
        parts[-1].update(source=str(description["source"]), mesh_path=path.relative_to(output_dir).as_posix(),
                         mesh_sha256=cad.sha256(path), mesh_bytes=path.stat().st_size,
                         bounds_m=reloaded.bounds.tolist(), cad_bounds_m=cad.cad_bounds(shape).tolist(),
                         vertex_count=len(mesh.vertices), face_count=len(mesh.faces), cad_face_count=face_count,
                         zero_area_faces_omitted=omitted, recovered_planar_faces=recovered, topology=topology(shape))
        print(f"{description['id']}: {len(mesh.faces):,} triangles, {description['coordinate_frame']}", flush=True)
    fixture_bounds = np.array([part["cad_bounds_m"] for part in parts if part["role"] != "skin"])
    fixture_bounds = np.array([fixture_bounds[:, 0].min(axis=0), fixture_bounds[:, 1].max(axis=0)])
    support_z = bottom_support_plane([component["shape"] for component in fixtures])
    xy_center = fixture_bounds.mean(axis=0)[:2]
    skin_bounds = cad.cad_bounds(source_skin)
    corners = np.array([[x, y, z] for x in skin_bounds[:, 0] for y in skin_bounds[:, 1] for z in skin_bounds[:, 2]])
    registered_points = trimesh.transform_points(corners, np.asarray(skin_registration["matrix"]))
    registered_bounds = np.array([registered_points.min(axis=0), registered_points.max(axis=0)])
    normalize_translation = -np.r_[xy_center, support_z]
    manifest = {
        "schema_version": 1, "name": "Standalone skin 3 and three fixtures with curved insert",
        "mesh_coordinate_unit": "m", "reader_coordinate_unit": "mm", "unit_scale": 0.001,
        "sources": [{"path": str(path), "sha256": source_hashes[str(path)],
                     "bytes": path.stat().st_size, "declared_length_units": units,
                     "cad_bounds_m": cad.cad_bounds(shape).tolist(), "topology": topology(shape)}
                    for path, units, shape in ((skin_path, skin_units, source_skin),
                                               (assembly_path, assembly_units, source_assembly))],
        "parts": parts, "skin_registration": skin_registration,
        "excluded_embedded_skin": {
            "name": embedded["name"], "instance": embedded["instance"],
            "cad_bounds_m": cad.cad_bounds(embedded["shape"]).tolist(), "topology": topology(embedded["shape"]),
            "reason": "Named assembly skin 4 is replaced by explicitly requested standalone skin 3; exclude it to avoid two overlapping skins",
            "identical_geometry": False, "width_difference_m": skin_registration["width_difference_m"],
        },
        "layout": {
            "assembly_up_axis": "+Z", "assembly_long_axis": "+X",
            "fixture_support_plane_z_m": support_z,
            "fixture_assembly_cad_bounds_m": fixture_bounds.tolist(),
            "registered_skin_assembly_cad_bounds_m": registered_bounds.tolist(),
            "assembly_xy_center_m": xy_center.tolist(),
            "normalization_translation_m": normalize_translation.tolist(),
            "normalized_fixture_bounds_m": (fixture_bounds + normalize_translation).tolist(),
            "normalized_registered_skin_bounds_m": (registered_bounds + normalize_translation).tolist(),
            "platform_top_height_m": 0.5,
            "assembly_to_centered_platform_xyz_m": (normalize_translation + [0, 0, 0.5]).tolist(),
            "assembly_to_centered_platform_rpy_deg": [0., 0., 0.],
            "suggested_platform_xy_m": (np.ptp(fixture_bounds[:, :2], axis=0) + 0.2).tolist(),
            "note": "Register only the standalone skin first, then apply ONE common layout transform to all components; fixtures need no leveling rotation",
        },
        "tessellation": {"skin_deflection_mm": skin_deflection_mm, "fixture_deflection_mm": fixture_deflection_mm,
                         "angular_deflection_rad": angle_rad, "relative": False, "decimation": "none"},
        "software": {name: importlib.metadata.version(name) for name in
                     ("cadquery-ocp-novtk", "numpy", "trimesh", "shapely", "mapbox-earcut")},
        "total_triangle_count": sum(part["face_count"] for part in parts),
    }
    for path, original_hash in source_hashes.items():
        if cad.sha256(path) != original_hash:
            raise RuntimeError("A source STEP changed during conversion")
    path = output_dir / "geometry_manifest.json"
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)
    print(json.dumps({"manifest": str(path), "skin_registration": skin_registration,
                      "layout": manifest["layout"], "total_triangles": manifest["total_triangle_count"]}, ensure_ascii=False, indent=2), flush=True)
    return manifest


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "assets" / "skin_fixture_configured")
    parser.add_argument("--skin-deflection-mm", type=float, default=0.05)
    parser.add_argument("--fixture-deflection-mm", type=float, default=0.15)
    parser.add_argument("--angle-rad", type=float, default=0.2)
    args = parser.parse_args()
    convert(args.source_dir, args.output_dir, args.skin_deflection_mm, args.fixture_deflection_mm, args.angle_rad)


if __name__ == "__main__":
    main()
