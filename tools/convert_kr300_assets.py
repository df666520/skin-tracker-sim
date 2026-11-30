"""Reproduce metre meshes from iPoint3D's eight original KR300 STEP assets.

The input STEP files are only read. Their assembly locations and common CAD
zero-pose coordinates remain intact; no recentering, mounting or joint offset
is baked into the mesh. The caller supplies those transforms in its URDF.

Available local runtime (OCP + numpy + trimesh + shapely + mapbox-earcut):
    D:/gpt/mechanism-editor/.venv/Scripts/python.exe tools/convert_kr300_assets.py
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import time

import numpy as np
import trimesh


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = Path("D:/gpt/iPoint3D-suite/Robot_Machining/KR_300_R2700_2")
FILES = tuple(f"KR300_{index}.STEP" for index in range(1, 8)) + ("tool_asm2.STEP",)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def mapped_shapes(shape, kind):
    from OCP.TopExp import TopExp
    from OCP.TopTools import TopTools_IndexedMapOfShape
    indexed = TopTools_IndexedMapOfShape()
    TopExp.MapShapes_s(shape, kind, indexed)
    return [indexed.FindKey(i) for i in range(1, indexed.Extent() + 1)]


def cad_bounds(shape):
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib
    box = Bnd_Box()
    BRepBndLib.AddOptimal_s(shape, box, False, False)
    bounds = np.asarray(box.Get(), dtype=float).reshape(2, 3) * 0.001
    if not np.all(np.isfinite(bounds)):
        raise ValueError("STEP has invalid bounds")
    return bounds


def read_step(source):
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.STEPControl import STEPControl_Reader
    from OCP.TColStd import TColStd_SequenceOfAsciiString
    reader = STEPControl_Reader()
    if reader.ReadFile(str(source)) != IFSelect_RetDone:
        raise ValueError(f"Cannot read STEP: {source}")
    length, angle, solid_angle = (TColStd_SequenceOfAsciiString() for _ in range(3))
    reader.FileUnits(length, angle, solid_angle)
    units = [length.Value(i).ToCString() for i in range(1, length.Length() + 1)]
    # OCCT's setting is millimetres per internal coordinate, regardless of the
    # file's declared units. Transfer assembly roots after selecting millimetres.
    reader.SetSystemLengthUnit(1.0)
    if reader.TransferRoots() == 0:
        raise ValueError(f"STEP has no transferable root: {source}")
    shape = reader.OneShape()
    if shape.IsNull():
        raise ValueError(f"STEP transferred an empty shape: {source}")
    return shape, units


def planar_wire_mesh(face, tolerance_mm):
    """Recover a planar trim that OCCT cannot mesh, including touching holes.

    The source CAD is untouched. Sample the actual 3-D boundary curves, project
    to their exact supporting plane, subtract the inner loops, and triangulate
    the resulting planar region. The measured CAD area must agree within the
    approximation tolerance; otherwise fail instead of filling missing holes.
    """
    from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
    from OCP.BRepGProp import BRepGProp
    from OCP.BRepTools import BRepTools, BRepTools_WireExplorer
    from OCP.GCPnts import GCPnts_QuasiUniformDeflection
    from OCP.GeomAbs import GeomAbs_Plane
    from OCP.GProp import GProp_GProps
    from OCP.TopAbs import TopAbs_REVERSED, TopAbs_WIRE
    from OCP.TopoDS import TopoDS
    from shapely import make_valid
    from shapely.geometry import Polygon
    from shapely.ops import unary_union

    surface = BRepAdaptor_Surface(face, True)
    if surface.GetType() != GeomAbs_Plane:
        raise ValueError("Unmeshed face is not planar; automatic planar fallback is unsafe")
    plane = surface.Plane()
    origin = np.array(plane.Location().Coord())
    u = np.array(plane.Position().XDirection().Coord())
    v = np.array(plane.Position().YDirection().Coord())
    outer = BRepTools.OuterWire_s(face)
    outside, inside = None, []
    boundary_tolerance = min(tolerance_mm, 0.005)
    for item in mapped_shapes(face, TopAbs_WIRE):
        wire = TopoDS.Wire_s(item)
        points = []
        explorer = BRepTools_WireExplorer(wire, face)
        while explorer.More():
            edge = explorer.Current()
            curve = BRepAdaptor_Curve(edge)
            sampler = GCPnts_QuasiUniformDeflection(curve, boundary_tolerance)
            if not sampler.IsDone() or sampler.NbPoints() < 2:
                raise ValueError("Cannot sample a planar trim boundary")
            samples = [np.array(sampler.Value(i).Coord()) for i in range(1, sampler.NbPoints() + 1)]
            if edge.Orientation() == TopAbs_REVERSED:
                samples.reverse()
            points.extend(samples[:-1])
            explorer.Next()
        if len(points) < 3:
            raise ValueError("Planar trim loop has fewer than three points")
        points = np.asarray(points) - origin
        if np.max(np.abs(points @ np.cross(u, v))) > 1e-5:
            raise ValueError("Boundary does not lie on its supporting plane")
        polygon = make_valid(Polygon(np.column_stack((points @ u, points @ v))))
        if wire.IsSame(outer):
            outside = polygon
        else:
            inside.append(polygon)
    if outside is None:
        raise ValueError("Planar face has no identifiable outer boundary")
    region = outside.difference(unary_union(inside)) if inside else outside
    properties = GProp_GProps()
    BRepGProp.SurfaceProperties_s(face, properties)
    cad_area = abs(properties.Mass())
    if not region.is_valid or region.is_empty or abs(region.area - cad_area) > max(0.005 * cad_area, 1e-5):
        raise ValueError(f"Planar trim recovery area mismatch: CAD={cad_area:g}, polygon={region.area:g} mm2")
    polygons = [region] if region.geom_type == "Polygon" else list(region.geoms)
    vertices, triangles = [], []
    for polygon in polygons:
        if polygon.geom_type != "Polygon" or polygon.area < 1e-10:
            continue
        xy, faces = trimesh.creation.triangulate_polygon(polygon, engine="earcut")
        if not len(faces):
            raise ValueError("Planar fallback produced no triangles")
        # Earcut is expected to conserve the full trimmed polygon, including holes.
        triangles_xy = xy[faces]
        a, b = triangles_xy[:, 1] - triangles_xy[:, 0], triangles_xy[:, 2] - triangles_xy[:, 0]
        signed = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
        if abs(np.abs(signed).sum() / 2 - polygon.area) > max(1e-7 * polygon.area, 1e-7):
            raise ValueError("Planar triangulation does not conserve trimmed area")
        faces = faces.copy()
        reverse = signed < 0
        faces[reverse] = faces[reverse][:, [0, 2, 1]]
        if face.Orientation() == TopAbs_REVERSED:
            faces = faces[:, [0, 2, 1]]
        offset = len(vertices)
        vertices.extend((origin + xy[:, :1] * u + xy[:, 1:] * v) * 0.001)
        triangles.extend(faces + offset)
    record = {"method": "planar CAD boundary sampling + outer-minus-inner polygon + earcut",
              "boundary_deflection_mm": boundary_tolerance, "cad_area_mm2": float(cad_area),
              "triangulated_area_mm2": float(region.area),
              "relative_area_difference": float(abs(region.area - cad_area) / max(cad_area, 1e-12)),
              "bounds_m": cad_bounds(face).tolist(), "triangle_count": len(triangles)}
    return vertices, triangles, record


def tessellate(shape, deflection_mm, angular_deflection_rad):
    from OCP.BRep import BRep_Tool
    from OCP.BRepGProp import BRepGProp
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.GProp import GProp_GProps
    from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED
    from OCP.TopLoc import TopLoc_Location
    from OCP.TopoDS import TopoDS
    mesher = BRepMesh_IncrementalMesh(shape, deflection_mm, False, angular_deflection_rad, True)
    if not mesher.IsDone():
        raise ValueError("OCCT tessellation did not complete")
    vertices, triangles, omitted, recovered = [], [], 0, []
    faces = mapped_shapes(shape, TopAbs_FACE)
    for item in faces:
        face = TopoDS.Face_s(item)
        location = TopLoc_Location()
        triangulation = BRep_Tool.Triangulation_s(face, location)
        if triangulation is None or triangulation.NbTriangles() == 0:
            properties = GProp_GProps()
            BRepGProp.SurfaceProperties_s(face, properties)
            if abs(properties.Mass()) > 1e-8:
                recovered_vertices, recovered_faces, record = planar_wire_mesh(face, deflection_mm)
                triangles.extend(np.asarray(recovered_faces) + len(vertices))
                vertices.extend(recovered_vertices)
                recovered.append(record)
                print(f"    Recovered planar face: {record['triangle_count']} triangles, "
                      f"area difference {record['relative_area_difference']:.3%}", flush=True)
                continue
            omitted += 1
            continue
        placement = location.Transformation()
        offset = len(vertices)
        for index in range(1, triangulation.NbNodes() + 1):
            point = triangulation.Node(index).Transformed(placement)
            vertices.append((point.X() * 0.001, point.Y() * 0.001, point.Z() * 0.001))
        reversed_face = face.Orientation() == TopAbs_REVERSED
        for index in range(1, triangulation.NbTriangles() + 1):
            a, b, c = triangulation.Triangle(index).Get()
            if reversed_face:
                b, c = c, b
            triangles.append((offset + a - 1, offset + b - 1, offset + c - 1))
    mesh = trimesh.Trimesh(vertices=vertices, faces=triangles, process=True)
    if not len(mesh.faces) or not np.all(np.isfinite(mesh.vertices)):
        raise ValueError("No valid finite triangle mesh was produced")
    return mesh, len(faces), omitted, recovered


def reference_surfaces(shape):
    """Record geometric evidence, never label a bounding box as calibrated TCP."""
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.BRepGProp import BRepGProp
    from OCP.GeomAbs import GeomAbs_Cylinder, GeomAbs_Plane
    from OCP.GProp import GProp_GProps
    from OCP.TopAbs import TopAbs_FACE
    from OCP.TopoDS import TopoDS
    planes, cylinders = [], []
    for item in mapped_shapes(shape, TopAbs_FACE):
        face = TopoDS.Face_s(item)
        surface = BRepAdaptor_Surface(face, True)
        kind = surface.GetType()
        if kind not in (GeomAbs_Plane, GeomAbs_Cylinder):
            continue
        geometry = surface.Plane() if kind == GeomAbs_Plane else surface.Cylinder()
        axis = geometry.Axis()
        direction = np.array(axis.Direction().Coord(), dtype=float)
        point = np.array(axis.Location().Coord(), dtype=float) * 0.001
        properties = GProp_GProps()
        BRepGProp.SurfaceProperties_s(face, properties)
        record = {"point_m": point.tolist(), "direction": direction.tolist(),
                  "area_m2": float(abs(properties.Mass()) * 1e-6),
                  "bounds_m": cad_bounds(face).tolist()}
        if kind == GeomAbs_Cylinder:
            record["radius_m"] = float(geometry.Radius() * 0.001)
            cylinders.append(record)
        else:
            planes.append(record)
    return {"largest_planes": sorted(planes, key=lambda p: -p["area_m2"])[:12],
            "largest_cylinders": sorted(cylinders, key=lambda p: -p["area_m2"])[:12],
            "status": "CAD geometry candidates only; mounting frame/TCP require explicit definition"}


def convert(source_dir, output_dir, deflection_mm=0.5, tool_deflection_mm=0.12, angle_rad=0.3):
    source_dir, output_dir = Path(source_dir).resolve(), Path(output_dir).resolve()
    settings = np.asarray([deflection_mm, tool_deflection_mm, angle_rad], dtype=float)
    if not np.all(np.isfinite(settings)) or np.any(settings <= 0):
        raise ValueError("Tessellation tolerances must be finite and positive")
    sources = [source_dir / name for name in FILES]
    for source in sources:
        if not source.is_file():
            raise FileNotFoundError(source)
    mesh_dir = output_dir / "meshes"
    mesh_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema_version": 1, "robot": "KUKA KR300 R2700-2 (original iPoint3D CAD assets)",
        "source_directory": str(source_dir),
        "coordinate_system": "Original shared CAD root at internal simulation joint angles [0,0,0,0,0,0]",
        "source_length_unit": "Declared by each STEP; OCCT transfer explicitly normalized to mm",
        "output_length_unit": "m", "coordinate_scale": 0.001,
        "tessellation": {"robot_deflection_mm": float(deflection_mm),
                         "tool_deflection_mm": float(tool_deflection_mm),
                         "angular_deflection_rad": float(angle_rad), "relative": False,
                         "decimation": "none"},
        "software": {name: importlib.metadata.version(name)
                     for name in ("cadquery-ocp-novtk", "numpy", "trimesh", "shapely", "mapbox-earcut")},
        "source_loader": "Robot_Machining/robot_machining.py:load_step_files_async",
        "tcp_status": "Not defined by this conversion; do not infer calibrated TCP from a bounding box",
        "parts": [],
    }
    for index, source in enumerate(sources):
        started = time.perf_counter()
        print(f"[{index + 1}/8] Reading {source.name}", flush=True)
        source_hash = sha256(source)
        shape, units = read_step(source)
        from OCP.TopAbs import TopAbs_FACE, TopAbs_SHELL, TopAbs_SOLID
        topology = {"solids": len(mapped_shapes(shape, TopAbs_SOLID)),
                    "shells": len(mapped_shapes(shape, TopAbs_SHELL)),
                    "faces": len(mapped_shapes(shape, TopAbs_FACE))}
        original_bounds = cad_bounds(shape)
        tolerance = tool_deflection_mm if source.name == "tool_asm2.STEP" else deflection_mm
        mesh, face_count, omitted, recovered = tessellate(shape, tolerance, angle_rad)
        destination = mesh_dir / (source.stem + ".stl")
        temporary = destination.with_suffix(".stl.tmp")
        mesh.export(temporary, file_type="stl")
        temporary.replace(destination)
        reloaded = trimesh.load_mesh(destination, process=False)
        if len(reloaded.faces) != len(mesh.faces) or not np.all(np.isfinite(reloaded.vertices)):
            raise ValueError(f"Export round-trip failed: {destination}")
        if sha256(source) != source_hash:
            raise RuntimeError(f"Source changed during conversion: {source}")
        part = {"id": source.stem, "source": str(source), "source_sha256": source_hash,
                "source_bytes": source.stat().st_size, "source_declared_length_units": units,
                "reader_coordinate_unit": "mm", "mesh_coordinate_unit": "m",
                "mesh_path": destination.relative_to(output_dir).as_posix(),
                "mesh_sha256": sha256(destination), "mesh_bytes": destination.stat().st_size,
                "bounds_m": reloaded.bounds.tolist(), "cad_bounds_m": original_bounds.tolist(),
                "vertex_count": int(len(mesh.vertices)), "face_count": int(len(mesh.faces)),
                "cad_face_count": face_count, "zero_area_faces_omitted": omitted,
                "recovered_planar_faces": recovered,
                "topology": topology, "deflection_mm": float(tolerance),
                "actuated_prefix_count": min(index, 6),
                "role": "fixed_base" if index == 0 else "tool_assembly" if index == 7 else f"arm_link_{index}"}
        if index in (6, 7):
            part["reference_geometry"] = reference_surfaces(shape)
        manifest["parts"].append(part)
        print(f"    {len(mesh.faces):,} triangles; bounds(m)={np.round(reloaded.bounds, 6).tolist()}; "
              f"{time.perf_counter() - started:.1f}s", flush=True)
    bounds = np.asarray([part["bounds_m"] for part in manifest["parts"]])
    manifest["bounds_m"] = [bounds[:, 0].min(axis=0).tolist(), bounds[:, 1].max(axis=0).tolist()]
    manifest["total_triangle_count"] = sum(part["face_count"] for part in manifest["parts"])
    path = output_dir / "geometry_manifest.json"
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)
    print(f"Wrote {path} ({manifest['total_triangle_count']:,} total triangles)", flush=True)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "assets" / "kr300_r2700_2")
    parser.add_argument("--deflection-mm", type=float, default=0.5)
    parser.add_argument("--tool-deflection-mm", type=float, default=0.12)
    parser.add_argument("--angle-rad", type=float, default=0.3)
    args = parser.parse_args()
    convert(args.source_dir, args.output_dir, args.deflection_mm, args.tool_deflection_mm, args.angle_rad)


if __name__ == "__main__":
    main()
