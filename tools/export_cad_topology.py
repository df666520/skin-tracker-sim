"""Export true STEP face wires and analytic features for NumPy-only picking.

Run using D:/gpt/mechanism-editor/.venv/Scripts/python.exe. No source STEP or
render mesh is modified. All coordinates remain in raw CAD metres, matching
the existing skin/tool meshes before their scene registration or flange offset.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import sys

import numpy as np

import convert_kr300_assets as cad


ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    "skin": {
        "step": Path("D:/gpt/仿真布局/梁昊宇重画模型/蒙皮加工件3.STEP"),
        "mesh": ROOT / "assets/skin_fixture_configured/meshes/skin.stl",
        "output": ROOT / "assets/skin_fixture_configured/skin_topology.json",
        "curve_deflection_mm": 0.02, "mesh_deflection_mm": 0.05, "mesh_angle_rad": 0.2,
    },
    "tool": {
        "step": Path("D:/gpt/iPoint3D-suite/Robot_Machining/KR_300_R2700_2/tool_asm2.STEP"),
        "mesh": ROOT / "assets/kr300_r2700_2/meshes/tool_asm2.stl",
        "output": ROOT / "assets/kr300_r2700_2/tool_topology.json",
        "curve_deflection_mm": 0.02, "mesh_deflection_mm": 0.12, "mesh_angle_rad": 0.3,
    },
}


def xyz(value, scale=1.0):
    return (np.array(value.Coord(), dtype=float) * scale).tolist()


def kind_name(value):
    return str(value).split(".")[-1].replace("GeomAbs_", "").replace("Curve", "").replace("Surface", "").lower()


def indexed_shapes(shape, kind):
    from OCP.TopExp import TopExp
    from OCP.TopTools import TopTools_IndexedMapOfShape
    result = TopTools_IndexedMapOfShape()
    TopExp.MapShapes_s(shape, kind, result)
    return result


def edge_record(edge, identifier, tolerance_mm):
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.BRepGProp import BRepGProp
    from OCP.GCPnts import GCPnts_QuasiUniformDeflection
    from OCP.GeomAbs import GeomAbs_Circle, GeomAbs_Ellipse, GeomAbs_Line
    from OCP.GProp import GProp_GProps
    from OCP.TopExp import TopExp
    if BRep_Tool.Degenerated_s(edge):
        vertex = TopExp.FirstVertex_s(edge)
        point = xyz(BRep_Tool.Pnt_s(vertex), 0.001)
        return {"id": identifier, "kind": "degenerate", "points_m": [point], "closed": True,
                "length_m": 0., "polyline_length_m": 0., "geometry": {}, "degenerate": True}
    curve = BRepAdaptor_Curve(edge)
    first, last = float(curve.FirstParameter()), float(curve.LastParameter())
    kind = kind_name(curve.GetType())
    sampler = GCPnts_QuasiUniformDeflection(curve, tolerance_mm)
    if not sampler.IsDone() or sampler.NbPoints() < 2:
        raise ValueError(f"Cannot sample CAD edge {identifier}")
    points = np.array([sampler.Value(i).Coord() for i in range(1, sampler.NbPoints() + 1)]) * 0.001
    geometry = {"parameter_start": first, "parameter_end": last}
    if curve.GetType() == GeomAbs_Line:
        line = curve.Line()
        geometry.update(point_m=xyz(line.Location(), 0.001), direction=xyz(line.Direction()))
    elif curve.GetType() in (GeomAbs_Circle, GeomAbs_Ellipse):
        conic = curve.Circle() if curve.GetType() == GeomAbs_Circle else curve.Ellipse()
        geometry.update(center_m=xyz(conic.Location(), 0.001), axis=xyz(conic.Axis().Direction()),
                        x_direction=xyz(conic.Position().XDirection()), y_direction=xyz(conic.Position().YDirection()))
        if curve.GetType() == GeomAbs_Circle:
            geometry["radius_m"] = float(conic.Radius()) * 0.001
        else:
            geometry.update(major_radius_m=float(conic.MajorRadius()) * 0.001,
                            minor_radius_m=float(conic.MinorRadius()) * 0.001)
    properties = GProp_GProps()
    BRepGProp.LinearProperties_s(edge, properties)
    return {"id": identifier, "kind": kind, "points_m": points.tolist(),
            "closed": bool(np.linalg.norm(points[0] - points[-1]) < 1e-8),
            "length_m": float(abs(properties.Mass())) * 0.001,
            "polyline_length_m": float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum()),
            "geometry": geometry, "degenerate": False}


def surface_record(face):
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.GeomAbs import GeomAbs_Cylinder, GeomAbs_Plane, GeomAbs_Cone, GeomAbs_Sphere, GeomAbs_Torus
    from OCP.TopAbs import TopAbs_REVERSED
    surface = BRepAdaptor_Surface(face, True)
    kind = surface.GetType()
    result = {"kind": kind_name(kind)}
    normal = None
    if kind == GeomAbs_Plane:
        plane = surface.Plane()
        normal = np.array(plane.Axis().Direction().Coord())
        if face.Orientation() == TopAbs_REVERSED:
            normal *= -1
        normal = normal.tolist()
        result.update(point_m=xyz(plane.Location(), 0.001), normal=normal)
    elif kind in (GeomAbs_Cylinder, GeomAbs_Cone, GeomAbs_Torus):
        geometry = surface.Cylinder() if kind == GeomAbs_Cylinder else surface.Cone() if kind == GeomAbs_Cone else surface.Torus()
        result.update(point_m=xyz(geometry.Axis().Location(), 0.001), axis=xyz(geometry.Axis().Direction()))
        if kind == GeomAbs_Cylinder:
            result["radius_m"] = float(geometry.Radius()) * 0.001
        elif kind == GeomAbs_Cone:
            result.update(reference_radius_m=float(geometry.RefRadius()) * 0.001,
                          semi_angle_rad=float(geometry.SemiAngle()))
        else:
            result.update(major_radius_m=float(geometry.MajorRadius()) * 0.001,
                          minor_radius_m=float(geometry.MinorRadius()) * 0.001)
    elif kind == GeomAbs_Sphere:
        sphere = surface.Sphere()
        result.update(center_m=xyz(sphere.Location(), 0.001), radius_m=float(sphere.Radius()) * 0.001)
    return result, normal


def wire_record(wire, face, edge_map, edges, normal=None, inner=False):
    from OCP.BRep import BRep_Tool
    from OCP.BRepTools import BRepTools_WireExplorer
    from OCP.TopAbs import TopAbs_REVERSED
    explorer = BRepTools_WireExplorer(wire, face)
    references = []
    while explorer.More():
        edge = explorer.Current()
        index = edge_map.FindIndex(edge) - 1
        if index < 0:
            raise ValueError("Wire references an unmapped CAD edge")
        references.append((index, edge.Orientation() == TopAbs_REVERSED, bool(BRep_Tool.IsClosed_s(edge, face))))
        explorer.Next()
    if not references:
        raise ValueError("Empty CAD face wire")

    def assemble(refs):
        points, ranges = [], []
        for index, reverse, seam in refs:
            samples = np.array(edges[index]["points_m"])
            if reverse:
                samples = samples[::-1]
            start = max(len(points) - 1, 0)
            if points:
                gap = np.linalg.norm(np.asarray(points[-1]) - samples[0])
                if gap > 1e-6:
                    raise ValueError(f"CAD edge ordering is discontinuous ({gap:g} m)")
                points.extend(samples[1:].tolist())
            else:
                points.extend(samples.tolist())
            ranges.append({"edge_id": edges[index]["id"], "start": start,
                           "end": len(points) - 1, "reversed": reverse, "seam": seam})
        if np.linalg.norm(np.asarray(points[0]) - points[-1]) > 1e-6:
            raise ValueError("CAD face boundary did not close")
        points[-1] = points[0].copy()
        return np.asarray(points), ranges

    points, ranges = assemble(references)
    if normal is not None and len(points) > 2:
        vector_area = np.cross(points[:-1], points[1:]).sum(axis=0)
        desired_sign = -1 if inner else 1
        if desired_sign * np.dot(vector_area, normal) < -1e-15:
            references = [(index, not reverse, seam) for index, reverse, seam in references[::-1]]
            points, ranges = assemble(references)
    return {"points_m": points.tolist(), "edge_ids": [edges[index]["id"] for index, _, _ in references],
            "edge_reversed": [reverse for _, reverse, _ in references], "edge_point_ranges": ranges,
            "closed": True, "length_m": float(sum(edges[index]["length_m"] for index, _, _ in references)),
            "polyline_length_m": float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum()),
            "orientation": "outer CCW / inner CW relative to oriented planar face normal; otherwise native CAD wire order"}


def export_model(name, spec):
    from OCP.BRep import BRep_Tool
    from OCP.BRepGProp import BRepGProp
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.BRepTools import BRepTools
    from OCP.GProp import GProp_GProps
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_REVERSED, TopAbs_WIRE
    from OCP.TopLoc import TopLoc_Location
    from OCP.TopoDS import TopoDS
    source, mesh_path, output = Path(spec["step"]), Path(spec["mesh"]), Path(spec["output"])
    source_hash, mesh_hash = cad.sha256(source), cad.sha256(mesh_path)
    shape, units = cad.read_step(source)
    edge_map, face_map = indexed_shapes(shape, TopAbs_EDGE), indexed_shapes(shape, TopAbs_FACE)
    edges = [edge_record(TopoDS.Edge_s(edge_map.FindKey(i)), f"e{i:04d}", spec["curve_deflection_mm"])
             for i in range(1, edge_map.Extent() + 1)]
    mesher = BRepMesh_IncrementalMesh(shape, spec["mesh_deflection_mm"], False, spec["mesh_angle_rad"], True)
    if not mesher.IsDone():
        raise ValueError("CAD picker mesh triangulation failed")
    faces, vertices, triangles, triangle_faces = [], [], [], []
    for index in range(1, face_map.Extent() + 1):
        face = TopoDS.Face_s(face_map.FindKey(index))
        surface, normal = surface_record(face)
        outer = BRepTools.OuterWire_s(face)
        properties = GProp_GProps()
        BRepGProp.SurfaceProperties_s(face, properties)
        inner = [wire for wire in cad.mapped_shapes(face, TopAbs_WIRE) if not wire.IsSame(outer)]
        identifier = f"f{index:04d}"
        faces.append({"id": identifier, "label": f"Face {index:03d} · {surface['kind']}",
                      "orientation": "reversed" if face.Orientation() == TopAbs_REVERSED else "forward",
                      "surface": surface, "normal": normal, "area_m2": float(abs(properties.Mass())) * 1e-6,
                      "centroid_m": xyz(properties.CentreOfMass(), 0.001), "bounds_m": cad.cad_bounds(face).tolist(),
                      "outer_wire": wire_record(outer, face, edge_map, edges, normal),
                      "inner_wires": [wire_record(TopoDS.Wire_s(wire), face, edge_map, edges, normal, True) for wire in inner]})
        placement = TopLoc_Location()
        triangulation = BRep_Tool.Triangulation_s(face, placement)
        if triangulation is None or triangulation.NbTriangles() == 0:
            raise ValueError(f"CAD face {identifier} has no picker triangles")
        offset = len(vertices)
        transform = placement.Transformation()
        for i in range(1, triangulation.NbNodes() + 1):
            vertices.append(xyz(triangulation.Node(i).Transformed(transform), 0.001))
        triangle_start = len(triangles)
        for i in range(1, triangulation.NbTriangles() + 1):
            a, b, c = triangulation.Triangle(i).Get()
            if face.Orientation() == TopAbs_REVERSED:
                b, c = c, b
            triangles.append([offset + a - 1, offset + b - 1, offset + c - 1])
            triangle_faces.append(index - 1)
        faces[-1]["picker_triangle_range"] = [triangle_start, len(triangles)]
    output.parent.mkdir(parents=True, exist_ok=True)
    picker_path = output.with_name(output.stem + "_picker.npz")
    temporary_picker = picker_path.with_suffix(".npz.tmp")
    with temporary_picker.open("wb") as stream:
        np.savez_compressed(stream, vertices_m=np.asarray(vertices, dtype=np.float64),
                            triangles=np.asarray(triangles, dtype=np.int32),
                            face_indices=np.asarray(triangle_faces, dtype=np.int32))
    temporary_picker.replace(picker_path)
    topology = {"schema_version": 1, "model": name, "coordinate_unit": "m", "coordinate_frame": "source_cad",
                "source": {"step_path": str(source.resolve()), "step_sha256": source_hash,
                           "mesh_path": Path(os.path.relpath(mesh_path, output.parent)).as_posix(), "mesh_sha256": mesh_hash,
                           "declared_length_units": units, "reader_coordinate_unit": "mm", "unit_scale": 0.001},
                "bounds_m": cad.cad_bounds(shape).tolist(), "edges": edges, "faces": faces,
                "curve_sampling": {"deflection_mm": spec["curve_deflection_mm"],
                                   "canonical_edge_order": "increasing underlying curve parameter",
                                   "wire_order": "edge_reversed determines traversal of canonical edge samples"},
                "picker_mesh": {"path": picker_path.name, "sha256": cad.sha256(picker_path),
                                "vertex_count": len(vertices), "triangle_count": len(triangles),
                                "face_indices": "zero-based indices into faces array", "coordinate_frame": "source_cad",
                                "deflection_mm": spec["mesh_deflection_mm"], "angular_deflection_rad": spec["mesh_angle_rad"]},
                "software": {"cadquery-ocp-novtk": importlib.metadata.version("cadquery-ocp-novtk")},
                "notes": ["Boundaries come from STEP topology, never mesh triangle edges.",
                          "Periodic-surface seam edges are real topological seams, marked seam in edge_point_ranges.",
                          "Tool remains in raw CAD metres; do not subtract flange position twice."]}
    if cad.sha256(source) != source_hash or cad.sha256(mesh_path) != mesh_hash:
        raise RuntimeError("Source STEP or render mesh changed during topology export")
    temporary_json = output.with_suffix(".json.tmp")
    temporary_json.write_text(json.dumps(topology, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary_json.replace(output)
    print(f"{name}: {len(faces)} faces, {len(edges)} edges, {len(triangles)} picker triangles -> {output}", flush=True)
    return topology


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["skin", "tool", "all"], default="all")
    args = parser.parse_args()
    for name in (["skin", "tool"] if args.model == "all" else [args.model]):
        export_model(name, MODELS[name])


if __name__ == "__main__":
    main()
