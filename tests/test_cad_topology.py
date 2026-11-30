"""True CAD boundaries, finite-face picking, and conservative path sampling."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from numpy.testing import assert_allclose

from skin_tracker.cad_topology import (
    load_picker_mesh, load_topology, nearest_face, nearest_polyline, resample_polyline,
)


ROOT = Path(__file__).resolve().parents[1]
SKIN = ROOT / "assets/skin_fixture_configured/skin_topology.json"
TOOL = ROOT / "assets/kr300_r2700_2/tool_topology.json"


class PathGeometryTests(unittest.TestCase):
    def test_fixed_stations_retain_corners_without_shortcuts(self):
        path = np.array([[0., 0., 0.], [.7, 0, 0], [.7, .7, 0]])
        sampled = resample_polyline(path, .5)
        assert_allclose(sampled, [[0, 0, 0], [.5, 0, 0], [.7, 0, 0], [.7, .3, 0], [.7, .7, 0]])
        self.assertLessEqual(np.linalg.norm(np.diff(sampled, axis=0), axis=1).max(), .5 + 1e-12)
        for point in path:
            self.assertTrue(np.any(np.all(np.isclose(sampled, point), axis=1)))

    def test_closed_path_has_one_closing_endpoint_and_preserves_original_order(self):
        path = np.array([[0., 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]])
        sampled = resample_polyline(path, .3, closed=True)
        assert_allclose(sampled[0], sampled[-1])
        self.assertEqual(np.sum(np.linalg.norm(sampled - sampled[0], axis=1) < 1e-12), 2)
        assert_allclose(resample_polyline(np.vstack((path, path[0])), .3, closed=True), sampled)
        self.assertAlmostEqual(np.linalg.norm(np.diff(sampled, axis=0), axis=1).sum(), 4)

    def test_spacing_near_a_vertex_does_not_create_numerical_duplicates(self):
        corner = .3 + 2e-16
        path = [[0,0,0],[corner,0,0],[corner,.2,0],[0,.2,0],[0,0,2e-14]]
        sampled = resample_polyline(path,.1,closed=True)
        self.assertTrue(np.all(np.linalg.norm(np.diff(sampled,axis=0),axis=1)>1e-12))
        self.assertTrue(np.any(np.all(sampled==[corner,0,0],axis=1)))
        assert_allclose(sampled[0],sampled[-1],atol=0,rtol=0)

    def test_duplicate_points_and_short_edges_are_safe(self):
        path = [[0, 0, 0], [0, 0, 0], [.001, 0, 0], [.001, .002, 0]]
        assert_allclose(resample_polyline(path, 1), [[0, 0, 0], [.001, 0, 0], [.001, .002, 0]])
        nearest = nearest_polyline(path, [.002, .001, 0])
        assert_allclose(nearest["point_m"], [.001, .001, 0])
        self.assertEqual(nearest["segment_index"], 2)
        self.assertAlmostEqual(nearest["arc_length_m"], .002)
        with self.assertRaises(ValueError):
            resample_polyline([[0, 0, 0], [0, 0, 0]], .01)

    def test_nearest_polyline_clamps_and_includes_closing_segment(self):
        path = [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]]
        result = nearest_polyline(path, [-.2, .4, .3], closed=True)
        assert_allclose(result["point_m"], [0, .4, 0])
        self.assertEqual(result["segment_index"], 3)
        self.assertAlmostEqual(result["t"], .6)
        self.assertAlmostEqual(result["arc_length_m"], 3.6)
        self.assertAlmostEqual(result["distance_m"], np.hypot(.2, .3))
        assert_allclose(nearest_polyline([[0, 0, 0], [1, 0, 0]], [2, 3, 0])["point_m"], [1, 0, 0])

    def test_invalid_spacing_and_path_sizes_do_not_allocate_unbounded_arrays(self):
        for spacing in (0, -1, np.nan, np.inf, 1e-100):
            with self.subTest(spacing=spacing), self.assertRaises(ValueError):
                resample_polyline([[0, 0, 0], [1, 0, 0]], spacing)
        with self.assertRaises(ValueError):
            nearest_polyline([[0, 0, 0], [np.nan, 0, 0]], [0, 0, 0])

    def test_nearest_face_uses_trimmed_triangles_not_infinite_supporting_plane(self):
        topology = {"faces": [{"id": "near_infinite_plane"}, {"id": "actual_finite_face"}]}
        picker = {"vertices_m": np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0],
                                            [9, 0, .1], [11, 0, .1], [9, 2, .1]], dtype=float),
                  "triangles": np.array([[0, 1, 2], [3, 4, 5]]), "face_indices": np.array([0, 1])}
        result = nearest_face(topology, picker, [9.5, .2, .001])
        self.assertEqual(result["face_id"], "actual_finite_face")
        assert_allclose(result["point_m"], [9.5, .2, .1])
        self.assertAlmostEqual(result["distance_m"], .099)
        # Outside a triangle, closest finite edge wins rather than its plane projection.
        result = nearest_face(topology, picker, [2, 0, 0])
        assert_allclose(result["point_m"], [1, 0, 0])
        self.assertEqual(result["face_index"], 0)

    def test_face_hole_is_not_filled_by_picking(self):
        vertices = np.array([[-1,-1,0],[1,-1,0],[1,1,0],[-1,1,0],
                             [-.5,-.5,0],[.5,-.5,0],[.5,.5,0],[-.5,.5,0],
                             [-.4,-.4,.2],[.4,-.4,.2],[0,.4,.2]])
        ring = [[0,1,5],[0,5,4],[1,2,6],[1,6,5],[2,3,7],[2,7,6],[3,0,4],[3,4,7]]
        picker = {"vertices_m": vertices, "triangles": np.array([*ring,[8,9,10]]),
                  "face_indices": np.array([0]*8+[1])}
        topology = {"faces": [{"id": "perforated_face"},{"id": "face_behind_hole"}]}
        result = nearest_face(topology,picker,[0,0,.01])
        self.assertEqual(result["face_id"],"face_behind_hole")
        self.assertAlmostEqual(result["distance_m"],.19)


class ExportedTopologyTests(unittest.TestCase):
    def test_skin_has_true_six_face_twelve_edge_boundaries_without_mesh_diagonals(self):
        data = load_topology(SKIN)
        self.assertEqual(len(data["faces"]), 6)
        self.assertEqual(len(data["edges"]), 12)
        self.assertEqual(sum(face["surface"]["kind"] == "cylinder" for face in data["faces"]), 2)
        edges = {edge["id"]: edge for edge in data["edges"]}
        for face in data["faces"]:
            wire = face["outer_wire"]
            self.assertEqual(len(wire["edge_ids"]), 4)
            points = np.asarray(wire["points_m"])
            assert_allclose(points[0], points[-1], atol=1e-14)
            for item in wire["edge_point_ranges"]:
                expected = np.asarray(edges[item["edge_id"]]["points_m"])
                if item["reversed"]:
                    expected = expected[::-1]
                assert_allclose(points[item["start"]:item["end"]+1], expected, atol=1e-8)
            if face["normal"] is not None:
                oriented_area = np.cross(points[:-1], points[1:]).sum(axis=0)
                self.assertGreater(np.dot(oriented_area, face["normal"]), 0)

    def test_real_face_picker_recovers_each_skin_face_and_boundaries(self):
        data = load_topology(SKIN)
        picker = load_picker_mesh(SKIN, data)
        for index, face in enumerate(data["faces"]):
            triangle_index = int(np.flatnonzero(picker["face_indices"] == index)[0])
            triangle = picker["vertices_m"][picker["triangles"][triangle_index]]
            result = nearest_face(data, picker, triangle.mean(axis=0))
            self.assertEqual(result["face_id"], face["id"])
            self.assertLess(result["distance_m"], 1e-10)
        assert_allclose(picker["vertices_m"].min(axis=0), [-.27,-.75,0], atol=5e-5)
        assert_allclose(picker["vertices_m"].max(axis=0), [.27,.75,.08451335548663434], atol=5e-5)

    def test_all_real_skin_outer_wires_at_five_mm_have_no_duplicate_steps(self):
        data=load_topology(SKIN)
        for face in data['faces']:
            with self.subTest(face=face['id']):
                points=np.asarray(face['outer_wire']['points_m'])
                sampled=resample_polyline(points,.005,closed=True)
                lengths=np.linalg.norm(np.diff(sampled,axis=0),axis=1)
                self.assertTrue(np.all(lengths>1e-12))
                self.assertLessEqual(float(lengths.max()),.005+2e-12)
                assert_allclose(sampled[0],sampled[-1],atol=0,rtol=0)
                # At least all original CAD corners survive within rounding.
                for point in points:
                    self.assertLess(float(np.linalg.norm(sampled-point,axis=1).min()),1e-11)

    def test_tool_analytic_circles_and_cylinders_remain_in_raw_cad_metres(self):
        data = load_topology(TOOL)
        self.assertEqual(len(data["faces"]),239)
        self.assertEqual(len(data["edges"]),639)
        for edge in data["edges"]:
            if edge["kind"] != "circle":
                continue
            geometry = edge["geometry"]
            delta = np.asarray(edge["points_m"]) - geometry["center_m"]
            assert_allclose(delta @ geometry["axis"],0,atol=1e-10)
            assert_allclose(np.linalg.norm(delta,axis=1),geometry["radius_m"],atol=1e-10)
        cylinders = [face for face in data["faces"] if face["surface"]["kind"] == "cylinder"]
        cutter = next(face for face in cylinders if abs(face["surface"]["radius_m"]-.0065)<1e-10
                      and face["bounds_m"][0][2] < 1.526)
        self.assertAlmostEqual(cutter["surface"]["point_m"][0],2.054,places=10)
        self.assertAlmostEqual(abs(cutter["surface"]["axis"][2]),1,places=12)
        picker = load_picker_mesh(TOOL,data)
        self.assertGreater(picker["vertices_m"][:,0].min(),1.7,"Tool must not already have flange translation removed")
        self.assertEqual(set(picker["face_indices"]),set(range(239)))

    def test_closed_wires_reference_ordered_real_edges_for_all_tool_faces(self):
        data = load_topology(TOOL)
        edge_map = {edge["id"]:edge for edge in data["edges"]}
        for face in data["faces"]:
            for wire in [face["outer_wire"],*face["inner_wires"]]:
                points=np.asarray(wire["points_m"])
                assert_allclose(points[0],points[-1],atol=1e-12)
                for ref in wire["edge_point_ranges"]:
                    expected=np.asarray(edge_map[ref["edge_id"]]["points_m"])
                    if ref["reversed"]:expected=expected[::-1]
                    assert_allclose(points[ref["start"]:ref["end"]+1],expected,atol=1e-6)

    def test_tampered_picker_or_sources_are_rejected(self):
        data=load_topology(SKIN)
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp)
            source=folder/'topology.json'
            picker=folder/'picker.npz'
            picker.write_bytes(b'invalid')
            data['picker_mesh']['path']='picker.npz'
            source.write_text(json.dumps(data),encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'hash'):
                load_picker_mesh(source)
            for kind in ('mesh','step'):
                asset=folder/(kind+'.bin');asset.write_bytes(b'original')
                data['source'][kind+'_path']=asset.name
                data['source'][kind+'_sha256']=hashlib.sha256(b'original').hexdigest()
            source.write_text(json.dumps(data),encoding='utf-8')
            load_topology(source,verify_sources=True)
            (folder/'mesh.bin').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'hash'):
                load_topology(source,verify_sources=True)


if __name__ == '__main__':
    unittest.main()
