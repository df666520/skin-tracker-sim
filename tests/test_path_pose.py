"""Saved position/normal/pose definitions and their world-space targets."""
import copy
from pathlib import Path
import unittest

import numpy as np
from numpy.testing import assert_allclose
from scipy.spatial.transform import Rotation

from skin_tracker.cad_topology import load_picker_mesh, load_topology, resample_polyline
from skin_tracker.path_pose import build_path_definition, path_poses


ROOT = Path(__file__).resolve().parents[1]
SKIN = ROOT / "assets/skin_fixture_configured/skin_topology.json"


def route(points, boundary="f1", **extras):
    return {"coordinate_frame": "source_cad", "points_m": np.asarray(points).tolist(),
            "source_boundary": boundary, **extras}


def plane(normal=(0, 0, 1)):
    return {"faces": [{"id": "f1", "orientation": "reversed", "normal": list(normal),
                       "surface": {"kind": "plane", "normal": list(normal)},
                       "outer_wire": {"edge_ids": ["e1"]}}],
            "edges": [{"id": "e1", "kind": "circle"}]}


def cylinder(orientation="forward"):
    return {"faces": [{"id": "f1", "orientation": orientation,
                       "surface": {"kind": "cylinder", "point_m": [0, 0, 0],
                                   "axis": [0, 0, 1], "radius_m": 1},
                       "outer_wire": {"edge_ids": ["e1"]}}],
            "edges": [{"id": "e1", "kind": "circle"}]}


def assert_rotations(test, rotations):
    test.assertTrue(np.isfinite(rotations).all())
    assert_allclose(np.swapaxes(rotations, 1, 2) @ rotations,
                    np.broadcast_to(np.eye(3), rotations.shape), atol=1e-12)
    assert_allclose(np.linalg.det(rotations), 1, atol=1e-12)


class PathDefinitionTests(unittest.TestCase):
    def test_position_definition_needs_no_topology(self):
        self.assertEqual(build_path_definition([[0, 0, 0], [1, 0, 0]], None, None, "position"),
                         {"definition": "position"})

    def test_normal_plane_is_already_oriented_and_inner_cylinder_is_reversed(self):
        data = build_path_definition([[0, 0, 0], [1, 0, 0]], "f1", plane(), "normal")
        self.assertEqual(set(data), {"definition", "normals_m"})
        assert_allclose(data["normals_m"], [[0, 0, 1], [0, 0, 1]])
        data = build_path_definition([[1, 0, 2], [0, 1, 3]], "f1", cylinder("reversed"), "normal")
        assert_allclose(data["normals_m"], [[-1, 0, 0], [0, -1, 0]])

    def test_pose_projects_central_tangent_and_preserves_closed_endpoint(self):
        points = np.array([[0., 0, 0], [2, 0, 0], [2, 1, 0], [0, 1, 0], [0, 0, 0]])
        data = build_path_definition(points, "f1", plane(), "pose")
        self.assertEqual(set(data), {"definition", "normals_m", "rpy_deg"})
        _, matrices = path_poses(route(points, **data), np.eye(4))
        expected = np.array([[2, -1, 0], [2, 1, 0], [-2, 1, 0], [-2, -1, 0], [2, -1, 0]], dtype=float)
        expected /= np.linalg.norm(expected, axis=1)[:, None]
        assert_allclose(matrices[:, :, 0], expected, atol=1e-12)
        assert_allclose(matrices[:, :, 2], np.tile([0, 0, 1], (5, 1)), atol=1e-12)
        assert_allclose(matrices[-1], matrices[0], atol=0, rtol=0)
        assert_rotations(self, matrices)

    def test_open_endpoints_and_gimbal_lock_rpy_reconstruct_full_frame(self):
        points = [[0, 0, 0], [0, 0, 1], [0, 1, 2]]
        for normal in ([1, 0, 0], [-1, 0, 0]):
            with self.subTest(normal=normal):
                data = build_path_definition(points, "f1", plane(normal), "pose")
                _, matrices = path_poses(route(points, **data), np.eye(4))
                assert_allclose(matrices[0, :, 0], [0, 0, 1], atol=1e-12)
                assert_allclose(matrices[1, :, 0], np.array([0, 1, 2]) / np.sqrt(5), atol=1e-12)
                assert_allclose(matrices[-1, :, 0], np.array([0, 1, 1]) / np.sqrt(2), atol=1e-12)
                assert_allclose(matrices[:, :, 2], np.tile(normal, (3, 1)), atol=1e-12)
                assert_allclose(matrices, Rotation.from_euler("xyz", data["rpy_deg"], degrees=True).as_matrix(), atol=1e-12)

    def test_pose_parallel_or_degenerate_tangent_is_explicit_error(self):
        with self.assertRaisesRegex(ValueError, "切线与曲面法向平行"):
            build_path_definition([[0, 0, 0], [0, 0, 1]], "f1", plane(), "pose")
        with self.assertRaisesRegex(ValueError, "退化|折返"):
            build_path_definition([[0, 0, 0], [1, 0, 0], [0, 0, 0], [-1, 0, 0]], "f1", plane(), "pose")

    def test_edge_requires_unique_adjacent_face_and_position_is_unrestricted(self):
        topology = plane()
        points = [[0, 0, 0], [1, 0, 0]]
        build_path_definition(points, "e1", topology, "normal")
        other = copy.deepcopy(topology["faces"][0])
        other["id"] = "f2"
        topology["faces"].append(other)
        with self.assertRaisesRegex(ValueError, "请选择面的外轮廓"):
            build_path_definition(points, "e1", topology, "normal")
        self.assertEqual(build_path_definition(points, "e1", topology, "position"), {"definition": "position"})

    def test_missing_orientation_unsupported_surface_and_missing_boundary_fail(self):
        points = [[1, 0, 0], [0, 1, 0]]
        topology = cylinder()
        del topology["faces"][0]["orientation"]
        with self.assertRaisesRegex(ValueError, "重新导出"):
            build_path_definition(points, "f1", topology, "normal")
        topology["faces"][0]["surface"]["kind"] = "bspline"
        with self.assertRaises(ValueError):
            build_path_definition(points, "f1", topology, "normal")
        with self.assertRaisesRegex(ValueError, "重新提取"):
            build_path_definition(points, "unknown", plane(), "normal")


class PathPoseTests(unittest.TestCase):
    def test_position_applies_registration_once_and_returns_only_placeholder_rotation(self):
        path = route([[1, 2, 3], [2, 3, 4]])
        transform = np.eye(4)
        transform[:3, :3] = Rotation.from_euler("z", 90, degrees=True).as_matrix()
        transform[:3, 3] = [4, 5, 6]
        fixed = Rotation.from_euler("xyz", [25, -70, 130], degrees=True).as_matrix()
        before = copy.deepcopy(path)
        points, matrices = path_poses(path, transform, fixed_rotation=fixed)
        assert_allclose(points, [[2, 6, 9], [1, 7, 10]], atol=1e-12)
        assert_allclose(matrices, np.stack([fixed, fixed]), atol=0, rtol=0)
        self.assertEqual(path, before)
        matrices[0] = 0
        self.assertGreater(np.linalg.norm(fixed), 1)
        _, matrices = path_poses(path, transform)
        assert_allclose(matrices, np.stack([np.eye(3)] * 2), atol=0, rtol=0)

    def test_normal_only_reads_saved_data_and_transports_without_reference_flip(self):
        angles = np.linspace(0, 2*np.pi, 361)
        normals = np.column_stack((np.cos(angles), np.sin(angles), np.zeros(len(angles))))
        normals[-1] = normals[0]
        # A detached normal snapshot deliberately has no CAD source boundary.
        path = {"points_m": normals.tolist(), "definition": "normal", "normals_m": normals.tolist()}
        _, matrices = path_poses(path, np.eye(4))
        assert_allclose(matrices[:, :, 2], normals, atol=1e-12)
        assert_allclose(matrices[0, :, 0], [0, 1, 0], atol=1e-12)
        assert_allclose(matrices[90, :, 0], [-1, 0, 0], atol=1e-12)
        steps = Rotation.from_matrix(np.swapaxes(matrices[:-1], 1, 2) @ matrices[1:]).magnitude()
        assert_allclose(steps, np.deg2rad(1), atol=1e-12)
        assert_allclose(matrices[-1], matrices[0], atol=1e-12)
        assert_rotations(self, matrices)

    def test_stored_normals_and_pose_rotate_into_world(self):
        transform = np.eye(4)
        transform[:3, :3] = Rotation.from_euler("xyz", [70, -20, 25], degrees=True).as_matrix()
        transform[:3, 3] = [5, 6, 7]
        points = [[1, 0, 2], [0, 1, 3]]
        path = route(points, definition="normal", normals_m=[[0, 0, 1], [0, 1, 0]])
        _, normal = path_poses(path, transform)
        assert_allclose(normal[:, :, 2], np.array(path["normals_m"]) @ transform[:3, :3].T, atol=1e-12)
        source = Rotation.from_euler("xyz", [[10, 20, 30], [-45, 70, 120]], degrees=True).as_matrix()
        for field, value in (("rotations", source.tolist()), ("rpy_deg", [[10, 20, 30], [-45, 70, 120]])):
            path = route(points, definition="pose", **{field: value})
            _, full = path_poses(path, transform)
            assert_allclose(full, transform[:3, :3] @ source, atol=1e-12)
            _, normal_only = path_poses(path, transform, mode="normal")
            assert_allclose(normal_only[:, :, 2], full[:, :, 2], atol=1e-12)

    def test_missing_fields_do_not_silently_derive_normals_or_pose(self):
        path = route([[1, 0, 0], [0, 1, 0]])
        for definition in ("normal", "pose"):
            with self.subTest(definition=definition), self.assertRaises(ValueError):
                path_poses(path, np.eye(4), mode=definition)
        path["normals_m"] = [[0, 0, 1], [0, 0, 1]]
        with self.assertRaisesRegex(ValueError, "已保存"):
            path_poses(path, np.eye(4), mode="pose")

    def test_invalid_transforms_and_nonphysical_pose_are_rejected(self):
        path = route([[1, 0, 0], [0, 1, 0]])
        for invalid in (np.diag([1, 1, 0, 1]), np.diag([1, 1, -2, 1]), np.full((4, 4), np.nan), np.eye(3)):
            with self.subTest(transform=invalid), self.assertRaises(ValueError):
                path_poses(path, invalid)
        for extras in ({"definition": "pose", "rotations": [-np.eye(3), np.eye(3)]},
                       {"definition": "pose", "rpy_deg": [[0, 0, 0]]},
                       {"definition": "normal", "normals_m": [[0, 0, 0], [0, 0, 1]]},
                       {"definition": "fixed"}):
            with self.subTest(extras=extras), self.assertRaises(ValueError):
                path_poses(path | extras, np.eye(4))


class RealSkinPoseTests(unittest.TestCase):
    def test_user_single_edge_accepts_explicit_adjacent_reference_face(self):
        topology = load_topology(SKIN)
        edge = next(edge for edge in topology["edges"] if edge["id"] == "e0006")
        points = resample_polyline(edge["points_m"], .020)
        normals = []
        for face_id in ("f0002", "f0003"):
            with self.subTest(face=face_id):
                data = build_path_definition(points, face_id, topology, "pose")
                _, matrices = path_poses(route(points, "e0006", **data), np.eye(4))
                tangent = points[-1] - points[0]
                tangent /= np.linalg.norm(tangent)
                assert_allclose(matrices[:, :, 0], np.broadcast_to(tangent, points.shape), atol=1e-12)
                assert_allclose(matrices[:, :, 2], data["normals_m"], atol=1e-12)
                normals.append(matrices[0, :, 2])
        self.assertLess(abs(normals[0] @ normals[1]), 1e-10)

    def test_six_real_outlines_all_definitions_roundtrip_and_close(self):
        topology = load_topology(SKIN)
        original = copy.deepcopy(topology)
        transform = np.eye(4)
        transform[:3, :3] = Rotation.from_euler("z", 90, degrees=True).as_matrix()
        transform[:3, 3] = [3.3, 2.3, .6300885714285714]
        for face in topology["faces"]:
            points = resample_polyline(face["outer_wire"]["points_m"], .005, closed=True)
            for definition in ("position", "normal", "pose"):
                with self.subTest(face=face["id"], definition=definition):
                    data = build_path_definition(points, face["id"], topology, definition)
                    world, matrices = path_poses(route(points, face["id"], **data), transform)
                    assert_allclose(world, points @ transform[:3, :3].T + transform[:3, 3], atol=1e-12)
                    assert_rotations(self, matrices)
                    assert_allclose(matrices[-1], matrices[0], atol=1e-12)
                    if definition != "position":
                        assert_allclose(matrices[:, :, 2], np.array(data["normals_m"]) @ transform[:3, :3].T, atol=1e-12)
                    if definition == "normal":
                        steps = Rotation.from_matrix(np.swapaxes(matrices[:-1], 1, 2) @ matrices[1:]).magnitude()
                        self.assertLess(steps.max(), .03)
        self.assertEqual(topology, original)

    def test_real_outward_normals_match_oriented_cad_picker_triangles(self):
        topology = load_topology(SKIN)
        picker = load_picker_mesh(SKIN, topology)
        triangles = picker["vertices_m"][picker["triangles"]]
        centres = triangles.mean(axis=1)
        normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        normals /= np.linalg.norm(normals, axis=1)[:, None]
        for index, face in enumerate(topology["faces"]):
            with self.subTest(face=face["id"]):
                selected = picker["face_indices"] == index
                data = build_path_definition(centres[selected], face["id"], topology, "normal")
                alignment = np.sum(np.array(data["normals_m"]) * normals[selected], axis=1)
                self.assertGreater(alignment.min(), .9998)


if __name__ == "__main__":
    unittest.main()
