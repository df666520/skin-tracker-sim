"""Three path definitions through UI callbacks, validation, and file export."""
import copy
import csv
import json
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.spatial.transform import Rotation

from skin_tracker.config import ROOT, KR300_CONFIG, load_config
from skin_tracker.geometry_state import validate_geometry_config, validate_workbench
from skin_tracker.geometry_ui import DEFINITIONS
from tests.test_geometry_workbench import Handle, pose, workbench


@pytest.fixture
def saved_edge_path():
    """Immutable 76-point snapshot from before_detection_20261125_215836.json."""
    source = Path(__file__).parent / "fixtures/e0006_path.json"
    path = json.loads(source.read_text(encoding="utf-8"))
    assert path["source_boundary"] == "e0006"
    assert len(path["points_m"]) == 76
    # Explicitly exercise legacy XYZ-only loading using isolated fixture data.
    for key in ("definition", "normals_m", "rpy_deg", "rotations", "normal_reference_face"):
        path.pop(key, None)
    return path


@pytest.fixture
def bench(saved_edge_path):
    target = {
        "world_transform": pose([3.3, 2.3, .5], [.2, -.15, .4]),
        "source_to_local": pose([.05, -.03, .1300885714], [0, 0, np.pi/2]),
        "mesh_path": str(ROOT / "assets/skin_fixture_configured/meshes/skin.stl"),
        "handle": Handle(),
    }
    config = {"tool_link": "tool_assembly", "geometry_assets": {
        "skin": str(ROOT / "assets/skin_fixture_configured/skin_topology.json")},
        "geometry_workbench": {"parent_link": "flange", "features": [], "paths": [saved_edge_path]}}
    wb = workbench(config, targets={"skin": target})
    wb.normal_face_ui.value = next(label for label, face in wb.normal_faces.items() if face["id"] == "f0002")
    return wb


def choose_definition(wb, definition):
    wb.definition_ui.value = next(label for label, key in DEFINITIONS.items() if key == definition)
    wb.dispatch("path_definition", None)


def selected_path(wb):
    return wb.path_map[wb.path_choice.value]


def test_delete_by_id_preserves_other_path_then_clears_last_path_display(bench):
    wb=bench
    original=copy.deepcopy(wb.state['paths'][0])
    other={**copy.deepcopy(original),'id':'keep_other','name':'保留轨迹'}
    wb.state['paths'].append(other)
    wb.persist();wb.sync_paths(other['id'])
    wb.remove_path(original['id'])
    assert wb.state['paths']==[other]
    assert wb.sim.config['geometry_workbench']['paths']==[other]
    assert selected_path(wb)['id']==other['id']
    assert wb.path_line.visible
    wb.remove_path(other['id'])
    assert wb.path_map=={} and wb.path_choice.value=='暂无轨迹'
    assert not wb.path_line.visible and not wb.path_marker.visible
    assert not wb.path_normal.visible and not wb.path_frame.visible
    with pytest.raises(ValueError,match='已不存在'):wb.remove_path(other['id'])


def expected_upper_normals(points):
    # The upper broad face is the reversed inner cylinder, radius 0.47934 m.
    delta = np.asarray(points) - [0, .75, .48134]
    delta[:, 1] = 0
    return -delta / np.linalg.norm(delta, axis=1)[:, None]


@pytest.mark.parametrize("definition", ["position", "normal", "pose"])
def test_ui_builds_single_edge_with_explicit_adjacent_face(bench, definition):
    wb = bench
    wb.boundary_kind.value = "单条 CAD 边"
    wb.dispatch("boundary_kind", None)
    wb.boundary_choice.value = next(label for label, edge in wb.boundary_entries.items() if edge["id"] == "e0006")
    wb.dispatch("boundary_select", None)
    wb.spacing_mm.value = 20.
    choose_definition(wb, definition)
    assert wb.normal_face_ui.disabled is (definition == "position")
    wb.dispatch("path_build", None)
    path = selected_path(wb)
    assert len(wb.state["paths"]) == 2
    assert path["id"] != "p_1b7070d4"
    assert path["source_boundary"] == "e0006"
    assert len(path["points_m"]) == 76
    assert path["definition"] == definition
    assert wb.sim.config["geometry_workbench"] == wb.state
    if definition == "position":
        assert not {"normals_m", "rpy_deg", "normal_reference_face"}.intersection(path)
        assert not wb.path_normal.visible and not wb.path_frame.visible
    else:
        assert path["normal_reference_face"] == "f0002"
        assert_allclose(path["normals_m"], expected_upper_normals(path["points_m"]), atol=1e-12)
        assert wb.path_normal.visible
        assert wb.path_frame.visible is (definition == "pose")
        if definition == "pose":
            rotations = Rotation.from_euler("xyz", path["rpy_deg"], degrees=True).as_matrix()
            assert_allclose(rotations[:, :, 2], path["normals_m"], atol=1e-12)
            tangent = np.asarray(path["points_m"][-1]) - path["points_m"][0]
            tangent /= np.linalg.norm(tangent)
            assert_allclose(rotations[:, :, 0], np.broadcast_to(tangent, (76, 3)), atol=1e-12)


def test_redefine_preserves_user_points_identity_and_removes_obsolete_fields(bench):
    wb = bench
    before = copy.deepcopy(selected_path(wb))
    for definition in ("pose", "normal", "position", "pose"):
        choose_definition(wb, definition)
        wb.dispatch("path_redefine", None)
        path = selected_path(wb)
        for key, value in before.items():
            assert path[key] == value
        assert len(wb.state["paths"]) == 1
        assert path["definition"] == definition
        assert wb.sim.config["geometry_workbench"] == wb.state
        assert ("normals_m" in path) is (definition != "position")
        assert ("normal_reference_face" in path) is (definition != "position")
        assert ("rpy_deg" in path) is (definition == "pose")
        assert "rotations" not in path
    # Incoming matrix representation is also removed on downgrade.
    path = selected_path(wb)
    path["rotations"] = Rotation.from_euler("xyz", path["rpy_deg"], degrees=True).as_matrix().tolist()
    wb.persist()
    wb.sync_paths(path["id"])
    choose_definition(wb, "normal")
    wb.dispatch("path_redefine", None)
    assert "rotations" not in selected_path(wb)
    assert "rpy_deg" not in selected_path(wb)


def test_nonadjacent_reference_rejects_update_without_mutating_state(bench):
    wb = bench
    choose_definition(wb, "normal")
    wb.normal_face_ui.value = next(label for label, face in wb.normal_faces.items() if face["id"] == "f0001")
    before_state, before_config = copy.deepcopy(wb.state), copy.deepcopy(wb.sim.config)
    with pytest.raises(ValueError, match="不与该 CAD 边相邻"):
        wb.dispatch("path_redefine", None)
    assert wb.state == before_state
    assert wb.sim.config == before_config


def test_face_boundary_uses_its_own_normal_despite_other_dropdown_selection(bench):
    wb = bench
    choose_definition(wb, "normal")
    wb.normal_face_ui.value = next(label for label, face in wb.normal_faces.items() if face["id"] == "f0003")
    face = next(face for face in wb.topologies["skin"]["faces"] if face["id"] == "f0002")
    points = face["outer_wire"]["points_m"]
    data = wb.definition_data(points, "f0002")
    assert data["normal_reference_face"] == "f0002"
    assert_allclose(data["normals_m"], expected_upper_normals(points), atol=1e-12)


def test_legacy_xyz_path_remains_loadable_without_invented_orientation(saved_edge_path, tmp_path):
    config = load_config(KR300_CONFIG)
    state = {"parent_link": "flange", "features": [], "paths": [saved_edge_path]}
    config["geometry_workbench"] = copy.deepcopy(state)
    source = tmp_path / "legacy.json"
    source.write_text(json.dumps(config, ensure_ascii=False), encoding="utf-8")
    loaded = load_config(source)
    validate_geometry_config(loaded)
    assert loaded["geometry_workbench"] == state
    assert "definition" not in loaded["geometry_workbench"]["paths"][0]
    assert validate_workbench(state) == state


@pytest.mark.parametrize("definition,null_field", [("normal", "normals_m"), ("pose", "rotations")])
def test_nullable_optional_fields_accepted_by_preflight_remain_renderable(bench, definition, null_field):
    wb = bench
    choose_definition(wb, "pose")
    wb.dispatch("path_redefine", None)
    state = copy.deepcopy(wb.state)
    state["paths"][0]["definition"] = definition
    state["paths"][0][null_field] = None
    validated = validate_workbench(state)
    config = copy.deepcopy(wb.sim.config)
    config["geometry_workbench"] = validated
    rebuilt = workbench(config, targets=wb.sim.scene.geometry_targets())
    assert selected_path(rebuilt)["definition"] == definition
    assert rebuilt.path_normal.visible
    assert rebuilt.path_frame.visible is (definition == "pose")


@pytest.mark.parametrize("bad_kind", [
    "zero_normal", "nan_normal", "short_normals", "missing_normal",
    "nan_rpy", "short_rpy", "missing_pose", "reflected_rotation",
    "scaled_rotation", "nan_rotation", "short_rotations",
])
def test_invalid_saved_definitions_are_rejected(bench, bad_kind):
    wb = bench
    choose_definition(wb, "pose")
    wb.dispatch("path_redefine", None)
    state = copy.deepcopy(wb.state)
    path = state["paths"][0]
    if bad_kind == "zero_normal":
        path["normals_m"][3] = [0, 0, 0]
    elif bad_kind == "nan_normal":
        path["normals_m"][3][0] = float("nan")
    elif bad_kind == "short_normals":
        path["normals_m"].pop()
    elif bad_kind == "missing_normal":
        path["definition"] = "normal"
        path.pop("normals_m")
        path.pop("rpy_deg")
    elif bad_kind == "nan_rpy":
        path["rpy_deg"][3][0] = float("nan")
    elif bad_kind == "short_rpy":
        path["rpy_deg"].pop()
    elif bad_kind == "missing_pose":
        path.pop("rpy_deg")
    else:
        matrices = Rotation.from_euler("xyz", path.pop("rpy_deg"), degrees=True).as_matrix()
        if bad_kind == "reflected_rotation":
            matrices[3, :, 0] *= -1
        elif bad_kind == "scaled_rotation":
            matrices[3, :, 0] *= 2
        elif bad_kind == "nan_rotation":
            matrices[3, 0, 0] = np.nan
        elif bad_kind == "short_rotations":
            matrices = matrices[:-1]
        path["rotations"] = matrices.tolist()
    before = copy.deepcopy(wb.state)
    with pytest.raises(ValueError):
        validate_workbench(state)
    assert wb.state == before


@pytest.mark.parametrize("definition", ["position", "normal", "pose"])
def test_json_csv_exports_match_current_world_transform_and_definition(bench, tmp_path, definition):
    wb = bench
    choose_definition(wb, definition)
    wb.dispatch("path_redefine", None)
    path = copy.deepcopy(selected_path(wb))
    # Export must use the latest platform location, not the construction snapshot.
    target = wb.sim.scene.geometry_targets()["skin"]
    target["world_transform"] = pose([4.1, -.8, .73], [-.3, .21, -.65])
    transform = target["world_transform"] @ target["source_to_local"]
    source_points = np.asarray(path["points_m"])
    expected_points = source_points @ transform[:3, :3].T + transform[:3, 3]
    if definition != "position":
        expected_normals = expected_upper_normals(source_points) @ transform[:3, :3].T
    if definition == "pose":
        source_rotations = Rotation.from_euler("xyz", path["rpy_deg"], degrees=True).as_matrix()
        expected_rotations = transform[:3, :3] @ source_rotations

    output = tmp_path / (definition + ".json")
    wb.export_path.value = str(output)
    wb.dispatch("path_export", None)
    exported = json.loads(output.read_text(encoding="utf-8"))
    assert exported["definition"] == definition
    assert exported["path"] == path
    assert_allclose(exported["source_cad_to_world"], transform, atol=1e-12)
    assert_allclose(exported["world_points_m"], expected_points, atol=1e-12)
    assert ("world_normals" in exported) is (definition != "position")
    assert ("world_rpy_deg" in exported) is (definition == "pose")
    if definition != "position":
        assert_allclose(exported["world_normals"], expected_normals, atol=1e-12)
    if definition == "pose":
        assert_allclose(Rotation.from_euler("xyz", exported["world_rpy_deg"], degrees=True).as_matrix(),
                        expected_rotations, atol=1e-12)

    output = tmp_path / (definition + ".csv")
    wb.export_path.value = str(output)
    wb.dispatch("path_export", None)
    with output.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        header, rows = reader.fieldnames, list(reader)
    assert len(rows) == len(source_points)
    assert len(header) == {"position": 7, "normal": 10, "pose": 13}[definition]
    assert [int(row["index"]) for row in rows] == list(range(len(rows)))
    def columns(names):
        return np.array([[float(row[key]) for key in names] for row in rows])
    assert_allclose(columns(["cad_x_m", "cad_y_m", "cad_z_m"]), source_points, atol=1e-12)
    assert_allclose(columns(["world_x_m", "world_y_m", "world_z_m"]), expected_points, atol=1e-12)
    if definition != "position":
        assert_allclose(columns(["world_nx", "world_ny", "world_nz"]), expected_normals, atol=1e-12)
    if definition == "pose":
        angles = columns(["world_rx_deg", "world_ry_deg", "world_rz_deg"])
        assert_allclose(Rotation.from_euler("xyz", angles, degrees=True).as_matrix(), expected_rotations, atol=1e-12)
    assert selected_path(wb) == path
