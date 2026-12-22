"""World-space edits persist as restorable source-CAD orientation data."""
from copy import deepcopy
import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from skin_tracker.geometry_state import validate_workbench
from skin_tracker.path_orientation import adjusted_path, orientation_args, preview_rotation, restore_path
from skin_tracker.path_pose import path_poses


def world_matrix():
    world = np.eye(4)
    world[:3, :3] = Rotation.from_euler("xyz", [18., -33., 121.], degrees=True).as_matrix() @ np.array(
        [[2., .3, -.1], [0., .4, .2], [0., 0., 3.1]])
    world[:3, 3] = [-2., 5., .25]
    return world


def path_with(definition):
    path = dict(id="p_line", name="Test edge", target="skin", coordinate_frame="source_cad",
                mesh_sha256="f"*64, closed=False, spacing_m=.1, source_boundary="e1",
                points_m=[[0., 0., 0.], [.1, 0., 0.], [.2, .1, 0.], [.3, .1, .1]])
    if definition is not None:
        path["definition"] = definition
    if definition in ("pose", "normal"):
        path.update(normal_reference_face="f1", normals_m=[[0., 0., 1.], [0., 1., 1.],
                                                            [1., 1., 1.], [.1, .4, .6]])
    if definition == "pose":
        path.update(rpy_deg=[[34., -45., 0.], [90., 20., 45.], [15., 0., 120.], [9., 90., -4.]])
    return path


def roundtrip(path):
    state = dict(parent_link="flange", features=[], paths=[path])
    stored = json.loads(json.dumps(state, allow_nan=False))
    return validate_workbench(stored)["paths"][0]


@pytest.mark.parametrize("mode", ["local", "world", "fixed"])
@pytest.mark.parametrize("source", ["pose", "matrices", "normal"])
def test_edit_in_world_under_anisotropic_scaling_and_shear(source, mode):
    path = path_with("normal" if source == "normal" else "pose")
    if source == "matrices":
        path["rotations"] = Rotation.from_euler("xyz", path.pop("rpy_deg"), degrees=True).as_matrix().tolist()
    baseline = deepcopy(path)
    world = world_matrix()
    points, frames = path_poses(path, world)
    angles = [42., -23., 58.]
    delta = Rotation.from_euler("xyz", angles, degrees=True).as_matrix()
    expected = {"fixed": np.broadcast_to(delta, frames.shape), "local": frames @ delta,
                "world": delta @ frames}[mode]
    assert orientation_args(path) == ("local", [0., 0., 0.])
    output = adjusted_path(path, world, mode, angles)
    assert path == baseline
    assert output["definition"] == "pose" and "normal_reference_face" not in output
    assert "rpy_deg" not in output
    assert orientation_args(output) == (mode, angles)
    np.testing.assert_array_equal(output["normals_m"], np.asarray(output["rotations"])[:, :, 2])
    restored = roundtrip(output)
    saved_points, saved_frames = path_poses(restored, world)
    np.testing.assert_array_equal(saved_points, points)
    np.testing.assert_allclose(saved_frames, expected, atol=1.e-12)
    np.testing.assert_allclose(path_poses(restored, world, mode="normal")[1][:, :, 2],
                               expected[:, :, 2], atol=1.e-12)
    ids = np.array([3, 0, 1, 3], dtype=np.int32)
    np.testing.assert_allclose(preview_rotation(path, world, ids, mode, angles), expected[ids], atol=1.e-12)
    np.testing.assert_allclose(preview_rotation(path, world, np.int64(2), mode, angles), expected[2], atol=1.e-12)
    assert restore_path(restored) == baseline
    output["points_m"][0][0] = 10.
    output["orientation_edit"]["original"]["normals_m"][0][0] = 9.
    assert path == baseline


def test_later_edits_and_previews_always_start_from_first_pose():
    original = path_with("pose")
    world = world_matrix()
    saved = roundtrip(adjusted_path(original, np.eye(4), "fixed", [1., 2., 3.]))
    angles = [20., 30., 90.]
    expected = adjusted_path(original, world, "world", angles)
    second = adjusted_path(saved, world, "world", angles)
    assert second == expected == adjusted_path(second, world, "world", angles)
    np.testing.assert_allclose(preview_rotation(saved, world, [2], "world", angles),
                               path_poses(expected, world)[1][[2]], atol=1.e-12)
    assert restore_path(second) == original
    assert "orientation_edit" not in second["orientation_edit"]["original"]


def test_restore_preserves_optional_null_fields_in_legacy_pose():
    original = dict(path_with("pose"), rotations=None)
    edited = adjusted_path(original, world_matrix(), "world", [15., 30., -35.])
    assert restore_path(roundtrip(edited)) == original


@pytest.mark.parametrize("definition", [None, "position"])
def test_position_only_accepts_fixed_and_restores_legacy_absence(definition):
    path = path_with(definition)
    assert orientation_args(path) == ("fixed", [0., 0., 0.])
    assert restore_path(path) == path and restore_path(path) is not path
    edited = adjusted_path(path, world_matrix(), "fixed", [22., 90., -50.])
    assert restore_path(roundtrip(edited)) == path
    for mode in ("world", "local"):
        with pytest.raises(ValueError, match="只有位置"):
            adjusted_path(edited, np.eye(4), mode, [0., 0., 0.])
        with pytest.raises(ValueError, match="只有位置"):
            preview_rotation(path, np.eye(4), 0, mode, [0., 0., 0.])


def test_closed_normal_transport_uses_one_frame_at_the_repeated_vertex():
    path = path_with("normal")
    path["closed"] = True
    path["points_m"][-1] = path["points_m"][0]
    path["normals_m"] = [[0, 0, 1], [1, 0, 0], [0, 1, 0], [0, 0, 1]]
    output = adjusted_path(path, np.eye(4), "local", [20., 5., 0.])
    assert output["closed"] and output["points_m"] == path["points_m"]
    np.testing.assert_array_equal(output["rotations"][0], output["rotations"][-1])
    np.testing.assert_allclose(preview_rotation(path, np.eye(4), 3, "local", [20., 5., 0.]),
                               output["rotations"][0], atol=1.e-12)
    assert restore_path(roundtrip(output)) == path


@pytest.mark.parametrize("mode", ["fixed", "world", "local"])
def test_sparse_preview_only_reads_the_requested_rows(mode):
    indices = np.array([51, 10562, 190000])

    class Sparse:
        def __len__(self):
            return 200000

        def __getitem__(self, index):
            assert index in indices
            return [1., 2., 3.]

        def __iter__(self):
            pytest.fail("preview must not iterate over a large path")

    path = dict(points_m=Sparse(), definition="pose", rpy_deg=Sparse())
    assert preview_rotation(path, world_matrix(), indices, mode, [3., 2., 1.]).shape == (3, 3, 3)


@pytest.mark.parametrize("index", [-1, 4, 2., True, [[1, 2]], [1, -1]])
def test_bad_preview_indices_are_rejected(index):
    with pytest.raises(ValueError, match="点号"):
        preview_rotation(path_with("pose"), np.eye(4), index, "local", [0., 0., 0.])


@pytest.mark.parametrize("corrupt", [
    lambda edit: edit.pop("mode"),
    lambda edit: edit.update(mode="invalid"),
    lambda edit: edit.update(rpy_deg=[0., np.inf, 0.]),
    lambda edit: edit.update(rpy_deg=[0., -361., 0.]),
    lambda edit: edit.update(rpy_deg=[0., False, 0.]),
    lambda edit: edit.update(rpy_deg=[0., 0.]),
    lambda edit: edit.update(original={"definition": "position"}),
    lambda edit: edit.update(original={"definition": "normal", "normals_m": [[0., 0., 0.]]*4}),
    lambda edit: edit.update(original={"definition": "pose", "rpy_deg": {"wrong": 1}}),
    lambda edit: edit.update(original={"definition": "pose", "rotations": [(-np.eye(3)).tolist()]*4}),
    lambda edit: edit["original"].update(points_m=[]),
    lambda edit: edit["original"].update(orientation_edit={}),
    lambda edit: edit["original"].update(normal_reference_face=[]),
    lambda edit: edit["original"]["rpy_deg"].pop(),
])
def test_invalid_restoration_metadata_is_rejected_at_load(corrupt):
    edited = adjusted_path(path_with("pose"), np.eye(4), "local", [1., 2., 3.])
    corrupt(edited["orientation_edit"])
    with pytest.raises(ValueError):
        validate_workbench(dict(parent_link="flange", features=[], paths=[edited]))


def test_stale_normal_data_is_rejected_at_load():
    edited = adjusted_path(path_with("pose"), np.eye(4), "local", [1., 2., 3.])
    edited["normals_m"][0] = [1., 0., 0.]
    with pytest.raises(ValueError, match="法向"):
        roundtrip(edited)
