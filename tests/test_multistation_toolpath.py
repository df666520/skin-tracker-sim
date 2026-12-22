import numpy as np
import pytest

from skin_tracker.multistation_toolpath import endpoint_pose, matches_feed_reference


def test_same_corner_has_independent_cutting_frames_for_generated_feed_reference():
    xyz = np.array([[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]])
    tangent = np.roll(xyz, -1, axis=0) - np.roll(xyz, 1, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1)[:, None]
    z = np.tile([0., 0., 1.], (4, 1))
    rotations = np.stack((tangent, np.cross(z, tangent), z), axis=2)
    path = dict(points_m=np.vstack((xyz, xyz[0])), definition="pose",
                rotations=np.concatenate((rotations, rotations[:1])))
    assert matches_feed_reference(path)
    frame = np.eye(4)
    frame[:3, 3], frame[:3, :3] = xyz[1], rotations[1]
    for direction in ([1., 0., 0.], [0., 1., 0.]):
        pose = endpoint_pose(frame, np.array(direction), True)
        np.testing.assert_allclose(pose[:3, 0], direction)
        np.testing.assert_allclose(pose[:, 2:], frame[:, 2:])
        assert np.linalg.det(pose[:3, :3]) == pytest.approx(1.)

    path["rotations"] = np.tile(np.eye(3), (5, 1, 1))
    assert not matches_feed_reference(path)
    np.testing.assert_array_equal(endpoint_pose(frame, np.array([0., 1., 0.]), False), frame)
    with pytest.raises(ValueError, match="切向"):
        endpoint_pose(frame, np.array([0., 0., 1.]), True)
