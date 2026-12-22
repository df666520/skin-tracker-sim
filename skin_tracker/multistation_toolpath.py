"""Resolve a shared CAD vertex into the two tool poses used on its adjoining cuts."""
import numpy as np

from .path_pose import path_poses


def matches_feed_reference(path):
    """Recognize the saved CAD feed frames before any anisotropic scene scaling.

    Older projects store the frames themselves, without a roll-reference flag.
    Require agreement along the entire path to preserve custom tool postures.
    """
    # An explicit frame takes precedence even when its X axis happens to
    # coincide with the feed. Do not rebuild it at operation boundaries.
    if "orientation_edit" in path or path.get("definition") != "pose" or not ({"rotations", "rpy_deg"} & path.keys()):
        return False
    points, frames = path_poses(path, np.eye(4), mode="pose")
    if len(points) < 3:
        return False
    repeated = np.linalg.norm(points[0] - points[-1]) <= 1e-10
    positions = points[:-1] if repeated else points
    z = frames[:len(positions), :, 2]
    tangent = np.roll(positions, -1, axis=0) - np.roll(positions, 1, axis=0)
    # build_path_definition uses one-sided differences on unclosed point arrays.
    # A closed import without a repeated end may instead use the cyclic formula.
    def agrees(directions):
        projected = directions - np.sum(directions * z, axis=1)[:, None] * z
        norms = np.linalg.norm(projected, axis=1)
        return bool(np.all(norms > 1e-12)
                    and np.allclose(projected / norms[:, None], frames[:len(z), :, 0],
                                    rtol=0., atol=1e-6))

    if agrees(tangent):
        return True
    if repeated:
        return False
    tangent[0] = positions[1] - positions[0]
    tangent[-1] = positions[-1] - positions[-2]
    return agrees(tangent)


def endpoint_pose(frame, feed, follow_feed):
    """Use this cut's own tangent at a CAD corner, keeping its TCP and signed Z."""
    pose = frame.copy()
    if follow_feed:
        z = pose[:3, 2]
        x = feed - np.dot(feed, z) * z
        length = np.linalg.norm(x)
        if length <= 1e-10:
            raise ValueError("工序端点的进给切向与刀轴平行，无法确定进刀姿态")
        pose[:3, 0] = x / length
        pose[:3, 1] = np.cross(z, pose[:3, 0])
    return pose
