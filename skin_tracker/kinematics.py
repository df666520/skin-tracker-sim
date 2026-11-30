"""Kinematics of an ideal two-axis, self-orienting tracking target.

The mount transform maps target-base coordinates into world coordinates. The
two joints intersect at its origin, which is also the optical centre. At zero
angles the receiver faces +X; yaw rotates about +Z and pitch about local -Y.
All distances use the caller's consistent units and all input angles are radians.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np


_TAU = 2.0 * math.pi
_ANGLE_TOL = 1e-8
_TIE_TOL = 1e-12


@dataclass(frozen=True)
class AimSolution:
    """A feasible joint configuration and its residual pointing error.

    ``direction_world`` is the actual receiver direction after applying joint
    limits, not the requested line of sight. ``reachable`` means the remaining
    angular error is at most 1e-8 radians. It makes no claim about obstruction,
    motor speed, measurement range, or optical acquisition.
    """

    yaw: float
    pitch: float
    error_deg: float
    reachable: bool
    direction_world: np.ndarray


def _rotation(value: Sequence[Sequence[float]]) -> np.ndarray:
    rotation = np.asarray(value, dtype=float)
    if rotation.shape != (3, 3) or not np.all(np.isfinite(rotation)):
        raise ValueError("Rotation must be a finite 3-by-3 matrix.")
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-7, rtol=0.0):
        raise ValueError("Rotation must be orthonormal; scale is not supported.")
    if not math.isclose(float(np.linalg.det(rotation)), 1.0, abs_tol=1e-7):
        raise ValueError("Rotation must be right-handed with determinant +1.")
    return rotation


def _transform(value: Sequence[Sequence[float]]) -> np.ndarray:
    transform = np.asarray(value, dtype=float)
    if transform.shape != (4, 4) or not np.all(np.isfinite(transform)):
        raise ValueError("Transform must be a finite 4-by-4 matrix.")
    if not np.allclose(transform[3], [0, 0, 0, 1], atol=1e-9, rtol=0.0):
        raise ValueError("Transform must have homogeneous last row [0, 0, 0, 1].")
    _rotation(transform[:3, :3])
    return transform


def _point(value: Sequence[float]) -> np.ndarray:
    point = np.asarray(value, dtype=float)
    if point.shape != (3,) or not np.all(np.isfinite(point)):
        raise ValueError("Point must contain three finite coordinates.")
    return point


def _limits(value: Sequence[float], name: str) -> tuple[float, float]:
    limits = np.asarray(value, dtype=float)
    if limits.shape != (2,) or not np.all(np.isfinite(limits)):
        raise ValueError(f"{name} must contain two finite angles.")
    lower, upper = float(limits[0]), float(limits[1])
    if lower > upper:
        raise ValueError(f"{name} lower bound must not exceed its upper bound.")
    return lower, upper


def _equivalent_angle(
    angle: float, reference: float, limits: tuple[float, float] | None
) -> float | None:
    """The 2*pi equivalent nearest reference, if one lies inside limits."""
    winding = round((reference - angle) / _TAU)
    if limits is not None:
        lower, upper = limits
        first = math.ceil((lower - angle) / _TAU - 1e-14)
        last = math.floor((upper - angle) / _TAU + 1e-14)
        if first > last:
            return None
        winding = min(max(winding, first), last)
        # Clamp insignificant floating point excursions at inclusive endpoints.
        return float(np.clip(angle + _TAU * winding, lower, upper))
    return angle + _TAU * winding


def aiming_rotation(yaw: float, pitch: float) -> np.ndarray:
    """Return Rz(yaw) @ Ry(-pitch), mapping optical frame into mount frame."""
    if not math.isfinite(yaw) or not math.isfinite(pitch):
        raise ValueError("Joint angles must be finite.")
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    return np.array(
        [[cy * cp, -sy, -cy * sp], [sy * cp, cy, -sy * sp], [sp, 0.0, cp]],
        dtype=float,
    )


def transform_point(
    transform: Sequence[Sequence[float]], point: Sequence[float]
) -> np.ndarray:
    """Apply a rigid homogeneous transform to one three-dimensional point."""
    matrix = _transform(transform)
    return matrix[:3, :3] @ _point(point) + matrix[:3, 3]


def solve_aim(
    mount_transform: Sequence[Sequence[float]],
    tracker_position: Sequence[float],
    previous_yaw: float = 0.0,
    yaw_limits: Sequence[float] | None = None,
    pitch_limits: Sequence[float] = (-math.pi / 2.0, math.pi / 2.0),
) -> AimSolution:
    """Aim the target at the tracker with joint limits and continuous yaw.

    ``yaw_limits=None`` represents a continuous joint. Finite limits are
    inclusive and may use unwrapped angles, e.g. (170, 190) degrees. Among
    configurations with the same minimum pointing error, the yaw nearest the
    previous value is preferred. At a pole the previous yaw is retained, or
    clamped if it is outside finite limits.

    If limits prevent exact pointing, return the closest feasible direction
    with ``reachable=False``. The ideal model has no motor-rate restriction.
    Coincident tracker/optical centres and malformed rigid transforms raise
    ``ValueError``; they do not define a valid aiming direction.
    """
    mount = _transform(mount_transform)
    tracker = _point(tracker_position)
    if not math.isfinite(previous_yaw):
        raise ValueError("previous_yaw must be finite.")
    yaw_bounds = None if yaw_limits is None else _limits(yaw_limits, "yaw_limits")
    pitch_bounds = _limits(pitch_limits, "pitch_limits")

    difference = tracker - mount[:3, 3]
    distance = float(np.linalg.norm(difference))
    if not math.isfinite(distance) or distance <= 1e-12:
        raise ValueError("Tracker and optical centre must be distinct finite points.")
    requested_world = difference / distance
    direction = mount[:3, :3].T @ requested_world
    horizontal = math.hypot(float(direction[0]), float(direction[1]))
    canonical_pitch = math.atan2(float(direction[2]), horizontal)
    retained_yaw = (
        previous_yaw
        if yaw_bounds is None
        else float(np.clip(previous_yaw, *yaw_bounds))
    )
    yaw_candidates = [retained_yaw]
    if horizontal > 1e-12:
        azimuth = math.atan2(float(direction[1]), float(direction[0]))
        # Both extrema matter when pitch bounds permit pointing behind the
        # yaw axis (cos(pitch) < 0). This also supports nonstandard joint ranges.
        for phase in (azimuth, azimuth + math.pi):
            candidate = _equivalent_angle(phase, previous_yaw, yaw_bounds)
            if candidate is not None:
                yaw_candidates.append(candidate)
    if yaw_bounds is not None:
        yaw_candidates.extend(yaw_bounds)

    candidates: list[tuple[float, float, float, np.ndarray]] = []
    for yaw in yaw_candidates:
        horizontal_projection = (
            float(direction[0]) * math.cos(yaw)
            + float(direction[1]) * math.sin(yaw)
        )
        pitch_candidates = [
            pitch_bounds[0],
            pitch_bounds[1],
            float(np.clip(canonical_pitch, *pitch_bounds)),
        ]
        optimum_pitch = math.atan2(float(direction[2]), horizontal_projection)
        equivalent_pitch = _equivalent_angle(
            optimum_pitch, canonical_pitch, pitch_bounds
        )
        if equivalent_pitch is not None:
            pitch_candidates.append(equivalent_pitch)
        for pitch in pitch_candidates:
            actual = mount[:3, :3] @ aiming_rotation(yaw, pitch)[:, 0]
            actual /= np.linalg.norm(actual)
            # atan2 is accurate close to zero, unlike acos(dot).
            error = math.atan2(
                float(np.linalg.norm(np.cross(actual, requested_world))),
                float(np.dot(actual, requested_world)),
            )
            candidates.append((error, yaw, pitch, actual))

    minimum_error = min(candidate[0] for candidate in candidates)
    equivalent_candidates = [
        candidate for candidate in candidates
        if candidate[0] <= minimum_error + _TIE_TOL
    ]
    error, yaw, pitch, actual = min(
        equivalent_candidates,
        key=lambda candidate: (
            abs(candidate[1] - previous_yaw),
            abs(candidate[2] - canonical_pitch),
            candidate[0],
        ),
    )
    return AimSolution(
        yaw=float(yaw),
        pitch=float(pitch),
        error_deg=math.degrees(error),
        reachable=error <= _ANGLE_TOL,
        direction_world=actual,
    )


def matrix_to_wxyz(rotation: Sequence[Sequence[float]]) -> np.ndarray:
    """Convert a proper 3-by-3 rotation to a normalized [w, x, y, z] quaternion."""
    matrix = _rotation(rotation)
    trace = float(np.trace(matrix))
    if trace > 0.0:
        scale = 2.0 * math.sqrt(trace + 1.0)
        quaternion = np.array(
            [0.25 * scale, (matrix[2, 1] - matrix[1, 2]) / scale,
             (matrix[0, 2] - matrix[2, 0]) / scale,
             (matrix[1, 0] - matrix[0, 1]) / scale]
        )
    else:
        index = int(np.argmax(np.diag(matrix)))
        other, last = (index + 1) % 3, (index + 2) % 3
        scale = 2.0 * math.sqrt(
            max(0.0, 1.0 + matrix[index, index] - matrix[other, other] - matrix[last, last])
        )
        quaternion = np.empty(4)
        quaternion[0] = (matrix[last, other] - matrix[other, last]) / scale
        quaternion[index + 1] = 0.25 * scale
        quaternion[other + 1] = (matrix[other, index] + matrix[index, other]) / scale
        quaternion[last + 1] = (matrix[last, index] + matrix[index, last]) / scale
    quaternion /= np.linalg.norm(quaternion)
    # q and -q encode the same rotation; choose a deterministic representation.
    significant = np.flatnonzero(np.abs(quaternion) > 1e-15)
    if quaternion[significant[0]] < 0.0:
        quaternion = -quaternion
    return quaternion
