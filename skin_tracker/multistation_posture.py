"""Cutting-posture metrics at the configured TCP, with the rail locked."""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np


@dataclass(frozen=True)
class CuttingPosture:
    joint_margin_deg: float
    position_isotropy: float
    stiffness_n_mm: float


def cutting_posture(q_deg, lower_deg, upper_deg, jacobian, joint_stiffness):
    # All six columns use radians. Restrict the Jacobian to translation so its
    # condition ratio has no dependence on a length chosen to weight rotation.
    linear = jacobian[:3]
    singular = np.linalg.svd(linear, compute_uv=False)
    ratio = singular[-1] / singular[0] if singular[0] else 0.
    # C = Jv Kq^-1 Jv^T in m/N. Its largest eigenvalue is the maximum
    # displacement per unit force over all directions at this TCP.
    max_compliance = np.linalg.eigvalsh((linear / joint_stiffness) @ linear.T)[-1]
    stiffness = .001 / max_compliance if max_compliance > 0. else np.inf
    margin = np.min(np.minimum(q_deg - lower_deg, upper_deg - q_deg))
    return CuttingPosture(float(margin), float(ratio), float(stiffness))


def cut_jacobian_cache(kinematics, stiffness):
    lower, upper = np.rad2deg(kinematics.lower_rad), np.rad2deg(kinematics.upper_rad)

    @lru_cache(maxsize=128)
    def evaluate(rail, angles):
        q = np.asarray(angles)
        jac = kinematics.jacobian(rail, q)
        return jac, cutting_posture(q, lower, upper, jac, stiffness)

    return evaluate


def posture_minima(states):
    minima = {}
    for key in ("joint_margin_deg", "position_isotropy", "stiffness_n_mm"):
        value = min(getattr(state.posture, key) for state in states)
        minima[key] = value if np.isfinite(value) else None
    return minima
