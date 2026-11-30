"""Illustrative joint-space cycle, not a machining or collision-free trajectory."""
from __future__ import annotations
import numpy as np


_FOLD_OFFSET_DEG = np.array([0.0, 18.0, -24.0, 0.0, 6.0, 0.0])
_SWEEP_AMPLITUDE_DEG = np.array([12.0, 0.0, 0.0, 18.0, 0.0, 25.0])
# max |sin(pi*t)**2 * sin(2*pi*t)| on [0, 1], attained at t=1/3, 2/3.
_SWEEP_PEAK = 3.0 * np.sqrt(3.0) / 8.0


def _motion_parameters(home, joint_limits_deg):
    """Scale entire motion curves before evaluating them, preserving smoothness."""
    offset = _FOLD_OFFSET_DEG.copy()
    amplitude = _SWEEP_AMPLITUDE_DEG.copy()
    if joint_limits_deg is None:
        return home + offset, amplitude
    if not isinstance(joint_limits_deg, (list, tuple, np.ndarray)) or len(joint_limits_deg) != 6:
        raise ValueError("joint_limits_deg 必须包含六对角度上下限")

    for index, limits in enumerate(joint_limits_deg):
        if limits is None:
            continue
        if not isinstance(limits, (list, tuple, np.ndarray)) or len(limits) != 2:
            raise ValueError(f"关节 {index + 1} 限位必须为 (lower, upper) 或 None")
        lower, upper = limits
        for bound in (lower, upper):
            if bound is not None and (not np.isscalar(bound) or not np.isfinite(bound)):
                raise ValueError(f"关节 {index + 1} 限位必须为有限角度或 None")
        if lower is not None and upper is not None and lower > upper:
            raise ValueError(f"关节 {index + 1} 限位下限不能大于上限")
        if lower is not None and home[index] < lower:
            raise ValueError(f"home_deg 的关节 {index + 1} 小于下限")
        if upper is not None and home[index] > upper:
            raise ValueError(f"home_deg 的关节 {index + 1} 大于上限")

        lower_margin = np.inf if lower is None else float(home[index] - lower)
        upper_margin = np.inf if upper is None else float(upper - home[index])
        if offset[index] > 0:
            offset[index] = min(offset[index], upper_margin)
        elif offset[index] < 0:
            offset[index] = max(offset[index], -lower_margin)
        # Fold offsets and sweep oscillations use disjoint joint sets. For
        # sweep joints the pose is home + amplitude * the bounded sine product.
        amplitude[index] = min(
            amplitude[index], lower_margin / _SWEEP_PEAK, upper_margin / _SWEEP_PEAK
        )
    return home + offset, amplitude


def demo_state(progress: float, stations, home_deg, joint_limits_deg=None):
    """Alternate smooth stationary sweeps and transfers in a folded posture.

    ``home_deg`` and the optional six pairs of joint limits are in degrees.
    A bound of ``None`` is unlimited; a whole pair of ``None`` leaves that joint
    unlimited. A legal home at a bound may reduce an affected motion to zero.
    Offsets and sweep amplitudes are scaled once per evaluation from the fixed
    home/limits, so no per-frame clipping introduces trajectory corners.

    Progress is clamped to [0, 1]. Endpoints use the folded pose; the middle of
    every stationary segment reaches home. Transfer segments hold folded pose
    while the rail moves. This remains an illustrative joint-space trajectory,
    without machining, collision, velocity, or acceleration validation.
    """
    stations = np.asarray(stations, dtype=float)
    if stations.ndim != 1 or stations.size == 0 or not np.all(np.isfinite(stations)):
        raise ValueError("stations 必须包含至少一个有限站位")
    home = np.asarray(home_deg, dtype=float)
    if home.shape != (6,) or not np.all(np.isfinite(home)):
        raise ValueError("home_deg 必须包含六个有限关节角")
    if not np.isscalar(progress) or not np.isfinite(progress):
        raise ValueError("progress 必须为有限数值")
    folded, amplitude = _motion_parameters(home, joint_limits_deg)
    phase = float(np.clip(progress, 0, 1)) * (2 * len(stations) - 1)
    segment = min(int(phase), 2 * len(stations) - 2)
    local = phase - segment
    blend = local * local * (3 - 2 * local)
    index = segment // 2
    if segment % 2 == 0:
        # Smoothly enter/leave the illustrative sweep at the folded posture.
        weight = np.sin(np.pi * local) ** 2
        q = folded + weight * (home - folded)
        q += weight * np.sin(2 * np.pi * local) * amplitude
        return float(stations[index]), q, f"站位 {index + 1} · 姿态演示"
    return float((1 - blend) * stations[index] + blend * stations[index + 1]), folded, f"换站 {index + 1} → {index + 2}"
