"""Coarse-to-fine tool roll selection on a periodic angular grid."""
from functools import lru_cache

import numpy as np


def _distance(a, b):
    return abs((a - b + 180.) % 360. - 180.)


def roll_span(start, end):
    """Positive local-Z sweep. Equal endpoints lock the tool roll."""
    if not (-360. <= start <= 360. and -360. <= end <= 360.):
        raise ValueError("冗余角起点和终点必须位于 −360°～360°")
    delta = end - start
    if abs(delta) > 360.:
        raise ValueError("冗余角起点与终点之差不能超过 360°")
    return 360. if abs(delta) == 360. else delta % 360.


def roll_value(start, end, offset):
    """Map one or more positive offsets back into the entered angle convention."""
    span = roll_span(start, end)
    if span == 360.:
        return min(start, end) + offset
    angles = start + offset
    if start > end:
        # Keep common wrapped inputs in their own display convention, e.g.
        # 330 → 30 passes through 0 and 170 → -170 passes through ±180.
        seam = 360. if end >= 0. else 0. if start <= 0. else max(start, min(180., end + 360.))
        angles = angles - 360. * ((angles >= seam) & (offset > 0.))
    aligned = (offset > 0.) & (abs(offset - span) <= 1e-12)
    if np.isscalar(offset):
        return end if aligned else angles
    return np.where(aligned, end, angles)


def roll_angles(step, start=0., end=360.):
    """Equally spaced samples, including an aligned end except on a full turn."""
    if not 1. <= step <= 180.:
        raise ValueError("冗余角步长必须位于 1°～180°")
    span = roll_span(start, end)
    # Generate offsets from zero to avoid accumulating error from a nonzero start.
    offsets = np.arange(0., 360., step)
    return roll_value(start, end, offsets[(offsets < 360.) & (offsets <= span + 1e-12)])


def sampled_rolls(settings):
    return roll_angles(settings["gamma_step_deg"], settings.get("gamma_start_deg", 0.),
                       settings.get("gamma_end_deg", 360.))


def roll_grid(step, start=0., end=360.):
    grid = roll_angles(step, start, end)
    if step > 10.:
        return grid, grid
    if start == 0. and end == 360.:
        # Preserve the legacy full-circle search even for a step such as 7°.
        grid = np.union1d(grid, [0., 90., 180., 270.])
        anchors = [grid[np.argmin(_distance(grid, target))] for target in range(0, 360, 45)]
        return grid, np.array(anchors)
    # Anchor both ends of a bounded grid. Never insert an off-grid quarter turn.
    intervals = int(np.ceil((len(grid) - 1) * step / 45.))
    indices = np.rint(np.linspace(0, len(grid) - 1, intervals + 1)).astype(int)
    return grid, grid[indices]


def refine_rolls(grid, anchors, step, probe):
    """Probe at most two distinct basins, retaining coarse coverage for final checking."""
    def nearest(target):
        return float(grid[np.argmin(_distance(grid, target))])

    @lru_cache(None)
    def rank(angle):
        values = np.asarray(probe(angle), dtype=float)
        finite = values[np.isfinite(values)]
        # Partial coverage matters when a long straight can be split among stations.
        return (-len(finite), float(max(finite)) if len(finite) else np.inf)

    starts = set(map(float, anchors))
    if not any(rank(angle)[0] < 0 for angle in sorted(starts)):
        starts.update(nearest(a + 22.5) for a in anchors)
    choices = sorted(starts, key=lambda a: (*rank(a), a))
    centres = []
    for angle in choices:
        if rank(angle)[0] < 0 and all(_distance(angle, other) >= 45. for other in centres):
            centres.append(angle)
            if len(centres) == 2:
                break
    keep = set(starts)
    for centre in centres:
        radius = 22.5
        while True:
            offset = max(step, radius)
            choices = (centre, nearest(centre - offset), nearest(centre + offset))
            centre = min(choices, key=rank)
            if radius <= step:
                break
            radius *= .5
        keep.update((centre, nearest(centre - step), nearest(centre + step)))
    return sorted(keep)


def roll_search_report(planners):
    first = planners[0]
    step = first.settings["gamma_step_deg"]
    return dict(strategy="adaptive" if step <= 10. else "uniform", step_deg=step,
                start_deg=first.settings.get("gamma_start_deg", 0.),
                end_deg=first.settings.get("gamma_end_deg", 360.),
                evaluated_modes=sum(len(p.modes) for p in planners),
                full_grid_modes=sum(len(p.roll_grid) * len(p.names) for p in planners),
                pilot_ik_calls=sum(p.pilot_ik_calls for p in planners))
