"""Compare machining fronts in the common minimization space (time, -stiffness)."""
from math import fsum, isfinite

import numpy as np


_TOLERANCE = (1.e-9, 1.e-7)  # seconds and N/mm, before normalization
_REFERENCE = 1.1


def _points(front):
    values = np.array([(p["time_s"], p["mean_stiffness_n_mm"]) for p in front],
                      dtype=float).reshape(-1, 2)
    if not np.isfinite(values).all():
        raise ValueError("Front objectives must be finite")
    values[:, 1] *= -1.
    return values


def _hypervolume(points):
    """Sweep left to right, counting only new strips under the reference point."""
    top = _REFERENCE
    areas = []
    for x, y in sorted(points.tolist()):
        if x >= _REFERENCE:
            break
        if y < top:
            areas.append((_REFERENCE - x) * (top - y))
            top = y
    return fsum(areas)


def compare_fronts(mdg, nsga):
    """Compare NSGA-II to MDG. Counts refer to input rows, regardless of order.

    Scale each objective by the MDG range, or max(1, abs(ideal)) for a constant
    objective. Missing reference metrics and IGD+ to an empty set are None.
    """
    reference, candidate = _points(mdg), _points(nsga)
    result = dict(mdg_count=len(reference), nsga_count=len(candidate), matched_count=0,
                  coverage=None, mdg_hv=0., nsga_hv=None if len(candidate) else 0.,
                  hv_ratio=None, igd_plus=None)
    if not len(reference):
        return result

    with np.errstate(over="raise", invalid="raise"):
        ideal = reference.min(axis=0)
        span = reference.max(axis=0) - ideal
        scale = np.where(span > 0., span, np.maximum(1., np.abs(ideal)))
        mdg_hv = _hypervolume((reference - ideal) / scale)
        nsga_hv = _hypervolume((candidate - ideal) / scale)
        matched = 0
        distances = []
        for point in reference:
            if not len(candidate):
                break
            delta = candidate - point
            if (np.abs(delta) <= _TOLERANCE).all(axis=1).any():
                matched += 1
            # IGD+ penalizes only directions in which the approximation is worse.
            excess = np.maximum(delta, 0.) / scale
            distances.append(float(np.hypot(excess[:, 0], excess[:, 1]).min()))
    result.update(matched_count=matched, coverage=matched / len(reference),
                  mdg_hv=mdg_hv, nsga_hv=nsga_hv, hv_ratio=nsga_hv / mdg_hv,
                  igd_plus=fsum(distances) / len(distances) if distances else None)
    if not all(isfinite(v) for v in result.values() if v is not None):
        raise ValueError("Front metrics exceed the finite numeric range")
    return result
