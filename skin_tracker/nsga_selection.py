"""NSGA-II selection for two objectives, both minimized."""
from bisect import bisect_right
from math import isfinite
from numbers import Integral, Real

import numpy as np


def rank_crowding(objectives):
    """Return zero-based Pareto ranks and within-front crowding distances."""
    # Keep integer rail-time ticks exact even in a mixed (int, float) row.
    # The common denominator can exceed 64 bits for decimal rail speeds.
    values = np.asarray(objectives, dtype=object)
    if (values.ndim != 2 or values.shape[1] != 2 or
            not all(isinstance(v, Real) and isfinite(v) for v in values.flat)):
        raise ValueError("Expected a finite, real (N, 2) objective array")
    points = values.tolist()
    rank = np.empty(len(points), dtype=np.intp)
    crowding = np.zeros(len(points))
    fronts, tails = [], []
    previous = None
    # In lexicographic order a distinct earlier point dominates iff its
    # second objective is <= this one. Track each front's minimum in O(N log N).
    for i in sorted(range(len(points)), key=points.__getitem__):
        point = points[i]
        if point != previous:
            level = bisect_right(tails, point[1])
            if level == len(tails):
                fronts.append([])
                tails.append(point[1])
            else:
                tails[level] = point[1]
            previous = point
        rank[i] = level
        fronts[level].append(i)

    for front in fronts:
        if len(front) <= 2:
            crowding[front] = np.inf
            continue
        for axis in range(2):
            order = sorted(front, key=lambda i: points[i][axis])
            column = [points[i][axis] for i in order]
            span = column[-1] - column[0]
            if span == 0:
                continue  # No artificial boundary preference for a flat objective.
            if not isfinite(span):  # Opposite, near-maximum finite floats.
                column = [v * .5 for v in column]
                span = column[-1] - column[0]
            crowding[order[0]] = crowding[order[-1]] = np.inf
            for i, left, right in zip(order[1:-1], column, column[2:]):
                crowding[i] += (right - left) / span
    return rank, crowding


def _count(value):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError("Selection count must be a nonnegative integer")
    return int(value)


def survivors(objectives, size, rng):
    """Select distinct indices from the combined parent and offspring population."""
    size = _count(size)
    rank, crowding = rank_crowding(objectives)
    if size > len(rank):
        raise ValueError("Selection size exceeds the population")
    return np.lexsort((rng.permutation(len(rank)), -crowding, rank))[:size]


def tournament(rank, crowding, count, rng):
    """Draw independent binary tournaments, preferring low rank then high distance."""
    count = _count(count)
    rank, crowding = np.asarray(rank), np.asarray(crowding)
    if (rank.ndim != 1 or crowding.shape != rank.shape or not np.isfinite(rank).all()
            or np.isnan(crowding).any() or (count and not len(rank))):
        raise ValueError("Expected matching rank and crowding vectors with eligible parents")
    if len(rank) < 2:
        return np.zeros(count, dtype=np.intp)
    # Sample distinct opponents in random order, so the first wins exact ties fairly.
    a = rng.integers(len(rank), size=count)
    b = rng.integers(len(rank) - 1, size=count)
    b += b >= a
    better = (rank[b] < rank[a]) | ((rank[b] == rank[a]) & (crowding[b] > crowding[a]))
    return np.where(better, b, a)
