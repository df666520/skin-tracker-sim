"""Posture and speed sensitivity on one ordered paper-MDG cutter path.

The caller supplies IK solutions that passed the Jacobian rank test. Results
describe that graph only, before any omitted collision or exact station-count
checks. The stiffness filter is for the weakest translation direction.
"""
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from scipy.spatial.distance import cdist


_KEYS = ("min_joint_margin_deg", "min_position_isotropy", "min_stiffness_n_mm")
_UPPER = (180., 1., np.inf)
_SPEED_SCALES = (.5, .75, 1., 1.25, 1.5, 2.)


@dataclass(frozen=True, slots=True, eq=False)
class _PackedLayer:
    groups: tuple[tuple[int, np.ndarray, np.ndarray], ...]

    def __len__(self):
        return sum(len(arms) for _, arms, _ in self.groups)


def _groups(layer):
    if isinstance(layer, _PackedLayer):
        yield from layer.groups
        return
    stations = defaultdict(list)
    for (station, _), sample in layer.items():
        stations[station].append(sample)
    for station, samples in stations.items():
        arms = np.asarray([q for q, _ in samples], dtype=np.float64)
        values = np.asarray([(p.joint_margin_deg, p.position_isotropy, p.stiffness_n_mm)
                             for _, p in samples], dtype=np.float64)
        yield station, arms, values


def pack_layers(layers, check):
    """Snapshot IK candidates for repeated threshold scans at 72 bytes per node.

    Each station has two aligned float64 matrices of six angles and three
    posture metrics. Row identity within a station preserves the roll choice.
    No input dictionaries, arm arrays or posture objects are retained.
    """
    packed = []
    for layer in layers:
        check()
        groups = []
        for station, arms, values in _groups(layer):
            check()
            arms.flags.writeable = values.flags.writeable = False
            groups.append((station, arms, values))
        packed.append(_PackedLayer(tuple(groups)))
    return tuple(packed)


def candidate_pairs(prev_arms, arms, allowed, *, sparse_only=False):
    """One-axis prefilter. Callers must check the returned six-axis deltas.

    Threshold analysis may request None when direct matrix tests are cheaper.
    The production graph always receives the full set of candidate pairs.
    """
    small = len(prev_arms) * len(arms) <= 4096
    if sparse_only and small:
        return None
    # At fine roll spacing most pairs violate the speed limit on the joint
    # with greatest travel relative to its allowance. Reject those pairs first.
    spread = np.maximum(np.ptp(arms, axis=0), np.ptp(prev_arms, axis=0))
    axis = np.argmax(spread / allowed)
    left, right = prev_arms[:, axis], arms[:, axis]
    if small:
        dest, source = np.nonzero(np.abs(right[:, None] - left) <= allowed[axis])
    else:
        # Avoid a quadratic distance matrix for fine grids. Widen the search
        # by one ulp so rounding of the subtraction cannot drop a boundary
        # pair. Callers recheck all six inequalities including this axis.
        order = np.argsort(left)
        sorted_left = left[order]
        radius = np.nextafter(allowed[axis], np.inf)
        start = np.searchsorted(sorted_left, right - radius)
        stop = np.searchsorted(sorted_left, right + radius, side="right")
        sizes = stop - start
        if sparse_only:
            # The compiled distance kernel for equal limits breaks even at
            # fewer pairs per target than testing six unequal limits. This
            # crossover only selects the representation, never prunes a pair.
            crossover = 8 if np.all(allowed == allowed[0]) else 32
            if sizes.sum() > len(right) * crossover:
                return None
        dest = np.repeat(np.arange(len(right)), sizes)
        # Expand each half-open [start, stop) range in destination order.
        offsets = stop - np.cumsum(sizes)
        source = order[np.arange(len(dest)) + offsets[dest]]
    return dest, source, np.abs(arms[dest] - prev_arms[source])


def _cut_masks(prev_arms, arms, bounds):
    """One station's legal predecessor masks, indexed by speed, target, source."""
    if np.all(bounds == bounds[:, :1]):
        # With equal joint limits the six inequalities are exactly a Chebyshev
        # distance test. Compute it only once, including for all speed scans.
        distance = cdist(arms, prev_arms, metric="chebyshev")
        return distance <= bounds[:, 0, None, None]
    # Keep the original per-axis comparisons for unequal limits, including
    # the solver's absolute tolerance. Normalizing angles can alter a tie.
    valid = np.ones((len(bounds), len(arms), len(prev_arms)), dtype=bool)
    for axis in range(6):
        delta = np.abs(arms[:, axis, None] - prev_arms[:, axis])
        valid &= delta <= bounds[:, axis, None, None]
    return valid


def _widest_arrivals(previous, arms, capacity, allowed):
    """Best path minimum at each node, independently for each posture limit."""
    prev_arms, departures = previous
    pairs = candidate_pairs(prev_arms, arms, allowed, sparse_only=True)
    if pairs is None:
        dest, source = np.nonzero(_cut_masks(prev_arms, arms, allowed[None, :])[0])
    else:
        dest, source, delta = pairs
        feasible = np.all(delta <= allowed, axis=1)
        dest, source = dest[feasible], source[feasible]
    arrivals = np.full_like(capacity, -np.inf)
    if len(dest):
        starts = np.r_[0, np.flatnonzero(np.diff(dest)) + 1]
        best = np.maximum.reduceat(departures[source], starts, axis=0)
        targets = dest[starts]
        arrivals[targets] = np.minimum(best, capacity[targets])
    return arrivals


def _metrics(layers, limits, allowed, check):
    # Keep only the three scalar samples per node for exact percentiles.
    samples = np.empty((3, sum(map(len, layers))))
    ceilings = np.full(3, np.inf)
    offset = 0
    previous = {}
    for i, layer in enumerate(layers):
        check()
        current, peaks = {}, {}
        coverage = np.full(3, -np.inf)
        path = np.full(3, -np.inf)
        for station, arms, values in _groups(layer):
            check()
            samples[:, offset:offset + len(values)] = values.T
            offset += len(values)
            # Each column varies only one bound. A node failing either of
            # the other two is unusable even when that bound is disabled.
            failed = values < limits
            eligible = (failed.sum(axis=1, keepdims=True) - failed) == 0
            capacity = np.where(eligible, np.clip(values, 0., _UPPER), -np.inf)
            coverage = np.maximum(coverage, capacity.max(axis=0))
            if i == 0:
                arrivals = capacity
            elif station in previous:
                arrivals = _widest_arrivals(previous[station], arms, capacity, allowed[i-1])
            else:
                arrivals = np.full_like(capacity, -np.inf)
            current[station] = (arms, capacity, arrivals)
            peaks[station] = arrivals.max(axis=0)
            path = np.maximum(path, peaks[station])
        ceilings = np.minimum(ceilings, coverage)
        previous = {}
        for station, (arms, capacity, arrivals) in current.items():
            # Switches can start only at arrivals from a different station.
            # Include the two endpoint postures at each shared cutter location.
            if 0 < i < len(layers)-1:
                other = np.full(3, -np.inf)
                for origin, peak in peaks.items():
                    if station != origin:
                        other = np.maximum(other, peak)
                arrivals = np.maximum(arrivals, np.minimum(capacity, other))
            keep = (arrivals > -np.inf).any(axis=1)
            if keep.all():
                previous[station] = (arms, arrivals)
            elif keep.any():
                previous[station] = (arms[keep], arrivals[keep])

    result = {}
    for key, row, limit, ceiling, best in zip(_KEYS, samples, limits, ceilings, path):
        check()
        rejected = int(np.count_nonzero(row < limit))
        if not np.isfinite(row).all():
            row = row[np.isfinite(row)]
        quantiles = (np.percentile(row, [0, 10, 50, 90, 100], overwrite_input=True).tolist()
                     if len(row) else [None] * 5)
        result[key] = dict(zip(("min", "p10", "p50", "p90", "max"), quantiles),
                           rejected=rejected,
                           path_ceiling=float(best) if np.isfinite(best) else None,
                           coverage_ceiling=float(ceiling) if np.isfinite(ceiling) else None)
    return result


def _scenarios(baseline, metrics):
    """Represent each scan by columns into one shared set of graph computations."""
    rows = [baseline]
    indices = {}
    for column, key in enumerate((*_KEYS, "speed_scale")):
        current = baseline[column]
        if key == "speed_scale":
            values = _SPEED_SCALES
        else:
            data = metrics[key]
            upper = _UPPER[column]
            values = {0., current}
            for name in ("p10", "p50", "p90"):
                if data[name] is not None:
                    values.add(min(upper, max(0., float(f"{data[name]:.4g}"))))
            # Preserve exact endpoints because equality is admissible.
            values.update(data[name] for name in ("coverage_ceiling", "path_ceiling")
                          if data[name] is not None)
            if len(values) < 4:
                values.update((.75 * current, min(upper, 1.25 * current)))
        indices[key] = []
        for value in sorted(values):
            if value == current:
                indices[key].append(0)
            elif np.isfinite(value):
                indices[key].append(len(rows))
                row = baseline.copy()
                row[column] = value
                rows.append(row)
    return np.asarray(rows), indices


def _packed_sources(mask):
    """Pack each predecessor set into whole words with zero padding."""
    data = np.packbits(mask, axis=-1)
    words = np.zeros((*mask.shape[:-1], (mask.shape[-1] + 63) // 64), dtype=np.uint64)
    words.view(np.uint8)[..., :data.shape[-1]] = data
    return words


def _advance(previous, arms, valid, bounds, speed_indices, cut_counts):
    """Propagate all scans across one same-station interval, without edge dicts."""
    prev_arms, prev_valid, departures = previous
    pairs = candidate_pairs(prev_arms, arms, bounds[-1], sparse_only=True)
    if pairs is not None:
        # Tight speed bounds can leave only one or two links per target.
        # In that case, avoid building a matrix over all angle combinations.
        dest, source, delta = pairs
        arrivals = np.zeros_like(valid)
        if len(dest):
            speed_ok = delta[:, 0, None] <= bounds[:, 0]
            for axis in range(1, 6):
                speed_ok &= delta[:, axis, None] <= bounds[:, axis]
            edges = valid[dest] & prev_valid[source] & speed_ok[:, speed_indices]
            cut_counts += np.count_nonzero(edges, axis=0)
            starts = np.r_[0, np.flatnonzero(np.diff(dest)) + 1]
            arrivals[dest[starts]] = np.logical_or.reduceat(edges & departures[source], starts, axis=0)
        return arrivals
    # Share the ordinary-speed mask across all posture scans. Expand the
    # speed dimension to scenarios only after packing the predecessor sets.
    sources = _packed_sources(_cut_masks(prev_arms, arms, bounds))[speed_indices]
    eligible = sources & _packed_sources(prev_valid.T)[:, None, :]
    counts = np.bitwise_count(eligible).sum(axis=2, dtype=np.int64)
    counts *= valid.T
    cut_counts += counts.sum(axis=1)
    # Structural counts include disconnected edges. Propagate only from
    # reached nodes when some eligible predecessors are inaccessible.
    if np.array_equal(departures, prev_valid):
        return counts.T > 0
    reachable = sources & _packed_sources(departures.T)[:, None, :]
    return np.any(reachable, axis=2).T & valid


def _summaries(layers, dt, speeds, scenarios, check):
    # The solver disables any lower bound set to zero.
    limits = np.where(scenarios[:, :3] > 0, scenarios[:, :3], -np.inf)
    scales, speed_indices = np.unique(scenarios[:, 3], return_inverse=True)
    speed_limits = speeds * scales[:, None]
    n = len(scenarios)
    nodes, empty, bottleneck, cuts, dense, sparse, gap = np.zeros((7, n), dtype=np.int64)
    minimum, min_edges = np.full((2, n), np.iinfo(np.int64).max)
    previous = {}
    for i, layer in enumerate(layers):
        check()
        current = {}
        counts, active, reached, edge_counts, squared = np.zeros((5, n), dtype=np.int64)
        if i:
            bounds = dt[i-1] * speed_limits + 1.e-9
        for station, arms, values in _groups(layer):
            check()
            valid = ~((values[:, 0, None] < limits[:, 0]) |
                      (values[:, 1, None] < limits[:, 1]) |
                      (values[:, 2, None] < limits[:, 2]))
            keep = valid.any(axis=1)
            if not keep.all():
                if not keep.any():
                    continue
                valid, arms = valid[keep], arms[keep]
            size = np.count_nonzero(valid, axis=0)
            counts += size
            active += size > 0
            squared += size * size
            if i == 0:
                arrivals = valid
            elif station not in previous:
                arrivals = np.zeros_like(valid)
            else:
                arrivals = _advance(previous[station], arms, valid, bounds, speed_indices, edge_counts)
            reached += arrivals.any(axis=0)
            current[station] = (arms, valid, arrivals)
        nodes += counts
        empty += counts == 0
        bottleneck[counts < minimum] = i + 1
        np.minimum(minimum, counts, out=minimum)
        gap[(gap == 0) & (reached == 0)] = i + 1
        if i:
            cuts += edge_counts
            np.minimum(min_edges, edge_counts, out=min_edges)
        if 0 < i < len(layers)-1:
            dense += counts * counts - squared
            sparse += np.where(active > 1, 2*counts + active*(active-1), 0)
            # As in solve_mdg, identity or one cross-station switch is legal.
            # Use arrival counts captured before switching, never a switch chain.
            for _, valid, arrivals in current.values():
                from_other_station = reached > arrivals.any(axis=0)
                arrivals |= valid & from_other_station
        previous = current
    return [dict(nodes=int(nodes[j]), min_nodes=int(minimum[j]), bottleneck=int(bottleneck[j]),
                 empty_layers=int(empty[j]), cut_edges=int(cuts[j]), min_cut_edges=int(min_edges[j]),
                 dense_switch_edges=int(dense[j]), sparse_switch_edges=int(sparse[j]),
                 connected=not bool(gap[j]), first_gap=int(gap[j]) or None)
            for j in range(n)]


def analyze_thresholds(layers, arc_mm, settings, check, *, sweep=True):
    """Return JSON-ready graph counts and one-at-a-time parameter scans.

    Accepts pack_layers output or layers mapping (station, roll column) to
    (six unwrapped joint angles in degrees, CuttingPosture). Report indices start at 1.
    coverage_ceiling requires a node per location. path_ceiling additionally
    requires one continuous path under the given joint speed limits.
    """
    arc = np.asarray(arc_mm, dtype=float)
    if (arc.shape != (len(layers),) or len(layers) < 2 or not np.isfinite(arc).all()
            or np.any(np.diff(arc) <= 0)):
        raise ValueError("刀位层须按严格递增的弧长排列，且至少包含两个刀位。")
    baseline = np.array([*(settings[key] for key in _KEYS), 1.], dtype=float)
    dt = np.diff(arc) / settings["feed_mm_s"]
    speeds = np.asarray(settings["mdg_joint_speeds_deg_s"])
    if sweep:
        metrics = _metrics(layers, np.where(baseline[:3] > 0., baseline[:3], -np.inf),
                           dt[:, None] * speeds + 1.e-9, check)
        scenarios, indices = _scenarios(baseline, metrics)
    else:
        metrics, scenarios, indices = {}, baseline[None, :], {}
    summaries = _summaries(layers, dt, speeds, scenarios, check)
    scans = {key: [dict(summaries[j], value=float(scenarios[j, column])) for j in rows]
             for column, (key, rows) in enumerate(indices.items())}
    return dict(current=summaries[0], scans=scans, metrics=metrics)
