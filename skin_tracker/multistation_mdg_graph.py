"""Dense and station-aggregated arrival/departure graphs for ordered straight cuts.

Internal station changes assume that their cost and feasibility depend only
on the station pair. Cutting edges, in contrast, retain both endpoint rolls.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from math import isfinite, lcm
from numbers import Integral


Node = tuple[int, int]  # station index, roll index


@dataclass(frozen=True)
class MDGLine:
    """edges[i][u, v] is mean load stiffness over the cutting step i -> i+1."""
    arc_mm: Sequence[float]
    layers: Sequence[Collection[Node]]
    edges: Sequence[Mapping[tuple[Node, Node], float]]
    switch_layers: Collection[int]


def switch_edge_counts(lines):
    """Structural counts at switch layers before tracking, length or budget checks."""
    dense = sparse = 0
    for line in lines:
        for layer in line.switch_layers:
            counts = Counter(station for station, _ in line.layers[layer])
            station_count = len(counts)
            if station_count > 1:
                nodes = sum(counts.values())
                dense += sum(count * (nodes - count) for count in counts.values())
                sparse += 2 * nodes + station_count * (station_count - 1)
    return dense, sparse


@dataclass(frozen=True)
class MDGCut:
    line: int
    start: int
    end: int
    nodes: tuple[Node, ...]


@dataclass(frozen=True)
class MDGPlan:
    time_s: float
    mean_stiffness_n_mm: float
    cuts: tuple[MDGCut, ...]


@dataclass(frozen=True, slots=True)
class _Step:
    previous: _Step | None
    line: int
    layer: int
    left: Node
    right: Node


@dataclass(frozen=True, slots=True)
class _Label:
    overhead: int       # integer time ticks; cutting time is common to each path
    area: float         # integrated stiffness, to maximize
    trace: _Step | None


def _keep(front, candidate):
    if any(old.overhead <= candidate.overhead and old.area >= candidate.area for old in front):
        return
    front[:] = [old for old in front
                if old.overhead < candidate.overhead or old.area > candidate.area]
    front.append(candidate)


def _sparse_transfer(arrivals, targets, moves, lead, can_leave, new_start, *, same_station, count_split,
                     station_bits, exact_station_count, check):
    """U by source station -> W by target station -> feasible departure nodes.

    Keep the spent split budget and visited stations in U/W for future choices.
    Once a station is left, the length accrued since entering it is immaterial.
    """
    groups = defaultdict(list)
    for (station, _angle), resources in arrivals.items():
        check()
        for (used, start, visited), labels in resources.items():
            if can_leave(used, start):
                front = groups[station, used, visited]
                for label in labels:
                    _keep(front, label)

    incoming = defaultdict(dict)
    for dest in sorted({node[0] for node in targets}):
        check()
        for (station, used, visited), labels in groups.items():
            if station == dest and not same_station:
                continue
            move = moves[station][dest]
            if move is None:
                continue
            next_visited = visited | station_bits[dest]
            if exact_station_count is not None and next_visited.bit_count() > exact_station_count:
                continue
            front = incoming[dest].setdefault((used + count_split, new_start, next_visited), [])
            for label in labels:
                _keep(front, _Label(label.overhead + move + lead, label.area, label.trace))
    return {node: {resource: list(labels) for resource, labels in incoming[node[0]].items()}
            for node in targets if node[0] in incoming}


def _dense_transfer(arrivals, targets, moves, lead, can_leave, new_start, *, same_station, count_split,
                    station_bits, exact_station_count, check):
    """Relax each reachable source-configuration to destination-configuration arc directly."""
    incoming = {}
    for (station, _angle), resources in arrivals.items():
        check()
        for (used, start, visited), labels in resources.items():
            if not can_leave(used, start):
                continue
            for ordinal, dest in enumerate(targets):
                if ordinal and ordinal % 512 == 0:
                    check()
                target_station = dest[0]
                if station == target_station and not same_station:
                    continue
                move = moves[station][target_station]
                if move is None:
                    continue
                next_visited = visited | station_bits[target_station]
                if exact_station_count is not None and next_visited.bit_count() > exact_station_count:
                    continue
                front = incoming.setdefault(dest, {}).setdefault((used + count_split, new_start, next_visited), [])
                for label in labels:
                    _keep(front, _Label(label.overhead + move + lead, label.area, label.trace))
    return incoming


def _time_grid(move_s, lead_s):
    count = len(move_s)
    if not count or any(len(row) != count for row in move_s):
        raise ValueError("MDG 转站时间矩阵须为非空方阵")
    moves = []
    lead = Fraction(str(float(lead_s)))
    scale = lead.denominator
    for i, row in enumerate(move_s):
        times = []
        for j, value in enumerate(row):
            seconds = float(value)
            if not seconds >= 0 or (i == j and seconds != 0):
                raise ValueError("MDG 转站时间须非负且对角线为零")
            time = None
            if isfinite(seconds):
                time = value if isinstance(value, Fraction) else Fraction(str(seconds))
            if time is not None:
                scale = lcm(scale, time.denominator)
            times.append(time)
        moves.append(times)
    return ([[int(time * scale) if time is not None else None for time in row] for row in moves],
            int(lead * scale), scale)


def _cuts(trace):
    steps = []
    while trace is not None:
        steps.append(trace)
        trace = trace.previous
    cuts = []
    nodes = []
    for step in reversed(steps):
        if nodes and (step.line != line or step.left[0] != nodes[-1][0]):
            cuts.append(MDGCut(line, start, start + len(nodes) - 1, tuple(nodes)))
            nodes = []
        if not nodes:
            line, start = step.line, step.layer
            nodes.append(step.left)
        nodes.append(step.right)
    if nodes:
        cuts.append(MDGCut(line, start, start + len(nodes) - 1, tuple(nodes)))
    return tuple(cuts)


def solve_mdg(lines: Sequence[MDGLine], move_s, *, feed_mm_s: float, lead_s: float,
              max_splits: int | None = None, min_length_mm: float = 0.,
              exact_station_count: int | None = None,
              check: Callable[[], None] | None = None, graph_mode: str = "sparse",
              layer_progress: Callable[[int, int], None] | None = None) -> list[MDGPlan]:
    """Compute one witness per Pareto pair on the supplied discrete cut graph.

    move_s is the station-pair time (+inf may exclude a pair). The paper
    model includes t0 in off-diagonal times and sets lead_s to zero.
    Each CAD line and each additional cut pays lead_s once. At the boundary
    between CAD lines a new roll is permitted even when keeping the station.
    An entire unsplit CAD line is admissible even if shorter than min_length_mm.
    Dense mode enumerates the configuration pairs on demand at each switch
    and line boundary. Both modes use the same Pareto and cutting-edge updates.
    When exact_station_count is supplied, compute the front among plans using
    that many distinct station indices for cutting over all CAD lines.
    """
    if (not isfinite(feed_mm_s) or feed_mm_s <= 0 or not isfinite(lead_s) or lead_s < 0
            or not isfinite(min_length_mm) or min_length_mm < 0
            or (max_splits is not None and (not isinstance(max_splits, Integral) or max_splits < 0))):
        raise ValueError("MDG 的速度、抬落耗时、最短切削长度或切分预算无效")
    moves, lead, scale = _time_grid(move_s, lead_s)
    if exact_station_count is not None and (isinstance(exact_station_count, bool)
            or not isinstance(exact_station_count, Integral) or exact_station_count < 1):
        raise ValueError("MDG 实际使用站位数须为正整数")
    if graph_mode not in ("dense", "sparse"):
        raise ValueError("MDG 图模式须为 sparse 或 dense")
    transfer = _dense_transfer if graph_mode == "dense" else _sparse_transfer
    check = check or (lambda: None)
    # Without the count constraint all histories share 0, so visits add no DP states.
    station_bits = [1 << i for i in range(len(moves))] if exact_station_count is not None else [0] * len(moves)
    transfer_options = dict(station_bits=station_bits, exact_station_count=exact_station_count, check=check)
    if exact_station_count is not None and (exact_station_count > len(moves)
            or (max_splits is not None and exact_station_count > len(lines) + max_splits)):
        return []
    arrivals = {}
    length = 0.
    for number, line in enumerate(lines):
        check()
        arc = line.arc_mm
        if (len(arc) < 2 or len(arc) != len(line.layers) or len(arc) - 1 != len(line.edges)
                or any(not isfinite(x) for x in arc) or any(b <= a for a, b in zip(arc, arc[1:]))):
            raise ValueError("MDG 刀位层须按照严格递增弧长排列，并为每对相邻层提供切削边")
        layers = [set(nodes) for nodes in line.layers]
        if any(station < 0 or station >= len(moves) for layer in layers for station, _ in layer):
            raise ValueError("MDG 节点站位超出转站矩阵范围")
        if any(i <= 0 or i >= len(arc) - 1 for i in line.switch_layers):
            raise ValueError("MDG 只允许在直线的内部刀位层额外切分")
        length += float(arc[-1] - arc[0])
        # -1 means the current cut is already long enough; histories with
        # different starts can then share a state. Whole lines may be short.
        initial = -1 if min_length_mm == 0 else 0
        if number == 0:
            arrivals = {node: {(0, initial, station_bits[node[0]]): [_Label(lead, 0., None)]} for node in layers[0]}
        else:
            arrivals = transfer(arrivals, layers[0], moves, lead, lambda used, start: True,
                                initial, same_station=True, count_split=False, **transfer_options)

        for i, edges in enumerate(line.edges):
            check()
            if layer_progress is not None:
                layer_progress(i, len(line.edges))
            if not arrivals:
                return []
            # A shared cut point's departure layer contains identity arcs
            # plus cross-station arcs. Switches use arrivals only, preventing
            # zero-cut switch chains or roll jumps at the same station.
            if i in line.switch_layers and arc[-1] - arc[i] >= min_length_mm - 1.e-8:
                switched = transfer(
                    arrivals, layers[i], moves, lead,
                    lambda used, start: start == -1 and (max_splits is None or used < max_splits),
                    -1 if min_length_mm == 0 else i, same_station=False, count_split=max_splits is not None,
                    **transfer_options)
                for node, states in switched.items():
                    target = arrivals.setdefault(node, {})
                    for resource, labels in states.items():
                        front = target.setdefault(resource, [])
                        for label in labels:
                            _keep(front, label)

            following = {}
            distance = float(arc[i + 1] - arc[i])
            for ordinal, ((left, right), mean_k) in enumerate(edges.items()):
                if ordinal % 512 == 0:
                    check()
                if (left not in layers[i] or right not in layers[i + 1] or left[0] != right[0]
                        or not isfinite(mean_k) or mean_k < 0):
                    raise ValueError("MDG 切削边须连接同站相邻层的有效节点并提供有限非负刚度")
                area = distance * mean_k
                for (used, start, visited), labels in arrivals.get(left, {}).items():
                    mature = start == -1 or arc[i + 1] - arc[start] >= min_length_mm - 1.e-8
                    front = following.setdefault(right, {}).setdefault((used, -1 if mature else start, visited), [])
                    for label in labels:
                        _keep(front, _Label(label.overhead, label.area + area,
                                            _Step(label.trace, number, i, left, right)))
            arrivals = following
    final = []
    for states in arrivals.values():
        for (_, _, visited), labels in states.items():
            if exact_station_count is not None and visited.bit_count() != exact_station_count:
                continue
            for label in labels:
                _keep(final, label)
    return [MDGPlan(length / feed_mm_s + label.overhead / scale, label.area / length, _cuts(label.trace))
            for label in sorted(final, key=lambda label: (-label.area, label.overhead))]
