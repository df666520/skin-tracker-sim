"""Feasible-path NSGA-II for the manuscript's single ordered CL sequence.

A gene is one verified cutting edge (departure, arrival, integrated stiffness).
The reachability index only removes dead ends. No optimal label, shortest
path, MDG witness or reference front is used in initialization or variation.
"""
from collections import defaultdict
from dataclasses import dataclass
from random import Random
from time import perf_counter

import numpy as np

from .multistation_mdg_graph import MDGCut, MDGPlan, Node, _time_grid
from .nsga_selection import rank_crowding, survivors, tournament


Gene = tuple[Node, Node, float]
Path = tuple[Gene, ...]


@dataclass(slots=True)
class _Layer:
    outgoing: dict[Node, list[Gene]]
    by_station: dict[int, list[Gene]]
    switches: list[tuple[int, ...]]
    continuous: set[Node]


def _index(graph, moves, check, *, allow_switches):
    """Backwards boolean reachability, without expanding switch pairs of poses."""
    layers = [None] * len(graph.edges)
    following = None
    for i in reversed(range(len(layers))):
        check()
        outgoing, by_station = defaultdict(list), defaultdict(list)
        distance = float(graph.arc_mm[i+1] - graph.arc_mm[i])
        continuous = set()
        for (left, right), k in graph.edges[i].items():
            if (following is not None and right not in following.outgoing
                    and not following.switches[right[0]]):
                continue
            gene = left, right, distance * k
            outgoing[left].append(gene)
            by_station[left[0]].append(gene)
            if following is None or right in following.continuous:
                continuous.add(left)
        if not outgoing:
            return []
        switches = [tuple(j for j in by_station if j != s and row[j] is not None)
                    if allow_switches and i in graph.switch_layers else () for s, row in enumerate(moves)]
        following = layers[i] = _Layer(dict(outgoing), dict(by_station), switches, continuous)
    return layers


class _Variation:
    def __init__(self, layers, rng, target):
        self.layers, self.rng, self.target = layers, rng, target
        self.n = len(layers)
        self.stations = list(layers[0].by_station)
        rng.shuffle(self.stations)

    def _joins(self, arrival, departure, i):
        return arrival == departure or departure[0] in self.layers[i].switches[arrival[0]]

    def _grow(self, prefix, stop, suffix=(), *, first=None, switch_rate=0., greedy=0.):
        # Reconnect to the retained suffix as soon as a legal join is possible.
        path = list(prefix)
        rng = self.rng
        visited = {a[0] for a, _, _ in prefix} if self.target else set()
        for i in range(len(prefix), self.n):
            layer = self.layers[i]
            if i == 0:
                station = first if first is not None else rng.choice(tuple(layer.by_station))
                choices = layer.by_station[station]
            else:
                arrival = path[-1][1]
                if i >= stop and self._joins(arrival, suffix[i][0], i):
                    return tuple(path) + suffix[i:]
                choices = layer.outgoing.get(arrival)
                alternatives = layer.switches[arrival[0]]
                if self.target and len(visited) >= self.target:
                    preferred = tuple(s for s in alternatives if s in visited)
                    if choices or preferred:
                        alternatives = preferred
                if not choices or (alternatives and rng.random() < switch_rate):
                    choices = layer.by_station[rng.choice(alternatives)]
            if len(choices) == 1:
                gene = choices[0]
            elif rng.random() < greedy:
                gene = max(choices, key=lambda item: item[2])
            else:
                gene = rng.choice(choices)
            if self.target:
                visited.add(gene[0][0])
            path.append(gene)
        return tuple(path)

    def initial(self, index):
        station = self.stations[index % len(self.stations)]
        # Try one random, uninterrupted path per starting station. Boolean
        # reachability avoids losing rare long cuts to a single early dead end.
        if index < len(self.stations) and not self.target:
            starts = [node for node in self.layers[0].outgoing
                      if node[0] == station and node in self.layers[0].continuous]
            if starts:
                node = self.rng.choice(starts)
                path = []
                for i, layer in enumerate(self.layers):
                    choices = layer.outgoing[node]
                    if i+1 < self.n:
                        choices = [g for g in choices if g[1] in self.layers[i+1].continuous]
                    path.append(self.rng.choice(choices))
                    node = path[-1][1]
                return tuple(path)
        rate = self.rng.choice((0., 1/self.n, 3/self.n, .05, .3))
        return self._grow((), self.n, first=station,
                          switch_rate=min(rate, 1.), greedy=self.rng.choice((0., .5, .95)))

    def cross(self, left, right):
        if self.n < 2:
            return left
        cut = self.rng.randrange(1, self.n)
        if self._joins(left[cut-1][1], right[cut][0], cut):
            return left[:cut] + right[cut:]
        # Same station, different rolls: repair by resampling, never by
        # changing roll at zero machining distance.
        return self._grow(left[:cut], cut+1, right, switch_rate=1/self.n)

    def mutate(self, path):
        rng = self.rng
        start = rng.choice((0, self.n-1)) if rng.random() < .1 else rng.randrange(self.n)
        window = rng.choice((1, 3, max(1, self.n//20), rng.randint(1, self.n-start)))
        return self._grow(path[:start], min(self.n, start+window), path,
                          switch_rate=rng.choice((0., 0., 1/self.n, .1, 1/window)),
                          greedy=rng.choice((0., .5, 1.)))


@dataclass(slots=True)
class _Individual:
    path: Path
    ticks: int
    area: float
    violation: int


def _evaluate(path, moves, target):
    ticks, area = 0, 0.
    previous = path[0][0][0]
    for left, _, weight in path:
        station = left[0]
        if station != previous:
            ticks += moves[previous][station]
            previous = station
        area += weight
    violation = abs(len({left[0] for left, _, _ in path}) - target) if target else 0
    return _Individual(path, ticks, area, violation)


def _costs(population):
    # Optional fixed-P runs use constraint dominance. Any feasible individual
    # beats every infeasible one. The manuscript uses target=0 (unrestricted).
    worst = max(p.ticks for p in population)
    return [(p.ticks, -p.area) if not p.violation else (worst+p.violation, p.violation)
            for p in population]


def _plan(individual, length, feed, scale):
    cuts, nodes = [], []
    start = 0
    for i, (left, right, _) in enumerate(individual.path):
        if nodes and nodes[-1][0] != left[0]:
            cuts.append(MDGCut(0, start, i, tuple(nodes)))
            start, nodes = i, []
        if not nodes:
            nodes.append(left)
        nodes.append(right)
    cuts.append(MDGCut(0, start, len(individual.path), tuple(nodes)))
    return MDGPlan(length / feed + individual.ticks / scale, individual.area / length, tuple(cuts))


def solve_nsga2(graph, move_s, settings, *, check=lambda: None, progress=None):
    """Return distinct rank-0 pairs from the last population and search metadata.

    Inputs are a verified paper MDGLine and settings from validate_settings().
    Only random operations local to this run are used.
    """
    started = perf_counter()
    size, generations = settings["nsga_population"], settings["nsga_generations"]
    seed, target = settings["nsga_seed"], settings["mdg_exact_station_count"]
    pc, pm = settings["nsga_crossover"], settings["nsga_mutation"]
    rng, selection = Random(seed), np.random.default_rng(seed)
    stats = dict(population_size=size, generations=generations, seed=seed,
                 crossover_probability=pc, mutation_probability=pm, evaluations=0,
                 front_scope="last_population", history=[])
    moves, _, scale = _time_grid(move_s, 0.)
    layers = _index(graph, moves, check, allow_switches=target != 1)
    if not layers:
        stats["search_s"] = perf_counter() - started
        return [], stats
    ops = _Variation(layers, rng, target)
    population = []
    for i in range(size):
        check()
        population.append(_evaluate(ops.initial(i), moves, target))
    length = float(graph.arc_mm[-1] - graph.arc_mm[0])
    feed = settings["feed_mm_s"]
    for generation in range(generations+1):
        check()
        rank, distance = rank_crowding(_costs(population))
        front = {(p.ticks, p.area): p for p, r in zip(population, rank) if r == 0 and not p.violation}
        stats["evaluations"] += size
        stats["history"].append(dict(generation=generation, count=len(front),
            min_time_s=min((length / feed + t / scale for t, _ in front), default=None),
            max_stiffness_n_mm=max((a / length for _, a in front), default=None)))
        if progress:
            progress(generation / generations, f"NSGA-II · 种子 {seed} · 第 {generation}/{generations} 代"
                     f" · 当前 {len(front)} 组非支配目标")
        if generation == generations:
            break
        parents = tournament(rank, distance, 2*size, selection).reshape(size, 2)
        combined = population.copy()
        for a, b in parents:
            check()
            path = population[a].path
            if rng.random() < pc:
                path = ops.cross(path, population[b].path)
            if rng.random() < pm:
                path = ops.mutate(path)
            combined.append(_evaluate(path, moves, target))
        # Prefer unique chromosomes; fill a very small search space with
        # duplicates only when necessary to maintain the population size.
        unique = {p.path: p for p in combined}
        pool = list(unique.values())
        if len(pool) < size:
            pool.extend(combined[:size-len(pool)])
        population = [pool[i] for i in survivors(_costs(pool), size, selection)]
    plans = [_plan(p, length, feed, scale) for p in sorted(front.values(), key=lambda p: -p.area)]
    stats["search_s"] = perf_counter() - started
    return plans, stats
