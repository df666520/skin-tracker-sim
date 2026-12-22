"""Direct integer NSGA-II for the paper problem, with post-variation constraints.

Each interval carries its station, departure roll and a roll for its terminal
CL. At an unswitched CL the two intervals share the next departure roll by
definition. The extra terminal roll is expressed only at a switch or at the end.
Only optional additional initial individuals use blockwise node eligibility.
Crossover and mutation act directly on integers before constraint checks.
"""
from dataclasses import dataclass
from time import perf_counter

import numpy as np

from .multistation_mdg_graph import MDGCut, MDGPlan, _time_grid
from .nsga_selection import rank_crowding, survivors, tournament


def _initial(rng, size, n, limits):
    return rng.integers(0, limits, size=(size, n, 3), dtype=np.int32)


def _block_seeds(problem, rng, extra, check):
    """Adapt Hua & Wang (2026), Sect. 4.2, to a discrete rail and a single path.

    Preallocate consecutive intervals. Sample one station and roll from the
    intersection of the eligible poses over each block. A failed construction
    leaves that entire draw uniform. There are no retries or objective queries.
    """
    seeds = _initial(rng, extra, problem.n, problem.limits)
    assigned = np.zeros(extra, dtype=bool)
    boundaries = np.flatnonzero(problem.can_switch) + 1
    max_blocks = min(problem.limits[0], len(boundaries) + 1)
    for i in range(extra):
        check()
        count = problem.target or (1 + i % max_blocks)
        if count > max_blocks:
            continue
        splits = sorted(rng.choice(boundaries, count-1, replace=False).tolist())
        chosen = []
        a = 0
        for b in splits + [problem.n]:
            # Two consecutive blocks include the shared CL in their node tests,
            # but retain separate arrival and departure angles at that CL.
            eligible = (problem.index[a:b+1] != 0).all(axis=0)
            if chosen:
                previous = chosen[-1][2]
                eligible[previous] = False
                eligible[problem.blocked[previous]] = False
                if problem.target:
                    for _, _, used, _ in chosen:
                        eligible[used] = False
            choices = np.argwhere(eligible)
            if not len(choices):
                break
            station, roll = choices[rng.integers(len(choices))]
            chosen.append((a, b, station, roll))
            a = b
        else:
            for a, b, station, roll in chosen:
                seeds[i, a:b] = station, roll, roll
            assigned[i] = True
    return seeds, assigned


def _offspring(parents, pairs, rng, limits, pc, pm):
    """Single-point crossover, then one random integer reset per mutated child."""
    children = parents[pairs[:, 0]].copy()
    n = parents.shape[1]
    mutable = np.flatnonzero(np.asarray(limits) > 1)
    for child, (_, second) in zip(children, pairs):
        if rng.random() < pc:
            cut = rng.integers(1, 3*n)
            child.reshape(-1)[cut:] = parents[second].reshape(-1)[cut:]
        if rng.random() < pm and len(mutable):
            i, j = rng.integers(n), rng.choice(mutable)
            v = rng.integers(limits[j]-1)
            child[i, j] = v + int(v >= child[i, j])
    return children


def _arrivals(genes):
    # A station change has two independent poses at one CL. Continuation
    # has only one angle variable there, including after varying a station.
    station, departure, terminal = genes.transpose(2, 0, 1)
    arrival = terminal.copy()
    changed = station[:, :-1] != station[:, 1:]
    arrival[:, :-1] = np.where(changed, terminal[:, :-1], departure[:, 1:])
    return station, departure, arrival, changed


@dataclass(frozen=True)
class _Score:
    bad_nodes: int
    bad_speeds: int
    bad_transfers: int
    station_error: int
    ticks: int = 0
    area: float = 0.

    @property
    def violation(self):
        return self.bad_nodes + self.bad_speeds + self.bad_transfers + self.station_error


class _Problem:
    """Lookup of individual CL poses only. No station or roll transitions are stored."""
    def __init__(self, candidates, arc_mm, move_s, settings, angle_count, switch_layers, check):
        self.moves, _, self.scale = _time_grid(move_s, 0.)
        m = len(self.moves)
        self.limits = (m, angle_count, angle_count)
        self.n = len(candidates) - 1
        self.dl = np.diff(np.asarray(arc_mm, dtype=float))
        if (self.n < 1 or angle_count < 1 or self.dl.shape != (self.n,)
                or not np.isfinite(self.dl).all() or np.any(self.dl <= 0)):
            raise ValueError("Invalid cutter locations or roll grid")
        self.length = float(arc_mm[-1] - arc_mm[0])
        self.feed = settings["feed_mm_s"]
        self.target = settings["mdg_exact_station_count"]
        self.bounds = (self.dl[:, None] / self.feed) * settings["mdg_joint_speeds_deg_s"] + 1.e-9
        self.can_switch = np.array([i in switch_layers for i in range(1, self.n)], dtype=bool)
        self.blocked = np.array([[v is None for v in row] for row in self.moves])
        # Index zero represents a pose rejected by IK, posture or collision.
        self.index = np.zeros((self.n+1, m, angle_count), dtype=np.int32)
        count = sum(map(len, candidates))
        self.q = np.zeros((count+1, 6))
        self.k = np.zeros(count+1)
        row = 0
        for i, layer in enumerate(candidates):
            check()
            for (s, g), candidate in layer.items():
                row += 1
                self.index[i, s, g] = row
                self.q[row] = candidate.state.arm
                self.k[row] = candidate.stiffness

    def evaluate(self, genes):
        """One binary cutting constraint per interval, plus transfer and count violations."""
        station, start, end, changed = _arrivals(genes)
        layers = np.arange(self.n)
        left = self.index[layers, station, start]
        right = self.index[layers+1, station, end]
        missing = (left == 0) | (right == 0)
        delta = np.abs(self.q[right] - self.q[left])
        too_fast = ~missing & np.any(delta > self.bounds, axis=2)
        blocked = changed & (~self.can_switch | self.blocked[station[:, :-1], station[:, 1:]])
        violations = np.column_stack([x.sum(axis=1) for x in (missing, too_fast, blocked)])
        scores = []
        for i, (bad, speed, switch) in enumerate(violations.tolist()):
            error = abs(len(set(station[i].tolist())) - self.target) if self.target else 0
            if bad or speed or switch or error:
                scores.append(_Score(bad, speed, switch, error))
                continue
            # Preserve exact integer ticks even for nonterminating rail times.
            ticks = sum(self.moves[station[i, j]][station[i, j+1]] for j in np.flatnonzero(changed[i]))
            area = .5 * float(self.dl @ (self.k[left[i]] + self.k[right[i]]))
            scores.append(_Score(0, 0, 0, 0, ticks, area))
        return scores

    def plan(self, genes, score):
        station, start, end, changed = _arrivals(genes[None])
        cuts, a = [], 0
        for b in [*(np.flatnonzero(changed[0])+1).tolist(), self.n]:
            s = int(station[0, a])
            angles = start[0, a:b].tolist() + [int(end[0, b-1])]
            cuts.append(MDGCut(0, a, b, tuple((s, angle) for angle in angles)))
            a = b
        return MDGPlan(self.length/self.feed + score.ticks/self.scale,
                       score.area/self.length, tuple(cuts))


def _costs(scores):
    # Feasible points dominate all infeasible ones. Among infeasible
    # chromosomes, only the aggregate violation determines dominance.
    high = max(s.ticks for s in scores)
    return [(high+s.violation, s.violation) if s.violation else (s.ticks, -s.area)
            for s in scores]


def solve_nsga2_baseline(candidates, arc_mm, move_s, settings, *, angle_count, switch_layers,
                         check=lambda: None, progress=None):
    """Run independent NSGA-II without a cutting graph or repair, including lookup setup in time."""
    started = perf_counter()
    check()
    problem = _Problem(candidates, arc_mm, move_s, settings, angle_count, switch_layers, check)
    size, generations = settings["nsga_population"], settings["nsga_generations"]
    # Older frozen experiment dictionaries predate block initialization.
    extra = settings.get("nsga_initial_extra", 0)
    pc, pm = settings["nsga_crossover"], settings["nsga_mutation"]
    seed = settings["nsga_seed"]
    rng = np.random.default_rng(seed)
    history = []
    stats = dict(variant="baseline", seed=seed, population_size=size, generations=generations,
                 crossover_probability=pc, mutation_probability=pm, front_scope="last_population",
                 encoding="interval_station_departure_terminal", graph_used=False,
                 constraint_handling="post_variation_constraint_dominance",
                 history=history, evaluations=0, feasible_offspring=0, offspring_count=0,
                 first_feasible_generation=None, lookup_setup_s=perf_counter()-started)
    # Draw the original population first, so the same seed gives exactly the
    # same uniform chromosomes with and without supplemental individuals.
    population = _initial(rng, size, problem.n, problem.limits)
    assigned = np.zeros(0, dtype=bool)
    if extra:
        seeds, assigned = _block_seeds(problem, rng, extra, check)
        population = np.concatenate((population, seeds))
    scores = problem.evaluate(population)
    feasible_initial = np.asarray([not s.violation for s in scores])
    stats.update(initialization="uniform_plus_blocks" if extra else "uniform",
                 initial_population_size=len(scores), initial_extra=extra,
                 initial_feasible=int(feasible_initial.sum()),
                 block_initialized=int(assigned.sum()),
                 block_feasible=int((assigned & feasible_initial[size:]).sum()),
                 evaluations=len(scores))
    if extra:
        keep = survivors(_costs(scores), size, rng)
        population = population[keep]
        scores = [scores[i] for i in keep]
    stats["initialization_s"] = perf_counter()-started-stats["lookup_setup_s"]
    for generation in range(generations+1):
        check()
        newborn = 0
        if generation:
            pairs = tournament(rank, distance, 2*size, rng).reshape(size, 2)
            children = _offspring(population, pairs, rng, problem.limits, pc, pm)
            child_scores = problem.evaluate(children)
            newborn = sum(s.violation == 0 for s in child_scores)
            stats["feasible_offspring"] += newborn
            stats["offspring_count"] += size
            stats["evaluations"] += size
            combined = scores + child_scores
            keep = survivors(_costs(combined), size, rng)
            population = np.concatenate((population, children))[keep]
            scores = [combined[i] for i in keep]
        rank, distance = rank_crowding(_costs(scores))
        front = {(s.ticks, s.area): i for i, s in enumerate(scores) if rank[i] == 0 and not s.violation}
        feasible = sum(s.violation == 0 for s in scores)
        if feasible and stats["first_feasible_generation"] is None:
            stats["first_feasible_generation"] = generation
        best = min(scores, key=lambda s: s.violation)
        history.append(dict(generation=generation, count=len(front), feasible_count=feasible,
                            offspring_feasible=newborn, min_violations=best.violation,
                            mean_violations=sum(s.violation for s in scores)/size,
                            best_invalid_intervals=best.bad_nodes, best_speed_violations=best.bad_speeds,
                            best_invalid_switches=best.bad_transfers, best_station_error=best.station_error,
                            min_time_s=min((problem.length/problem.feed+t/problem.scale for t, _ in front), default=None),
                            max_stiffness_n_mm=max((a/problem.length for _, a in front), default=None)))
        if progress:
            progress(generation/generations, f"NSGA-II 基线 · 种子 {seed} · 第 {generation}/{generations} 代"
                     f" · 可行个体 {feasible}/{size} · 最少违规 {best.violation}")
    check()
    plans = [problem.plan(population[i], scores[i])
             for _, i in sorted(front.items(), key=lambda item: -item[0][1])]
    stats.update(final_feasible=feasible, min_violations=best.violation,
                 feasible_rate=stats["feasible_offspring"]/stats["offspring_count"],
                 search_s=perf_counter()-started)
    return plans, stats
