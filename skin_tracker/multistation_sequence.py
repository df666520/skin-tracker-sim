"""Station-locked paths with tool-axis roll selected along each CAD straight."""
from dataclasses import dataclass
from functools import lru_cache
import math

import numpy as np

from .multistation_engine import (_Rejected, _State, _interpolate, _rotation_step, cutting_basis,
                                  load_deflection_mm)
from .multistation_graph import rotate_local_z
from .multistation_posture import posture_minima
from .multistation_roll import refine_rolls, roll_span, roll_value
from .multistation_toolpath import endpoint_pose


def _angle_delta(before, after):
    return (after - before + 180.) % 360. - 180.


class _RollMove:
    """Interpolate within the allowed arc. Only a full circle permits either route."""

    def __init__(self, settings, before, after):
        start, end = settings["gamma_start_deg"], settings["gamma_end_deg"]
        span = roll_span(start, end)
        self.start, self.end = start, end
        self.before, self.after = float(before), float(after)
        self.full = span == 360.
        if self.full:
            self.offset = before - min(start, end)
            self.delta = _angle_delta(before, after)
            return
        left, right = (before-start) % 360., (after-start) % 360.
        if not (left <= span + 1.e-9 and right <= span + 1.e-9):
            raise _Rejected("切削冗余角超出指定范围")
        self.offset = left
        self.delta = right - left

    def angle(self, fraction):
        if fraction <= 0. or not self.delta:
            return self.before
        if fraction >= 1.:
            return self.after
        offset = self.offset + fraction*self.delta
        return roll_value(self.start, self.end, offset % 360. if self.full else offset)


def _roll_steps(base0, base1, roll, begin, finish, length_mm, sample_mm, minimum=1):
    """Subdivide local roll and the path frame separately before doing Cartesian IK."""
    delta = _rotation_step(base0, base1)
    # Leave each cartesian_move within a single Cartesian interpolation interval.
    change = abs(roll.delta * (finish-begin))
    divisions = max(minimum, math.ceil(length_mm / (.99 * min(15., sample_mm))),
                    math.ceil((np.rad2deg(np.linalg.norm(delta)) + change) / 3.96))
    pose = rotate_local_z(base0, roll.angle(begin))
    for i in range(1, divisions+1):
        u = i / divisions
        base = _interpolate(base0, base1, delta, u)
        goal = rotate_local_z(base, roll.angle(begin + u*(finish-begin)))
        yield pose, goal, i, divisions
        pose = goal


@dataclass
class _Lattice:
    angles: np.ndarray
    arm: np.ndarray       # path layer, angle, joint
    quality: np.ndarray   # error or positive stiffness, NaN for a rejected node


class _SampleRejected(_Rejected):
    def __init__(self, point, reason):
        super().__init__(str(reason), details=reason.details)
        self.point = point


def _best_path(lattice, arc_mm, a, b, stiffness, max_step, max_speed, feed,
               forbidden, cancelled):
    """Optimize one fixed station/interval. Histories at the same node have identical continuations."""
    qualities, arm = lattice.quality, lattice.arm
    columns = np.arange(len(lattice.angles))
    costs = np.where(np.isfinite(qualities[a]), 0. if stiffness else qualities[a], np.inf)
    for column in forbidden.get(a, ()):
        costs[column] = np.inf
    travel = np.zeros(len(columns))
    parents = []
    for h in range(a + 1, b + 1):
        cancelled()
        ds = arc_mm[h] - arc_mm[h-1]
        change = np.max(np.abs(arm[h-1, :, None, :] - arm[h, None, :, :]), axis=2)
        valid = change <= min(max_step, max_speed * ds / feed) + 1e-9
        for old, new in forbidden.get(h, ()):
            valid[old, new] = False
        if stiffness:
            extended = costs[:, None] - .5 * ds * (qualities[h-1, :, None] + qualities[h, None, :])
        else:
            extended = np.maximum(costs[:, None], qualities[h, None, :])
        extended = np.where(valid & np.isfinite(extended), extended, np.inf)
        best = extended.min(axis=0)
        if not np.isfinite(best).any():
            return None
        # Equal objective values can occur on a long minimax plateau. Prefer
        # the least joint motion among equal-quality prefixes reaching a node.
        moves = np.where(extended == best, travel[:, None] + change, np.inf)
        moves = np.where(np.isfinite(moves), moves, np.inf)
        predecessors = moves.argmin(axis=0)
        parents.append(predecessors)
        costs, travel = best, moves[predecessors, columns]
    last = int(np.lexsort((travel, costs))[0])
    value = -costs[last] / (arc_mm[b]-arc_mm[a]) if stiffness else costs[last]
    path = [last]
    for previous in reversed(parents):
        path.append(int(previous[path[-1]]))
    return float(value), tuple(reversed(path))


class SequenceOracle:
    """Shared IK layers for one line, lazy physical checks of selected roll paths.

    Interval bounds are inclusive local CAD vertex indices from planner.indices.
    Cuts are independent in straight-line assignment. Optical winding is continued
    through an entire selected cut and initialized anew only at a cut entry.
    """

    def __init__(self, planner, line_number):
        self.p = planner
        self.line_number = line_number
        self.stiffness = planner.settings["coupled_quality"] == "stiffness"
        self.arc_mm = planner.arc * 1000.
        self.layer_mm = self.arc_mm[planner.indices]
        self.base = planner.frames.copy()
        for j, direction in ((0, planner.feed[0]), (-1, planner.feed[-1])):
            self.base[j] = endpoint_pose(self.base[j], direction, planner.seams.feed_reference)
        self.max_speed = planner.settings["sequence_max_joint_speed_deg_s"]
        self.max_step = planner.settings["sequence_max_joint_step_deg"]
        self.feed = planner.settings["feed_mm_s"]
        self.force_scale = float(np.max(np.abs(planner.force)))
        self.scaled_force = planner.force / self.force_scale if self.force_scale else planner.force
        self.scaled_norm = np.linalg.norm(self.scaled_force)
        self.lattices = {}
        self.diagnostics = dict(layers=len(planner.indices), station_angle_counts={},
                                proposals_checked=0, max_paths_per_interval=24, retry_limit_hits=0)
        self._path = lru_cache(maxsize=32768)(self._initial_path)
        self._verified_edge = lru_cache(maxsize=192)(self._from_anchor)

    def _note(self, station, j, angle, exc, stage):
        p = self.p
        reason = str(exc)
        p.rejected[reason] += 1
        p.failure_examples.setdefault((stage, reason), dict(
            reason=reason, phase=stage, activity=stage, point_index=int(p.source_indices[j]),
            station_index=int(station), station_name=p.names[station], gamma_deg=float(angle),
            **exc.details))

    def _metrics(self, rail, q, axis, tangent):
        jac, _ = self.p.checked_cut_jacobian(rail, q)
        basis = cutting_basis(axis, tangent)
        delta = load_deflection_mm(jac, basis, self.scaled_force, self.p.stiffness)
        error = float(abs(basis[:, 1] @ delta) * self.force_scale)
        magnitude = np.linalg.norm(delta)
        stiffness = float(self.scaled_norm / magnitude) if magnitude > 0. else None
        if not math.isfinite(error):
            raise _Rejected("预测切削变形超出数值范围")
        if self.stiffness and (stiffness is None or not math.isfinite(stiffness)):
            raise _Rejected("载荷等效刚度无法计算")
        return error, stiffness

    def _lattice(self, station):
        if station in self.lattices:
            return self.lattices[station]
        p = self.p
        rail = p.config["stations_m"][station]
        grid = p.roll_grid
        if len(grid) <= 36:
            angles = grid
        else:
            pilots = p.indices[np.linspace(0, len(p.indices)-1, min(3, len(p.indices))).round().astype(int)]

            def probe(gamma):
                costs = []
                for j in pilots:
                    pose = rotate_local_z(self.base[j], gamma)
                    try:
                        q = p.solve_ik(pose, rail, p.seed)
                        err, stiff = self._metrics(rail, q, pose[:3, 2], p.feed[min(j, len(p.feed)-1)])
                        costs.append(-stiff if self.stiffness else err)
                    except _Rejected:
                        costs.append(np.inf)
                return costs

            fine = refine_rolls(grid, p.roll_anchors, p.settings["gamma_step_deg"], probe)
            # Intermediate angles connect the refined basins under joint-rate limits.
            span = roll_span(p.settings["gamma_start_deg"], p.settings["gamma_end_deg"])
            if span == 360.:
                coarse = [grid[np.argmin(np.abs(_angle_delta(angle, grid)))] for angle in range(0, 360, 15)]
            else:
                n = math.ceil(span / 15.)
                coarse = grid[np.linspace(0, len(grid)-1, n+1).round().astype(int)]
            angles = grid[np.isin(grid, np.union1d(coarse, fine))]
        n, m = len(p.indices), len(angles)
        arm = np.full((n, m, 6), np.nan)
        quality = np.full((n, m), np.nan)
        for col, angle in enumerate(angles):
            poses = rotate_local_z(self.base[p.indices], angle)
            seed = p.seed
            for h, (j, pose) in enumerate(zip(p.indices, poses)):
                p.notice(f"直线 {self.line_number} · {p.names[station]} · 冗余角序列逆解 {col+1}/{m}")
                try:
                    q = p.solve_ik(pose, rail, seed)
                    seed = q
                    err, stiff = self._metrics(rail, q, pose[:3, 2], p.feed[min(j, len(p.feed)-1)])
                    quality[h, col] = stiff if self.stiffness else err
                    arm[h, col] = q
                except _Rejected as exc:
                    self._note(station, j, angle, exc, "冗余角序列粗筛")
                    seed = p.seed
        self.lattices[station] = _Lattice(angles, arm, quality)
        self.diagnostics["station_angle_counts"][p.names[station]] = m
        return self.lattices[station]

    def _search(self, station, a, b, forbidden):
        return _best_path(self._lattice(station), self.layer_mm, a, b, self.stiffness,
                          self.max_step, self.max_speed, self.feed, forbidden, self.p.check_cancel)

    def _initial_path(self, station, a, b):
        path = self._search(station, a, b, {})
        if path is None:
            j = self.p.indices[a]
            self._note(station, j, self.lattices[station].angles[0],
                       _Rejected("无满足关节步长与速度的可行冗余角链"), "冗余角序列连接")
        return path

    def estimate(self, station, a, b):
        path = self._path(station, self.p.coarse_index[a], self.p.coarse_index[b])
        return path[0] if path else None

    def _edge(self, station, h, old, new, state):
        p = self.p
        table = self.lattices[station]
        left, right = p.indices[h-1:h+1]
        g0, g1 = table.angles[[old, new]]
        roll = _RollMove(p.settings, g0, g1)
        states, gammas, positions, vertex_offsets = [], [], [], []
        for j in range(left+1, right+1):
            p.check_cancel()
            begin, finish = (self.arc_mm[j-1:j+1] - self.arc_mm[left]) / (
                self.arc_mm[right]-self.arc_mm[left])
            base0, base1 = self.base[j-1:j+1]
            ds = self.arc_mm[j] - self.arc_mm[j-1]
            vertex_start = state
            steps = _roll_steps(base0, base1, roll, begin, finish, ds, p.settings["sample_mm"])
            for pose0, goal, division, divisions in steps:
                final = table.arm[h, new] if j == right and division == divisions else None
                samples = p.cartesian_move(state, pose0, goal, "cut", final_q=final)
                sub_mm = ds / divisions / len(samples)
                for k, sample in enumerate(samples, 1):
                    dq = np.max(abs(sample.arm - state.arm))
                    if dq > self.max_speed * sub_mm / self.feed + 1e-8:
                        raise _Rejected("切削关节速度超过上限")
                    if dq > self.max_step + 1e-8:
                        raise _Rejected("切削关节步长超过上限")
                    t = (division-1 + k/len(samples)) / divisions
                    gammas.append(float(roll.angle(begin + t*(finish-begin))))
                    positions.append(float(self.arc_mm[j-1] + ds*t))
                    states.append(sample)
                    state = sample
            if np.max(abs(state.arm - vertex_start.arm)) > self.max_step + 1e-8:
                raise _Rejected("相邻路径点关节步长超过上限")
            vertex_offsets.append(len(states)-1)
        return states, gammas, positions, vertex_offsets

    def _from_anchor(self, station, h, old, new, prior_sts, prior_tracker):
        # Reuse a checked edge across intervals only when its initial arm AND
        # the windings of both tracking devices are identical.
        rail = self.p.config["stations_m"][station]
        q = self.lattices[station].arm[h-1, old]
        start = _State(rail, q, np.asarray(prior_sts), np.asarray(prior_tracker), self.p.kin.pose(rail, q))
        return self._edge(station, h, old, new, start)

    def validate(self, station, a, b):
        p = self.p
        first, last = p.coarse_index[a], p.coarse_index[b]
        path = self._path(station, first, last)
        table = self._lattice(station)
        rail = p.config["stations_m"][station]
        forbidden = {}
        for _ in range(self.diagnostics["max_paths_per_interval"]):
            if path is None:
                return None
            p.blocks += 1
            self.diagnostics["proposals_checked"] += 1
            columns = path[1]
            col = columns[0]
            try:
                state = p.sample(rail, table.arm[first, col], None, "cut")
            except _Rejected as exc:
                self._note(station, a, table.angles[col], exc, "切削起点")
                forbidden.setdefault(first, set()).add(col)
            else:
                states = [state]
                gammas = [float(table.angles[col])]
                distances = [self.arc_mm[a]]
                vertices = [0]
                for h, (old, new) in enumerate(zip(columns, columns[1:]), first+1):
                    try:
                        block, gs, ds, offsets = self._verified_edge(
                            station, h, old, new, tuple(state.sts), tuple(state.tracker))
                    except _Rejected as exc:
                        self._note(station, p.indices[h], table.angles[new], exc, "冗余角序列切削验证")
                        forbidden.setdefault(h, set()).add((old, new))
                        break
                    vertices.extend(len(states)+index for index in offsets)
                    states.extend(block)
                    gammas.extend(gs)
                    distances.extend(ds)
                    state = block[-1]
                else:
                    try:
                        return self._record(station, a, b, states, gammas, distances, vertices)
                    except _SampleRejected as exc:
                        h = int(np.searchsorted(p.indices, exc.point))
                        new = columns[h-first]
                        self._note(station, exc.point, table.angles[new], exc, "切削样点载荷验证")
                        if h == first:
                            forbidden.setdefault(first, set()).add(new)
                        else:
                            forbidden.setdefault(h, set()).add((columns[h-first-1], new))
            path = self._search(station, first, last, forbidden)
        if path is not None:
            self.diagnostics["retry_limit_hits"] += 1
            self._note(station, a, table.angles[path[1][0]],
                       _Rejected("达到备选冗余角序列验证上限"), "冗余角序列切削验证")
        return None

    def _record(self, station, a, b, states, gammas, distances, vertices):
        p = self.p
        rail = p.config["stations_m"][station]
        stiffness_integral = 0.
        worst = 0.
        records = []
        interval = 0

        def metrics(state, tangent, point):
            try:
                return self._metrics(rail, state.arm, state.pose[:3, 2], tangent)
            except _Rejected as exc:
                raise _SampleRejected(point, exc) from exc

        for i, state in enumerate(states):
            tangent = p.feed[a + interval]
            error, k = metrics(state, tangent, a + interval + int(i > 0))
            worst = max(worst, error)
            if i:
                if k is None or old_k is None:
                    stiffness_integral = np.nan
                else:
                    stiffness_integral += .5 * (old_k+k) * (distances[i]-distances[i-1])
            record = state.record()
            record.update(gamma_deg=gammas[i], distance_mm=float(distances[i]-distances[0]))
            records.append(record)
            if interval < b-a-1 and i == vertices[interval+1]:
                interval += 1
                error, k = metrics(state, p.feed[a + interval], a + interval)
                worst = max(worst, error)
            old_k = k
        length = float(self.arc_mm[b] - self.arc_mm[a])
        return dict(kind="line", line_number=self.line_number, station_index=station, station_name=p.names[station],
                    rail_m=float(rail), start_index=int(p.source_indices[a]), end_index=int(p.source_indices[b]),
                    length_mm=length, error_mm=worst, mean_stiffness_n_mm=(
                        float(stiffness_integral/length) if np.isfinite(stiffness_integral) else None),
                    gamma_deg=gammas[0], gamma_sequence_deg=[gammas[i] for i in vertices],
                    arm_sequence_deg=[records[i]["arm_deg"] for i in vertices],
                    source_indices=p.source_indices[a:b+1].tolist(), vertex_sample_indices=vertices,
                    samples=records, points_world=p.frames[a:b+1, :3, 3].tolist(), posture_minima=posture_minima(states))
