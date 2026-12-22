"""Bounded real-valued search for a shared shortlist of rail coordinates."""

import numpy as np
from scipy.optimize import minimize_scalar

from .model import WorkcellModel
from .multistation_graph import candidate_boundaries, rotate_local_z
from .multistation_posture import cut_jacobian_cache
from .multistation_roll import roll_grid, roll_span
from .multistation_toolpath import endpoint_pose
from .trajectory import RobotKinematics


def _check_cancel(event):
    if event is not None and event.is_set():
        raise RuntimeError("多站位规划已取消")


def _samples(frames, operations, settings, feed_reference):
    from .multistation_engine import cutting_basis

    samples, bases, windows, runs = [], [], [], []
    # Bound the cost on imported contours with many short CAD edges. The
    # subsequent cutting planner still sees every original operation and point.
    representatives = np.unique(np.linspace(0, len(operations) - 1, min(6, len(operations))).round().astype(int))
    split_key = "assignment_max_interruptions" if settings["planning_mode"] == "line_assignment" else "max_interruptions"
    for op in representatives:
        start, end = operations[op]
        points = frames[start:end + 1, :3, 3]
        differences = np.diff(points, axis=0)
        lengths = np.linalg.norm(differences, axis=1)
        arc = np.r_[0., np.cumsum(lengths)]
        indices = candidate_boundaries(arc, 4 if len(representatives) <= 3 else 2)
        first = len(samples)
        for j in indices:
            edge = min(j, len(differences) - 1)
            tangent = differences[edge] / lengths[edge]
            frame = frames[start + j]
            if j in (0, end - start):
                frame = endpoint_pose(frame, tangent, feed_reference)
            samples.append(frame)
            bases.append(cutting_basis(frame[:3, 2], tangent))
        last = len(samples)
        runs.append((first, last))
        straight = np.linalg.norm(points[-1] - points[0]) >= arc[-1] * (1. - 1e-8)
        if settings[split_key] and straight and last - first > 2:
            windows.extend((k, k + 2) for k in range(first, last - 1))
        else:
            windows.append((first, last))
    return np.asarray(samples), bases, windows, runs


def _search(low, high, count, hints, evaluate, cancel_event, progress, *, whole_operations=False):
    """Rank trial layouts by sampled coverage, bottleneck error and rail travel.

    evaluate(r) returns two vectors of lateral errors in mm. A window requires
    one fixed roll over several samples. Individual samples guide the search
    even when no station yet covers a complete window.
    """
    profiles = {}
    seeds = np.unique(np.clip(np.r_[np.linspace(low, high, 7), hints], low, high))
    centre_hint = float(np.clip(np.median(hints), low, high)) if len(hints) else (low + high) / 2.
    budget = len(seeds) + 9 * count

    def profile(x):
        x = float(x)
        _check_cancel(cancel_event)
        if x not in profiles:
            if progress:
                progress(min(.98, len(profiles) / budget), f"连续选站 · 试算导轨位置 {x:.4f} m")
            profiles[x] = evaluate(x)
        return profiles[x]

    selected = []
    for x in seeds:
        profile(x)
    # Preserve spatial diversity of the shortlist, including where the pilot
    # rolls do not converge. This only governs candidate generation.
    separation = (high - low) / max(100, 15 * count)
    for _ in range(count):
        options = [x for x in profiles if all(abs(x - s) > separation for s in selected)]
        if not options:
            break

        def rank(x):
            rails = [*selected, float(x)]
            entries = [profile(s) for s in rails]
            windows = np.stack([v[0] for v in entries])
            best_windows = np.min(windows, axis=0)
            best_points = np.min([v[1] for v in entries], axis=0)
            window_hits = np.isfinite(best_windows)
            point_hits = np.isfinite(best_points)
            errors = best_windows[window_hits] if window_hits.any() else best_points[point_hits]
            worst = float(np.max(errors)) if len(errors) else 0.
            mean = float(np.mean(best_points[point_hits])) if point_hits.any() else 0.
            # Ordered representative windows retain path order. This is a
            # proximity tie-break; actual allocation and time are solved later.
            owners = np.argmin(windows[:, window_hits], axis=0)
            travel = float(np.abs(np.diff(np.asarray(rails)[owners])).sum())
            misses = (len(window_hits) - np.count_nonzero(window_hits)) * (len(point_hits) + 1)
            misses += len(point_hits) - np.count_nonzero(point_hits)
            own_hits = np.isfinite(entries[-1][1]).sum()
            distance = min((abs(x - s) for s in selected), default=0.)
            # With splitting disabled, a station covering just one endpoint
            # cannot take over a cut when the preferred station fails a dense
            # check. Keep distinct whole-operation alternatives in that case.
            backup_hits = int(np.isfinite(windows[-1]).sum()) if whole_operations and selected else 0
            backup_distance = distance if backup_hits else 0.
            return (int(misses), worst, -backup_hits, -backup_distance,
                    mean, travel, -int(own_hits), -distance, abs(x - centre_hint))

        centre = min(options, key=rank)
        left = seeds[seeds < centre]
        right = seeds[seeds > centre]
        a = float(left[-1]) if len(left) else low
        b = float(right[0]) if len(right) else high

        baseline = rank(selected[0])[:2] if whole_operations and selected else None

        def objective(x):
            misses, worst, neg_hits, neg_distance, *_ = rank(x)
            value = misses + worst / (1. + worst)
            if (misses, worst) == baseline:
                # The incumbent already attains this bottleneck. Break the
                # resulting flat objective by refining useful backup coverage.
                value += 1. + (neg_hits + neg_distance / (high - low)) / (1. + len(profile(x)[0]))
            return value

        if b > a:
            minimize_scalar(objective, bounds=(a, b), method="bounded",
                            options={"maxiter": 9, "xatol": max((high - low) * .0001, 1e-8)})
        options = [x for x in profiles if all(abs(x - s) > separation for s in selected)]
        selected.append(min(options, key=rank))
    selected.sort()
    selected_windows = np.min([profile(x)[0] for x in selected], axis=0)
    return selected, dict(evaluated_positions=len(profiles), covered_windows=int(np.isfinite(selected_windows).sum()),
                          pilot_windows=len(selected_windows))


def propose_stations(config, frames, operations, settings, *, feed_reference=False, cancel_event=None, progress=None):
    """Search anywhere inside the installed rail's joint limits, in metres.

    These coordinates are proposals. Dense IK, posture, tracking and geometry
    checks for cuts and any requested transfers belong to the exact downstream
    planner. The user's saved stations are never inputs to the search.
    """
    from .multistation_engine import contour_error_mm, load_deflection_mm

    _check_cancel(cancel_event)
    low, high = map(float, config["rail_limits_m"])
    if not np.isfinite([low, high]).all() or low >= high:
        raise ValueError("连续选站需要有效的导轨行程")
    frames = np.asarray(frames, dtype=float)
    operations = list(operations)
    if not operations or any(not 0 <= start < end < len(frames) for start, end in operations):
        raise ValueError("连续选站需要有效的加工段索引")
    if progress:
        progress(0., "连续选站 · 准备轨迹代表点与机器人模型")
    poses, bases, windows, runs = _samples(frames, operations, settings, feed_reference)
    start, end = settings["gamma_start_deg"], settings["gamma_end_deg"]
    grid, _ = roll_grid(settings["gamma_step_deg"], start, end)
    if roll_span(start, end) == 360.:
        angles = sorted({float(grid[np.argmin(np.abs((grid - angle + 180.) % 360. - 180.))])
                         for angle in (0., 90., 180., 270.)})
    else:
        # Cover the allowed sector, including short sweeps between quarter turns.
        indices = np.linspace(0, len(grid)-1, min(4, len(grid))).round().astype(int)
        angles = grid[indices].tolist()
    targets = [rotate_local_z(poses, angle) for angle in angles]
    kin = RobotKinematics(WorkcellModel(config), nominal=False)
    initial = np.asarray(config["initial_arm_deg"], dtype=float)
    stiffness = np.asarray(settings["stiffness_nm_rad"])
    force = np.asarray(settings["force_n"])
    variable_roll = settings["solver_mode"] == "coupled"
    prefer_stiffness = variable_roll and settings["coupled_quality"] == "stiffness"
    if prefer_stiffness:
        unit_load = force / np.max(np.abs(force))
        unit_load /= np.linalg.norm(unit_load)
    jacobian = cut_jacobian_cache(kin, stiffness)
    calls = 0

    def evaluate(rail):
        nonlocal calls
        errors = np.full((len(angles), len(poses)), np.inf)
        for row, rotated in enumerate(targets):
            for start, end in runs:
                seed = initial
                for k in range(start, end):
                    _check_cancel(cancel_event)
                    calls += 1
                    result = kin.solve(rotated[k], rail, seed, max_nfev=22, cancel_event=cancel_event)
                    if not result.success:
                        continue
                    seed = result.arm_deg
                    matrix, posture = jacobian(rail, tuple(seed))
                    if (posture.joint_margin_deg >= settings["min_joint_margin_deg"]
                            and posture.position_isotropy >= settings["min_position_isotropy"]
                            and posture.stiffness_n_mm >= settings["min_stiffness_n_mm"]):
                        if prefer_stiffness:
                            errors[row, k] = np.linalg.norm(load_deflection_mm(matrix, bases[k], unit_load, stiffness))
                        else:
                            errors[row, k] = contour_error_mm(matrix, bases[k], force, stiffness)
        _check_cancel(cancel_event)
        point_errors = np.min(errors, axis=0)
        # A coupled cutting segment may change roll. Its optimistic placement
        # screen allows different rolls at successive probes; the sequence
        # solver checks that the chosen configurations actually connect.
        if variable_roll:
            window_errors = [np.max(point_errors[a:b]) for a, b in windows]
        else:
            window_errors = [np.min(np.max(errors[:, a:b], axis=1)) for a, b in windows]
        return np.asarray(window_errors), point_errors

    hints = []
    first = kin.pose(low, initial)[:3, 3]
    # The displacement includes the installed rail's rotation and URDF drive
    # sign. Projecting onto world X would reverse some installations.
    direction = (kin.pose(high, initial)[:3, 3] - first) / (high - low)
    speed2 = np.dot(direction, direction)
    if speed2 > 1e-12:
        projected = low + (poses[:, :3, 3] - first) @ direction / speed2
        hints = np.quantile(projected, np.linspace(0., 1., min(5, len(projected))))
    positions, info = _search(low, high, settings["continuous_station_count"], hints,
                              evaluate, cancel_event, progress, whole_operations=windows == runs)
    _check_cancel(cancel_event)
    if progress:
        progress(1., f"连续选站 · 已选出 {len(positions)} 个候选，开始验证加工段")
    info.update(strategy="bounded_continuous_search", pilot_points=len(poses), pilot_operations=len(runs),
                operation_count=len(operations), pilot_ik_calls=calls, pilot_rolls_deg=angles)
    return positions, info
