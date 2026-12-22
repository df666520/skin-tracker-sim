"""Verify connecting motions and any unsampled interiors of a selected allocation."""
from dataclasses import replace

import numpy as np

from .model import WorkcellModel
from .multistation_engine import (_Planner, _State, _Rejected, _LeadRejected, _interpolate,
                                  _rotation_step, validate_settings)
from .multistation_geometry import paper_collision_factory
from .multistation_graph import rotate_local_z
from .multistation_roll import roll_span
from .multistation_sequence import _RollMove, _roll_steps
from .trajectory import RobotKinematics


def _cut_state(kin, record):
    rail = record["rail_m"]
    arm = np.asarray(record["arm_deg"])
    return _State(rail, arm, np.asarray(record["sts_rad"]), np.asarray(record["tracker_rad"]),
                  kin.pose(rail, arm))


def _bounded_interior(planner, state, end, before, after):
    """Reconstruct the two unrolled frames, then stay on the allowed arc."""
    roll = _RollMove(planner.settings, before, after)
    base0, base1 = rotate_local_z(state.pose, -before), rotate_local_z(end.pose, -after)
    length = 1000. * np.linalg.norm(end.pose[:3, 3] - state.pose[:3, 3])
    steps = _roll_steps(base0, base1, roll, 0., 1., length, planner.settings["sample_mm"], minimum=2)
    for pose, goal, i, count in steps:
        last = i == count
        samples = planner.cartesian_move(state, pose, end.pose if last else goal, "cut",
                                         final_q=end.arm if last else None, anchor=end if last else None,
                                         refinements=3)
        for k, sample in enumerate(samples, 1):
            if not last or k < len(samples):
                angle = roll.angle((i-1 + k/len(samples)) / count)
                yield dict(sample.record(), gamma_deg=float(angle))
        state = samples[-1]


def _verify_paper_cut(planner, cut, number):
    """Densify a copy for replay. The discrete objective and anchors stay intact."""
    rows = cut["samples"]
    records = [rows[0]]
    vertices = [0]
    state = _cut_state(planner.kin, rows[0])
    bounded = roll_span(planner.settings["gamma_start_deg"], planner.settings["gamma_end_deg"]) < 360.

    def gamma(index):
        value = rows[index].get("gamma_deg")
        if value is not None:
            return value
        sequence = cut.get("gamma_sequence_deg", ())
        if len(sequence) == len(rows):
            return sequence[index]
        if planner.settings["gamma_start_deg"] == planner.settings["gamma_end_deg"]:
            return planner.settings["gamma_start_deg"]
        raise _Rejected("缺少刀位冗余角，无法校验指定范围")

    position = "起点"
    try:
        planner.sample(state.rail, state.arm, None, "cut", anchor=state)
        for j, row in enumerate(rows[1:], 1):
            planner.check_cancel()
            position = f"第 {j} 个区间"
            end = _cut_state(planner.kin, row)
            if end.rail != state.rail:
                raise _Rejected("切削区间内发生站位变化")
            # Check at least one interior position even on short input edges.
            if bounded:
                records.extend(_bounded_interior(planner, state, end, gamma(j-1), gamma(j)))
            else:
                middle = _interpolate(state.pose, end.pose, _rotation_step(state.pose, end.pose), .5)
                first = planner.cartesian_move(state, state.pose, middle, "cut", refinements=3)
                last = planner.cartesian_move(first[-1], middle, end.pose, "cut", final_q=end.arm,
                                              anchor=end, refinements=3)
                records.extend(sample.record() for sample in first)
                records.extend(sample.record() for sample in last[:-1])
            vertices.append(len(records))
            records.append(row)
            state = end
    except _Rejected as exc:
        raise ValueError(f"第 {number} 段（{cut['station_name']}）{position}切削插值检查未通过：{exc}") from exc
    return dict(cut, samples=records, vertex_sample_indices=vertices)


def prepare_assignment_playback(config, segments, settings, safety_factory, cancel, progress):
    """Build the approach, lift, and traverse witnesses without changing any cut."""
    if not segments:
        raise ValueError("当前方案没有已分配的切削段")
    model = WorkcellModel(config)
    kin = RobotKinematics(model, nominal=False)
    settings = validate_settings(settings)
    paper = settings["solver_mode"] == "mdg_paper"
    if paper:
        # The interpolation checks and the fallback RRT must use the same policy.
        safety_factory = paper_collision_factory(safety_factory)
    # Only the motion sampler is needed. Use the first recorded line as its
    # geometric reference and skip station/angle search and cut evaluation.
    first = segments[0]
    frames = np.stack([_cut_state(kin, first["samples"][i]).pose for i in (0, -1)])
    arc = np.array([0., first["length_mm"] / 1000.])
    # Legacy playback uses the recorded cuts. Keep the range, with at most two
    # unused roll modes per station when initializing the motion sampler.
    motion_settings = settings if paper else dict(settings, gamma_step_deg=180.)
    planner = _Planner(config, frames, arc, motion_settings,
                       safety_factory, cancel, None, shared_workcell=(model, kin, safety_factory(model)))
    arrivals, departures = [], []
    total = len(segments)
    if paper:
        checked = []
        for i, cut in enumerate(segments, 1):
            progress(f"检查第 {i}/{total} 段（{cut['station_name']}）切削插值与碰撞")
            checked.append(_verify_paper_cut(planner, cut, i))
        segments = checked
    for i, cut in enumerate(segments, 1):
        planner.check_cancel()
        progress(f"检查第 {i}/{total} 段（{cut['station_name']}）进退刀")
        points = np.asarray(cut["points_world"])
        for side, row, paths in (("start", 0, arrivals), ("end", -1, departures)):
            cut_state = _cut_state(kin, cut["samples"][row])
            tangent = points[1] - points[0] if row == 0 else points[-1] - points[-2]
            try:
                paths.append(planner.lead_from_endpoint(cut_state, cut_state.pose,
                                                        tangent / np.linalg.norm(tangent), side))
            except _LeadRejected as exc:
                raise ValueError(f"第 {i} 段（{cut['station_name']}）{exc.stage}未通过：{exc}") from exc

    moves = []
    for i, (departure, arrival) in enumerate(zip(departures, arrivals[1:])):
        planner.check_cancel()
        start, goal = departure[-1], arrival[0]
        label = f"第 {i+1}→{i+2} 段（{segments[i]['station_name']} → {segments[i+1]['station_name']}）"
        progress("检查抬刀位置之间的转移 · " + label)
        try:
            bridge = [start, *planner.joint_move(start, goal.rail, goal.arm, "transfer", anchor=goal)]
            records = [replace(state, phase="transfer").record() for state in bridge]
        except _Rejected as direct_error:
            from .transfer_scene import plan_scene_transfer
            search = "无碰撞转移" if paper else "无碰撞无断光转移"
            progress(f"{label}直连未通过，搜索{search}")
            try:
                path = plan_scene_transfer(config, safety_factory, start.record(), goal.record(),
                                           cancelled=cancel.is_set, collision_only=paper)
            except ValueError as exc:
                raise ValueError(f"{label}未找到可回放的转移。直连：{direct_error}。搜索：{exc}") from exc
            records = list(path.payloads)
        samples = [*(s.record() for s in departure), *records, *(s.record() for s in arrival)]
        moves.append(dict(samples=samples, points_world=[s["tcp_world_m"] for s in samples]))

    return dict(planning_mode="assignment_playback", solver_mode=settings["solver_mode"], success=True, segments=segments,
                entry=planner.motion_record(arrivals[0]), exit=planner.motion_record(departures[-1]),
                transfers=moves)
