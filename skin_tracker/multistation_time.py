"""Fixed-speed process time and selectable witnesses for a Pareto front."""
from math import fsum


def lead_distance_mm(settings):
    """One independent cut starts raised and ends raised."""
    return settings["lead_in_mm"] + settings["lead_out_mm"] + 2. * abs(settings["retract_mm"])


def machining_time(segments, settings):
    """Use the selected objective's accounting boundary, independent of playback."""
    cutting_mm = fsum(segment["length_mm"] for segment in segments)
    moves = [abs(after["rail_m"] - before["rail_m"]) for before, after in zip(segments, segments[1:])
             if after["rail_m"] != before["rail_m"]]
    rail_mm = 1000. * fsum(moves)
    cutting_s = cutting_mm / settings["feed_mm_s"]
    rail_s = rail_mm / settings["rail_speed_mm_s"]
    paper = settings.get("solver_mode") == "mdg_paper"
    if paper:
        # Eqs. (7)–(10): only an actual switch incurs t0. Height is
        # geometric preview data; the time is an independent measurement.
        lead_mm = len(moves) * 2. * abs(settings["retract_mm"])
        lead_s = len(moves) * settings["mdg_switch_overhead_s"]
    else:
        lead_mm = len(segments) * lead_distance_mm(settings)
        lead_s = lead_mm / settings["feed_mm_s"]
    timing = dict(cutting_mm=cutting_mm, lead_mm=lead_mm, rail_mm=rail_mm,
                  cutting_s=cutting_s, lead_s=lead_s, rail_s=rail_s,
                  total_s=fsum((cutting_s, lead_s, rail_s)))
    if paper:
        timing["switch_s"] = lead_s + rail_s
    return timing


def _paper_solution(segments, option):
    """Recover Eqs. (3)–(6) per cutter location, with both sides of each switch."""
    assignment = []
    source = [segments[0]["source_indices"][0]]
    gamma_in, gamma_out = [None], []
    q_in, q_out = [None], []
    k_in, k_out = [None], []
    for segment in segments:
        indices = segment["source_indices"]
        if indices[0] != source[-1]:
            raise ValueError("论文 MDG 的相邻加工段须共用同一个刀位点")
        source.extend(indices[1:])
        assignment.extend([int(segment["station_index"]) + 1] * (len(indices) - 1))
        samples = segment["samples"]
        vertices = segment.get("vertex_sample_indices", range(len(samples)))
        stiffness = [samples[j]["directional_stiffness_n_mm"] for j in vertices]
        for sequence, arrival, departure in (
            (segment["gamma_sequence_deg"], gamma_in, gamma_out),
            (segment["arm_sequence_deg"], q_in, q_out),
            (stiffness, k_in, k_out),
        ):
            if len(sequence) != len(indices):
                raise ValueError("论文 MDG 的刀位索引、冗余角、关节构型与方向刚度须一一对应")
            arrival.extend(sequence[1:])
            departure.extend(sequence[:-1])
    assignment.append(assignment[-1])
    return dict(A=assignment, source_indices=source, selected_station_indices=sorted(set(assignment)),
                switch_count=sum(a != b for a, b in zip(assignment, assignment[1:])),
                gamma_minus_deg=gamma_in, gamma_plus_deg=gamma_out + [None],
                q_minus_deg=q_in, q_plus_deg=q_out + [None],
                k_minus_n_mm=k_in, k_plus_n_mm=k_out + [None],
                objective=[option["timing"]["total_s"], -option["mean_stiffness_n_mm"]])


def finish_plan_report(result, plans, settings):
    result["solver_mode"] = settings["solver_mode"]
    if settings["solver_mode"] in ("pareto", "coupled", "mdg", "mdg_paper"):
        return attach_pareto(result, plans, settings)
    if plans:
        plan, = plans
        segments = plan["segments"]
        result.update(plan, timing=machining_time(segments, settings),
                      worst_error_mm=max(s["error_mm"] for s in segments))
        _describe_solution(result)
    return result


def attach_pareto(result, plans, settings):
    """Store shared geometry and sampled motions once across alternative plans."""
    pools = {"segments": [], "motions": []}
    indices = {key: {} for key in pools}

    def intern(key, record):
        index = indices[key].get(id(record))
        if index is None:
            index = len(pools[key])
            indices[key][id(record)] = index
            pools[key].append(record)
        return index

    options = []
    for plan in plans:
        segments = plan["segments"]
        entry = dict(segment_ids=[intern("segments", segment) for segment in segments],
                     transfer_ids=[intern("motions", move) for move in plan.get("transfers", ())],
                     extra_interruptions=int(plan["extra_interruptions"]),
                     worst_error_mm=max(segment["error_mm"] for segment in segments),
                     timing=machining_time(segments, settings))
        if settings.get("solver_mode") in ("coupled", "mdg", "mdg_paper") and all(
                s.get("mean_stiffness_n_mm") is not None for s in segments):
            entry["mean_stiffness_n_mm"] = (fsum(s["length_mm"] * s["mean_stiffness_n_mm"] for s in segments)
                                            / entry["timing"]["cutting_mm"])
        if settings.get("solver_mode") == "mdg_paper":
            entry["paper"] = _paper_solution(segments, entry)
        for key in ("entry", "exit"):
            if key in plan:
                entry[key + "_id"] = intern("motions", plan[key])
        options.append(entry)
    if settings.get("solver_mode") in ("mdg", "mdg_paper") or (
            settings.get("solver_mode") == "coupled" and settings["coupled_quality"] == "stiffness"):
        options.sort(key=lambda entry: (-entry["mean_stiffness_n_mm"], entry["timing"]["total_s"]))
    else:
        options.sort(key=lambda entry: (entry["worst_error_mm"], entry["timing"]["total_s"]))
    result.update(pareto_plans=options, witness_pool=pools, selected_plan=None, timing=None)
    if options:
        select_pareto_plan(result, 0)
    return result


def select_pareto_plan(result, index):
    """Activate one solution for scene preview, playback and report export."""
    options = result["pareto_plans"]
    if not 0 <= index < len(options):
        raise ValueError("所选方案不存在")
    option = options[index]
    pools = result["witness_pool"]
    segments = [pools["segments"][i] for i in option["segment_ids"]]
    transfers = [pools["motions"][i] for i in option["transfer_ids"]]
    extra = option["extra_interruptions"]
    result.update(segments=segments, transfers=transfers, selected_plan=index,
                  worst_error_mm=option["worst_error_mm"], timing=option["timing"],
                  extra_interruptions=extra)
    if result.get("solver_mode") in ("coupled", "mdg", "mdg_paper"):
        result["mean_stiffness_n_mm"] = option.get("mean_stiffness_n_mm")
    if result.get("solver_mode") in ("mdg", "mdg_paper"):
        settings = result["settings"]
        if result["solver_mode"] == "mdg_paper":
            result["paper"] = option["paper"]
            overhead = settings["mdg_switch_overhead_s"]
        else:
            overhead = lead_distance_mm(settings) / settings["feed_mm_s"]
        events = []
        for before, after in zip(segments, segments[1:]):
            if before["line_number"] != after["line_number"] or before["rail_m"] == after["rail_m"]:
                continue
            events.append(dict(line_number=before["line_number"], point_index=before["end_index"],
                               from_station=before["station_name"], to_station=after["station_name"],
                               arrival_gamma_deg=before["gamma_sequence_deg"][-1],
                               departure_gamma_deg=after["gamma_sequence_deg"][0],
                               switch_s=overhead + 1000. * abs(after["rail_m"] - before["rail_m"])
                               / settings["rail_speed_mm_s"]))
        result["internal_switches"] = events
    for key in ("entry", "exit"):
        if key + "_id" in option:
            result[key] = pools["motions"][option[key + "_id"]]
    _describe_solution(result)


def _describe_solution(result):
    segments = result["segments"]
    extra = result["extra_interruptions"]
    if result.get("planning_mode") == "line_assignment":
        result["assigned_length_mm"] = result["timing"]["cutting_mm"]
        if result.get("solver_mode") == "mdg_paper":
            paper = result["paper"]
            result["message"] = (f"已覆盖 {len(paper['A'])} 个刀位点，"
                                 f"使用 {len(paper['selected_station_indices'])} 个站位，"
                                 f"{len(segments)} 个切削段，换站 {paper['switch_count']} 次。")
        else:
            result["message"] = (f"已完成 {result['line_count']} 条直线的站位分配，"
                                 f"{len(segments)} 个切削段，{extra} 次直线内额外切分。")
    else:
        mandatory = sum(move["mandatory"] for move in result["transfers"])
        result["mandatory_transfers"] = mandatory
        result["message"] = (f"已覆盖完整闭合轮廓，{len(segments)} 个切削段，"
                             f"{mandatory} 次工序衔接，{extra} 次额外中断。")
