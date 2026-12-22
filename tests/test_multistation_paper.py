import json
from types import SimpleNamespace

import numpy as np
import pytest

from skin_tracker.model import WorkcellModel
from skin_tracker.multistation_assignment import plan_line_assignment
from skin_tracker.multistation_engine import plan_multistation, validate_settings
from skin_tracker.multistation_paper import _connect, _ordered_path, _switch_times, directional_stiffness
from skin_tracker.trajectory import RobotKinematics
from tests.test_multistation_engine import small_contour


def test_contour_direction_is_projected_compliance_in_n_per_mm():
    # Translation along d and motion perpendicular to d differ for a
    # nondiagonal compliance matrix. Only the former enters equation (12).
    jac = np.eye(6)
    jac[0, 1] = 2.
    stiffness = np.array([4., 2., 1., 1., 1., 1.]) * 1e6
    d = np.array([1., -1., 0.]) / np.sqrt(2)
    c = jac[:3] @ np.diag(1 / stiffness) @ jac[:3].T
    assert directional_stiffness(jac, stiffness, d) == pytest.approx(.001 / (d @ c @ d))
    assert directional_stiffness(jac, stiffness, -d) != pytest.approx(.001 / np.linalg.norm(c @ d))


def test_joint_limit_vector_rejects_one_excess_and_preserves_unwrapped_angles():
    def candidate(q):
        return SimpleNamespace(state=SimpleNamespace(arm=np.asarray(q)), stiffness=1200.)

    start = {(0, 0): candidate([0, 0, 0, 0, 0, 170])}
    end = {(0, 1): candidate([1, 2, 3, 4, 5, 176]),
           (0, 2): candidate([1, 3, 3, 4, 5, 176]),
           (0, 3): candidate([0, 0, 0, 0, 0, -190])}
    assert _connect(start, end, np.arange(1., 7.)) == {((0, 0), (0, 1)): 1200.}


@pytest.mark.parametrize("size", [17, 100, 360])
def test_cut_edges_preserve_full_enumeration_order_and_weights(size):
    rng = np.random.default_rng(421)
    def layer():
        return {(0, int(i)): SimpleNamespace(state=SimpleNamespace(arm=rng.uniform(-50., 50., 6)),
                                           stiffness=float(rng.uniform(130., 1300.)))
                for i in rng.permutation(size)}
    a, b = layer(), layer()
    allowed = np.array([42., 47., 39., 35., 76., 52.])
    keys = list(b)
    targets = np.asarray([item.state.arm for item in b.values()])
    expected = []
    for source, start in a.items():
        for j in np.flatnonzero(np.all(abs(targets-start.state.arm) <= allowed+1.e-9, axis=1)):
            dest = keys[j]
            expected.append(((source, dest), .5*(start.stiffness+b[dest].stiffness)))
    assert list(_connect(a, b, allowed).items()) == expected


@pytest.mark.parametrize("overhead, limits", [(-1, [30]*6), (np.nan, [30]*6), (1, [1, 2, 3]),
                                                (1, [1]*5+[0]), (1, [1]*5+[True])])
def test_invalid_paper_time_and_velocity(overhead, limits):
    with pytest.raises(ValueError):
        validate_settings(dict(solver_mode="mdg_paper", mdg_switch_overhead_s=overhead,
                               mdg_joint_speeds_deg_s=limits))


def test_rail_time_repeated_fractions_do_not_create_distinct_costs():
    times = _switch_times([.9, 1.7, 2.5], dict(rail_speed_mm_s=15., mdg_switch_overhead_s=2.))
    assert times[0][0] == 0
    assert times[0][1] + times[1][2] == times[0][2] + 2


def test_closed_path_uses_every_cutter_including_the_return(small_contour):
    config, frames = small_contour
    result = plan_multistation(config, frames, closed=True, safety_factory=lambda _: lambda *_: None,
                                settings=dict(solver_mode="mdg_paper", gamma_step_deg=180.,
                                              mdg_graph_mode="compare", mdg_exact_station_count=2,
                                              force_n=[0., 0., 0.], min_length_mm=500.,
                                              assignment_max_interruptions=0, mdg_switch_overhead_s=1.25))
    assert result["success"], result["message"]
    stats = result["diagnostics"]["mdg"]
    assert stats["comparison"]["same_objectives"]
    assert stats["switch_layers"] == 3 and stats["layers"] == 5
    assert stats["cut_interiors_checked"] is False
    assert result["diagnostics"]["ik_calls"] == 5 * 2 * 2
    assert result["path_length_mm"] == pytest.approx(12.)
    assert not result["transitions_checked"]
    kin = RobotKinematics(WorkcellModel(config), nominal=False)
    settings = result["settings"]
    for option in result["pareto_plans"]:
        plan = option["paper"]
        a = plan["A"]
        assert len(a) == 5 and a[-1] == a[-2] and set(a) == {1, 2}
        assert plan["gamma_minus_deg"][0] is None and plan["gamma_plus_deg"][-1] is None
        count = sum(i != j for i, j in zip(a[:-1], a[1:]))
        assert count >= 1 and count == plan["switch_count"]
        assert plan["objective"][0] == pytest.approx(.4 + count * (1.25 + 10./15.))
        endpoint_k = []
        for j in range(len(a)-1):
            rail = config["stations_m"][a[j]-1]
            for index, side in ((j, "plus"), (j+1, "minus")):
                q = plan[f"q_{side}_deg"][index]
                jac = kin.jacobian(rail, q)[:3]
                c = jac @ np.diag(1./np.array(settings["stiffness_nm_rad"])) @ jac.T
                d = frames[index % 4, :3, 1]
                endpoint_k.append(.001 / (d @ c @ d))
            if a[j] == a[j+1] and j < len(a)-2:
                assert plan["q_plus_deg"][j+1] == plan["q_minus_deg"][j+1]
        assert -plan["objective"][1] == pytest.approx(np.mean(endpoint_k))
    json.dumps(result, allow_nan=False)


def test_nonuniform_spacing_keeps_endpoint_costs_and_rejects_blocked_location(small_contour):
    config, frames = small_contour
    frames = frames[:3].copy()
    frames[2, :3, 3] += frames[2, :3, 1] * .006
    settings = dict(solver_mode="mdg_paper", gamma_step_deg=180., mdg_exact_station_count=1)
    result = plan_line_assignment(config, frames, closed=False, safety_factory=lambda _: lambda *_: None,
                                  settings=settings)
    assert result["success"], result["message"]
    assert result["timing"]["total_s"] == pytest.approx(.4)
    selected = result["paper"]
    a, b = selected["k_plus_n_mm"], selected["k_minus_n_mm"]
    assert result["mean_stiffness_n_mm"] == pytest.approx((a[0]+b[1]+3*(a[1]+b[2]))/8.)

    def safety(model):
        def check(*_):
            if np.linalg.norm(model.tcp_transform[:3, 3]-frames[1, :3, 3]) < .0005:
                return "碰撞：测试遮挡物"
        return check

    blocked = plan_line_assignment(config, frames, closed=False, safety_factory=safety, settings=settings)
    assert not blocked["success"] and not blocked["pareto_plans"]
    assert "P2" in blocked["message"] and "碰撞" in blocked["message"]
    slow = plan_line_assignment(config, frames, closed=False, safety_factory=lambda _: lambda *_: None,
                                settings={**settings, "mdg_joint_speeds_deg_s": [.001]*6})
    assert not slow["success"] and "六轴速度" in slow["message"] and "最快需要" in slow["message"]
    with pytest.raises(ValueError, match="间距"):
        _ordered_path(frames[[0, 0, 2]], False)
