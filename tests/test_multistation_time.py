import json

import pytest

from skin_tracker.multistation_engine import validate_settings
from skin_tracker.multistation_time import attach_pareto, finish_plan_report, machining_time, select_pareto_plan


def test_three_time_terms_count_each_cut_and_each_actual_rail_move():
    settings = validate_settings(dict(feed_mm_s=10., rail_speed_mm_s=20., lead_in_mm=5.,
                                      lead_out_mm=9., retract_mm=-3.))
    segments = [dict(length_mm=length, rail_m=rail)
                for length, rail in [(100., .2), (50., .7), (30., .7), (20., .4)]]
    timing = machining_time(segments, settings)
    assert timing == pytest.approx(dict(cutting_mm=200., lead_mm=80., rail_mm=800.,
                                        cutting_s=20., lead_s=8., rail_s=40., total_s=68.))
    assert machining_time(segments[:1], settings)["rail_s"] == 0.


def test_paper_plan_uses_shared_endpoints_and_only_charges_actual_switches():
    settings = validate_settings(dict(solver_mode="mdg_paper", feed_mm_s=10., rail_speed_mm_s=50.,
                                      mdg_switch_overhead_s=1.25, retract_mm=120.))
    def segment(station, start, length, gamma, k):
        return dict(line_number=1, station_index=station, station_name=f"S{station}", rail_m=.25 * station,
                    length_mm=length, error_mm=.01, start_index=start, end_index=start+len(gamma)-1,
                    gamma_sequence_deg=gamma, arm_sequence_deg=[[angle]*6 for angle in gamma],
                    source_indices=list(range(start, start+len(gamma))),
                    mean_stiffness_n_mm=k, samples=[dict(directional_stiffness_n_mm=k) for _ in gamma])
    first = segment(1, 0, 20., [0., 10., 20.], 400.)
    second = segment(0, 2, 30., [60., 70.], 900.)
    last = segment(1, 3, 10., [80., 90.], 700.)
    whole = segment(0, 0, 60., [0., 10., 20., 30., 40.], 500.)
    result = finish_plan_report(
        dict(settings=settings, planning_mode="line_assignment"),
        [dict(segments=[whole], extra_interruptions=0),
         dict(segments=[first, second, last], extra_interruptions=2)], settings)
    assert result["mean_stiffness_n_mm"] == pytest.approx((20*400+30*900+10*700)/60)
    assert result["timing"] == pytest.approx(dict(cutting_mm=60., rail_mm=500., lead_mm=480.,
        cutting_s=6., rail_s=10., lead_s=2.5, switch_s=12.5, total_s=18.5))
    assert [e["switch_s"] for e in result["internal_switches"]] == [6.25,6.25]
    data = result["paper"]
    assert data["objective"] == pytest.approx([18.5, -700.])
    assert data["A"] == [2,2,1,2,2] and data["selected_station_indices"] == [1,2]
    assert data["source_indices"] == [0,1,2,3,4] and data["switch_count"] == 2
    assert data["gamma_minus_deg"] == [None,10,20,70,90]
    assert data["gamma_plus_deg"] == [0,10,60,80,None]
    assert data["q_minus_deg"][2] == [20.]*6 and data["q_plus_deg"][2] == [60.]*6
    assert data["k_minus_n_mm"] == [None,400,400,900,700]
    assert data["k_plus_n_mm"] == [400,400,900,700,None]
    restored = json.loads(json.dumps(result, allow_nan=False))
    select_pareto_plan(restored, 1)
    assert restored["internal_switches"] == []
    assert restored["paper"]["objective"] == [6.,-500.]
    assert restored["paper"]["A"] == [1]*5 and restored["timing"]["lead_s"] == 0.


@pytest.mark.parametrize("key", ["feed_mm_s", "rail_speed_mm_s"])
@pytest.mark.parametrize("value", [False, 0, -1., float("inf"), float("nan")])
def test_planning_speeds_must_be_finite_positive_numbers(key, value):
    with pytest.raises(ValueError, match="速度"):
        validate_settings({key: value})


def test_selected_plan_restores_correct_motion_witnesses_after_roundtrip():
    def segment(rail, error):
        return dict(length_mm=40., rail_m=rail, error_mm=error)

    common, low, fast = segment(.8, .02), segment(1., .05), segment(.8, .08)
    a, b = dict(mandatory=True, samples=["A"]), dict(mandatory=True, samples=["B"])
    start, end_a, end_b = dict(samples=["first"]), dict(samples=["last A"]), dict(samples=["last B"])
    plans = [dict(segments=[common, fast], transfers=[b], entry=start, exit=end_b, extra_interruptions=0),
             dict(segments=[common, low], transfers=[a], entry=start, exit=end_a, extra_interruptions=0)]
    result = attach_pareto({}, plans, validate_settings())
    assert result["selected_plan"] == 0 and result["segments"][-1] is low
    assert len(result["witness_pool"]["segments"]) == 3
    assert result["transfers"] == [a] and result["exit"] == end_a
    result = json.loads(json.dumps(result, allow_nan=False))
    select_pareto_plan(result, 1)
    assert result["worst_error_mm"] == .08 and result["timing"]["rail_s"] == 0.
    assert result["segments"][-1] == fast and result["transfers"] == [b]
    assert result["entry"] == start and result["exit"] == end_b
