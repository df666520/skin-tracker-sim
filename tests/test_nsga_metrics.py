import json
from math import sqrt

import pytest

from skin_tracker.nsga_metrics import compare_fronts


def _point(time, stiffness):
    return dict(time_s=time, mean_stiffness_n_mm=stiffness, extra="ignored")


# Normalized minimization pairs are (0, 1), (.5, .5), (1, 0).
FRONT = [_point(10, 100), _point(15, 150), _point(20, 200)]


def test_single_midpoint_hand_calculation():
    metrics = compare_fronts(FRONT, [FRONT[1]])
    assert metrics["mdg_count"] == 3 and metrics["nsga_count"] == 1
    assert metrics["matched_count"] == 1 and metrics["coverage"] == pytest.approx(1 / 3)
    assert metrics["mdg_hv"] == pytest.approx(.11 + .3 + .05)
    assert metrics["nsga_hv"] == pytest.approx(.36)
    assert metrics["hv_ratio"] == pytest.approx(.36 / .46)
    assert metrics["igd_plus"] == pytest.approx((.5 + 0 + .5) / 3)


def test_igd_plus_uses_euclidean_excess_and_does_not_clip_better_points():
    metrics = compare_fronts(FRONT, [_point(17.5, 125)])
    assert metrics["igd_plus"] == pytest.approx((.75 + .25 * sqrt(2) + .75) / 3)
    better = compare_fronts(FRONT, [_point(5, 250)])
    assert better["igd_plus"] == 0. and better["coverage"] == 0.
    assert better["hv_ratio"] == pytest.approx(1.6 ** 2 / .46)


def test_dominated_duplicate_and_ineligible_rectangles_add_no_area():
    points = FRONT[::-1] + [FRONT[0], _point(19, 110), _point(24, 300), _point(8, 70)]
    results = compare_fronts(FRONT, points)
    assert results["nsga_count"] == 7 and results["matched_count"] == 3
    assert results["coverage"] == results["hv_ratio"] == 1.
    assert results["igd_plus"] == 0.
    assert compare_fronts(FRONT, points[-2:])["nsga_hv"] == 0.


def test_matching_is_absolute_and_requires_both_coordinates_of_one_point():
    close = _point(10 + 5.e-10, 100 - 5.e-8)
    far = [_point(15, 150 + 2.e-7), _point(15 + 2.e-9, 150)]
    assert compare_fronts(FRONT, [close, close, *far])["matched_count"] == 1


def test_flat_reference_scales_by_absolute_magnitude_or_one():
    metrics = compare_fronts([_point(0, 200)], [_point(.5, 100)])
    assert metrics["igd_plus"] == pytest.approx(sqrt(.5))
    assert metrics["mdg_hv"] == pytest.approx(1.1 ** 2)
    assert metrics["nsga_hv"] == pytest.approx(.6 ** 2)
    assert compare_fronts([_point(0, 0)], [_point(0, 0)])["hv_ratio"] == 1.


@pytest.mark.parametrize(("reference", "candidate"), [(FRONT, []), ([], FRONT), ([], [])])
def test_empty_front_metrics_are_json_safe(reference, candidate):
    metrics = compare_fronts(reference, candidate)
    assert metrics["matched_count"] == 0 and metrics["igd_plus"] is None
    assert metrics["hv_ratio"] == metrics["coverage"] == (0. if reference else None)
    assert json.loads(json.dumps(metrics, allow_nan=False)) == metrics


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_input_is_rejected(invalid):
    with pytest.raises(ValueError):
        compare_fronts(FRONT, [_point(1, invalid)])
    with pytest.raises(ValueError):
        compare_fronts([_point(invalid, 1)], [])
