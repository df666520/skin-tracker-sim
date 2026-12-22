"""User-defined angle arcs and reuse of whole seeded angle histories."""
import numpy as np
import pytest

from skin_tracker.multistation_engine import plan_multistation, validate_settings
from skin_tracker.multistation_geometry import _FrozenGeometry
from skin_tracker.multistation_paper_pool import worker_count
from skin_tracker.multistation_roll import roll_angles, roll_grid, sampled_rolls
from tests.test_multistation_engine import small_contour


@pytest.mark.parametrize("start,end,step,expected", [
    (-30., 30., 10., [-30, -20, -10, 0, 10, 20, 30]),
    (330., 30., 15., [330, 345, 0, 15, 30]),
    (170., -170., 10., [170, -180, -170]),
    (15., 15., 180., [15]),
    (12., 14., 10., [12]),
    (1., 15., 6., [1, 7, 13]),
    (-2.2, 2.2, 1.1, [-2.2, -1.1, 0, 1.1, 2.2]),
    (-180., 180., 90., [-180, -90, 0, 90]),
    (360., 0., 90., [0, 90, 180, 270]),
])
def test_roll_grid_is_an_ordered_arc_with_no_duplicate_poses(start, end, step, expected):
    angles = roll_angles(step, start, end)
    np.testing.assert_allclose(angles, expected, atol=1e-12)
    assert len(set(angles % 360.)) == len(angles)
    grid, anchors = roll_grid(step, start, end)
    np.testing.assert_array_equal(angles, grid)
    assert set(anchors) <= set(angles)


def test_default_grid_and_worker_limits_are_backward_compatible():
    for step in (1., 7., 12.5, 180.):
        np.testing.assert_array_equal(sampled_rolls(dict(gamma_step_deg=step)), np.arange(0., 360., step))
    settings = validate_settings(dict(gamma_start_deg=-20., gamma_end_deg=-20., mdg_workers=16))
    assert worker_count(settings, 601, 1, None) == (1, "")
    assert worker_count(settings, 601, 4, None) == (4, "")


@pytest.mark.parametrize("start,end", [(-361., 0.), (5., 361.), (-30., 360.), (True, 30.),
                                       (0., np.nan), (np.inf, 60.), ("-15", 15.)])
def test_invalid_bounds_rejected_before_planning(start, end):
    with pytest.raises(ValueError):
        validate_settings(dict(gamma_start_deg=start, gamma_end_deg=end))


def _run(contour, directory, mode, start=0., end=360., step=90., memory=None, **overrides):
    cfg, frames = contour
    settings = dict(solver_mode="mdg_paper", gamma_start_deg=start, gamma_end_deg=end,
                    gamma_step_deg=step, mdg_workers=1, paper_method="compare_nsga2",
                    nsga_population=8, nsga_generations=3, feed_mm_s=2.,
                    min_joint_margin_deg=0., min_position_isotropy=0., min_stiffness_n_mm=0.)
    return plan_multistation(cfg, frames, closed=False, settings={**settings, **overrides},
                             safety_factory=_FrozenGeometry((), (), {}, {}), preparation=mode,
                             ik_cache_dir=directory, posture_cache=memory)


def test_subset_of_full_grid_is_identical_to_fresh_solve_after_restart(small_contour, tmp_path):
    _run(small_contour, tmp_path, "diagnose", step=45.)
    memory = {}
    args = dict(start=-90., end=90., step=90.)
    precompute = _run(small_contour, tmp_path, "ik", **args)["context"]
    assert precompute["ik_hits"] == precompute["total"] == 24
    first = _run(small_contour, tmp_path, "diagnose", memory=memory, **args)
    cold = _run(small_contour, None, "diagnose", **args)
    ctx = first["context"]
    assert ctx["sampled_angles_deg"] == [-90., 0., 90.]
    assert ctx["ik_cache"]["posture_source"] == ctx["ik_cache"]["collision_source"] == "disk"
    assert ctx["safety_samples"] == ctx["ik_calls"] == 0
    assert ctx["verified"] == cold["context"]["verified"]
    assert first["current"] == cold["current"] and first["metrics"] == cold["metrics"]
    result = _run(small_contour, tmp_path, None, memory=memory, **args)
    reference = _run(small_contour, None, None, **args)
    assert result["success"]
    d = result["diagnostics"]
    assert d["mdg"]["sampled_angles_deg"] == ctx["sampled_angles_deg"]
    assert d["mdg"]["ik_cache"]["collision_source"] == "memory"
    assert d["safety_samples"] == d["ik_calls"] == 0
    assert result["witness_pool"] == reference["witness_pool"]
    assert result["pareto_plans"] == reference["pareto_plans"]
    assert d["nsga2"]["front"] == reference["diagnostics"]["nsga2"]["front"]
    assert all(g in ctx["sampled_angles_deg"] for plan in d["nsga2"]["front"]
               for cut in plan["cuts"] for g in cut["gamma_deg"])


def test_columns_checked_on_narrow_arc_merge_back_into_full_snapshot(small_contour, tmp_path):
    raw = _run(small_contour, tmp_path, "screen")
    partial = _run(small_contour, tmp_path, "diagnose", 270., 0., mdg_workers=2)["context"]
    assert partial["sampled_angles_deg"] == [270., 0.]
    assert partial["ik_cache"]["postures_reused"] and partial["ik_cache"]["collisions_saved"]
    whole = _run(small_contour, tmp_path, "diagnose")["context"]
    assert whole["ik_cache"]["reused_safety_samples"] == partial["safety_samples"] > 0
    assert whole["safety_samples"] + partial["safety_samples"] == raw["current"]["nodes"]
    assert whole["safety_samples"] > 0
    assert _run(small_contour, tmp_path, "diagnose")["context"]["safety_samples"] == 0


def test_offset_grid_keeps_full_cache_and_never_reuses_same_size_wrong_columns(small_contour, tmp_path):
    _run(small_contour, tmp_path, "diagnose")
    first = _run(small_contour, tmp_path, "diagnose", -45., 45., 45.)["context"]
    assert first["ik_hits"] == 8 and first["ik_calls"] == 16
    assert not first["ik_cache"]["postures_reused"]
    subset = _run(small_contour, tmp_path, "screen", 315., 0., 45.)["context"]
    assert subset["ik_cache"]["postures_reused"] and subset["total"] == 16
    changed = _run(small_contour, tmp_path, "diagnose", 45., 135., 45.)["context"]
    assert changed["ik_hits"] == 16 and changed["ik_calls"] == 8
    assert not changed["ik_cache"]["postures_reused"] and not changed["ik_cache"]["verification_reused"]
    assert _run(small_contour, tmp_path, "diagnose")["context"]["safety_samples"] == 0
    fixed = _run(small_contour, tmp_path, None, 0., 0.)
    assert fixed["success"] and fixed["diagnostics"]["mdg"]["sampled_angles_deg"] == [0.]
    assert all(set(cut["gamma_sequence_deg"]) == {0.} for cut in fixed["segments"])
