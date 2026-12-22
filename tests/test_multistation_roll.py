from collections import Counter

import numpy as np
import pytest

from skin_tracker.multistation_assignment import _joint_plans
from skin_tracker.multistation_engine import validate_settings
from skin_tracker.multistation_roll import refine_rolls, roll_grid


def test_one_degree_search_crosses_zero_and_probes_each_angle_once():
    grid, anchors = roll_grid(1.)
    calls = Counter()

    def probe(angle):
        calls[angle] += 1
        return [abs((angle - 357. + 180.) % 360. - 180.)]

    selected = refine_rolls(grid, anchors, 1., probe)
    assert {357., 0., 90., 180., 270.}.issubset(selected)
    assert len(selected) <= 14 and len(calls) < len(grid) / 4 and set(calls.values()) == {1}


def test_expands_shifted_sectors_when_coarse_pilots_are_unreachable():
    grid, anchors = roll_grid(1.)
    def probe(angle):
        return [abs(angle - 25.) if 18 <= angle <= 30 else np.inf]
    assert 25 in refine_rolls(grid, anchors, 1., probe)


def test_step_defaults_and_saved_settings():
    assert validate_settings()["gamma_step_deg"] == 5.
    for step in (1., 7., 10., 90.):
        assert validate_settings({"gamma_step_deg": step})["gamma_step_deg"] == step
        _, anchors = roll_grid(step)
        assert {0., 90., 180., 270.}.issubset(anchors)
    with pytest.raises(ValueError):
        validate_settings({"gamma_step_deg": .5})


def test_different_shortlists_on_two_lines_keep_local_physical_modes(monkeypatch):
    from types import SimpleNamespace as NS
    from skin_tracker import multistation_assignment as module
    def planner(modes):
        return NS(modes=modes, config={"stations_m":[0., .5]}, arc=np.array([0., 1.]),
                  indices=np.arange(2), boundaries=np.arange(2))
    planners = [planner([(0, 0.), (1, 17.)]), planner([(1, 15.), (1, 90.)])]
    tables = [np.array([[np.inf, 2.]]), np.array([[1., np.inf]])]
    validated = []
    def validator(line):
        def validate(mode, a, b):
            validated.append((line, mode))
            return tables[line][a,mode]
        return validate
    monkeypatch.setattr(module, "_cut_record", lambda p, s, i: p.modes[s.mode])
    settings = validate_settings({"gamma_step_deg": 1.})
    plans = _joint_plans(planners, tables, [validator(0), validator(1)], settings, None)
    assert len(plans) == 1 and plans[0]["segments"] == [(1, 17.), (1, 15.)]
    assert validated == [(0, 1), (1, 0)]
