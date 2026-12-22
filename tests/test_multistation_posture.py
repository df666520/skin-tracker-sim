from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from skin_tracker.config import ROOT, load_config
from skin_tracker.model import WorkcellModel
from skin_tracker.multistation_engine import _Planner, _Rejected, validate_settings
from skin_tracker.multistation_graph import prepare_contour
from skin_tracker.multistation_posture import cutting_posture, posture_minima
from skin_tracker.trajectory import RobotKinematics


def test_cut_metrics_use_tcp_translation_and_weakest_load_direction():
    jac = np.zeros((6, 6))
    jac[:3, :3] = np.diag([1., .5, .25])
    jac[3:] = 1.e5
    q = np.array([15., 0., 0., 0., 0., 0.])
    quality = cutting_posture(q, np.full(6, -30.), np.full(6, 30.),
                              jac, np.full(6, 1000.))
    assert quality.joint_margin_deg == 15.
    assert quality.position_isotropy == .25
    assert quality.stiffness_n_mm == 1.  # 1 mm/N in the weakest X direction
    second = replace(quality, position_isotropy=.2, stiffness_n_mm=1.5)
    assert posture_minima([SimpleNamespace(posture=p) for p in (quality, second)]) == dict(
        joint_margin_deg=15., position_isotropy=.2, stiffness_n_mm=1.)


@pytest.fixture(scope="module")
def planner():
    cfg = load_config(ROOT / "configs/kl4000_scene.json")
    tcp = RobotKinematics(WorkcellModel(cfg), nominal=False).pose(cfg["initial_rail_m"], cfg["initial_arm_deg"])
    frames = np.tile(tcp, (3, 1, 1))
    frames[1, 0, 3] += .001
    frames[2, 1, 3] += .001
    frames, arc = prepare_contour(frames, closed=True)
    return _Planner(cfg, frames, arc, validate_settings(dict(gamma_step_deg=180.)),
                    lambda _: lambda *args: None, None, None)


def test_extended_kr300_posture_in_report_is_filtered(planner, monkeypatch):
    # Former S3, straight 1, point 601. Rail position is in metres, joints in degrees.
    q = [53.413021638, -18.004640149, 37.994178845, -65.331698973, -41.012384572, 92.723904499]
    _, quality = planner.cached_cut_jacobian(2.5, tuple(q))
    assert quality.joint_margin_deg == pytest.approx(13.00464)
    assert quality.position_isotropy == pytest.approx(.1718503)
    assert quality.stiffness_n_mm == pytest.approx(499.615865)
    with pytest.raises(_Rejected, match="奇异值比") as ex:
        planner.checked_cut_jacobian(2.5, q)
    assert ex.value.details["actual"] == quality.position_isotropy
    monkeypatch.setitem(planner.settings, "min_position_isotropy", 0.)
    with pytest.raises(_Rejected, match="刚度"):
        planner.checked_cut_jacobian(2.5, q)
    monkeypatch.setitem(planner.settings, "min_stiffness_n_mm", 0.)
    assert planner.checked_cut_jacobian(2.5, q)[1] == quality
    monkeypatch.setitem(planner.settings, "min_joint_margin_deg", 14.)
    with pytest.raises(_Rejected, match="关节限位余量"):
        planner.checked_cut_jacobian(2.5, q)


def test_joint_interpolation_checks_cut_quality_between_valid_endpoints(planner, monkeypatch):
    rail = planner.config["initial_rail_m"]
    start = planner.sample(rail, planner.seed, None, "cut")
    end = start.arm.copy()
    end[0] += 4.
    checked = planner.cached_cut_jacobian
    def local_weak_spot(rail, q):
        jac, posture = checked(rail, q)
        if abs(q[0] - start.arm[0] - 2.) < 1.e-8:
            posture = replace(posture, stiffness_n_mm=10.)
        return jac, posture
    monkeypatch.setattr(planner, "cached_cut_jacobian", local_weak_spot)
    planner.checked_cut_jacobian(rail, end)
    with pytest.raises(_Rejected, match="刚度"):
        planner.joint_move(start, rail, end, "cut")
    assert len(planner.joint_move(start, rail, end, "transfer")) == 2


@pytest.mark.parametrize("key,value", [
    ("min_joint_margin_deg", -1.), ("min_position_isotropy", 1.1),
    ("min_stiffness_n_mm", float("inf")), ("min_stiffness_n_mm", True),
])
def test_invalid_quality_settings(key, value):
    with pytest.raises(ValueError):
        validate_settings({key: value})
