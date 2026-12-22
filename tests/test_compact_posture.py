"""The robot inspector follows the displayed joints, not a plan or threshold."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from skin_tracker.compact_layout import CompactUI, _posture_rows
from skin_tracker.config import ROOT, load_config
from skin_tracker.interface_language import _markup
from skin_tracker.model import WorkcellModel
from skin_tracker.multistation_posture import cut_jacobian_cache
from skin_tracker.robot_errors import example_errors
from skin_tracker.trajectory import RobotKinematics
from tests.test_multistation_playback import player, record


@pytest.fixture
def inspector(player):
    sim = player.sim
    config = load_config(ROOT / "configs/kl4000_scene.json")
    sim.model = WorkcellModel(config)
    sim.model.set_parameter_errors(example_errors())
    sim.rail = 1.7
    sim.arm = np.array([-43.784, -12.658, 24.413, -96.666, -119.115, 76.509])
    sim.multistation.stiffness = [NS(value=k) for k in (7.5e6, 5.4e6, 4.3e6, 9.e5, 8.e5, 4.9e5)]
    sim.status = sim.execution.status_ui = NS(content="待规划")
    sim.detection = NS(collision_status=sim.status, optical_status=sim.status)
    sim.closed_loop.active = False
    sim.path_manager.stage = "idle"
    ui = CompactUI.__new__(CompactUI)
    ui.menu = NS(settings=dict(mode="compact", inspector_page="状态", compact_page="多站位加工规划"))
    ui.sim, ui.readout, ui._last_html = sim, NS(content=""), None
    return ui


def _read(ui):
    ui._next_update = 0.
    ui.update()
    return ui.readout.content


def _expected(sim):
    stiffness = np.array([f.value for f in sim.multistation.stiffness])
    check = cut_jacobian_cache(RobotKinematics(sim.model, nominal=False), stiffness)
    _, pose = check(sim.rail, tuple(sim.arm))
    return f"{pose.stiffness_n_mm:.2f} N/mm", f"{pose.position_isotropy:.4f}"


def test_live_metrics_after_a6_match_planner_and_follow_stiffness(inspector):
    sim = inspector.sim
    before = sim.arm.copy()
    k, ratio = _expected(sim)
    text = _read(inspector)
    assert text.index("A6") < text.index("最弱方向平移刚度") < text.index(k)
    assert text.index(k) < text.index("平移雅可比奇异值比") < text.index(ratio) < text.index("轨迹执行")
    en = _markup(text)
    assert "Min. TCP stiffness" in en and "Jacobian SV ratio" in en and "translational Jacobian" in en
    for ui in sim.multistation.stiffness:
        ui.value *= 2.
    updated, unchanged = _expected(sim)
    assert updated != k and unchanged == ratio
    assert updated in _read(inspector) and unchanged in inspector.readout.content
    np.testing.assert_array_equal(sim.arm, before)


def test_status_recomputes_at_fixed_joints_when_tcp_or_model_changes(inspector):
    sim = inspector.sim
    original = _read(inspector)
    sim.model.set_parameter_errors(None)
    assert _read(inspector) != original
    spec = sim.model.tcp_spec
    sim.model.set_tcp(None)
    assert _read(inspector).count("<dd>—</dd>") == 2
    sim.model.set_tcp(dict(spec, xyz_m=[.12, .15, -.27]))
    assert all(v in _read(inspector) for v in _expected(sim))
    sim.multistation.stiffness[0].value = 0.
    assert [r[1] for r in _posture_rows(sim)] == ["—", "—"]


def test_paper_segment_playback_displays_current_frame_and_final_pose(inspector, player):
    sim = inspector.sim
    q = sim.arm.copy()
    samples = [dict(record(0, "cut"), rail_m=1.7, arm_deg=(q + [0., d, 0., 0., 0., 0.]).tolist())
               for d in (0., -4., -8.)]
    result = dict(success=True, planning_mode="line_assignment", solver_mode="mdg_paper",
                  segments=[dict(kind="path", station_name="S2", samples=samples)])
    player.start_segment(result, 0)
    readings = []
    for frame in samples:
        player.tick(1./30.)
        np.testing.assert_allclose(sim.arm, frame["arm_deg"])
        readings.append(_expected(sim))
        assert all(v in _read(inspector) for v in readings[-1])
    assert not player.active and len(set(readings)) == 3
