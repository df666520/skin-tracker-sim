from itertools import product

import numpy as np
import pytest

from skin_tracker.config import ROOT, load_config
from skin_tracker.model import WorkcellModel
from skin_tracker.multistation_assignment import _line_planner
from skin_tracker.multistation_engine import _Rejected, validate_settings
from skin_tracker.multistation_graph import rotate_local_z
from skin_tracker.multistation_sequence import SequenceOracle, _Lattice, _best_path
from skin_tracker.trajectory import RobotKinematics


@pytest.mark.parametrize("stiffness", [False, True])
def test_roll_path_agrees_with_exhaustive_search(stiffness):
    arc = np.array([0., 10., 14., 46.])
    values = np.array([[1., 4., 5.], [6., np.nan, 5.], [4., 5., 3.], [7., 1., 4.]])
    angles = np.array([0., 10., 22.])
    arm = np.zeros((4, 3, 6))
    arm[:, :, 5] = angles
    arm[np.isnan(values)] = np.nan
    lattice = _Lattice(angles, arm, values)
    forbidden = {0: {0}, 2: {(2, 2)}}
    feasible = []
    for path in product(range(3), repeat=4):
        selected = values[np.arange(len(arc)), path]
        if not np.isfinite(selected).all() or path[0] == 0 or path[1:3] == (2, 2):
            continue
        changes = np.abs(np.diff(angles[list(path)]))
        if np.any(changes > np.minimum(15., 2.*np.diff(arc))):
            continue
        objective = (np.sum(.5*(selected[:-1]+selected[1:])*np.diff(arc))/arc[-1]
                     if stiffness else max(selected))
        feasible.append(objective)
    result, _ = _best_path(lattice, arc, 0, 3, stiffness, 15., 2., 1., forbidden, lambda: None)
    assert result == pytest.approx(max(feasible) if stiffness else min(feasible))


def sequence_from_rail():
    config = load_config(ROOT / "configs/kl4000_scene.json")
    rail = config["initial_rail_m"]
    config.update(stations_m=[rail], station_names=["试验站"])
    kin = RobotKinematics(WorkcellModel(config), nominal=False)
    tcp = kin.pose(rail, config["initial_arm_deg"])
    arc = np.arange(5)*.003
    poses = np.tile(tcp, (5, 1, 1))
    poses[:, :3, 3] += arc[:, None] * tcp[:3, 0]
    degrees = np.array([355., 357.5, 0., 2.5, 5.])
    frames = np.stack([rotate_local_z(pose, -g) for pose, g in zip(poses, degrees)])
    p = _line_planner(config, frames, arc, np.arange(11, 16),
                      validate_settings(dict(coupled_quality="stiffness", gamma_step_deg=15.)),
                      1, False, lambda model: lambda *_: None, None, None, None)
    p.indices = np.array([0, 2, 4])
    p.coarse_index = {j: i for i, j in enumerate(p.indices)}
    oracle = SequenceOracle(p, 1)
    # Deliberately force the only path to cross the angular seam. Subsequent IK,
    # optics, dense rates and stiffness quadrature use the real workcell model.
    arm = np.full((3, 3, 6), np.nan)
    quality = np.full((3, 3), np.nan)
    for h, j in enumerate(p.indices):
        q = p.solve_ik(poses[j], rail, config["initial_arm_deg"])
        arm[h, h] = q
        quality[h, h] = oracle._metrics(rail, q, tcp[:3, 2], p.feed[j-1])[1]
    oracle.lattices[0] = _Lattice(degrees[p.indices], arm, quality)
    return oracle, kin, poses, degrees


def test_physical_roll_records_follow_each_original_cad_vertex_and_quadrature():
    oracle, kin, poses, expected = sequence_from_rail()
    cut = oracle.validate(0, 0, 4)
    assert cut is not None
    assert cut["source_indices"] == list(range(11, 16))
    np.testing.assert_allclose(cut["gamma_sequence_deg"], expected)
    for j, index in enumerate(cut["vertex_sample_indices"]):
        state = cut["samples"][index]
        assert state["arm_deg"] == cut["arm_sequence_deg"][j]
        assert state["gamma_deg"] == cut["gamma_sequence_deg"][j]
        actual = kin.pose(state["rail_m"], state["arm_deg"])
        assert np.linalg.norm(actual[:3, 3] - poses[j, :3, 3]) <= .0002
        np.testing.assert_allclose(actual[:3, 2], poses[j, :3, 2], atol=.0035)
    k = []
    for row in cut["samples"]:
        q, rail = np.asarray(row["arm_deg"]), row["rail_m"]
        pose = kin.pose(rail, q)
        _, value = oracle._metrics(rail, q, pose[:3, 2], oracle.p.feed[0])
        k.append(value)
    distance = np.array([row["distance_mm"] for row in cut["samples"]])
    mean_k = np.sum(np.diff(distance) * .5 * (np.array(k[1:]) + k[:-1])) / cut["length_mm"]
    assert cut["mean_stiffness_n_mm"] == pytest.approx(mean_k)
    assert all(v["phase"] == "cut" for v in cut["samples"])


def test_dense_optical_obstruction_rejects_coarse_angle_chain():
    oracle, _, _, _ = sequence_from_rail()
    p = oracle.p
    middle = p.frames[1, :3, 3]
    p.safety = lambda *_: "光路遮挡：测试支架" if np.linalg.norm(p.model.tcp_transform[:3, 3]-middle) < .001 else None
    assert oracle.estimate(0, 0, 4) > 0.
    assert oracle.validate(0, 0, 4) is None
    assert p.rejected["光路遮挡：测试支架"]


def test_interpolated_joint_rate_excludes_a_fast_unsampled_twist():
    oracle, _, _, _ = sequence_from_rail()
    oracle.base[1] = rotate_local_z(oracle.base[1], 20.)
    assert oracle.estimate(0, 0, 4) > 0.
    assert oracle.validate(0, 0, 4) is None
    assert oracle.p.rejected["切削关节速度超过上限"]


def test_unavailable_stiffness_at_dense_sample_rejects_that_sequence(monkeypatch):
    oracle, _, _, _ = sequence_from_rail()
    def invalid(*args):
        raise _Rejected("载荷等效刚度无法计算")
    monkeypatch.setattr(oracle, "_metrics", invalid)
    assert oracle.estimate(0, 0, 4) > 0.
    assert oracle.validate(0, 0, 4) is None
    assert oracle.p.rejected["载荷等效刚度无法计算"]
