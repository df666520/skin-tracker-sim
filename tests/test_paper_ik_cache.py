"""Restart, invalidation and error handling for IK and unfiltered posture caches."""
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import copy
import multiprocessing
import sqlite3
from threading import Event

import numpy as np
import pytest

from skin_tracker import paper_ik_cache as cache_module
from skin_tracker.model import WorkcellModel
from skin_tracker.multistation_engine import _Planner, _Rejected, plan_multistation
from skin_tracker.multistation_geometry import _FrozenGeometry
from skin_tracker.paper_ik_cache import PaperIKCache, load_postures, posture_key, save_postures
from skin_tracker.paper_samples import CheckedNodes, Samples
from skin_tracker.trajectory import RobotKinematics
from tests.test_multistation_engine import small_contour


@pytest.fixture(scope="module")
def inputs(small_contour):
    cfg, frames = small_contour
    return (RobotKinematics(WorkcellModel(cfg), nominal=False),
            cfg["initial_rail_m"], np.array(cfg["initial_arm_deg"]), frames)


def _planner(kin):
    p = _Planner.__new__(_Planner)
    p.kin, p.cancel_event, p.ik_calls = copy.deepcopy(kin), Event(), 0
    return p


def _profile_planner(inputs):
    kin, rail, seed, frames = inputs
    p = _planner(kin)
    p.config = {"stations_m": [rail, rail+.01]}
    p.seed, p.frames = seed.copy(), frames.copy()
    p.stiffness = np.full(6, 5.e6)
    p.force = np.array([30., -15., 100.])
    p.settings = dict(gamma_step_deg=120.)
    return p


def _profile(p):
    # Deliberately different axis lengths expose transposes that preserve file size.
    grid = np.zeros((2, 3, 4, 12))
    grid[0, 1, 0] = [1, *p.seed, 12., 0., 640., 0., 0.]
    grid[1, 0, 3] = [2, *(p.seed+1.), np.inf, .55, np.inf, 2000., 0.]
    grid[1, 2, 2] = [2, *p.seed, 3.123456789, .23, 720., 860.987654321, .00123456789]
    grid[0, 2, 1] = [3, *(p.seed-1.), 10., .33, 850., 0., 0.]
    return grid


def _reopen_profile(directory, inputs):
    p = _profile_planner(inputs)
    grid, force = load_postures(directory, posture_key(p), _profile(p).shape, p.check_cancel)
    return grid.tobytes(), force.tobytes()


def test_posture_restart_preserves_station_angle_point_identity_force_and_precision(tmp_path, inputs):
    p = _profile_planner(inputs)
    key, grid = posture_key(p), _profile(p)
    assert load_postures(tmp_path, key, grid.shape, p.check_cancel) is None
    assert save_postures(tmp_path, key, grid, p.force, p.check_cancel)
    with ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn")) as pool:
        assert pool.submit(_reopen_profile, tmp_path, inputs).result() == (grid.tobytes(), p.force.tobytes())
    restored = load_postures(tmp_path, key, grid.shape, p.check_cancel)
    for actual, expected in zip(restored, (grid, p.force), strict=True):
        assert actual.flags.c_contiguous and not actual.flags.writeable and actual.dtype == np.float64
        np.testing.assert_array_equal(actual, expected)
    assert grid.flags.writeable and p.force.flags.writeable
    # A new load can use the angles and metrics but must see the force attached to the old error.
    applied = p.force.copy()
    p.force *= 2.
    _, stored_force = load_postures(tmp_path, posture_key(p), grid.shape, p.check_cancel)
    np.testing.assert_array_equal(stored_force, applied)


def test_posture_key_tracks_metric_inputs_and_implementation_only(inputs, monkeypatch):
    p = _profile_planner(inputs)
    key = posture_key(p)
    ik_key = cache_module._model_key(p.kin, 0.).digest()
    p.settings.update(feed_mm_s=50., min_position_isotropy=.35, min_stiffness_n_mm=350.)
    p.force += 1.
    assert posture_key(p) == key
    for values in (p.config["stations_m"], p.seed, p.frames[1, 0], p.stiffness):
        before = values[0]
        values[0] += .01
        assert posture_key(p) != key
        values[0] = before
    p.settings["gamma_step_deg"] = 45.
    assert posture_key(p) != key
    p.settings["gamma_step_deg"] = 120.
    monkeypatch.setattr(cache_module, "_posture_id", lambda: b"changed rank check")
    assert posture_key(p) != key
    assert cache_module._model_key(p.kin, 0.).digest() == ik_key


def test_posture_snapshot_alone_never_restores_collision_results(tmp_path, inputs):
    p = _profile_planner(inputs)
    key, grid = posture_key(p), _profile(p)
    checked, _ = CheckedNodes.load(tmp_path, bytes(32), grid.shape[:3], p.check_cancel)
    samples, memory = Samples(grid, p.force, checked), {}
    assert samples.publish(tmp_path, memory, key, p.check_cancel, write=True)
    assert memory[key].checked is checked
    memory.clear()
    loaded, source = Samples.load(tmp_path, memory, key, grid.shape, p.check_cancel)
    assert source == "disk" and loaded.checked is None
    np.testing.assert_array_equal(loaded.grid, grid)


def test_posture_version_includes_force_and_stiffness_calculations(monkeypatch):
    original = cache_module.getsource
    version = cache_module._posture_id.__wrapped__
    reference = version()
    for changed in ("_measure", "directional_stiffness", "contour_error_mm", "load_deflection_mm"):
        def source(obj):
            return original(obj) + ("# modified" if obj.__name__ == changed else "")
        monkeypatch.setattr(cache_module, "getsource", source)
        assert version() != reference


def test_posture_snapshot_corruption_and_bad_writes_are_cache_misses(tmp_path, inputs):
    p = _profile_planner(inputs)
    key, grid = posture_key(p), _profile(p)
    assert save_postures(tmp_path, key, grid, p.force, p.check_cancel)
    path = tmp_path / "paper_postures_v2.bin"
    original = path.read_bytes()
    for shape in [(2, 4, 3, 12), (2, 3, 4, 11), (2, 3, 10**10, 12), (2, 3, -4, 12)]:
        assert load_postures(tmp_path, key, shape, p.check_cancel) is None
    assert not save_postures(tmp_path, key, grid[..., :-1], p.force, p.check_cancel)
    assert not save_postures(tmp_path, key, grid.astype(np.float32), p.force, p.check_cancel)
    assert not save_postures(tmp_path, key, grid, p.force[:2], p.check_cancel)
    assert not save_postures(tmp_path, key, grid, np.full(3, np.nan), p.check_cancel)
    assert not save_postures(path, key, grid, p.force, p.check_cancel)
    for position, value in [((0, 0, 0, 1), 1.), ((1, 2, 2, 0), 1.5), ((1, 2, 2, 5), np.inf),
                            ((1, 2, 2, 8), np.nan), ((1, 2, 2, 10), 0.), ((0, 2, 1, 11), .1)]:
        invalid = grid.copy()
        invalid[position] = value
        assert not save_postures(tmp_path, key, invalid, p.force, p.check_cancel)
    assert path.read_bytes() == original
    for offset in (0, cache_module._HEADER.size - 2, len(original) // 2, -1):
        corrupt = bytearray(original)
        corrupt[offset] ^= 1
        path.write_bytes(corrupt)
        assert load_postures(tmp_path, key, grid.shape, p.check_cancel) is None
    for data in (original[:-1], original+b"junk", b""):
        path.write_bytes(data)
        assert load_postures(tmp_path, key, grid.shape, p.check_cancel) is None
    assert save_postures(tmp_path, key, grid, p.force, p.check_cancel)
    np.testing.assert_array_equal(load_postures(tmp_path, key, grid.shape, p.check_cancel)[0], grid)


def test_posture_cancellation_and_competing_writers_leave_one_complete_v2_file(tmp_path, inputs, monkeypatch):
    p = _profile_planner(inputs)
    key, grid = posture_key(p), _profile(p)
    monkeypatch.setattr(cache_module, "_BLOCK_ROWS", 3)
    others = [tmp_path / name for name in ("paper_postures_v1.bin", "paper_ik_v1.sqlite3", "user.txt")]
    for other in others:
        other.write_bytes(b"preserve")
    assert load_postures(tmp_path, key, grid.shape, p.check_cancel) is None
    assert save_postures(tmp_path, key, grid, p.force, p.check_cancel)

    def interrupt():
        calls.append(1)
        if len(calls) == 3:
            raise InterruptedError("cancel")

    for function, args in ((save_postures, (grid, p.force+1)), (load_postures, (grid.shape,))):
        calls = []
        with pytest.raises(InterruptedError, match="cancel"):
            function(tmp_path, key, *args, interrupt)
    np.testing.assert_array_equal(load_postures(tmp_path, key, grid.shape, p.check_cancel)[1], p.force)
    keys = [i.to_bytes(16, "little") for i in range(1, 5)]
    with ThreadPoolExecutor(4) as pool:
        jobs = [pool.submit(save_postures, tmp_path, k, grid, p.force+i, p.check_cancel)
                for i, k in enumerate(keys)]
    assert any(job.result() for job in jobs)
    matches = [(i, result) for i, k in enumerate(keys)
               if (result := load_postures(tmp_path, k, grid.shape, p.check_cancel)) is not None]
    assert len(matches) == 1
    winner, (actual, force) = matches[0]
    np.testing.assert_array_equal(actual, grid)
    np.testing.assert_array_equal(force, p.force+winner)
    assert load_postures(tmp_path, key, grid.shape, p.check_cancel) is None
    assert all(other.read_bytes() == b"preserve" for other in others)
    assert set(tmp_path.iterdir()) == {*others, tmp_path / "paper_postures_v2.bin"}


def test_exact_success_and_failure_replay_across_grid_and_history_indices(tmp_path, inputs):
    kin, rail, seed, frames = inputs
    far = frames[0].copy()
    far[2, 3] += 100.
    answers = []
    for column in (1, 3):
        p = _planner(kin)
        cache = PaperIKCache(tmp_path, p, rail, {column: 0.})
        arm = cache.solve(0, column, frames[0], seed)
        with pytest.raises(_Rejected, match="^IK 未达容差$"):
            cache.solve(1, column, far, arm)
        # Last *successful* solution remains the warm start after an IK failure.
        answers.append(cache.solve(column+1, column, frames[1], arm))
        cache.flush()
        assert cache.errors == 0
        counts = p.ik_calls, cache.saved, cache.hits
        assert counts == ((3, 3, 0) if column == 1 else (0, 0, 3))
    np.testing.assert_array_equal(*answers)


def test_key_tracks_seed_target_angle_rail_chain_limits_and_tcp(tmp_path, inputs):
    kin, rail, seed, frames = inputs

    def run(p, gamma=0., r=rail, target=frames[0], q=seed):
        cache = PaperIKCache(tmp_path, p, r, {0: gamma})
        cache.solve(0, 0, target, q)
        cache.flush()
        assert not cache.errors
        return cache.hits

    assert run(_planner(kin)) == 0
    assert run(_planner(kin)) == 1
    assert run(_planner(kin), q=seed+.001) == 0
    assert run(_planner(kin), target=frames[1]) == 0
    assert run(_planner(kin), r=rail+.0001) == 0
    assert run(_planner(kin), gamma=5.) == 0
    p = _planner(kin)
    p.kin._tip[0, 3] += .0001
    assert run(p) == 0
    p = _planner(kin)
    p.kin._chain[0][0][1, 3] += .0001
    assert run(p) == 0
    p = _planner(kin)
    p.kin.lower_rad[0] -= .0001
    assert run(p) == 0


def test_partial_batch_is_visible_and_cancellation_is_never_cached(tmp_path, inputs, monkeypatch):
    kin, rail, seed, frames = inputs
    monkeypatch.setattr(cache_module, "_BATCH", 2)
    monkeypatch.setattr(cache_module, "_SECONDS", float("inf"))
    p = _planner(kin)
    first = PaperIKCache(tmp_path, p, rail, {0: 0.})
    for i in range(3):
        first.solve(i, 0, frames[i], seed)
    assert first.saved == 2
    reader = PaperIKCache(tmp_path, _planner(kin), rail, {0: 0.})
    reader.solve(1, 0, frames[1], seed)
    assert reader.hits == 1
    reader.flush()
    p.cancel_event.set()
    for i in (0, 3):
        with pytest.raises(RuntimeError, match="取消"):
            first.solve(i, 0, frames[i], seed)
    first.flush()
    assert first.saved == 3
    second = PaperIKCache(tmp_path, _planner(kin), rail, {0: 0.})
    for i, frame in enumerate(frames):
        second.solve(i, 0, frame, seed)
    second.flush()
    assert (second.hits, second.saved, second.errors) == (3, 1, 0)


def test_damage_is_repaired_and_disk_errors_only_bypass_cache(tmp_path, inputs):
    kin, rail, seed, frames = inputs
    p = _planner(kin)

    def run(path=tmp_path, *, read_only=False):
        cache = PaperIKCache(path, p, rail, {0: 0.})
        if read_only:
            cache._db.execute("PRAGMA query_only=ON")
        cache.solve(0, 0, frames[0], seed)
        cache.flush()
        return cache.saved, cache.hits, cache.errors

    assert run() == (1, 0, 0)
    db = next(tmp_path.glob("*.sqlite3"))
    con = sqlite3.connect(db)
    with con:
        con.execute("UPDATE ik SET answer=zeroblob(64)")
    con.close()
    assert run() == (1, 0, 1)
    assert run() == (0, 1, 0)
    assert run(db) == (0, 0, 1)  # not a directory
    assert run(tmp_path / "readonly", read_only=True) == (0, 0, 1)
    assert p.ik_calls == 4


def test_spawn_precompute_refine_grid_and_recheck_without_repeating_ik(tmp_path, small_contour):
    cfg, frames = small_contour

    def run(step, prepare=False, workers=1, directory=tmp_path, scene=cfg, safety=None, **settings):
        return plan_multistation(scene, frames, closed=False, safety_factory=safety or _FrozenGeometry((), (), {}, {}),
                                 settings=dict(solver_mode="mdg_paper", gamma_step_deg=step,
                                               mdg_workers=workers, **settings),
                                 preparation="ik" if prepare else None, ik_cache_dir=directory)

    coarse = run(180., prepare=True, workers=2)["context"]
    assert coarse["workers"] == 2 and coarse["safety_samples"] == 0
    assert coarse["ik_cache"]["saved"] == coarse["total"] == 16
    fine = run(90., prepare=True)["context"]
    assert fine["ik_hits"] == fine["ik_calls"] == 16
    warm, cold = run(90.), run(90., directory=None)
    assert warm["diagnostics"]["ik_calls"] == 0
    assert warm["diagnostics"]["mdg"]["ik_cache"]["hits"] == 32
    assert warm["diagnostics"]["safety_samples"] == cold["diagnostics"]["safety_samples"] > 0
    assert warm["pareto_plans"] == cold["pareto_plans"]
    assert warm["witness_pool"] == cold["witness_pool"]
    doubled = run(90., force_n=[2*x for x in warm["settings"]["force_n"]])
    assert doubled["diagnostics"]["mdg"]["ik_cache"]["posture_source"] == "disk"
    assert doubled["diagnostics"]["ik_calls"] == 0
    assert doubled["diagnostics"]["safety_samples"] == 0
    assert doubled["diagnostics"]["mdg"]["ik_cache"]["reused_safety_samples"] == cold["diagnostics"]["safety_samples"]
    assert doubled["segments"][0]["error_mm"] == pytest.approx(2 * warm["segments"][0]["error_mm"])
    strict = run(90., min_position_isotropy=1.)
    assert not strict["success"] and strict["diagnostics"]["ik_calls"] == 0

    checks = []

    def blocked(*args):
        checks.append(args[-1])
        return "碰撞：新增夹具"

    rejected = run(90., safety=lambda _: blocked)
    assert not rejected["success"] and rejected["diagnostics"]["ik_calls"] == 0
    assert len(checks) == rejected["diagnostics"]["failures"]["碰撞：新增夹具"] > 0
    # Changing one rail coordinate invalidates just that station, even when
    # both names and indices change.
    a = cfg["stations_m"][0]
    moved = dict(cfg, stations_m=[a-.001, a], station_names=["A", "B"])
    partial = run(90., prepare=True, scene=moved)["context"]
    assert partial["ik_hits"] == partial["ik_calls"] == 16
