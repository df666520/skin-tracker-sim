"""Only checked successes may contribute TCP data to a collision snapshot."""
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import multiprocessing

import numpy as np
import pytest

from skin_tracker import paper_collision_cache as cache
from skin_tracker.paper_collision_cache import load_collisions, save_collisions


KEY = bytes(range(32))


def check():
    pass


def sample():
    states = np.arange(30, dtype=np.int32).reshape(2, 3, 5) % 4
    poses = np.full(states.shape + (4, 4), np.nan)
    for n, point in enumerate(zip(*np.where(states == 1))):
        theta = .017 * (n + 1)
        c, s = np.cos(theta), np.sin(theta)
        poses[point] = [[c, -s, 0., .123456789012345], [s, c, 0., -n],
                        [0., 0., 1., theta], [0., 0., 0., 1.]]
    return states, poses, ["碰撞：刀柄 ↔ 夹具", "挡板\nA · 0.02 mm"]


def _reopen(directory, shape):
    states, poses, reasons = load_collisions(directory, KEY, shape, check)
    return states.tobytes(), poses[states == 1].tobytes(), reasons


def test_sparse_round_trip_across_processes_with_different_chunk_sizes(tmp_path, monkeypatch):
    states, poses, reasons = sample()
    states, poses = states[:, ::-1], poses[:, ::-1]  # non-contiguous producer
    monkeypatch.setattr(cache, "_BLOCK", 7)
    assert save_collisions(tmp_path, KEY, states, poses, reasons, check)
    with ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn")) as pool:
        assert pool.submit(_reopen, tmp_path, states.shape).result() == (
            states.tobytes(), poses[states == 1].tobytes(), reasons)
    monkeypatch.setattr(cache, "_BLOCK", 5)
    actual, tcp, labels = load_collisions(tmp_path, KEY, states.shape, check)
    assert actual.dtype == np.int32 and tcp.dtype == np.float64 and labels == reasons
    np.testing.assert_array_equal(actual, states)
    np.testing.assert_array_equal(tcp[actual == 1], poses[states == 1])
    assert not tcp[actual != 1].any()
    actual[:] = 0
    tcp[:] = np.nan
    labels.clear()
    assert _reopen(tmp_path, states.shape) == (states.tobytes(), poses[states == 1].tobytes(), reasons)


def test_long_grid_and_only_passing_nodes_cost_pose_bytes(tmp_path):
    states = np.zeros((1, 1, 65537), dtype=np.int32)
    poses = np.full(states.shape + (4, 4), np.nan)
    file = tmp_path / "paper_collisions_v1.bin"
    assert save_collisions(tmp_path, KEY, states, poses, [], check)
    empty_size = file.stat().st_size
    assert empty_size == cache._HEADER.size + states.size + cache._DIGEST_SIZE
    states[0, 0, [0, 8191, 8192, 65535, 65536]] = 1
    poses[states == 1] = np.eye(4)
    assert save_collisions(tmp_path, KEY, states, poses, [], check)
    assert file.stat().st_size == empty_size + 5*12*8
    # Even a representable sub-tolerance last-row deviation must survive.
    poses[0, 0, -1, 3, 0] = 1.e-13
    poses[0, 0, 0, 3, 1] = -0.
    assert save_collisions(tmp_path, KEY, states, poses, [], check)
    stored, tcp, reasons = load_collisions(tmp_path, KEY, states.shape, check)
    np.testing.assert_array_equal(stored, states)
    assert not reasons and tcp[stored == 1].tobytes() == poses[states == 1].tobytes()


@pytest.mark.parametrize("count,width", [(254, 1), (255, 2), (65534, 2), (65535, 4)])
def test_state_encoding_never_truncates_high_reason_codes(tmp_path, count, width):
    reasons = [str(i) for i in range(count)]
    states = np.array([[[0, 2, count+1]]], dtype=np.int32)
    poses = np.full(states.shape + (4, 4), np.nan)
    assert save_collisions(tmp_path, KEY, states, poses, reasons, check)
    table = sum(cache._LENGTH.size + len(s) for s in reasons)
    size = (tmp_path / cache._FILE).stat().st_size
    assert size == cache._HEADER.size + states.size * width + table + cache._DIGEST_SIZE
    restored, tcp, labels = load_collisions(tmp_path, KEY, states.shape, check)
    np.testing.assert_array_equal(restored, states)
    assert not tcp.any() and labels == reasons


def test_stale_corrupt_truncated_oversized_and_unreadable_snapshots_are_misses(tmp_path):
    states, poses, reasons = sample()
    assert load_collisions(tmp_path, KEY, states.shape, check) is None
    assert save_collisions(tmp_path, KEY, states, poses, reasons, check)
    assert load_collisions(tmp_path, KEY[::-1], states.shape, check) is None
    for shape in [(3, 2, 5), (2, 3, 0), (1, 1, 2**65), (2, 3), (1, 2, -3)]:
        assert load_collisions(tmp_path, KEY, shape, check) is None
    path = tmp_path / cache._FILE
    original = path.read_bytes()
    assert not save_collisions(path, KEY, states, poses, reasons, check)
    assert load_collisions(path, KEY, states.shape, check) is None
    for offset in (0, 24, cache._HEADER.size + 5, len(original)//2, -1):
        data = bytearray(original)
        data[offset] ^= 1
        path.write_bytes(data)
        assert load_collisions(tmp_path, KEY, states.shape, check) is None
    fields = list(cache._HEADER.unpack_from(original))
    fields[-2] = 2**64-1
    huge_table = cache._HEADER.pack(*fields) + original[cache._HEADER.size:]
    huge_text = bytearray(original)
    cache._LENGTH.pack_into(huge_text, cache._HEADER.size, 2**32-1)
    for data in (b"", original[:-1], original + b"extra", huge_table, huge_text):
        path.write_bytes(data)
        assert load_collisions(tmp_path, KEY, states.shape, check) is None


def test_invalid_codes_reasons_or_tcp_never_replace_a_valid_snapshot(tmp_path):
    states, poses, reasons = sample()
    assert save_collisions(tmp_path, KEY, states, poses, reasons, check)
    path = tmp_path / cache._FILE
    original = path.read_bytes()
    assert not save_collisions(tmp_path, b"short", states, poses, reasons, check)
    assert not save_collisions(tmp_path, KEY, states.astype(float), poses, reasons, check)
    assert not save_collisions(tmp_path, KEY, states, poses[..., :3], reasons, check)
    assert not save_collisions(tmp_path, KEY, states, poses.astype(np.float32), reasons, check)
    for invalid in (["a", "a"], ["a", ""], ["a", None]):
        assert not save_collisions(tmp_path, KEY, states, poses, invalid, check)
    for code in (-1, 4, 257):
        wrong = states.copy()
        wrong.flat[0] = code
        assert not save_collisions(tmp_path, KEY, wrong, poses, reasons, check)
    for bad in (np.diag([-1., 1., 1., 1.]), np.diag([1., 1., 1., 2.]),
                np.diag([2., 1., 1., 1.]), np.full((4, 4), np.inf)):
        poses[0, 0, 1] = bad
        assert not save_collisions(tmp_path, KEY, states, poses, reasons, check)
    assert path.read_bytes() == original


def test_cancellation_and_competing_writers_leave_one_complete_snapshot(tmp_path):
    states, poses, reasons = sample()
    other = [tmp_path / name for name in ("paper_ik_v1.sqlite3", "paper_postures_v2.bin")]
    for path in other:
        path.write_bytes(b"unrelated")
    assert save_collisions(tmp_path, KEY, states, poses, reasons, check)

    def interrupt():
        calls.append(1)
        if len(calls) == 4:
            raise InterruptedError("cancel")

    for func, args in [(save_collisions, (states, poses, reasons[::-1])), (load_collisions, (states.shape,))]:
        calls = []
        with pytest.raises(InterruptedError, match="cancel"):
            func(tmp_path, KEY, *args, interrupt)
    assert load_collisions(tmp_path, KEY, states.shape, check)[2] == reasons
    keys = [i.to_bytes(32, "little") for i in range(4)]
    with ThreadPoolExecutor(4) as pool:
        jobs = [pool.submit(save_collisions, tmp_path, key, states, poses, [str(i), "other"], check)
                for i, key in enumerate(keys)]
    saved = [job.result() for job in jobs]
    assert any(saved)
    found = [(str(i), item[2][0]) for i, key in enumerate(keys)
             if (item := load_collisions(tmp_path, key, states.shape, check)) is not None]
    assert len(found) == 1 and found[0][0] == found[0][1]
    assert all(path.read_bytes() == b"unrelated" for path in other)
    assert set(tmp_path.iterdir()) == {*other, tmp_path / cache._FILE}
