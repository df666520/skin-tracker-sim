import numpy as np
import pytest

from skin_tracker.nsga_selection import rank_crowding, survivors, tournament


def _brute_ranks(points):
    """Peel off all undominated points simultaneously, including exact ties."""
    dominates = ((points[:, None] <= points).all(axis=2)
                 & (points[:, None] < points).any(axis=2))
    rank = np.full(len(points), -1)
    level = 0
    while (rank == -1).any():
        remaining = rank == -1
        rank[remaining & ~dominates[remaining].any(axis=0)] = level
        level += 1
    return rank


def test_ranks_match_brute_force_including_duplicates_and_single_axis_ties():
    rng = np.random.default_rng(79)
    for n in (0, 1, 2, 10, 75):
        for points in (rng.normal(size=(n, 2)), rng.integers(-3, 4, (n, 2))):
            original = points.copy()
            rank, crowding = rank_crowding(points)
            np.testing.assert_array_equal(rank, _brute_ranks(points))
            np.testing.assert_array_equal(points, original)
            assert rank.dtype.kind == "i" and crowding.dtype.kind == "f"
            assert crowding.shape == (n,) and np.all(crowding >= 0)


def test_distance_is_normalized_per_front_and_objective():
    points = [[0, 10], [1, 7], [2, 5], [4, 0], [100, 1000], [102, 300], [103, 200]]
    rank, crowding = rank_crowding(points)
    np.testing.assert_array_equal(rank, [0, 0, 0, 0, 1, 1, 1])
    np.testing.assert_allclose(crowding, [np.inf, 1., 1.45, np.inf, np.inf, 2., np.inf])


def test_tiny_fronts_and_flat_fronts():
    rank, crowding = rank_crowding([[1, 2], [2, 1], [3, 3], [4, 4], [4, 4], [4, 4]])
    np.testing.assert_array_equal(rank, [0, 0, 1, 2, 2, 2])
    np.testing.assert_array_equal(crowding, [np.inf, np.inf, np.inf, 0., 0., 0.])


def test_large_objectives_keep_exact_integer_ranks_and_finite_interior_distance():
    n = 2 ** 60
    rank, _ = rank_crowding([[n, n], [n, n + 1], [n + 1, n + 1]])
    np.testing.assert_array_equal(rank, [0, 1, 2])
    for ticks in (2**56, 2**72):
        rank, _ = rank_crowding([(ticks, -1.), (ticks+1, -1.), (ticks+2, -2.)])
        np.testing.assert_array_equal(rank, [0, 1, 0])
    _, crowding = rank_crowding([[-1.e308, 1.], [0., 0.], [1.e308, -1.]])
    assert crowding[1] == pytest.approx(2.)


def test_survival_preserves_elites_then_truncates_by_distance():
    points = [[0, 10], [1, 7], [2, 5], [4, 0], [5, 11]]
    assert set(survivors(points, 3, np.random.default_rng(1))) == {0, 2, 3}
    assert set(survivors(points, 4, np.random.default_rng(1))) == {0, 1, 2, 3}


def test_ties_are_seeded_and_survivors_are_distinct():
    points = np.ones((20, 2))
    rank, distance = rank_crowding(points)

    def draw(seed):
        rng = np.random.default_rng(seed)
        return survivors(points, 7, rng), tournament(rank, distance, 50, rng)

    keep, parents = draw(912)
    assert len(set(keep)) == len(keep) == 7
    assert len(parents) == 50 and np.all((0 <= parents) & (parents < len(points)))
    for a, b, c in zip((keep, parents), draw(912), draw(913)):
        np.testing.assert_array_equal(a, b)
        assert not np.array_equal(a, c)


def test_tournament_prefers_rank_then_distance_and_allows_repeated_winners():
    rng = np.random.default_rng(42)
    assert np.all(tournament([0, 1], [0., np.inf], 20, rng) == 0)
    assert np.all(tournament([0, 0], [.4, np.inf], 20, rng) == 1)
    assert np.all(tournament([0], [np.inf], 3, rng) == 0)
    assert set(tournament([0, 0], [np.inf, np.inf], 50, rng)) == {0, 1}


@pytest.mark.parametrize("points", [[0, 1], [[1]], [[1, 2, 3]], [[0., np.inf]],
                                    [[np.nan, 1]], [[1j, 0]]])
def test_invalid_objectives(points):
    with pytest.raises(ValueError):
        rank_crowding(points)


def test_empty_and_invalid_selection_sizes():
    rng = np.random.default_rng(1)
    assert survivors(np.empty((0, 2)), 0, rng).size == 0
    assert tournament([], [], 0, rng).size == 0
    for size in (-1, 1.5, True, 2):
        with pytest.raises(ValueError):
            survivors([[1, 1]], size, rng)
    with pytest.raises(ValueError):
        tournament([], [], 1, rng)
    with pytest.raises(ValueError):
        tournament([0], [0, 1], 1, rng)
