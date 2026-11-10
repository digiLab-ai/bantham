import numpy as np
import pytest

from bantham.scoring import coverage, crps, interval_width, pinball


def brute_force_crps(x, y, w=None):
    k = len(x)
    w = np.full(k, 1.0 / k) if w is None else w
    term1 = np.sum(w * np.abs(x - y))
    pair = np.abs(x[:, None] - x[None, :])
    term2 = np.sum(w[:, None] * w[None, :] * pair)
    return term1 - 0.5 * term2


def test_crps_fair_matches_pairwise_formula(rng):
    k = 30
    paths = rng.normal(size=(1, k, 1, 1))
    y = np.array([[[0.3]]])
    ours = crps(paths, y)[0, 0, 0]
    x = paths[0, :, 0, 0]
    biased = brute_force_crps(x, 0.3)
    fair = np.mean(np.abs(x - 0.3)) - np.sum(np.abs(x[:, None] - x[None, :])) / (
        2 * k * (k - 1)
    )
    assert ours == pytest.approx(fair)
    assert ours != pytest.approx(biased)


def test_crps_weighted_matches_pairwise_formula(rng):
    k = 25
    paths = rng.normal(size=(2, k, 1, 2))
    y = rng.normal(size=(2, 1, 2))
    w = rng.uniform(size=(2, k))
    w /= w.sum(axis=1, keepdims=True)
    ours = crps(paths, y, weights=w)
    for i in range(2):
        for h in range(2):
            expected = brute_force_crps(paths[i, :, 0, h], y[i, 0, h], w[i])
            assert ours[i, 0, h] == pytest.approx(expected)


def test_crps_is_zero_for_a_point_mass_on_the_truth():
    paths = np.full((1, 8, 1, 1), 2.0)
    assert crps(paths, np.array([[[2.0]]]))[0, 0, 0] == pytest.approx(0.0)
    assert crps(paths, np.array([[[3.0]]]))[0, 0, 0] == pytest.approx(1.0)


def test_pinball_and_intervals():
    q = np.array([[[[0.0, 1.0, 2.0]]]])  # levels 0.1, 0.5, 0.9
    levels = [0.1, 0.5, 0.9]
    y = np.array([[[1.0]]])
    # losses: 0.1*1, 0, 0.1*1 -> mean 0.2/3
    assert pinball(q, levels, y)[0, 0, 0] == pytest.approx(0.2 / 3)
    lo, hi = q[..., 0], q[..., 2]
    assert coverage(lo, hi, y)[0, 0, 0] == 1.0
    assert coverage(lo, hi, np.array([[[5.0]]]))[0, 0, 0] == 0.0
    assert np.isnan(coverage(lo, hi, np.array([[[np.nan]]]))[0, 0, 0])
    assert interval_width(lo, hi)[0, 0, 0] == 2.0
    with pytest.raises(ValueError):
        pinball(q, [0.5], y)


def test_skill_is_one_minus_geometric_mean_ratio():
    from bantham import skill

    assert skill([1.0, 1.0], [1.0, 1.0]) == 0.0
    np.testing.assert_allclose(skill([0.5, 0.5], [1.0, 1.0]), 50.0)
    # geometric, not arithmetic: halving on one set and doubling on another cancel
    np.testing.assert_allclose(skill([0.5, 2.0], [1.0, 1.0]), 0.0)
    assert skill([2.0], [1.0]) < 0.0
    # a zero reference drops out instead of poisoning the mean
    np.testing.assert_allclose(skill([0.5, 1.0], [1.0, 0.0]), 50.0)
    with pytest.raises(ValueError):
        skill([1.0, 2.0], [1.0])
    with pytest.raises(ValueError):
        skill([0.0], [0.0])
