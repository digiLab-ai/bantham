import numpy as np
import pytest

from bantham.maxent import (
    InfeasibleConstraint,
    exceedance,
    interval_coverage,
    mean_at,
    quantile_at,
    tilt,
    weighted_quantiles,
)


def cloud(rng, n=2, k=400, t=1, h=3):
    return rng.normal(size=(n, k, t, h))


def test_mean_constraint_is_met_with_minimal_kl(rng):
    p = cloud(rng)
    res = tilt(p, [mean_at(0, 0, 0.5)])
    assert res.converged.all()
    np.testing.assert_allclose(res.achieved[:, 0], 0.5, atol=1e-7)
    np.testing.assert_allclose(res.weights.sum(axis=1), 1.0)
    # Exponential tilting of a Gaussian cloud toward mean 0.5: KL about mu^2/2.
    assert np.all(res.kl > 0.05) and np.all(res.kl < 0.3)
    assert np.all(res.ess < p.shape[1]) and np.all(res.ess > p.shape[1] / 3)


def test_exceedance_and_quantile_constraints(rng):
    p = cloud(rng, k=1000)
    res = tilt(p, [exceedance(0, 1, 1.0, 0.3), quantile_at(0, 2, 0.1, -2.0)])
    assert res.converged.all()
    frac_above = (res.weights * (p[:, :, 0, 1] > 1.0)).sum(axis=1)
    np.testing.assert_allclose(frac_above, 0.3, atol=1e-7)
    frac_below = (res.weights * (p[:, :, 0, 2] <= -2.0)).sum(axis=1)
    np.testing.assert_allclose(frac_below, 0.1, atol=1e-7)


def test_interval_coverage_constraint(rng):
    p = cloud(rng, k=600)
    res = tilt(p, [interval_coverage(0, 0, -1.0, 1.0, 0.9)])
    inside = (res.weights * ((p[:, :, 0, 0] >= -1) & (p[:, :, 0, 0] <= 1))).sum(axis=1)
    np.testing.assert_allclose(inside, 0.9, atol=1e-7)


def test_no_constraint_change_leaves_weights_uniform(rng):
    p = cloud(rng, k=50)
    target = p[:, :, 0, 0].mean(axis=1)
    # one window at a time, each pinned at its own current mean
    for i in range(p.shape[0]):
        res = tilt(p[i], [mean_at(0, 0, float(target[i]))])
        np.testing.assert_allclose(res.weights, 1.0 / 50, atol=1e-9)
        assert res.kl[0] == pytest.approx(0.0, abs=1e-12)


def test_base_weights_are_respected(rng):
    p = cloud(rng, n=1, k=100)
    w0 = rng.uniform(size=(1, 100))
    w0 /= w0.sum()
    res = tilt(p, [mean_at(0, 0, 0.2)], weights=w0)
    np.testing.assert_allclose(
        (res.weights * p[:, :, 0, 0]).sum(axis=1), 0.2, atol=1e-7
    )
    # the tilt is exp-linear in the feature on top of the base weights
    x = p[0, :, 0, 0]
    ratio = np.log(res.weights[0] / w0[0])
    slope, intercept = np.polyfit(x, ratio, 1)
    np.testing.assert_allclose(ratio, slope * x + intercept, atol=1e-6)
    assert slope == pytest.approx(res.multipliers[0, 0])


def test_infeasible_targets_are_reported(rng):
    p = cloud(rng, n=1, k=100)
    with pytest.raises(InfeasibleConstraint):
        tilt(p, [mean_at(0, 0, 50.0)])
    with pytest.raises(InfeasibleConstraint):
        tilt(p, [exceedance(0, 0, 100.0, 0.1)])  # no path exceeds 100
    res = tilt(p, [mean_at(0, 0, 50.0)], strict=False)
    assert not res.converged.all()


def test_probability_constraints_validate():
    with pytest.raises(ValueError):
        exceedance(0, 0, 1.0, 1.0)
    with pytest.raises(ValueError):
        interval_coverage(0, 0, 1.0, 0.0, 0.5)


def test_weighted_quantiles_match_numpy_for_uniform_weights(rng):
    p = cloud(rng, n=2, k=201, t=2, h=3)
    levels = [0.1, 0.5, 0.9]
    ours = weighted_quantiles(p, None, levels)
    assert ours.shape == (2, 2, 3, 3)
    # uniform weights: the midpoint scheme is Hyndman & Fan's type 5 ("hazen")
    theirs = np.moveaxis(np.quantile(p, levels, axis=1, method="hazen"), 0, -1)
    np.testing.assert_allclose(ours, theirs, atol=1e-12)
    # exact at the median of an odd-sized uniform cloud
    np.testing.assert_allclose(ours[..., 1], np.median(p, axis=1), atol=1e-12)
    # and close to the default linear scheme
    linear = np.moveaxis(np.quantile(p, levels, axis=1), 0, -1)
    np.testing.assert_allclose(ours, linear, atol=0.05)


def test_weighted_quantiles_skip_zero_weight_samples():
    p = np.array([0.0, 10.0, 1.0]).reshape(1, 3, 1, 1)  # 10.0 carries no weight
    w = np.array([[0.5, 0.0, 0.5]])
    assert weighted_quantiles(p, w, [0.5])[0, 0, 0, 0] == pytest.approx(0.5)
    assert weighted_quantiles(p, w, [0.999])[0, 0, 0, 0] == pytest.approx(1.0)
    assert weighted_quantiles(p, w, [0.001])[0, 0, 0, 0] == pytest.approx(0.0)


@pytest.mark.parametrize("k", [1, 2, 13, 128])
def test_uniform_quantiles_accept_explicit_weights_and_strided_paths(rng, k):
    p = cloud(rng, n=2, k=k, t=2, h=6)[..., ::2]
    before = p.copy()
    levels = [0.999, 0.5, 0.001, 0.3]
    expected = np.moveaxis(np.quantile(p, levels, axis=1, method="hazen"), 0, -1)
    # Normalise independently per window; the supplied row sums can differ.
    weights = np.broadcast_to([[2.0], [7.0]], (2, k)).copy()
    for w in (None, weights):
        np.testing.assert_allclose(
            weighted_quantiles(p, w, levels), expected, atol=1e-12
        )
    np.testing.assert_array_equal(p, before)


def test_uniform_quantiles_preserve_nonfinite_path_convention():
    p = np.array([0.0, 1.0, 2.0, np.nan]).reshape(1, 4, 1, 1)
    q = weighted_quantiles(p, None, [0.1, 0.5, 0.99])
    np.testing.assert_allclose(q, [[[[0.0, 1.5, np.nan]]]])


def test_weighted_quantiles_follow_the_weights():
    p = np.array([0.0, 1.0, 2.0, 3.0]).reshape(1, 4, 1, 1)
    w = np.array([[0.0, 0.0, 0.5, 0.5]])
    q = weighted_quantiles(p, w, [0.5])
    assert q[0, 0, 0, 0] == pytest.approx(2.5)
    assert weighted_quantiles(p, w, [0.01])[0, 0, 0, 0] == pytest.approx(2.0)
    assert weighted_quantiles(p, w, [0.99])[0, 0, 0, 0] == pytest.approx(3.0)


def test_tilt_converges_tightly_on_indicator_features():
    # A regression: near the solution the dual's decrease drops below float
    # resolution and a naive line search stalls just above the tolerance.
    rng = np.random.default_rng(11)
    p = rng.normal(size=(1, 256, 2, 48))
    threshold = float(np.quantile(p[0, :, 1, -1], 0.9))
    res = tilt(p, [exceedance(1, 47, threshold, 0.25)], tol=1e-10)
    assert res.converged.all()
    assert res.residual.max() <= 1e-10
