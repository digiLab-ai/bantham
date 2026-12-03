import numpy as np
import pytest

from bantham.constraints import (
    Bounds,
    RateLimit,
    project_paths,
    project_quantiles,
    rate_limit_paths,
    violation_rate,
)


def test_bounds_defaults_and_validation():
    b = Bounds(lower=[0.0, None], upper=[None, 10.0])
    assert b.n_targets == 2
    lo, hi = b.arrays()
    assert lo[0] == 0.0 and lo[1] == -np.inf
    assert hi[0] == np.inf and hi[1] == 10.0
    assert Bounds(n_targets=3).lower == (-np.inf,) * 3
    # arrays (as a Forecast carries them) are fine, NaN means no bound
    arr = Bounds(np.array([0.0, -np.inf]), np.array([np.nan, 10.0]))
    assert arr.lower == (0.0, -np.inf) and arr.upper == (np.inf, 10.0)
    with pytest.raises(ValueError):
        Bounds(lower=[1.0], upper=[1.0])
    with pytest.raises(ValueError):
        Bounds(lower=[0.0, 0.0], upper=[1.0])
    with pytest.raises(ValueError):
        RateLimit([0.0])


def test_project_quantiles_keeps_order(rng):
    q = np.sort(rng.normal(size=(2, 2, 5, 7)), axis=-1)
    out = project_quantiles(q, np.array([-0.5, -np.inf]), np.array([0.5, 0.2]))
    assert out.shape == q.shape
    assert np.all(np.diff(out, axis=-1) >= 0)
    assert out[:, 0].min() >= -0.5 and out[:, 0].max() <= 0.5
    assert out[:, 1].max() <= 0.2
    assert np.array_equal(out[:, 1].min(), q[:, 1].min())


def test_project_quantiles_per_window_bounds(rng):
    q = rng.normal(size=(2, 1, 3, 3))
    lower = np.array([[0.0], [1.0]])
    out = project_quantiles(q, lower, np.array([[np.inf], [np.inf]]))
    assert out[0].min() >= 0.0 and out[1].min() >= 1.0


def test_project_paths(rng):
    p = rng.normal(size=(2, 10, 3, 4))
    out = project_paths(p, np.array([0.0, -1.0, -np.inf]), np.array([np.inf, 1.0, 0.0]))
    assert out[:, :, 0].min() >= 0.0
    assert out[:, :, 1].min() >= -1.0 and out[:, :, 1].max() <= 1.0
    assert out[:, :, 2].max() <= 0.0
    assert out is not p and p.min() < 0.0  # input untouched


def test_rate_limit_is_sequential_and_anchored():
    p = np.array([[[[0.0, 5.0, 5.0, 5.0]]]])  # (1,1,1,4): a jump then flat
    out = rate_limit_paths(p, np.array([1.0]))
    np.testing.assert_allclose(out[0, 0, 0], [0.0, 1.0, 2.0, 3.0])
    anchored = rate_limit_paths(p, np.array([1.0]), start=np.array([[10.0]]))
    np.testing.assert_allclose(anchored[0, 0, 0], [9.0, 8.0, 7.0, 6.0])
    untouched = rate_limit_paths(p, np.array([np.inf]))
    np.testing.assert_array_equal(untouched, p)


def test_violation_rate():
    q = np.array([[[[-1.0, 0.0, 1.0, 2.0]]]])  # (1,1,1,4)
    rate = violation_rate(q, np.array([0.0]), np.array([1.0]), target_axis=1)
    assert rate == pytest.approx([0.5])
    paths = np.zeros((1, 4, 2, 3))
    paths[0, :2, 1] = 9.0
    rate = violation_rate(
        paths, np.array([-1.0, -1.0]), np.array([1.0, 1.0]), target_axis=2
    )
    np.testing.assert_allclose(rate, [0.0, 0.5])
