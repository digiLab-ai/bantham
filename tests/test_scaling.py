import numpy as np
import pytest

from bantham.scaling import scale_windows
from bantham.tokens import patchify


def test_each_channel_on_its_own_scale(rng):
    n, L, H, C = 3, 32, 8, 2
    X = rng.normal(size=(n, L + H, C)) * np.array([10.0, 0.01]) + np.array([100.0, 5.0])
    s = scale_windows(X, ["target", "future"], context_length=L, reference_scale=0.5)
    ctx = X[:, :L]
    np.testing.assert_allclose(s.loc, ctx.mean(axis=1))
    np.testing.assert_allclose(s.scale, np.sqrt(ctx.var(axis=1) + 0.25))
    # scaled context has zero mean per channel
    scaled_ctx = s.values[:, :L]
    np.testing.assert_allclose(scaled_ctx.mean(axis=1), 0.0, atol=1e-12)


def test_horizon_visibility_follows_roles(rng):
    L, H = 32, 8
    X = rng.normal(size=(L + H, 3))
    s = scale_windows(
        X, ["target", "past", "future"], context_length=L, reference_scale=1.0
    )
    assert s.observed[0, :L].all()
    assert not s.observed[0, L:, 0].any()  # target horizon hidden
    assert not s.observed[0, L:, 1].any()  # past-only horizon hidden
    assert s.observed[0, L:, 2].all()  # known-future horizon visible
    assert np.all(s.values[0, L:, :2] == 0.0)


def test_missing_values_are_gaps_not_zeros(rng):
    L, H = 32, 8
    X = rng.normal(size=(L + H, 1)) + 50.0
    X[5:10, 0] = np.nan
    s = scale_windows(X, ["target"], context_length=L, reference_scale=1.0)
    assert not s.observed[0, 5:10, 0].any()
    assert np.all(s.values[0, 5:10, 0] == 0.0)
    assert np.isfinite(s.values).all()
    # loc/scale from the observed values only
    obs = X[:L, 0][~np.isnan(X[:L, 0])]
    np.testing.assert_allclose(s.loc[0, 0], obs.mean())


def test_all_missing_channel_falls_back_to_reference_scale():
    L, H = 8, 4
    X = np.full((L + H, 2), np.nan)
    X[:, 0] = 3.0
    s = scale_windows(X, ["target", "past"], context_length=L, reference_scale=0.7)
    assert s.loc[0, 1] == 0.0
    assert s.scale[0, 1] == pytest.approx(0.7)
    assert s.scale[0, 0] == pytest.approx(0.7)  # flat channel: var 0


def test_bounds_travel_through_the_affine_map(rng):
    L, H = 32, 8
    X = rng.normal(size=(L + H, 2)) * 4 + 20
    s = scale_windows(
        X,
        ["target", "target"],
        context_length=L,
        reference_scale=1.0,
        lower=[0.0, None],
        upper=[None, 100.0],
    )
    assert s.floor.shape == (1, 2) and s.ceiling.shape == (1, 2)
    np.testing.assert_allclose(s.floor[0, 0], (0.0 - s.loc[0, 0]) / s.scale[0, 0])
    assert s.floor[0, 1] == -np.inf
    assert s.ceiling[0, 0] == np.inf
    np.testing.assert_allclose(s.ceiling[0, 1], (100.0 - s.loc[0, 1]) / s.scale[0, 1])
    # and back: a scaled quantile at the floor maps to the floor in series units
    q = np.zeros((1, 2, H, 1))
    q[0, 0] = s.floor[0, 0]
    back = s.quantiles_to_series_units(q)
    np.testing.assert_allclose(back[0, 0], 0.0, atol=1e-12)
    np.testing.assert_allclose(back[0, 1], s.loc[0, 1])


def test_inverse_maps_for_paths(rng):
    L, H, K = 16, 4, 5
    X = rng.normal(size=(2, L + H, 3))
    s = scale_windows(
        X, ["target", "past", "target"], context_length=L, reference_scale=1.0
    )
    scaled = rng.normal(size=(2, K, 2, H))
    series = s.paths_to_series_units(scaled)
    expected = scaled * s.scale[:, None, [0, 2], None] + s.loc[:, None, [0, 2], None]
    np.testing.assert_allclose(series, expected)


def test_shape_and_role_errors(rng):
    X = rng.normal(size=(40, 2))
    with pytest.raises(ValueError):
        scale_windows(X, ["target"], context_length=32, reference_scale=1.0)
    with pytest.raises(ValueError):
        scale_windows(X, ["target", "past"], context_length=64, reference_scale=1.0)
    with pytest.raises(ValueError):
        scale_windows(
            X,
            ["target", "past"],
            context_length=32,
            reference_scale=1.0,
            lower=[1.0, None],
            upper=[0.0, None],
        )


def test_patchify_values_then_flags():
    values = np.arange(2 * 8 * 1, dtype=float).reshape(2, 8, 1)
    observed = np.ones((2, 8, 1), dtype=bool)
    observed[0, 3, 0] = False
    tokens = patchify(values, observed, 4)
    assert tokens.shape == (2, 1, 2, 8)
    assert tokens.dtype == np.float32
    np.testing.assert_array_equal(tokens[0, 0, 0, :4], [0, 1, 2, 3])
    np.testing.assert_array_equal(tokens[0, 0, 0, 4:], [1, 1, 1, 0])
    np.testing.assert_array_equal(tokens[1, 0, 1, :4], [12, 13, 14, 15])
    with pytest.raises(ValueError):
        patchify(values, observed, 3)
