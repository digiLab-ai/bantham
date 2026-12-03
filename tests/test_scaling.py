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
    # relative (the default): the context's own spread, times sqrt(1 + 0.5**2)
    np.testing.assert_allclose(s.scale, ctx.std(axis=1) * np.sqrt(1.25))
    # scaled context has zero mean per channel and the same spread on both
    scaled_ctx = s.values[:, :L]
    np.testing.assert_allclose(scaled_ctx.mean(axis=1), 0.0, atol=1e-12)
    np.testing.assert_allclose(scaled_ctx.std(axis=1), 1 / np.sqrt(1.25))
    # absolute: 0.5 in the series' units, the training map
    a = scale_windows(
        X,
        ["target", "future"],
        context_length=L,
        reference_scale=0.5,
        scaling="absolute",
    )
    np.testing.assert_allclose(a.scale, np.sqrt(ctx.var(axis=1) + 0.25))
    # ... which squashes the small channel towards a flat line
    assert a.values[:, :L, 1].std() < 0.05 < a.values[:, :L, 0].std()
    with pytest.raises(ValueError, match="scaling"):
        scale_windows(
            X,
            ["target", "future"],
            context_length=L,
            reference_scale=0.5,
            scaling="log",
        )


@pytest.mark.parametrize(
    "c, b", [(1e-3, 0.0), (1e-6, 0.0), (1e3, -7.0), (2.5, 1e4), (1e-3, 3.0)]
)
def test_relative_scaling_does_not_depend_on_units(rng, c, b):
    L, H = 32, 8
    X = rng.normal(size=(2, L + H, 3)) * np.array([3.0, 0.02, 40.0]) + np.array(
        [1.0, 0.5, -2.0]
    )
    X[0, 4:9, 1] = np.nan
    roles = ["target", "past", "future"]
    s = scale_windows(
        X, roles, context_length=L, reference_scale=0.5, lower=[0.0, None, None]
    )
    t = scale_windows(
        c * X + b, roles, context_length=L, reference_scale=0.5, lower=[b, None, None]
    )
    np.testing.assert_allclose(t.values, s.values, rtol=1e-9, atol=1e-9)
    np.testing.assert_array_equal(t.observed, s.observed)
    np.testing.assert_allclose(
        t.loc, c * s.loc + b, rtol=1e-9, atol=1e-9 * abs(b) + 1e-12
    )
    np.testing.assert_allclose(t.scale, c * s.scale, rtol=1e-9)
    np.testing.assert_allclose(t.floor, s.floor, rtol=1e-9, atol=1e-9)


def test_absolute_scaling_depends_on_units(rng):
    L, H = 32, 8
    X = rng.normal(size=(L + H, 1)) * 0.01 + 1.0
    small = scale_windows(
        X, ["target"], context_length=L, reference_scale=0.5, scaling="absolute"
    )
    big = scale_windows(
        1e3 * X, ["target"], context_length=L, reference_scale=0.5, scaling="absolute"
    )
    assert small.values[0, :L].std() < 0.05  # squashed: varies by far less than 0.5
    assert big.values[0, :L].std() > 0.95  # the same series in other units: unit spread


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


def test_flat_and_missing_channels():
    L, H = 8, 4
    X = np.full((L + H, 3), np.nan)
    X[:, 0] = 3.0  # flat at 3
    X[:, 2] = 0.0  # flat at zero
    s = scale_windows(
        X, ["target", "past", "target"], context_length=L, reference_scale=0.7
    )
    # relative: a flat channel is scaled by a millionth of its level, or by one at zero
    assert s.scale[0, 0] == pytest.approx(3e-6 * np.sqrt(1 + 0.49))
    assert s.loc[0, 1] == 0.0 and s.scale[0, 1] == 1.0  # nothing observed
    assert s.scale[0, 2] == 1.0
    assert np.all(s.values[0, :L] == 0.0) and np.isfinite(s.values).all()
    # absolute: the reference scale in the series' units, whatever the channel
    a = scale_windows(
        X,
        ["target", "past", "target"],
        context_length=L,
        reference_scale=0.7,
        scaling="absolute",
    )
    np.testing.assert_allclose(a.scale[0], 0.7)


@pytest.mark.parametrize("c, b", [(1.0, 0.0), (1e-4, 0.0), (250.0, -40.0)])
def test_a_known_setpoint_step_after_a_quiet_spell_is_a_step(rng, c, b):
    L, H = 64, 8
    X = np.column_stack([rng.normal(size=L + H), np.full(L + H, 50.0)])
    X[L + 2 :, 1] = 52.0  # the setpoint held at 50, stepped to 52 in the horizon
    X = c * X + b
    s = scale_windows(X, ["target", "future"], context_length=L, reference_scale=0.5)
    v = s.values[0, :, 1]
    np.testing.assert_allclose(v[: L + 2], 0.0, atol=1e-9)  # centred on the held value
    step = v[L + 2]
    assert 1.0 < step < 10.0  # a step, not the clip
    np.testing.assert_allclose(v[L + 2 :], step)
    # measured against the whole known window: 2 / (sd of the column * sqrt(1.25))
    col = np.r_[np.full(L + 2, 50.0), np.full(H - 2, 52.0)]
    assert step == pytest.approx(2.0 / (col.std() * np.sqrt(1.25)))
    # the targets and past-only channels never look at their horizon rows
    t = scale_windows(X, ["target", "past"], context_length=L, reference_scale=0.5)
    np.testing.assert_allclose(t.values[0, :, 1], 0.0, atol=1e-6)


def test_a_known_covariate_with_no_context_takes_its_horizon_level(rng):
    L, H = 32, 8
    fut = np.full(L + H, np.nan)
    fut[L:] = 15.0 + rng.normal(size=H)  # a forecast that only covers the horizon
    X = np.column_stack([rng.normal(size=L + H), fut])
    s = scale_windows(X, ["target", "future"], context_length=L, reference_scale=0.5)
    assert s.loc[0, 1] == pytest.approx(fut[L:].mean())
    assert s.scale[0, 1] == pytest.approx(fut[L:].std() * np.sqrt(1.25))
    assert np.abs(s.values[0, L:, 1]).max() < 3.0
    moved = scale_windows(
        np.column_stack([X[:, 0], 1e3 * fut - 7.0]),
        ["target", "future"],
        context_length=L,
        reference_scale=0.5,
    )
    np.testing.assert_allclose(moved.values, s.values, atol=1e-12)


def test_scaled_values_are_clipped_like_training(rng):
    L, H = 64, 8
    X = rng.normal(size=(L + H, 2))
    # A scheduled step in a known-future covariate, far outside its history. (A spike
    # inside the context cannot get this far: it inflates the context's own spread.)
    X[L:, 1] = X[:L, 1].mean() + 1e3
    s = scale_windows(X, ["target", "future"], context_length=L, reference_scale=0.5)
    assert np.abs(s.values).max() == pytest.approx(30.0)
    np.testing.assert_allclose(s.values[0, L:, 1], 30.0)
    assert np.abs(s.values[0, :L]).max() < 30.0  # the context itself is untouched
    raw = scale_windows(
        X, ["target", "future"], context_length=L, reference_scale=0.5, clip=None
    )
    assert np.abs(raw.values).max() > 100
    # the map itself is not clipped: it inverts exactly
    np.testing.assert_allclose(s.loc, raw.loc)
    np.testing.assert_allclose(s.scale, raw.scale)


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


@pytest.mark.parametrize("scaling", ["relative", "absolute"])
def test_scaling_does_not_modify_readonly_inputs(rng, scaling):
    X = rng.normal(size=(2, 40, 3))[:, ::-1]
    X[0, 3:7, 0] = np.nan
    before = X.copy()
    X.setflags(write=False)
    s = scale_windows(
        X,
        ["target", "past", "future"],
        context_length=32,
        reference_scale=0.5,
        scaling=scaling,
    )
    np.testing.assert_array_equal(X, before)
    assert not np.shares_memory(s.values, X)
    assert np.isfinite(s.values).all()


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64, np.int64])
def test_patchify_multichannel_strided_input(dtype):
    values = np.arange(2 * 8 * 3, dtype=dtype).reshape(2, 8, 3)[:, ::-1]
    observed = values % 3 != 0
    tokens = patchify(values, observed, 4)
    assert tokens.flags.c_contiguous and tokens.dtype == np.float32
    for b in range(2):
        for c in range(3):
            for j in range(2):
                sl = slice(j * 4, (j + 1) * 4)
                np.testing.assert_array_equal(tokens[b, c, j, :4], values[b, sl, c])
                np.testing.assert_array_equal(tokens[b, c, j, 4:], observed[b, sl, c])


def test_v0_scaling_is_the_training_map():
    """``"v0"``: targets take a share of their level, other channels ``rho``; no clip."""
    from bantham.scaling import V0_TARGET_ABS, V0_TARGET_REL

    rng = np.random.default_rng(3)
    X = rng.normal(size=(2, 24, 3)) * np.array([50.0, 0.01, 3.0]) + np.array(
        [1000.0, 0.0, -7.0]
    )
    X[0, 3, 0] = np.nan  # a gap in a target's context
    X[1, 20, 0] = 1.0e6  # a spike in the horizon: v0 does not clip it
    X[:, 16:, 2] = np.nan  # the past-only channel has no horizon
    out = scale_windows(
        X,
        ["target", "future", "past"],
        context_length=16,
        reference_scale=0.5,
        scaling="v0",
    )
    ctx = X[:, :16]
    loc = np.nanmean(ctx, axis=1)
    var = np.nanmean((ctx - loc[:, None]) ** 2, axis=1)
    level = np.nanmean(np.abs(ctx), axis=1)
    want = np.sqrt(var + 0.5**2)
    want[:, 0] = np.sqrt(
        var[:, 0] + (V0_TARGET_REL * level[:, 0]) ** 2 + V0_TARGET_ABS**2
    )
    np.testing.assert_allclose(out.loc, loc, rtol=1e-12)
    np.testing.assert_allclose(out.scale, want, rtol=1e-12)
    # a target's horizon is hidden, so the spike never reaches the model; the
    # known-future channel is visible over the horizon and is not clipped
    assert not out.observed[:, 16:, 0].any() and out.observed[:, 16:, 1].all()
    np.testing.assert_allclose(
        out.values[:, :, 1],
        (X[:, :, 1] - loc[:, None, 1]) / want[:, None, 1],
        rtol=1e-12,
    )
    big = X.copy()
    big[0, 18, 1] = 1.0e6
    assert (
        scale_windows(
            big,
            ["target", "future", "past"],
            context_length=16,
            reference_scale=0.5,
            scaling="v0",
        ).values.max()
        > 30.0
    )
