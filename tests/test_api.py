"""The Timestral-shaped entry point, the rollout and the Chronos-2 calls."""

import numpy as np
import pytest

from bantham import Forecaster, Window
from bantham.events import above


@pytest.fixture
def model(graph_path):
    return Forecaster.from_pretrained(graph_path)


@pytest.fixture
def series(model):
    t = np.arange(model.max_context + 40)
    y = np.stack(
        [10 + np.sin(2 * np.pi * t / 24), 5 + 0.5 * np.cos(2 * np.pi * t / 24)]
    )
    return np.stack([y, y + 1.0])  # (B=2, V=2, T)


def test_shapes_timestral_style(model, series):
    H = model.native_horizon
    fc = model.forecast(series, H, num_paths=16, seed=0)
    assert fc.quantiles.shape == (2, 2, H, len(model.quantile_levels))
    assert fc.paths.shape == (2, 16, 2, H) and fc.samples.shape == (2, 2, H, 16)
    assert fc.weights.shape == (2, 16) and fc.median.shape == (2, 2, H)
    assert fc.mean.shape == (2, 2, H)
    assert np.all(np.diff(fc.quantiles, axis=-1) >= -1e-9)
    # the last max_context steps are what the model sees: persistence from the last value
    np.testing.assert_allclose(fc.median[..., 0], series[..., -1], rtol=1e-5)
    assert fc.lower.shape == (2, 2) and np.isinf(fc.lower).all()
    assert model.supports_covariates and model.supports_known_covariates
    assert model.patch_size == model.spec.patch


def test_input_ranks_and_mask(model):
    L = model.max_context
    assert model.forecast(np.arange(100.0), 4).paths.shape[2:] == (1, 4)
    assert model.forecast(np.ones((3, 100)), 4).quantiles.shape[:2] == (3, 1)
    short = model.forecast(
        np.arange(float(L // 2)), 4
    )  # shorter than the context: padded
    np.testing.assert_allclose(short.median[0, 0, 0], L // 2 - 1, rtol=1e-5)
    y = np.arange(float(L))
    mask = np.ones(L, bool)
    mask[-1] = False
    masked = model.forecast(y, 4, observation_mask=mask)
    np.testing.assert_allclose(masked.median[0, 0, 0], L - 2, rtol=1e-5)
    with pytest.raises(ValueError):
        model.forecast(y, 4, observation_mask=mask[:-1])
    with pytest.raises(ValueError):
        model.forecast(y, 0)
    with pytest.raises(ValueError):
        model.forecast(np.zeros((2, 2, 2, 2)), 4)


def test_covariates(model, series):
    H = model.native_horizon
    T = series.shape[-1]
    k = np.ones((2, 1, T + H))
    p = np.ones((2, 1, T))
    fc = model.forecast(series, H, past_covariates=p, known_covariates=k, num_paths=4)
    assert fc.quantiles.shape[1] == 2 and fc.horizon == H
    # a single series takes (C, T) covariates
    fc1 = model.forecast(
        series[:1], H, past_covariates=p[0], known_covariates=k[0], num_paths=4
    )
    assert fc1.quantiles.shape[:2] == (1, 2)
    with pytest.raises(ValueError):
        model.forecast(series, H, known_covariates=np.ones((2, 1, T)))
    with pytest.raises(ValueError):
        model.forecast(series, H, past_covariates=np.ones((2, 1, T - 1)))
    with pytest.raises(ValueError):
        model.forecast(series, H, past_covariates=np.ones((3, 1, T)))


def test_long_horizon_rolls_out(model, series):
    Hn = model.native_horizon
    H = 2 * Hn + 3
    fc = model.forecast(series[:1], H, num_paths=8, seed=0)
    assert fc.paths.shape == (1, 8, 2, H) and np.isfinite(fc.paths).all()
    assert fc.quantiles.shape == (1, 2, H, len(fc.levels))
    assert np.all(np.diff(fc.quantiles, axis=-1) >= -1e-9)
    # the stand-in is a random walk: each path continues from its own last value, so
    # the spread keeps growing past the native horizon instead of resetting
    spread = fc.paths[0, :, 0].std(axis=0)
    assert spread[Hn] > 0.5 * spread[Hn - 1] and spread[-1] > spread[Hn - 1]
    # beyond the native horizon the median follows the path cloud
    np.testing.assert_allclose(
        fc.median[0, :, Hn:], fc.path_quantiles([0.5])[0, :, Hn:, 0]
    )
    with pytest.raises(NotImplementedError):
        model.forecast(series[:1], H, num_paths=0)
    with pytest.raises(NotImplementedError):
        model.forecast_window(
            np.zeros((model.max_context, 1)), ["target"], horizon=Hn + 1
        )


def test_rollout_keeps_bounds_and_known_covariates(model, series):
    Hn = model.native_horizon
    H = Hn + 5
    T = series.shape[-1]
    k = np.ones((1, 1, T + H))
    fc = model.forecast(
        series[:1],
        H,
        known_covariates=k,
        floor=[9.5, None],
        ceiling=11.0,
        num_paths=8,
        seed=1,
    )
    assert fc.paths[:, :, 0].min() >= 9.5 and fc.paths.max() <= 11.0
    assert fc.quantiles[:, 0].min() >= 9.5 and fc.quantiles.max() <= 11.0
    assert fc.violation_rate().tolist() == [0.0, 0.0]


def test_per_series_bounds(model, series):
    H = model.native_horizon
    floor = np.array([[9.5, -np.inf], [10.5, 5.0]])
    fc = model.forecast(series, H, floor=floor, num_paths=8, seed=2)
    assert fc.paths[0, :, 0].min() >= 9.5 and fc.paths[1, :, 0].min() >= 10.5
    assert fc.paths[1, :, 1].min() >= 5.0
    np.testing.assert_array_equal(fc.lower, floor)
    tighter = fc.constrain(lower=floor + 0.1)
    assert tighter.paths[1, :, 1].min() >= 5.1
    with pytest.raises(ValueError):
        model.forecast(series, H, floor=np.zeros((3, 2)))
    with pytest.raises(ValueError):
        fc.constrain(lower=[20.0, None], upper=[19.0, None])


def test_seed_reproducible_and_batches(model, series):
    H = model.native_horizon + 2
    a = model.forecast(series, H, seed=3, num_paths=4)
    b = model.forecast(series, H, seed=3, num_paths=4)
    np.testing.assert_array_equal(a.paths, b.paths)
    c = model.forecast(series, H, seed=3, num_paths=4, batch_size=1)
    assert c.paths.shape == a.paths.shape and c.lower.shape == (2, 2)
    assert len(c) == 2 and c[1].paths.shape[0] == 1
    rng = np.random.default_rng(3)
    d = model.forecast(series, H, seed=rng, num_paths=4)
    np.testing.assert_array_equal(d.paths, a.paths)


@pytest.mark.parametrize("length", [7, 32, 137])
@pytest.mark.parametrize("covariates", [False, True])
@pytest.mark.parametrize("scaling", ["relative", "absolute"])
def test_rollout_matches_full_history_reference(
    model, monkeypatch, length, covariates, scaling
):
    # Reference: extend every path's complete history, with no context trimming.
    # Compare graph feeds too: the stand-in itself ignores covariate values.
    model.scaling = scaling
    rng = np.random.default_rng(8)
    B, V, S, batch_size = 2, 2, 5, 3
    Hn = model.native_horizon
    H = 4 * model.max_context + 3
    y = rng.normal(size=(B, V, length))
    y[0, :, -2:] = np.nan
    pc = rng.normal(size=(B, 1, length)) if covariates else None
    kc = rng.normal(size=(B, 2, length + H)) if covariates else None
    if kc is not None:
        kc[:, 1] = 10.0  # flat context followed by a known setpoint change
        kc[:, 1, length + 2 :] = 12.0
        kc[0, 0, :length] = np.nan  # horizon-only known covariate
    lo = np.array([[-2.0, -np.inf], [-1.0, -3.0]])
    hi = np.full((B, V), 3.0)
    feeds = []
    run = model.runtime.run

    def record(values, outputs=None):
        feeds.append({name: value.copy() for name, value in values.items()})
        return run(values, outputs)

    monkeypatch.setattr(model.runtime, "run", record)
    stream = np.random.default_rng(19)
    first = model._shot(y, Hn, pc, kc, lo, hi, S, stream)
    paths = first.paths
    done = Hn
    while done < H:
        h = min(Hn, H - done)
        hist = np.concatenate(
            [np.repeat(y, S, axis=0), paths.reshape(B * S, V, done)], -1
        )
        pp = (
            None
            if pc is None
            else np.repeat(
                np.concatenate([pc, np.full((B, 1, done), np.nan)], -1), S, axis=0
            )
        )
        kk = None if kc is None else np.repeat(kc[..., : length + done + h], S, axis=0)
        pieces = []
        for start in range(0, B * S, batch_size):
            sl = slice(start, start + batch_size)
            shot = model._shot(
                hist[sl],
                h,
                None if pp is None else pp[sl],
                None if kk is None else kk[sl],
                np.repeat(lo, S, axis=0)[sl],
                np.repeat(hi, S, axis=0)[sl],
                1,
                stream,
            )
            pieces.append(shot.paths[:, 0])
        paths = np.concatenate([paths, np.concatenate(pieces).reshape(B, S, V, h)], -1)
        done += h
    expected_feeds = feeds.copy()
    feeds.clear()
    actual = model._rollout(
        y, H, pc, kc, lo, hi, S, np.random.default_rng(19), batch_size
    )
    np.testing.assert_array_equal(actual.paths, paths)
    np.testing.assert_array_equal(actual.quantiles[..., :Hn, :], first.quantiles)
    assert len(feeds) == len(expected_feeds)
    for actual_feed, expected_feed in zip(feeds, expected_feeds, strict=True):
        assert actual_feed.keys() == expected_feed.keys()
        for name in actual_feed:
            np.testing.assert_array_equal(actual_feed[name], expected_feed[name])


def test_window_goes_through_forecast_window(model, series):
    L = model.max_context
    w = Window(series[0, :, -L:].T, ["target", "target"], channels=["a", "b"])
    fc = model.forecast(w, num_paths=4, seed=0)
    assert fc.target_names == ("a", "b") and fc.horizon == model.native_horizon
    assert fc.prob(above("a", 0.0))[0] == 1.0


def test_predict_quantiles_chronos_style(model):
    L = model.max_context
    inputs = [
        {
            "target": np.arange(float(L)),
            "past_covariates": {"x": np.ones(L), "z": np.zeros(L)},
            "future_covariates": {"x": np.ones(4)},
        },
        {"target": np.ones((2, L))},
    ]
    q, m = model.predict_quantiles(
        inputs, 4, quantile_levels=[0.1, 0.5, 0.9], num_paths=4
    )
    assert q[0].shape == (1, 4, 3) and m[0].shape == (1, 4)
    assert q[1].shape == (2, 4, 3) and m[1].shape == (2, 4)
    assert np.all(q[0][..., 0] <= q[0][..., 1]) and np.all(q[0][..., 1] <= q[0][..., 2])
    with pytest.raises(ValueError):
        model.predict_quantiles(
            [{"target": np.ones(L), "future_covariates": {"x": np.ones(4)}}], 4
        )


def test_predict_df(model):
    pd = pytest.importorskip("pandas")
    L = model.max_context
    ts = pd.date_range("2026-01-01", periods=L, freq="h")
    df = pd.concat(
        [
            pd.DataFrame(
                {
                    "item_id": k,
                    "timestamp": ts,
                    "target": np.sin(np.arange(L) / 5) + i,
                    "wind": 1.0,
                }
            )
            for i, k in enumerate("ab")
        ],
        ignore_index=True,
    )
    out = model.predict_df(df, prediction_length=4, num_paths=4)
    assert len(out) == 8 and {
        "item_id",
        "timestamp",
        "predictions",
        "mean",
        "0.1",
        "0.5",
        "0.9",
    } <= set(out.columns)
    assert out.timestamp.iloc[0] == ts[-1] + pd.Timedelta(hours=1)
    fut = pd.concat(
        [
            pd.DataFrame(
                {
                    "item_id": k,
                    "timestamp": ts[-1] + pd.timedelta_range("1h", periods=4, freq="h"),
                    "wind": 2.0,
                }
            )
            for k in "ab"
        ],
        ignore_index=True,
    )
    out2 = model.predict_df(df, fut, num_paths=4, quantile_levels=[0.5])
    assert len(out2) == 8 and "0.5" in out2.columns and "0.1" not in out2.columns
    with pytest.raises(ValueError):
        model.predict_df(df)


def test_quantile_only_graph_mean_and_fallbacks(quantile_only_graph_path, rng):
    model = Forecaster.from_pretrained(quantile_only_graph_path)
    fc = model.forecast(rng.normal(size=model.max_context), 4)
    assert fc.paths is None and fc.samples is None and fc.n_paths == 0
    # the mean of the quantile function lies inside the extreme quantiles
    assert np.all(fc.quantiles[..., 0] <= fc.mean) and np.all(
        fc.mean <= fc.quantiles[..., -1]
    )
    with pytest.raises(KeyError):
        fc.quantile(0.01)  # outside the emitted levels and no paths to read it from
    for what in ("prob", "resample"):
        with pytest.raises(ValueError):
            getattr(fc, what)(above(0, 0.0)) if what == "prob" else fc.resample()


def test_quantile_outside_emitted_levels_reads_the_paths(model):
    fc = model.forecast(np.arange(float(model.max_context)), 4, num_paths=64, seed=0)
    q01 = fc.quantile(0.01)
    assert q01.shape == (1, 1, 4)
    np.testing.assert_allclose(q01, fc.path_quantiles([0.01])[..., 0])
    assert np.all(q01 <= fc.quantile(0.5) + 1e-9)


def test_gluonts_predictor_with_a_stand_in_module(model, monkeypatch):
    import sys
    import types

    made = []

    class SampleForecast:
        def __init__(self, samples, start_date, item_id=None):
            made.append((samples, start_date, item_id))

    fake = types.ModuleType("gluonts.model.forecast")
    fake.SampleForecast = SampleForecast
    monkeypatch.setitem(sys.modules, "gluonts", types.ModuleType("gluonts"))
    monkeypatch.setitem(sys.modules, "gluonts.model", types.ModuleType("gluonts.model"))
    monkeypatch.setitem(sys.modules, "gluonts.model.forecast", fake)

    L = model.max_context
    dataset = [
        {"target": np.arange(float(L)), "start": 0, "item_id": "a"},
        {"target": np.arange(float(L + 5)), "start": 0},
        {"target": np.ones((2, L // 2)), "start": 10, "item_id": "b"},
    ]
    predictor = model.to_gluonts_predictor(
        prediction_length=4, num_paths=8, batch_size=2
    )
    out = list(predictor.predict(dataset))
    assert len(out) == 3 and len(made) == 3
    samples, start, item = made[0]
    assert samples.shape == (8, 4) and start == L and item == "a"
    assert made[1][2] is None and made[1][1] == L + 5
    assert made[2][0].shape == (8, 4, 2) and made[2][1] == 10 + L // 2


def test_fev_window_with_a_stand_in_task(model):
    from bantham.adapters.fev import predict_fev_window

    L = model.max_context

    class Task:
        target = "y"
        past_dynamic_columns = ["p"]
        known_dynamic_columns = ["k"]
        horizon = 4
        quantile_levels = [0.1, 0.5, 0.9]

    past = [
        {"y": np.arange(float(L)), "p": np.ones(L), "k": np.zeros(L)} for _ in range(2)
    ]
    future = [{"k": np.zeros(4)} for _ in range(2)]
    out = predict_fev_window(model, past, future, Task(), num_paths=4)
    assert set(out) == {"predictions", "0.1", "0.5", "0.9"}
    assert len(out["predictions"]) == 2 and out["predictions"][0].shape == (4,)
    np.testing.assert_allclose(out["predictions"][0], out["0.5"][0])


@pytest.mark.parametrize("c, b", [(1e-3, 0.0), (1e-6, 0.0), (1e3, 5.0), (4.0, -250.0)])
def test_forecasts_do_not_depend_on_units(model, series, c, b):
    H = model.native_horizon + 5  # through a rollout too
    T = series.shape[-1]
    known = np.cos(np.arange(T + H) / 7.0)[None, None].repeat(2, 0)
    base = model.forecast(
        series, H, known_covariates=known, floor=[9.5, None], num_paths=8, seed=0
    )
    moved = model.forecast(
        c * series + b,
        H,
        known_covariates=1e4 * known - 3.0,  # covariates in other units too
        floor=[9.5 * c + b, None],
        num_paths=8,
        seed=0,
    )
    tol = 1e-5 * np.abs(base.quantiles).max()
    np.testing.assert_allclose(
        (moved.quantiles - b) / c, base.quantiles, rtol=1e-5, atol=tol
    )
    np.testing.assert_allclose((moved.paths - b) / c, base.paths, rtol=1e-5, atol=tol)
    assert moved.violation_rate().tolist() == [0.0, 0.0]


def test_absolute_scaling_reproduces_training_and_depends_on_units(graph_path, series):
    H = 8
    relative = Forecaster.from_pretrained(graph_path)
    absolute = Forecaster.from_pretrained(graph_path, scaling="absolute")
    assert relative.scaling == "relative" and absolute.scaling == "absolute"
    assert "scaling=absolute" in repr(absolute)
    small = 1e-3 * series
    a = absolute.forecast(small, H, num_paths=0)
    b = absolute.forecast(series, H, num_paths=0)
    # a series varying by far less than the reference scale gets a band in the
    # reference scale's units, not its own: wildly wider than the scaled copy
    width_small = np.ptp(a.quantiles, axis=-1).mean() / 1e-3
    width_big = np.ptp(b.quantiles, axis=-1).mean()
    assert width_small > 3 * width_big
    r = relative.forecast(small, H, num_paths=0)
    np.testing.assert_allclose(
        r.quantiles / 1e-3,
        relative.forecast(series, H, num_paths=0).quantiles,
        rtol=1e-5,
    )
    with pytest.raises(ValueError, match="scaling"):
        Forecaster.from_pretrained(graph_path, scaling="log")


def test_interval_reads_either_lane(model, series):
    H = model.native_horizon
    fc = model.forecast(series, H, num_paths=64, seed=0)
    lo, hi = fc.interval(0.8)
    np.testing.assert_allclose(lo, fc.quantile(0.1))
    np.testing.assert_allclose(hi, fc.quantile(0.9))
    plo, phi = fc.interval(0.8, source="paths")
    q = fc.path_quantiles([0.1, 0.9])
    np.testing.assert_allclose(plo, q[..., 0])
    np.testing.assert_allclose(phi, q[..., 1])
    assert plo.shape == lo.shape == (2, 2, H) and np.all(phi >= plo)
    with pytest.raises(ValueError):
        fc.interval(0.8, source="head")
