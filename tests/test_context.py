import numpy as np
import pytest

from bantham import (
    Context,
    Forecaster,
    backtest_windows,
    build_context,
    calendar_features,
    future_index,
    infer_bounds,
    regularise,
    stack_series,
)

pd = pytest.importorskip("pandas")


def frame(n=300, ids=("a", "b"), start="2026-01-01"):
    ts = pd.date_range(start, periods=n, freq="h")
    rng = np.random.default_rng(0)
    rows = [
        pd.DataFrame(
            {
                "site": i,
                "time": ts,
                "flow": np.abs(np.sin(np.arange(n) / 9)) + k,
                "level": np.cos(np.arange(n) / 9),
                "rain_obs": rng.random(n),
                "rain_fcst": rng.random(n),
            }
        )
        for k, i in enumerate(ids)
    ]
    return pd.concat(rows, ignore_index=True)


def test_stack_series_ragged_right_aligned():
    x = stack_series([np.arange(5.0), np.arange(3.0)])
    assert x.shape == (2, 1, 5)
    assert np.isnan(x[1, 0, :2]).all() and x[1, 0, -1] == 2.0
    left = stack_series([np.arange(5.0), np.arange(3.0)], align="left")
    assert left[1, 0, 0] == 0.0 and np.isnan(left[1, 0, -1])
    cut = stack_series([np.arange(5.0)], length=3)
    assert cut[0, 0].tolist() == [2.0, 3.0, 4.0]
    with pytest.raises(ValueError):
        stack_series([np.zeros((2, 5)), np.zeros(5)])


def test_calendar_features_span_horizon_and_drop_short_cycles():
    ts = pd.date_range("2026-01-01", periods=48, freq="h")
    k = calendar_features(ts, 24)
    assert k.shape == (6, 72)
    np.testing.assert_allclose(k[0, 0] ** 2 + k[1, 0] ** 2, 1.0)
    daily = pd.date_range("2026-01-01", periods=60, freq="D")
    assert calendar_features(daily, 7).shape == (4, 67)  # no hour cycle on daily data
    with pytest.raises(ValueError):
        calendar_features(ts, 0, ("week",))
    fut = future_index(ts, 3)
    assert fut[0] == np.datetime64("2026-01-03T00:00:00", "ns")
    with pytest.raises(ValueError):
        future_index(ts[:1], 3)


def test_build_context_long_frame(graph_path):
    df = frame()
    H = 8
    fut = frame(H, start="2026-01-13 12:00")
    ctx = build_context(
        df,
        ["flow", "level"],
        past=["rain_obs"],
        known=["rain_fcst"],
        id_column="site",
        timestamp_column="time",
        prediction_length=H,
        future_df=fut,
        calendar=True,
        infer_floor=True,
    )
    assert ctx.context.shape == (2, 2, 300)
    assert ctx.past_covariates.shape == (2, 1, 300)
    assert ctx.known_covariates.shape == (2, 7, 308)
    assert ctx.future_timestamps.shape == (2, H) and ctx.timestamps.shape == (2, 300)
    assert ctx.item_ids == ["a", "b"] and ctx.target_names == ["flow", "level"]
    assert ctx.known_names == [
        "rain_fcst",
        "hour_sin",
        "hour_cos",
        "dow_sin",
        "dow_cos",
        "doy_sin",
        "doy_cos",
    ]
    assert ctx.floor[0, 0] == 0.0 and np.isinf(
        ctx.floor[0, 1]
    )  # flow never negative, level is
    assert ctx.ceiling is None and ctx.prediction_length == H and len(ctx) == 2
    assert "2 series x 2 targets x 300 steps" in ctx.describe()

    model = Forecaster.from_pretrained(graph_path)
    fc = model.forecast(ctx)
    assert fc.paths.shape[:3] == (2, model.spec.num_paths, 2) and fc.horizon == H
    assert fc.paths[:, :, 0].min() >= 0.0
    assert fc.target_names == ("flow", "level")
    # the context carries the horizon; the call can still override it
    assert model.forecast(ctx, 4).horizon == 4
    # one series, wide frame, no ids
    one = build_context(
        df[df.site == "a"].drop(columns="site"),
        "flow",
        timestamp_column="time",
        prediction_length=H,
    )
    assert one.context.shape == (1, 1, 300) and one.item_ids == [None]
    with pytest.raises(ValueError):
        build_context(
            df, "flow", known=["rain_fcst"], id_column="site", timestamp_column="time"
        )
    with pytest.raises(ValueError):
        build_context(
            df,
            "flow",
            known=["rain_fcst"],
            id_column="site",
            timestamp_column="time",
            future_df=fut.head(3),
            prediction_length=H,
        )


def test_context_validation_and_kwargs():
    ctx = Context(np.zeros(10), known_covariates=np.zeros((1, 2, 14)))
    assert ctx.context.shape == (1, 1, 10) and ctx.prediction_length == 4
    kw = ctx.as_kwargs()
    assert kw["prediction_length"] == 4 and kw["known_covariates"].shape == (1, 2, 14)
    with pytest.raises(ValueError):
        Context(np.zeros((2, 10)), past_covariates=np.zeros((2, 1, 9)))
    with pytest.raises(ValueError):
        Context(
            np.zeros((2, 10)),
            known_covariates=np.zeros((2, 1, 12)),
            prediction_length=4,
        )
    with pytest.raises(ValueError):
        Context(np.zeros((2, 10)), known_covariates=np.zeros((1, 1, 12)))


def test_regularise_and_infer_bounds():
    ts = pd.to_datetime(["2026-01-01 00:00", "2026-01-01 01:00", "2026-01-01 04:00"])
    out = regularise(pd.DataFrame({"timestamp": ts, "y": [1.0, 2.0, 3.0]}), freq="1h")
    assert len(out) == 5 and out["y"].isna().sum() == 2
    long = pd.concat(
        [
            pd.DataFrame({"id": k, "timestamp": ts, "y": [1.0, 2.0, 3.0]})
            for k in ("a", "b")
        ],
        ignore_index=True,
    )
    out2 = regularise(long, freq="1h", id_column="id")
    assert len(out2) == 10 and list(out2.columns) == ["id", "timestamp", "y"]
    fl, ce = infer_bounds(np.array([[0.0, 1.0, 2.0]]), ceiling_from_max=1.0)
    assert fl.tolist() == [[0.0]] and ce.tolist() == [[2.0]]
    fl, ce = infer_bounds(np.array([-1.0, 1.0]))
    assert np.isinf(fl).all() and ce is None


def test_backtest_windows(graph_path):
    ctx, truth = backtest_windows(np.arange(1000.0), 512, 64, stride=64)
    assert ctx.context.shape == (7, 1, 512) and truth.shape == (7, 1, 64)
    assert truth[0, 0, 0] == 512.0 and ctx.prediction_length == 64
    with pytest.raises(ValueError):
        backtest_windows(np.arange(100.0), 512, 64)
    model = Forecaster.from_pretrained(graph_path)
    L, H = model.max_context, model.native_horizon
    ctx, truth = backtest_windows(
        np.sin(np.arange(200.0) / 5), L, H, known=np.cos(np.arange(200.0) / 5)[None]
    )
    assert ctx.known_covariates.shape == (ctx.n_series, 1, L + H)
    fc = model.forecast(ctx, seed=0)
    assert fc.median.shape == truth.shape
