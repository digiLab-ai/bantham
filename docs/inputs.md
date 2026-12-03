# Preparing inputs

## The four kinds of input

| Input | Shape | Known over | Examples |
|---|---|---|---|
| `context` (the targets) | `(B, V, T)` | the past | flow and level at a gauge; temperature and vibration on a bearing |
| `past_covariates` | `(B, Cp, T)` | the past only | observed rainfall, measured ambient temperature, an upstream sensor |
| `known_covariates` | `(B, Ck, T + H)` | past and horizon | a weather forecast, planned load, setpoints, a tariff, the calendar |
| `floor`, `ceiling` | scalar, `(V,)` or `(B, V)` | always | 0 for flows and powers; rated capacity; a tank's volume |

`B` series, `V` targets forecast jointly, `T` context steps (the last `model.max_context` are read), `H` horizon steps. `context` may also be `(T,)` or `(B, T)`; a covariate for a single series may be `(C, T)`. Missing values are `NaN` — do not fill them.

**Target or covariate?** If you want a forecast of it, or it moves with the thing you forecast, make it a target: targets are forecast jointly and their sample paths stay consistent with each other, so a function of two targets (a difference, a ratio, an efficiency) can be read off the paths. If it only explains the targets, make it a covariate — known-future if you will have its horizon values at forecast time, past-only otherwise.

**Floor and ceiling.** Set them whenever physics gives you one. They go into the graph in scaled units and every sample path and quantile is projected onto them before it leaves the model, so the forecast near a limit is shaped by it rather than cut off afterwards ([constraints](constraints.md)).

## From a DataFrame: `build_context`

```python
from bantham import build_context

ctx = build_context(
    df,                                   # long: one row per (id, timestamp); or wide, with no id_column
    target=["flow", "level"],
    past=["rain_obs"],
    known=["rain_fcst"],                  # needs future_df: the same columns, H rows per id
    id_column="site", timestamp_column="time",
    prediction_length=48, future_df=rain_forecast,
    context_length=512,                   # keep the last 512 rows per id
    calendar=True,                        # hour, weekday and day-of-year cycles as known covariates
    infer_floor=True,                     # floor 0 where a target never went negative
    ceiling=[None, 4.2],                  # per target (flow, level); or a (B, V) array
)
ctx.describe()            # '12 series x 2 targets x 512 steps (1.3% missing); past [...]; known [...]; ...'
fc = model.forecast(ctx)  # the Context carries the covariates, the bounds, the horizon and the names
ctx.future_timestamps     # (B, H), to label the forecast
```

Series of different lengths are right-aligned at their own last timestamp and padded with `NaN`. The target names travel with the context, so events can say `above("flow", 120)`.

## From arrays

```python
from bantham import stack_series, calendar_features, infer_bounds

context = stack_series([pump_a, pump_b, pump_c])             # ragged (V, T_i) arrays -> (B, V, T), right-aligned
known = calendar_features(timestamps, prediction_length=48)  # (2 x cycles, T + H) sine/cosine pairs
floor, _ = infer_bounds(context)                             # (B, V): 0 where the history never went negative
```

`calendar_features` drops cycles too short for the sampling rate (no hour-of-day on daily data). Bantham itself reads steps, not timestamps; the calendar reaches it only as a known covariate, which is what this helper is for.

## Messy timestamps: `regularise`

```python
clean = regularise(raw, timestamp_column="time", freq="15min", id_column="site")
```

One row per step per id. Missing steps become `NaN` and are left that way: every token the model reads carries an observed flag beside each value, so a gap is seen as *missing* — not as zero and not as the previous value. Interpolating only invents data.

## Checking a setup: `backtest_windows`

```python
from bantham import backtest_windows, crps

ctx, truth = backtest_windows(record, context_length=512, prediction_length=48, stride=48)
fc = model.forecast(ctx, seed=0)
crps(fc.paths, truth).mean()
```

Score a few hundred origins on your own data before you rely on it; `bantham.skill` turns a pair of per-set scores into the percentage improvement over the seasonal-naive baseline that the [benchmarks](benchmarks.md) report.

## The window underneath

`Forecaster.forecast` assembles, for each series, one **window**: `(context_length + native_horizon, channels)` in the series' units, the targets first, then the past-only covariates, then the known-future ones, each channel with a **role**:

| role     | what the model reads                   |
|----------|----------------------------------------|
| `target` | its history; forecast over the horizon |
| `past`   | its history only                       |
| `future` | its history and its horizon rows       |

The targets' and past covariates' horizon rows are hidden from the model whatever they hold. `Forecaster.forecast_window` takes such a window directly (with the roles, and a `Window` object wraps one), which is the right call when the window is already built — the CLI uses it — and the only call for a horizon longer than the native one is `forecast`, which rolls the paths out.

## Units do not matter

Each channel of each window is centred on its observed context mean and divided by its context standard deviation times `sqrt(1 + reference_scale**2)` (`reference_scale` comes from the model's spec) before the model sees it, and the forecast is mapped back afterwards. Multiply a series by a positive constant, or add one to it, and its forecast is multiplied, or shifted, by exactly the same amount: a cell's capacity in ampere-hours or milliampere-hours, a temperature in kelvin or degrees Celsius, a flow in cubic metres or litres per second all get the same forecast, expressed in their own units, and covariates may be in any units at all. There is nothing to configure. The map is affine and monotone per channel, so bounds given in the series' units pass through it exactly and a forecast's quantiles come back with no approximation.

The edge cases, for the record. A channel with no variation in its context reads as flat. A known-future covariate that is flat over the context — a setpoint held steady — is measured against every row of it you supply instead, so a step over the horizon reaches the model as a step; one that is missing from the context altogether takes its level from its horizon too. Any other channel that is entirely missing in the context is centred on zero with scale one, which matters only for a target with no history at all. Scaled values beyond ±30 are clipped, as they were in training, so a scheduled change far outside a covariate's history reaches the model at the largest size it has seen.

The v0 graphs declare `scaling = "v0"` in their metadata, the map their weights were trained with, and `Forecaster` uses it for them without being told; the two paragraphs above describe `scaling="relative"`, which a graph that declares nothing gets. Under `v0` a target is centred on its observed context mean and divided by `sqrt(var_context + (1e-3 * mean|x|)**2 + 1e-4**2)`: its context spread, with two small floors so that a flat target does not divide by zero. For a target that moves by more than about a thousandth of its typical magnitude the floors do nothing, and its forecast follows a change of units as described above. Below that (a temperature of 300 K that moves by 0.1 K within the window) the relative floor sets the scale, so the same series in kelvin and in degrees Celsius is scaled differently. A covariate is divided by `sqrt(var_context + reference_scale**2)`, with `reference_scale` (0.5) in the covariate's own units, and nothing is clipped. That part depends on units: a covariate whose context varies by much less than 0.5 of its own units reaches the model nearly flat, so a covariate that is small in its units (a valve position between 0 and 0.01) is better passed in rescaled to order one. `Forecaster.from_pretrained(..., scaling=...)` (or `--scaling` on the command line) overrides the graph's declaration with `"relative"` or `"absolute"` (`sqrt(var_context + reference_scale**2)` on every channel).
