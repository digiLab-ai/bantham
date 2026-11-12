# Quickstart

## Install

```sh
pip install "bantham[hub,pandas]"
```

The core needs only numpy and onnxruntime (`pip install bantham`). The extras add what particular features need: `hub` fetches weights from the Hugging Face Hub by repo id, `pandas` is for `build_context` and `predict_df`, `gluonts` for `to_gluonts_predictor`, and `notebook` for the example notebook (matplotlib, onnx, ipykernel).

Python 3.11–3.14 on Linux, Windows and Apple Silicon (Intel Macs get the last onnxruntime that supports them). Weights are fetched from the Hugging Face Hub on first use and cached; pass a local `.onnx` path to `from_pretrained` for an air-gapped install.

## Will a bearing run hot for half an hour?

Start with an engineering question and define the sampling interval, threshold and duration. Here the input is a regular 15-minute temperature series, and the event is at least two consecutive forecast steps above 80 °C.

```python
import numpy as np
import bantham
from bantham.events import above

model = bantham.Forecaster.from_pretrained("digiLab-ai/bantham")
print(model)   # context, native horizon, patch, quantile levels, whether it has a path lane

history = np.loadtxt("bearing_temp.csv")              # (T,) 15-minute readings in °C
fc = model.forecast(history, prediction_length=48, target_names=["temperature"], seed=0)

hot = above("temperature", 80).for_at_least(2)
risk = fc.event_probability(hot)                     # (1,) probability over the next 12 hours
lo, hi = fc.path_interval(0.9)                        # weighted pointwise intervals

fc.median.shape          # (1, 1, 48)   series x targets x steps
fc.quantiles.shape       # (1, 1, 48, 11)
fc.paths.shape           # (1, 128, 1, 48)  joint sample paths
```

The probability describes the sampled forecast. Validate event reliability against held-out observations before choosing an operational intervention rule. For a runnable example without weights or sensor files, see [the statistical-events example](https://github.com/digiLab-ai/bantham/blob/main/examples/statistical_events.py).

`context` can be `(T,)`, `(B, T)` or `(B, V, T)`: `B` series, `V` targets forecast jointly. Only the last `model.max_context` steps are read; a shorter history is padded. `prediction_length` is any length — beyond `model.native_horizon` the paths are rolled out, each continuing from its own history ([details](runtime.md)).

## With covariates

```python
fc = model.forecast(
    context,                         # (B, V, T) the targets' history
    prediction_length=48,
    past_covariates=inlet_pressure,  # (B, Cp, T)      observed up to now only
    known_covariates=setpoint,       # (B, Ck, T + 48) known over the horizon too
    floor=[0.0, None],               # per target; or (B, V) per series and target
    ceiling=rated,
)
```

## From a DataFrame

```python
from bantham import build_context

ctx = build_context(
    df, target=["flow", "level"], past=["rain_obs"], known=["rain_fcst"],
    id_column="site", timestamp_column="time", prediction_length=48,
    future_df=rain_forecast, calendar=True, infer_floor=True,
)
print(ctx.describe())
fc = model.forecast(ctx)         # a Context unpacks itself; ctx.future_timestamps labels the result
```

Or go straight from a long DataFrame to a long DataFrame, Chronos-2 style:

```python
out = model.predict_df(df, future_df=rain_forecast, prediction_length=48,
                       id_column="site", timestamp_column="time", target=["flow", "level"])
```

## Ask a question

Quantiles say how high it could be at 14:00. The joint paths say whether it will *stay* high, whether two things happen at once, and when:

```python
from bantham.events import above, below, peak

fc.prob(above("flow", 120))                       # P(over 120 at some step), per series
fc.prob(above("flow", 120).for_at_least(3))       # ... for three consecutive steps
fc.prob(above("flow", 120) & below("level", 0.2)) # both at the same step
fc.prob(peak("level") > 2.5)                      # a feature of the whole path
fc.prob_by(above("level", 2.5))                   # (B, H) P(it has happened by step h)
```

Names come from the `Context`'s targets (or `target_names=`); plain indices (`above(0, 120)`) work for arrays. See [Events](events.md).

`fc.event_probability(event)` also accepts these event builders. For a custom calculation across the full batch, pass a callable from `paths (B, S, V, H)` to Boolean outcomes `(B, S)`. For example, if target 0 is flow in m³/hour on a 15-minute grid:

```python
p_over_budget = fc.event_probability(lambda p: p[:, :, 0, :].sum(-1) * 0.25 > 100)
```

This is the probability that total volume over the horizon exceeds 100 m³. Specify the step length when converting rates into cumulative quantities.

## Tailor the forecast to the asset

```python
# Tighten the limits after the fact; rate-limit the paths from the last reading.
fc = fc.constrain(upper=[tank_volume], max_change=[max_pump_ramp])

# Illustrative external information applicable to this forecast's conditions.
from bantham import event_probability
tilted, info = fc.tilt([event_probability(above("flow", alarm), 0.02)])
tilted.event_probability(above("flow", alarm))  # 0.02, if the tilt converged
tilted.path_interval(0.9)                       # intervals from the reweighted cloud
info.ess                                       # weight concentration
```

`fc.event_probability(...)` measures probability; the top-level `bantham.event_probability(event, probability)` constructs a tilt constraint. A tilt changes path weights. Stored quantiles, including the head's median and intervals at its emitted levels, remain unchanged. Use path summaries to inspect the reweighted distribution. A site's historical event frequency is not automatically the right probability for every forecast window.

See [Hard constraints](constraints.md) and [The maximum-entropy tilt](maxent.md).

## Score it

```python
y = actual[None, None, :48]                                 # (B, V, H)
bantham.crps(fc.paths, y).mean()
bantham.pinball(fc.quantiles, fc.levels, y).mean()
bantham.coverage(lo, hi, y).mean()                          # about 0.9
bantham.skill(crps_bantham_by_set, crps_seasonal_naive_by_set)   # % better than the baseline
```

`backtest_windows` cuts rolling origins out of one long record so you can score a few hundred of them before you trust the model on your data ([inputs](inputs.md#checking-a-setup-backtest_windows)).

## Before the weights are out

`bantham.synthetic.persistence_graph` writes a stand-in graph with the real model's
inputs, outputs and metadata (it needs `onnx`: `pip install "bantham[notebook]"`).
It forecasts the way an engineer would without a model — the last observed value,
or with `period` set, yesterday's shape shifted to start from it (seasonal-naive
with level adjustment) — with a spread growing like √(lead time). It is for
exercising the plumbing and as the baseline, not for judging the model:

```python
from bantham import Forecaster
from bantham.synthetic import default_spec, persistence_graph

spec = default_spec(context_length=192, horizon=48, patch=8)
graph = persistence_graph("stand-in.onnx", spec, period=96)  # 15-min data: one day
model = Forecaster.from_pretrained(graph)
```

## From the shell

```sh
bantham info digiLab-ai/bantham
bantham forecast pump.csv --targets flow --future setpoint --lower flow=0 --out forecast.csv
```
