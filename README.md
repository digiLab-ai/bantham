# Bantham

**digiLab's small zero-shot time-series foundation model for engineering and physical systems.**
Probabilistic forecasts that respect hard constraints, from a ~1.2M-parameter model served through ONNX Runtime.

Bantham forecasts several channels of one asset at once — a pump's flow and pressure, a transformer's winding and oil temperatures, a river's level and discharge — from their recent history and the covariates known ahead (a setpoint, a schedule, a weather forecast). It returns quantiles and joint sample paths in the series' own units, and it knows that a flow is not negative and a tank does not overfill.

It is small on purpose. A 1.2M-parameter model runs on a CPU in milliseconds, inside the system the data already lives in, with no GPU and no call to anyone's API.

```python
import bantham
from bantham.events import above

model = bantham.Forecaster.from_pretrained("digiLab-ai/bantham")

# context (B, V, T): V targets forecast jointly, NaN where missing
fc = model.forecast(context, prediction_length=64,
                    past_covariates=inlet_pressure,   # (B, Cp, T)       observed up to now
                    known_covariates=setpoint,        # (B, Ck, T + 64)  known over the horizon too
                    floor=0.0, ceiling=rated)         # hard bounds: no path or quantile leaves them

fc.median                                   # (B, V, 64)        the central forecast
fc.quantiles                                # (B, V, 64, 11)    Timestral / Chronos-2 style
fc.paths                                    # (B, 128, V, 64)   joint sample paths (fc.samples: Toto's layout)

hot = above("temp", 80)                     # a condition on the paths, true or false at each step
fc.prob(hot)                                # P(above 80 at some step)
fc.prob(hot.for_at_least(6))                # ... for six consecutive steps: sustained, not a spike
fc.prob_by(hot)                             # (B, 64)  P(it has happened by step h): time to threshold
```

**Start here:** [`examples/transformer_top_oil.ipynb`](examples/transformer_top_oil.ipynb) — a power transformer forecast 12 hours ahead with the IEEE C57.91 thermal model as the asset: the inputs and their roles, the forecast and its sample paths, the physical floor and rate limit, the probability of crossing each operating limit by lead time, the maximum-entropy tilt against the site's records, and the scores against what happened. It runs before the weights are published, on a stand-in with the real model's interface that forecasts like the seasonal-naive baseline ([`bantham.synthetic`](src/bantham/synthetic.py)).

## Install

```sh
pip install "bantham[hub,pandas]"
```

The core needs only numpy and onnxruntime (`pip install bantham`). The extras add what particular features need: `hub` fetches weights from the Hugging Face Hub by repo id, `pandas` is for `build_context` and `predict_df`, `gluonts` for `to_gluonts_predictor`, and `notebook` for the example notebook.

Python 3.11–3.14, on Linux, Windows and Apple Silicon (Intel Macs get the last onnxruntime that supports them). Weights are fetched from the Hugging Face Hub on first use and cached; pass a local path to `from_pretrained` for an air-gapped install.

### Working on it in VS Code

```sh
git clone https://github.com/digiLab-ai/bantham.git && cd bantham
make setup && code .
```

Poetry creates the virtualenv inside the project and the repo carries its `.vscode/` setup, so the interpreter, the Jupyter kernel, the test runner and Ruff-on-save are configured when the folder opens. Open the notebook, pick the `.venv` kernel if asked, Run All. Details in [`examples/README.md`](examples/README.md).

## Inputs

| Input | Shape | Known over | Example |
|---|---|---|---|
| `context` (the targets) | `(B, V, T)` | the past | flow and level at a gauge |
| `past_covariates` | `(B, Cp, T)` | the past only | observed rainfall |
| `known_covariates` | `(B, Ck, T + H)` | past and horizon | a weather forecast, a schedule, the calendar |
| `floor`, `ceiling` | scalar, `(V,)` or `(B, V)` | always | 0 for a flow; a rated capacity |

Missing values are `NaN` and stay that way — the model is trained to see gaps, so a dropped sensor reading is a gap, not a zero. Every channel is put on its own scale before it reaches the model and mapped back afterwards, so a forecast does not depend on units — volts or millivolts, kelvin or degrees Celsius give the same forecast — and bounds in the series' units travel through exactly ([inputs](docs/inputs.md#units-do-not-matter)). From a DataFrame:

```python
from bantham import build_context
ctx = build_context(df, target=["flow", "level"], past=["rain_obs"], known=["rain_fcst"],
                    id_column="site", timestamp_column="time", prediction_length=64,
                    future_df=rain_forecast, calendar=True, infer_floor=True)
fc = model.forecast(ctx)                    # ctx.future_timestamps labels the result
```

Also in [`bantham.context`](docs/inputs.md): `stack_series` (ragged arrays to `(B, V, T)`), `calendar_features`, `regularise` (irregular rows onto a regular grid), `infer_bounds`, `backtest_windows` (rolling origins over your own record, to score before you trust).

## What is in the box

- **`Forecaster`** — loads the graph, prepares the inputs, decodes quantiles and joint sample paths in the series' units; any horizon, with paths rolled out one by one past the model's native 64 steps. [`docs/quickstart.md`](docs/quickstart.md), [`docs/runtime.md`](docs/runtime.md)
- **Events** — `above`, `below`, `between`, `rises_by`, `peak`, `total`, …, with `for_at_least`, `within`, `during`, `&`, `|`, `~`: engineering questions as probabilities, read off the joint paths. [`docs/events.md`](docs/events.md)
- **Hard constraints** — a floor and ceiling per target (or per series and target), enforced inside the graph, and a rate limit per step; `Forecast.constrain` tightens them per asset without re-running the model. [`docs/constraints.md`](docs/constraints.md)
- **The maximum-entropy tilt** — fold what the site knows into the forecast cloud with the smallest possible change: `event_probability(above("temp", alarm).for_at_least(4), 0.02)`, `expected(total("energy"), 410)`. Exact, convex, and it reports when what you asked for is not reachable. [`docs/maxent.md`](docs/maxent.md)
- **Proper scores** — CRPS (fair and weighted), pinball loss, coverage, width and skill against a baseline, per forecast point so they can be cut by asset, channel or lead time.
- **The calls other libraries make** — `forecast(...)` as Timestral; `predict_quantiles(...)` and `predict_df(...)` as Chronos-2; `to_gluonts_predictor(...)` for GIFT-Eval; an fev-bench adapter. [`docs/migrating.md`](docs/migrating.md)
- **A CLI** — `bantham info` and `bantham forecast` for a CSV in, quantiles out.

The graph's inputs and outputs are a documented contract — [`docs/onnx-contract.md`](docs/onnx-contract.md) — so Bantham can be served from any ONNX Runtime binding, not only this package. The full documentation site is in [`docs/`](docs/index.md) (`make docs` serves it).

## Coming from another model

| You call | Timestral | Chronos-2 | Bantham |
|---|---|---|---|
| load | `TimestralForecaster.from_pretrained(id)` | `Chronos2Pipeline.from_pretrained(id)` | `Forecaster.from_pretrained(id)` |
| arrays | `forecast(context, prediction_length, observation_mask, past_covariates, known_covariates)` | `predict_quantiles(inputs, prediction_length, quantile_levels)` | both |
| DataFrame | — | `predict_df(df, future_df, prediction_length, id_column, timestamp_column, target)` | same |
| output | `Forecast.quantiles (B, V, H, Q)`, `.median` | `(quantiles, mean)` | `.quantiles`, `.median`, `.mean`, `.paths`, `.prob(event)` |

## Models

Bantham is a surf beach in Devon; the models are sized by the tide.

| model | parameters | context | horizon | weights |
|-------|-----------:|--------:|--------:|---------|
| first release (name to follow) | ~1.2M | 512 | 64 per pass, longer by rollout | `digiLab-ai/bantham` |

Bantham is pretrained on real engineering and physical time series, physics simulations and synthetic priors — not on the public benchmark sets it is scored on.

## Benchmarks

We score zero-shot against Timestral and the other leading open time-series foundation models on public benchmark sets that are held out of Bantham's training, and we report the model-size-against-performance picture as well as the headline numbers, because for the systems Bantham is built for the size is the point. Results, protocol and the scripts that produce them: [`docs/benchmarks.md`](docs/benchmarks.md) and [`benchmarks/`](benchmarks/).

## The Uncertainty Engine

Bantham is the open model. The hard projection, the events and the maximum-entropy tilt in this package are the inference-time steps that need nothing but the forecast cloud. digiLab's [Uncertainty Engine](https://digilab.ai) is where Bantham does the rest of its work: guided inference-time reasoning that reshapes the predictive under soft constraints and problem-specific guides (the method of our NeurIPS paper, [Boosting Inference with Guided Reasoning](https://arxiv.org/abs/2605.25230)), per-asset fine-tuning, calibration and drift assurance, fleet-scale deployment, and the larger Bantham models. If you are putting a forecast in front of a decision that matters, start there: [`docs/uncertainty-engine.md`](docs/uncertainty-engine.md).

## Citing

A technical report describing Bantham, its training and its benchmarks accompanies the release; the citation will appear in [`CITATION.cff`](CITATION.cff) when it is on arXiv.

## Licence

Apache License 2.0 — code and weights. See [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE).

Bantham is a [digiLab](https://digilab.ai) model, built in Bristol and Exeter.
