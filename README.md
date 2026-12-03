# Bantham

**digiLab's small probabilistic forecasters for engineering and physical time series.**
Joint sample paths that respect hard constraints, from models of 1.2M and 4.7M parameters served through ONNX Runtime on a CPU.

**[Documentation](https://digilab-ai.github.io/bantham/)** · [Quickstart](https://digilab-ai.github.io/bantham/quickstart/) · [Models on Hugging Face](https://huggingface.co/digiLab-ai) · [PyPI](https://pypi.org/project/bantham/)

**Why Bantham.** Engineering decisions turn on the probability of the outcome that must not happen, and Bantham answers that question directly, from a model small enough to run next to the asset.

<a href="https://digilab-ai.github.io/bantham/">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/digiLab-ai/bantham/main/docs/assets/turbofan-threshold-dark.png">
    <img alt="128 forecast paths of turbine outlet temperature for the next ten minutes against the alarm threshold, with the chance of crossing it and when" src="https://raw.githubusercontent.com/digiLab-ai/bantham/main/docs/assets/turbofan-threshold.png">
  </picture>
</a>

*Will it cross the alarm threshold, and when? One window from an N-CMAPSS turbofan engine held out from training, forecast by Bantham-1.2M with its guide. The flight plan opens the throttle 2 min 40 s ahead; 113 of the 128 joint paths cross the threshold, most of them between 2 min 50 s and 3 min 10 s. The engine crossed at 2 min 50 s. The figure is live on the [documentation site](https://digilab-ai.github.io/bantham/), where it reads off how many paths have crossed by any time.*

| 1.2M · 4.7M | ×0.93 · ×0.88 | 55 ms | 100% |
|:--|:--|:--|:--|
| parameters, in ONNX graphs of 6.5 and 20 MB | CRPS against Timestral-5M on 48 real engineering test sets, with the pre-trained guide | for a guided forecast of one signal on one CPU thread (Bantham-1.2M) | of path values inside their physical bounds, on every test set |

Bantham forecasts several channels of one asset at once — a pump's flow and pressure, a transformer's winding and oil temperatures, a river's level and discharge — from their recent history and the covariates known ahead (a setpoint, a schedule, a weather forecast). It returns quantiles and joint sample paths in the series' own units, and it knows that a flow is not negative and a tank does not overfill.

It is small on purpose. A model of a few megabytes forecasts a signal on one CPU thread in tens of milliseconds, inside the system the data already lives in, with no GPU and no call to anyone's API. A guide of a few thousand parameters steers each forecast at inference, which is how a model this size finishes ahead of ones several times larger on real engineering data ([results](#results)).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/digiLab-ai/bantham/main/docs/assets/accuracy-vs-size-dark.png">
  <img alt="CRPS relative to Timestral-5M against model size on 48 real engineering test sets; Bantham-1.2M and Bantham-4.7M sit below models many times larger" src="https://raw.githubusercontent.com/digiLab-ai/bantham/main/docs/assets/accuracy-vs-size.png">
</picture>

*Accuracy against size on 48 real engineering test sets: CRPS relative to Timestral-5M, lower is better. Teal points are Bantham; at each size the backbone is on top and the same model with its guide is below.*

## Quickstart

```sh
pip install "bantham[hub]"
```

```python
import bantham
from bantham.events import above

model = bantham.Forecaster.from_pretrained("digiLab-ai/bantham-1.2M")   # or "digiLab-ai/bantham-4.7M"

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

**Start here:** the [quickstart](https://digilab-ai.github.io/bantham/quickstart/) takes a first forecast from arrays or a DataFrame, step by step.

**A worked example:** [`examples/transformer_top_oil.ipynb`](https://github.com/digiLab-ai/bantham/blob/main/examples/transformer_top_oil.ipynb) — a power transformer forecast 12 hours ahead with the IEEE C57.91 thermal model as the asset: the inputs and their roles, the forecast and its sample paths, the physical floor and rate limit, the probability of crossing each operating limit by lead time, the maximum-entropy tilt against the site's records, and the scores against what happened. It runs with no download, on a stand-in with the real model's interface that forecasts like the seasonal-naive baseline ([`bantham.synthetic`](https://github.com/digiLab-ai/bantham/blob/main/src/bantham/synthetic.py)); point `WEIGHTS` in its first cell at a Hub repo id to run it on a released model.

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

Poetry creates the virtualenv inside the project and the repo carries its `.vscode/` setup, so the interpreter, the Jupyter kernel, the test runner and Ruff-on-save are configured when the folder opens. Open the notebook, pick the `.venv` kernel if asked, Run All. Details in [`examples/README.md`](https://github.com/digiLab-ai/bantham/blob/main/examples/README.md).

## Documentation

The documentation is at **[digilab-ai.github.io/bantham](https://digilab-ai.github.io/bantham/)**. `make docs` serves it locally from `docs/`.

| Start here | Go further |
|---|---|
| [Quickstart](https://digilab-ai.github.io/bantham/quickstart/): install, and a first forecast from arrays or a DataFrame | [The maximum-entropy tilt](https://digilab-ai.github.io/bantham/maxent/): folding site knowledge into the forecast cloud |
| [The models](https://digilab-ai.github.io/bantham/models/): the two members, guided and backbone graphs, and which to load | [Long horizons and performance](https://digilab-ai.github.io/bantham/runtime/): rollouts past the native horizon, speed knobs and load time |
| [Preparing inputs](https://digilab-ai.github.io/bantham/inputs/): from your arrays or DataFrame to a forecast-ready context | [Coming from another model](https://digilab-ai.github.io/bantham/migrating/): side by side with Timestral, Chronos-2, TimesFM and Toto |
| [Reading a forecast](https://digilab-ai.github.io/bantham/forecasts/): quantiles, paths, and what each is for | [Benchmarks](https://digilab-ai.github.io/bantham/benchmarks/): accuracy, calibration of the paths, and speed |
| [Events](https://digilab-ai.github.io/bantham/events/): turning engineering questions into probabilities | [The ONNX contract](https://digilab-ai.github.io/bantham/onnx-contract/): serving Bantham from anything that runs ONNX |
| [Hard constraints](https://digilab-ai.github.io/bantham/constraints/): floors, ceilings and rate limits, per asset | [API reference](https://digilab-ai.github.io/bantham/api/): the public classes and modules, in one place |

## Inputs

| Input | Shape | Known over | Example |
|---|---|---|---|
| `context` (the targets) | `(B, V, T)` | the past | flow and level at a gauge |
| `past_covariates` | `(B, Cp, T)` | the past only | observed rainfall |
| `known_covariates` | `(B, Ck, T + H)` | past and horizon | a weather forecast, a schedule, the calendar |
| `floor`, `ceiling` | scalar, `(V,)` or `(B, V)` | always | 0 for a flow; a rated capacity |

Missing values are `NaN` and stay that way — the model is trained to see gaps, so a dropped sensor reading is a gap, not a zero. Every channel is put on its own scale before it reaches the model and mapped back afterwards, so forecasts come back in the series' own units and bounds in those units travel through exactly. The released graphs say which map they were trained with and the package applies it; the one thing to know is that a covariate that is tiny in its own units is better rescaled first ([inputs](https://digilab-ai.github.io/bantham/inputs/#units-do-not-matter)). From a DataFrame:

```python
from bantham import build_context
ctx = build_context(df, target=["flow", "level"], past=["rain_obs"], known=["rain_fcst"],
                    id_column="site", timestamp_column="time", prediction_length=64,
                    future_df=rain_forecast, calendar=True, infer_floor=True)
fc = model.forecast(ctx)                    # ctx.future_timestamps labels the result
```

Also in [`bantham.context`](https://digilab-ai.github.io/bantham/inputs/): `stack_series` (ragged arrays to `(B, V, T)`), `calendar_features`, `regularise` (irregular rows onto a regular grid), `infer_bounds`, `backtest_windows` (rolling origins over your own record, to score before you trust).

## What is in the box

- **`Forecaster`** — loads the graph, prepares the inputs, decodes quantiles and joint sample paths in the series' units; any horizon, with paths rolled out one by one past the model's native 64 steps. [Quickstart](https://digilab-ai.github.io/bantham/quickstart/), [long horizons and performance](https://digilab-ai.github.io/bantham/runtime/)
- **Guides** — each model's pre-trained guide is inside the graph that loads by default, so a guided forecast is the same call and needs no extra code; `fc.guide_weights` and `fc.guide_spread` report what it decided. `guided=False` loads the backbone alone. [The models](https://digilab-ai.github.io/bantham/models/)
- **Events** — `above`, `below`, `between`, `rises_by`, `peak`, `total`, …, with `for_at_least`, `within`, `during`, `&`, `|`, `~`: engineering questions as probabilities, read off the joint paths. [Events](https://digilab-ai.github.io/bantham/events/)
- **Hard constraints** — a floor and ceiling per target (or per series and target), enforced inside the graph, and a rate limit per step; `Forecast.constrain` tightens them per asset without re-running the model. [Hard constraints](https://digilab-ai.github.io/bantham/constraints/)
- **The maximum-entropy tilt** — fold what the site knows into the forecast cloud with the smallest possible change: `event_probability(above("temp", alarm).for_at_least(4), 0.02)`, `expected(total("energy"), 410)`. Exact, convex, and it reports when what you asked for is not reachable. [The maximum-entropy tilt](https://digilab-ai.github.io/bantham/maxent/)
- **Proper scores** — CRPS (fair and weighted), pinball loss, coverage, width and skill against a baseline, per forecast point so they can be cut by asset, channel or lead time.
- **The calls other libraries make** — `forecast(...)` as Timestral; `predict_quantiles(...)` and `predict_df(...)` as Chronos-2; `to_gluonts_predictor(...)` for GIFT-Eval; an fev-bench adapter. [Coming from another model](https://digilab-ai.github.io/bantham/migrating/)
- **A CLI** — `bantham info` and `bantham forecast` for a CSV in, quantiles out.

The graph's inputs and outputs are a documented contract — [the ONNX contract](https://digilab-ai.github.io/bantham/onnx-contract/) — so Bantham can be served from any ONNX Runtime binding, not only this package.

## Coming from another model

| You call | Timestral | Chronos-2 | Bantham |
|---|---|---|---|
| load | `TimestralForecaster.from_pretrained(id)` | `Chronos2Pipeline.from_pretrained(id)` | `Forecaster.from_pretrained(id)` |
| arrays | `forecast(context, prediction_length, observation_mask, past_covariates, known_covariates)` | `predict_quantiles(inputs, prediction_length, quantile_levels)` | both |
| DataFrame | — | `predict_df(df, future_df, prediction_length, id_column, timestamp_column, target)` | same |
| output | `Forecast.quantiles (B, V, H, Q)`, `.median` | `(quantiles, mean)` | `.quantiles`, `.median`, `.mean`, `.paths`, `.prob(event)` |

## Models

Bantham is a surf beach in Devon. Version 0 is a set of two models, named by their size, each in its own repo on the Hugging Face Hub.

| Model | Parameters | Graph, guided · backbone | Context | Horizon | Weights |
|---|--:|--:|--:|--:|---|
| **Bantham-1.2M** | 1.2M | 6.5 MB · 5.7 MB | 512 | 64 per pass, longer by rollout | [`digiLab-ai/bantham-1.2M`](https://huggingface.co/digiLab-ai/bantham-1.2M) |
| **Bantham-4.7M** | 4.7M | 20.2 MB · 19.4 MB | 512 | 64 per pass, longer by rollout | [`digiLab-ai/bantham-4.7M`](https://huggingface.co/digiLab-ai/bantham-4.7M) |

Each repo holds two graphs with the same inputs. The one that loads by default carries the model's pre-trained guide; `from_pretrained(repo, guided=False)` loads the backbone alone, which is about twice as fast. How to choose, what the guide does and how the files are laid out: [the models](https://digilab-ai.github.io/bantham/models/). The model cards are in [`hub/`](https://github.com/digiLab-ai/bantham/blob/main/hub/README.md).

Bantham is trained on real engineering and physical time series, physics simulations and synthetic priors — not on the public benchmark collections.

## Results

On 48 test sets of real engineering data (turbomachinery and process plant, batteries, water, wind, power systems and buildings), every model scored on identical windows. CRPS relative to Timestral-5M, geometric mean over the sets; lower is better.

| | Parameters | Backbone | With its pre-trained guide |
|---|--:|--:|--:|
| **Bantham-1.2M** | 1.2M | ×0.974 | ×0.932 |
| **Bantham-4.7M** | 4.7M | ×0.905 | ×0.883 |
| Timestral-5M | 5.2M | ×1.000 | |
| Timestral-28M | 28M | ×0.910 | |

The guide figures are on datasets the guide has not seen. On the same sets, every value on the backbones' sample paths is inside its physical bounds, and the 90% interval of the paths covers a median of 90.8% (1.2M) and 90.4% (4.7M) of outcomes. One guided forecast of a single signal with 32 paths takes 55 ms (1.2M) and 118 ms (4.7M) in ONNX Runtime on one CPU thread.

The full comparison, the method and a worked example are in the technical report (arXiv link to follow). What is measured and how: [benchmarks](https://digilab-ai.github.io/bantham/benchmarks/). Bantham is not a general-purpose forecaster: series with no physical process behind them, such as retail sales or web traffic, are not what it was trained for.

## The Uncertainty Engine

Bantham is the open model. The pre-trained guides, the hard projection, the events and the maximum-entropy tilt in this package are the inference-time steps that need nothing but the released graphs. digiLab's [Uncertainty Engine](https://digilab.ai) is where Bantham does the rest of its work: guides fitted to your own asset or trained towards a goal, guided inference-time reasoning that reshapes the predictive under soft constraints (the method of our NeurIPS paper, [Boosting Inference with Guided Reasoning](https://arxiv.org/abs/2605.25230)), per-asset fine-tuning, calibration and drift assurance, and fleet-scale deployment. If you are putting a forecast in front of a decision that matters, start there: [Bantham and the Uncertainty Engine](https://digilab-ai.github.io/bantham/uncertainty-engine/).

## Citing

A. Corbett, T. Dodwell and C. Van den Elsen, *Bantham: a set of small probabilistic forecasters for engineering time series*, digiLab technical report, December 2026. The arXiv link will be added here and to [`CITATION.cff`](https://github.com/digiLab-ai/bantham/blob/main/CITATION.cff) when the report is posted.

## Licence

Apache License 2.0 — code and weights. See [`LICENSE`](https://github.com/digiLab-ai/bantham/blob/main/LICENSE) and [`NOTICE`](https://github.com/digiLab-ai/bantham/blob/main/NOTICE).

Bantham is a [digiLab](https://digilab.ai) model, built in Bristol and Exeter.
