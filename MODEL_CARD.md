---
license: apache-2.0
library_name: bantham
pipeline_tag: time-series-forecasting
tags:
  - time-series
  - forecasting
  - foundation-model
  - probabilistic-forecasting
  - uncertainty-quantification
  - engineering
  - onnx
---

# Bantham

**digiLab's small zero-shot time-series foundation model for engineering and physical systems.**

Bantham forecasts several channels of one asset at once — targets, covariates
observed only up to now, and covariates known over the horizon — and returns
quantiles and sample paths in the series' own units, inside the physical limits
you give it. It is ~1.2M parameters and runs on a CPU through ONNX Runtime.

- **Code:** [github.com/digiLab-ai/bantham](https://github.com/digiLab-ai/bantham)
- **Install:** `pip install "bantham[hub]"`
- **Licence:** Apache-2.0, code and weights
- **Paper:** technical report, to follow on arXiv

## Files

| file           | what                                                              |
|----------------|-------------------------------------------------------------------|
| `bantham.onnx` | the graph, with its spec in the metadata                          |
| `config.json`  | the same spec as JSON, for tooling that cannot read ONNX metadata |

The inputs and outputs are a documented contract:
[docs/onnx-contract.md](https://github.com/digiLab-ai/bantham/blob/main/docs/onnx-contract.md).

## Use

```python
import bantham
from bantham.events import above

model = bantham.Forecaster.from_pretrained("digiLab-ai/bantham")
fc = model.forecast(context, prediction_length=64, known_covariates=schedule, floor=0.0)
fc.median, fc.interval(0.9), fc.paths                # (B, V, H), a band, (B, S, V, H) joint paths
fc.prob(above(0, 80.0).for_at_least(6))              # P(six consecutive steps above 80)
```

The same calls as Timestral (`forecast(context, prediction_length, observation_mask,
past_covariates, known_covariates)`) and Chronos-2 (`predict_quantiles`, `predict_df`);
a GluonTS predictor for GIFT-Eval. Docs: quickstart, inputs, events, constraints, the
maximum-entropy tilt, migrating, in the GitHub repo.

## Model

| | |
|---|---|
| parameters | ~1.2M |
| context length | 512 steps |
| horizon | 64 steps per pass; longer horizons roll out along the sample paths |
| outputs | quantiles at eleven levels (0.05, 0.1, 0.2, …, 0.9, 0.95); joint sample paths; score heads |
| channels | any number of targets, past-only and known-future covariates |
| bounds | a floor and ceiling per target, enforced inside the graph |
| runtime | ONNX Runtime, CPU (no PyTorch) |

A two-lane recursive forecaster: a quantile lane for a one-pass forecast and a
path lane that draws sample paths, both from one set of weights. Every window is
put on its own scale per channel before the model sees it, so a forecast does not
depend on the series' units and there is nothing to configure.

The weights were trained with a per-window scale whose floor was fixed in the
series' own units (`sqrt(var + 0.5²)`), which squashes series that vary by much
less than half a unit. The package serves them with a unit-free scale instead
(the context's standard deviation times `sqrt(1 + 0.5²)`); `scaling="absolute"`
restores the training map, for reproducing training-time evaluations.

## Training data

Bantham is pretrained on real engineering and physical time series, physics
simulations and synthetic priors. Public benchmark collections are excluded from
training as whole datasets. The technical report lists the sources.

## Evaluation

Zero-shot against Timestral and the other leading open time-series foundation
models on public benchmark sets held out of training; CRPS, coverage and width of
the 90% interval, violation rate against physical limits, and size and latency.
Protocol: [docs/benchmarks.md](https://github.com/digiLab-ai/bantham/blob/main/docs/benchmarks.md).
Numbers land with the weights.

## Intended use and limits

Bantham is built for engineering and physical series — sensors on assets, process
variables, environmental measurements — sampled on a regular grid. It is a
zero-shot model: it has not seen your asset. It forecasts 64 steps in one pass and
rolls longer horizons out along its sample paths. It does not read timestamps,
holidays or text (the calendar reaches it only as a known covariate). It should not be the only
thing between a forecast and a safety decision; see the note on the Uncertainty
Engine in the repository's README.

## Citation

To follow with the arXiv report. Authors: Tim Dodwell and Andrew Corbett,
digiLab and the University of Bristol.
