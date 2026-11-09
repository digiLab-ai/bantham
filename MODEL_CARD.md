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
model = bantham.Forecaster.from_pretrained("digiLab-ai/bantham")
fc = model.forecast(window, roles=["target", "future"], lower=[0.0, None])
fc.median, fc.interval(0.9), fc.paths
```

## Model

| | |
|---|---|
| parameters | ~1.2M |
| context length | lands with the weights |
| horizon | lands with the weights |
| outputs | quantiles at fixed levels; sample paths; score heads |
| channels | any number, any mix of roles |
| runtime | ONNX Runtime, CPU |

A two-lane recursive forecaster: a quantile lane for a one-pass forecast and a
path lane that draws sample paths, both from one set of weights. Every window is
put on its own scale per channel before the model sees it, so there is nothing to
configure for units or magnitudes.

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
zero-shot model: it has not seen your asset. It forecasts up to its horizon in one
pass. It does not read timestamps, holidays or text. It should not be the only
thing between a forecast and a safety decision; see the note on the Uncertainty
Engine in the repository's README.

## Citation

To follow with the arXiv report. Authors: Tim Dodwell and Andrew Corbett,
digiLab and the University of Bristol.
