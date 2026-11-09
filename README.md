# Bantham

**digiLab's small zero-shot time-series foundation model for engineering and physical systems.**
Probabilistic forecasts that respect hard constraints, from a ~1.2M-parameter model served through ONNX Runtime.

Bantham forecasts several channels of one asset at once — a pump's flow and pressure, a transformer's winding and oil temperatures, a river's level and discharge — from a window that carries the recent history of every channel and the future values of the ones that are known ahead (a setpoint, a schedule, a weather forecast). It returns quantiles and sample paths in the series' own units, and it knows that a flow is not negative and a tank does not overfill.

It is small on purpose. A 1.2M-parameter model runs on a CPU in milliseconds, inside the system the data already lives in, with no GPU and no call to anyone's API.

```python
import numpy as np
import bantham

model = bantham.Forecaster.from_pretrained("digiLab-ai/bantham")

# 512 steps of history for two channels: a target and a covariate known ahead.
window = np.column_stack([flow, setpoint])          # (512, 2), NaN where missing
fc = model.forecast(window, roles=["target", "future"], lower=[0.0, None])

fc.median[0, 0]            # (horizon,) the median forecast of `flow`
lo, hi = fc.interval(0.9)  # the central 90% interval
fc.paths[0]                # (n_paths, 1, horizon) sample paths, all >= 0
```

## Install

```sh
pip install bantham            # numpy + onnxruntime
pip install "bantham[hub]"     # + huggingface_hub, to fetch weights by repo id
pip install "bantham[pandas]"  # + Window.from_frame
```

Python 3.11–3.14, on Linux, Windows and Apple Silicon (Intel Macs get the last onnxruntime that supports them). Weights are fetched from the Hugging Face Hub on first use and cached; pass a local path to `from_pretrained` for an air-gapped install.

## What the model sees

A **window** is `(length, channels)` in the series' units, NaN where a value is missing. Each channel has a **role**:

| role       | meaning                                                                 |
|------------|-------------------------------------------------------------------------|
| `target`   | forecast over the horizon; its history is read                          |
| `past`     | a covariate observed only up to now                                     |
| `future`   | a covariate known over the horizon too — fill its horizon rows in       |

`length` is the model's context length (nothing known ahead) or context plus horizon (known-future covariates filled in). A shorter history is accepted and left-padded with gaps — the model is trained to see gaps, so a missing sensor reading is a gap, not a zero.

Every window is put on its own scale per channel before it reaches the model and the forecast is mapped back, so nothing about units or magnitudes needs setting up. Bounds given in the series' units travel through that map exactly. See [`docs/inputs.md`](docs/inputs.md).

## What is in the box

- **`Forecaster`** — loads the graph, prepares windows, decodes quantiles and sample paths in the series' units. [`docs/quickstart.md`](docs/quickstart.md)
- **Hard constraints** — a floor and ceiling per channel, and a rate limit per step, applied as projections. The graph already keeps its sample paths inside the bounds you pass; `Forecast.constrain` lets you tighten them per asset without re-running the model. [`docs/constraints.md`](docs/constraints.md)
- **The maximum-entropy tilt** — fold what you know about an asset into the forecast cloud with the smallest possible change: a known exceedance rate for an alarm limit, a mean set by a schedule, the coverage an interval should have. The solution is exact, convex, and reports when what you asked for is not reachable. [`docs/maxent.md`](docs/maxent.md)
- **Proper scores** — CRPS (fair and weighted), pinball loss, coverage and width, per forecast point so they can be cut by asset, channel or lead time.
- **A CLI** — `bantham info` and `bantham forecast` for a CSV in, quantiles out.

The graph's inputs and outputs are a documented contract — [`docs/onnx-contract.md`](docs/onnx-contract.md) — so Bantham can be served from any ONNX Runtime binding, not only this package.

## Models

Bantham is a surf beach in Devon; the models are sized by the tide.

| model | parameters | context | horizon | weights |
|-------|-----------:|--------:|--------:|---------|
| first release (name to follow) | ~1.2M | lands with the weights | | `digiLab-ai/bantham` |

Bantham is pretrained on real engineering and physical time series, physics simulations and synthetic priors — not on the public benchmark sets it is scored on.

## Benchmarks

We score zero-shot against Timestral and the other leading open time-series foundation models on public benchmark sets that are held out of Bantham's training, and we report the model-size-against-performance picture as well as the headline numbers, because for the systems Bantham is built for the size is the point. Results, protocol and the scripts that produce them: [`docs/benchmarks.md`](docs/benchmarks.md) and [`benchmarks/`](benchmarks/).

## The Uncertainty Engine

Bantham is the open model. The hard projection and the maximum-entropy tilt in this package are the two inference-time steps that need nothing but the forecast cloud. digiLab's [Uncertainty Engine](https://digilab.ai) is where Bantham does the rest of its work: guided inference-time reasoning that reshapes the predictive under soft constraints and problem-specific guides (the method of our NeurIPS paper, [Boosting Inference with Guided Reasoning](https://arxiv.org/abs/2605.25230)), per-asset fine-tuning, calibration and drift assurance, and the larger Bantham models. If you are putting a forecast in front of a decision that matters, start there: [`docs/uncertainty-engine.md`](docs/uncertainty-engine.md).

## Citing

A technical report describing Bantham, its training and its benchmarks accompanies the release; the citation will appear in [`CITATION.cff`](CITATION.cff) when it is on arXiv.

## Licence

Apache License 2.0 — code and weights. See [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE).

Bantham is a [digiLab](https://digilab.ai) model, built in Bristol and Exeter.
