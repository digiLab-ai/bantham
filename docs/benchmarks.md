# Benchmarks

## Inference performance

The source repository includes `benchmarks/inference.py` to measure warm
end-to-end inference latency and peak Python/NumPy allocations:

```sh
poetry run python benchmarks/inference.py --threads 1 --output /tmp/inference.json
poetry run python benchmarks/inference.py --model /path/to/bantham.onnx --threads 1
```

The default uses a synthetic persistence graph to exercise the serving pipeline;
use `--model` for trained-model performance. It covers single and batched series,
short horizons, quantiles only, and long-horizon rollout with different history
lengths. Allocation measurements exclude ONNX Runtime's native allocations and
are collected separately from latency. The source file
`benchmarks/inference-performance.md` records the initial review and measurements.

## Forecast quality

Numbers, protocol and scripts land with the weights. This page fixes the protocol
first, so the numbers mean something when they arrive.

## What we compare

Zero-shot, against Timestral and the other leading open time-series foundation
models, at their published sizes. Bantham is never fine-tuned on a benchmark
before being scored on it, and neither are the comparators.

## What we hold out

The public benchmark collections we score on are **excluded from Bantham's
training data** — as datasets, not just as test splits. Where a public set is
derived from a source that is in the training corpus, the whole source is removed
from training. We say so because the question of whether public time-series
foundation models have seen their benchmarks is a live one, and the only answer
worth giving is one you can check: the list of what Bantham trained on is in the
technical report, and the benchmark sets are not on it.

## What we report

- **CRPS** (the fair estimator on sample paths; the quantile-lane equivalent via
  the mean pinball loss over the released levels), per dataset and aggregated as
  a geometric mean of the ratio to a seasonal-naive baseline, so no one dataset's
  units dominate.
- **Coverage and width** of the central 90% interval, because a sharp forecast
  that misses is not a good forecast.
- **Violation rate** against each dataset's physical limits where it has them,
  which for the systems Bantham is built for is the number an engineer reads
  first.
- **Parameters, latency and memory**: the model-size-against-performance picture,
  on one CPU core, because the size is the point.

## What we do not do

We do not tune to a leaderboard. Live leaderboards are useful as an external
check and we will appear on them, but their datasets lean toward energy and
price series, and a model tuned to win there is not the model an engineer
running a pump needs.

## Reproducing

The `benchmarks/` directory will hold one script per collection, each writing a
CSV of per-window scores from which every table here is built. Until then, the
scoring functions themselves — `bantham.crps`, `bantham.pinball`,
`bantham.coverage`, `bantham.interval_width`, `bantham.skill`,
`Forecast.violation_rate` — are the ones the scripts use, so a result computed
with them on your own data is comparable with ours.

The public harnesses run through the adapters, so a leaderboard number is one
call away from the package:

| Harness | Run with |
|---|---|
| GIFT-Eval, and anything built on GluonTS | `model.to_gluonts_predictor(prediction_length)` |
| fev-bench | `bantham.adapters.fev.predict_fev_window` |
| Chronos-2-style evaluation code | `model.predict_quantiles(inputs, prediction_length)` |
| Your own record | `bantham.backtest_windows(record, context_length, prediction_length)` |

```python
predictor = model.to_gluonts_predictor(prediction_length=48, num_paths=128)
for forecast in predictor.predict(test_data.input):
    ...
```
