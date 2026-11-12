# Benchmarks

## Inference performance

```sh
poetry run python benchmarks/inference.py --output /tmp/inference.json
poetry run python benchmarks/inference.py --model /path/to/bantham.onnx --threads 1
poetry run python benchmarks/inference.py --profile /tmp/inference.prof
```

The default builds a persistence stand-in with 512 context steps, a 64-step
horizon and 128 paths. It measures warm end-to-end inference for individual and
batched series, short horizons, quantiles alone and long-horizon rollout, with
past and known covariates. Loading the model and preparing the caller's arrays
are outside the timer. JSON includes median and p95 latency and, in a separate
call, the peak Python/NumPy allocations tracked by `tracemalloc`; this excludes
ONNX Runtime's native allocations and is not process RSS.

These stand-in measurements describe the serving pipeline. Use `--model` to
measure the trained export before drawing conclusions about model latency.
The initial optimization results and remaining opportunities are recorded in
[`inference-performance.md`](inference-performance.md).

## Forecast quality

One script per public collection, each writing a CSV of per-window scores
(`dataset, window, target, step, crps, pinball, covered_90, width_90, violation`)
from which every table in [`docs/benchmarks.md`](../docs/benchmarks.md) is built.
The scripts land with the weights.

What is fixed now is the protocol — zero-shot, held-out collections, the scores
and the baselines — which is written up in `docs/benchmarks.md`. The scoring
functions the scripts use are the package's own (`bantham.crps`, `bantham.pinball`,
`bantham.coverage`, `bantham.interval_width`, `Forecast.violation_rate`), so a
number you compute with them on your own data is comparable with ours.
