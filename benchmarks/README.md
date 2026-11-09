# Benchmarks

One script per public collection, each writing a CSV of per-window scores
(`dataset, window, target, step, crps, pinball, covered_90, width_90, violation`)
from which every table in [`docs/benchmarks.md`](../docs/benchmarks.md) is built.
The scripts land with the weights.

What is fixed now is the protocol — zero-shot, held-out collections, the scores
and the baselines — which is written up in `docs/benchmarks.md`. The scoring
functions the scripts use are the package's own (`bantham.crps`, `bantham.pinball`,
`bantham.coverage`, `bantham.interval_width`, `Forecast.violation_rate`), so a
number you compute with them on your own data is comparable with ours.
