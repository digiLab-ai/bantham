# Reading a forecast

`forecast` returns a `Forecast`: the quantile lane, the joint sample paths, and everything derived from them.

| Attribute | Shape | What |
|---|---|---|
| `quantiles` | `(B, V, H, Q)` | the quantile lane at `levels` (0.05, 0.1, 0.2, …, 0.9, 0.95) |
| `levels` | tuple | the `Q` levels along the last axis |
| `paths` | `(B, S, V, H)` | joint sample paths: consistent across targets and through time |
| `samples` | `(B, V, H, S)` | the same paths in Toto's layout |
| `weights` | `(B, S)` | path weights; uniform until a tilt reweights them |
| `median`, `mean` | `(B, V, H)` | the 0.5 quantile; the weighted path mean |
| `quantile(q)` | `(B, V, H)` | any level: interpolated between emitted levels, read off the paths outside them |
| `interval(0.9)` | 2 × `(B, V, H)` | a central band |
| `path_quantiles(levels)` | `(B, V, H, n)` | quantiles of the (weighted) path cloud |
| `lower`, `upper` | `(B, V)` | the bounds the forecast was made under |
| `last_observed` | `(B, V)` | each target's last observed value, the anchor for a rate limit |
| `scores` | `(B, n_heads)` | the graph's score heads, when it has them |
| `target_names` | tuple | names for events |

Methods: `prob(event)`, `prob_by(condition)`, `first_time(condition)`, `exceedance(threshold, variate)` ([events](events.md)); `constrain(lower, upper, max_change)` ([constraints](constraints.md)); `tilt(constraints)` ([maxent](maxent.md)); `violation_rate()`; `resample(n)` for equal-weight paths after a tilt; slicing `fc[0]`, `fc[2:5]`, and `len(fc)`.

`B` series, `V` targets, `H` horizon steps, `S` paths, `Q` levels.

## Quantiles or paths?

The quantile lane is the model's direct, one-pass answer to "how high could it be at each step?", calibrated level by level. The path lane draws whole futures. A 95th percentile at every step is not a path anything will follow, so questions about *duration* (will it stay above the limit all afternoon?), *coincidence* (will both pumps be overloaded at once?) and *timing* (how soon?) need the paths — that is what [events](events.md) are for. Read the band from `quantiles` and the risk from `paths`.

Beyond the model's native horizon the quantile lane does not exist; there `quantiles` are read off the rolled-out path cloud ([long horizons](runtime.md)).

## Labelling

A `Context` from `build_context` carries the horizon's clock:

```python
import pandas as pd
out = pd.DataFrame({
    "time": ctx.future_timestamps[0],
    "p50": fc.median[0, 0],
    "p05": fc.quantile(0.05)[0, 0],
    "p95": fc.quantile(0.95)[0, 0],
})
```

Or let `model.predict_df(...)` return the long DataFrame directly, one row per id, timestamp and target with `predictions`, `mean` and a column per level.

## A cloud from somewhere else

`Forecast.from_paths(paths, target_names=...)` wraps any `(B, S, V, H)` sample cloud — an ensemble, a simulator, another model — so the events, the tilt and the scores apply to it too.
