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
| `path_interval(0.9)` | 2 × `(B, V, H)` | central pointwise intervals from the current weighted paths |
| `event_probability(event)` | `(B,)` | weighted probability of a statistical event across targets and time |
| `lower`, `upper` | `(B, V)` | the bounds the forecast was made under |
| `last_observed` | `(B, V)` | each target's last observed value, the anchor for a rate limit |
| `scores` | `(B, n_heads)` | the graph's score heads, when it has them |
| `target_names` | tuple | names for events |

Methods: `prob(event)`, `prob_by(condition)`, `first_time(condition)`, `exceedance(threshold, variate)` ([events](events.md)); `constrain(lower, upper, max_change)` ([constraints](constraints.md)); `tilt(constraints)` ([maxent](maxent.md)); `violation_rate()`; `resample(n)` for equal-weight paths after a tilt; slicing `fc[0]`, `fc[2:5]`, and `len(fc)`.

`B` series, `V` targets, `H` horizon steps, `S` paths, `Q` levels.

## Quantiles or paths?

The quantile lane is the model's direct, one-pass estimate of marginal quantiles. Its calibration must be measured on held-out outcomes. The path lane draws whole futures. Questions about *duration* (will it stay above the limit all afternoon?), *coincidence* (will both pumps be overloaded at once?) and *timing* (how soon?) need the paths — that is what [statistical events](events.md) are for.

Beyond the model's native horizon the quantile lane does not exist; there `quantiles` are read off the rolled-out path cloud ([long horizons](runtime.md)).

`path_interval(coverage)` always uses the current path weights. It uses the same midpoint interpolation as `path_quantiles` (NumPy's `hazen` convention for uniform weights). These are pointwise quantiles: a 90% interval at each step is neither a 90% simultaneous band nor a guarantee of observed coverage.

After a tilt, `event_probability`, `prob` and `path_interval` reflect the new weights. The stored `quantiles` do not change, including those originally computed by `from_paths` or rollout. Consequently, `median` and `interval` at stored levels retain their previous values. `quantile` can fall back to current path quantiles outside its stored range; use `path_interval` when the entire summary should describe the weighted cloud.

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
