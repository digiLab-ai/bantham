# Hard constraints

A pump's flow is not negative. A tank holds no more than its volume. A valve does
not travel faster than its actuator. These are not statistical regularities for a
model to learn; they are facts, and a forecast that breaks one is wrong whatever
its CRPS says. Bantham treats them as such.

## Inside the graph

```python
fc = model.forecast(ctx, 48, floor=0.0, ceiling=rated)        # per target: floor=[0.0, None]; per series: (B, V) arrays
```

The floor and ceiling you pass go into the graph in scaled units.
The path lane's head decodes every sample path and projects it onto
`[floor, ceiling]` before it leaves the model, so the paths are admissible by
construction — there is no post-hoc clip hiding a model that wanted to go
negative. The quantile lane is a one-pass forecast and is clipped on the way out
in the same way.

Because each channel's scaling is affine and monotone, a bound in the series'
units is the same bound in scaled units. Nothing is lost in the translation.

## After the graph

`Forecast.constrain` re-applies or tightens the constraints without re-running the
model:

```python
fc = fc.constrain(
    lower=[0.0],                 # per target, series units; None for none; or a (B, V) array
    upper=[tank_volume],
    max_change=[max_ramp_rate],  # per step; applies to the sample paths
)
```

- **Bounds** are applied by clipping — the forecast moves the least distance
  needed to be admissible and nothing else about it changes. On a forecast that
  already satisfies them it is the identity.
- **Rate limits** are applied sequentially along the horizon: each step is clipped
  to within `max_change` of the (already limited) step before it, the first step
  against the target's last observed value (`Forecast.last_observed`). This is a
  projection too, in the sense that a path that already satisfies the limit is
  untouched.

`Forecast.violation_rate()` reports the fraction of forecast values outside the
bounds the forecast carries, per target — a check that should read zero.

Over a horizon longer than the model's native one, the bounds hold on every
rolled-out step too: each shot of the rollout projects inside the graph as the
first did ([long horizons](runtime.md)).

## What a projection does not do

Clipping a path at a ceiling piles probability mass on the ceiling. For a hard
physical limit that is exactly right: the tank *is* full. For a *soft* limit — an
operating envelope that is usually but not always respected, an alarm threshold
that is costly rather than impossible to cross — a projection is the wrong tool,
because the constraint should reshape the predictive rather than truncate it.
That is what the Uncertainty Engine's guided inference does: constraints become
potentials that weight and steer the model's recursion, and a problem-specific
guide can be composed with them. See [uncertainty-engine.md](uncertainty-engine.md).

The maximum-entropy tilt in this package sits between the two: it reshapes the
cloud by reweighting it, exactly and with the least change, to match a known
probability or mean — see [maxent.md](maxent.md).
