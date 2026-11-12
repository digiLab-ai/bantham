# Statistical events

An engineer's decision often depends on a statistical event: a temperature staying high, two limits being crossed together, or a shift's cumulative demand exceeding a budget. An event is a yes/no question about a whole forecast path. `fc.event_probability(event)` evaluates it on every path and sums their normalised weights, returning one probability per series. `fc.prob(event)` also accepts the same event builders.

Define a threshold, time window, sampling interval and target units before interpreting the probability. Build an event in two steps: **a condition** (true or false at each step) and **when** it has to hold.

```python
from bantham.events import above, below, between, rises_by, peak, trough, total, mean, final

hot = above("temp", 80)                 # a condition
fc.event_probability(hot)                    # used alone: at some step of the horizon
fc.event_probability(hot.for_at_least(6))     # for 6 consecutive steps
```

The named target must be present in `fc.target_names`; use an index for unnamed targets. Six steps represent 90 minutes on a 15-minute grid. The event counts predicted steps; it does not establish what happens between them.

## Conditions

| Builder | True at a step when |
|---|---|
| `above(v, x)` / `below(v, x)` | the variate is over / under `x` |
| `between(v, lo, hi)` | `lo <= variate <= hi` |
| `rises_by(v, d, over=k)` | it climbed more than `d` over the last `k` steps (a ramp) |
| `condition(fn)` | your rule: paths `(V, H, S)` → `(H, S)` bool |

Combine conditions **at the same step** with `&`, `|` and `~`: `above("flow", 120) & below("level", 0.2)` is "high flow and low level at the same time".

Variates are named by the targets of the `Context` the forecast was made from (or `target_names=` on `forecast`), or indexed (`above(0, 80)`) for plain arrays.

## When

| Qualifier | The event happens when the condition holds … |
|---|---|
| `.anywhere()` (the default) | at some step |
| `.everywhere()` | at every step |
| `.at(h)` | at step `h` |
| `.within(a, b)` | at some step in `[a, b)` |
| `.for_at_least(k)` | for `k` consecutive steps: sustained, not a spike |
| `.count_at_least(k)` | on `k` steps in total |

`.during(a, b)` restricts a condition to the steps in `[a, b)` and keeps it a condition, so it chains: `above("temp", 80).during(0, 24).for_at_least(2)` is "two consecutive steps above 80 in the first day".

Combine events with `&`, `|` and `~`: `above("temp", 80).for_at_least(6) | (peak("vib") > 7.1)`.

## Features of a whole path

`peak`, `trough`, `total`, `mean`, `final` and `at_step` (each with optional `start`, `stop`) give one number per path. Compare them to make events (`total("energy") < 400`), or pin their expectation with the tilt (`expected(total("energy"), 410)`).

## Time to threshold

```python
fc.prob_by(above("level", 2.5))      # (B, H): P(it has happened by step h)
fc.first_time(above("level", 2.5))   # (B, S): the first step on each path, -1 if never
fc.exceedance(2.5, "level", anywhere=False)   # (B, H): P(above at each step), the per-step view
```

`prob_by` is the curve to read "how much warning do we have?" from.

## Worked examples

```python
# Transformer on an hourly grid: two consecutive steps over 98 °C in the
# first day, or any forecast step over 110 °C (illustrative operating limits).
risk = above("hot_spot", 98).during(0, 24).for_at_least(2) | above("hot_spot", 110)

# River gauge: level over the flood mark while flow is still rising
flood = above("level", 3.1) & rises_by("flow", 5, over=2)

# Battery: state of charge never falls below 20% across the shift
safe = ~below("soc", 0.2).anywhere()

# Wind farm: 144 ten-minute steps of power in kW, energy below 2,400 kWh.
# total() sums the readings; divide the energy threshold by hours per step.
short = total("power", 0, 144) < 2_400 / (10 / 60)
```

For a custom cumulative event, work in the units of the path values. If target 1 is power in kW sampled every 15 minutes:

```python
p_over_budget = fc.event_probability(lambda p: p[:, :, 1, :].sum(-1) * 0.25 > 10)
```

This asks whether total energy over the horizon exceeds 10 kWh, treating each power sample as the interval's average. If values already represent energy per interval, sum them directly.

### An example with known answers

Run `python examples/statistical_events.py` from an installed checkout. The example wraps four illustrative scenarios with `Forecast.from_paths`; it needs no trained model or network access. Two scenarios contain sustained heat and coincident heat/load limits; two exceed the energy budget.

| Event | Uniform weights | Weights 0.1, 0.2, 0.3, 0.4 |
|---|---:|---:|
| Temperature over 80 °C for two consecutive steps | 0.50 | 0.50 |
| Temperature over 80 °C and power over 10 kW at the same step | 0.50 | 0.50 |
| Energy over 10 kWh across four 15-minute steps | 0.50 | 0.70 |

These reference answers verify the event calculations. They are not evidence of model accuracy or calibration.

## Events drive the tilt too

The same objects say what the site knows ([maxent](maxent.md)):

```python
from bantham import event_probability, expected
tilted, info = fc.tilt([
    event_probability(above("temp", 80).for_at_least(6), 0.05),   # P(sustained overheat) = 5%
    expected(total("energy", 0, 24), 410.0),                      # day-one energy = 410
])
tilted.event_probability(above("temp", 80).for_at_least(6))
tilted.path_interval(0.9)     # pointwise intervals using the new weights
```

`fc.event_probability(...)` reads a probability. The top-level `bantham.event_probability(event, probability)` creates a constraint for reweighting. External information must apply to the forecast's conditions; a historical site-wide event rate does not automatically apply to every window. Inspect `info.converged`, `info.residual` and `info.ess` after fitting.

## Writing your own

`event_probability` accepts a callable over the full batch:

```python
# p: (B, S, V, H); return exactly one Boolean per series and path: (B, S).
probability = fc.event_probability(lambda p: (p[:, :, 0] - p[:, :, 1]).max(-1) > 15)
```

Evaluate each event on whole paths before averaging. Multiplying marginal probabilities would assume independence and lose the sampled dependence across signals or time. Callables must not mutate their input.

The existing `fc.prob(fn)` convention remains per series: `fn` accepts `(V, H, S)` and returns `(S,)`. `event(fn)` uses that same convention and can be passed to either probability method. `condition(fn)` accepts `(V, H, S)` and returns `(H, S)`. Numeric outputs, including 0/1 arrays, must be converted to Boolean explicitly; incorrect shapes raise an error rather than broadcasting.

### Weights and validation

Missing weights imply a uniform distribution. Supplied weights must have shape `(B, S)`, be finite and non-negative, and contain positive mass in every row; probability and path-summary methods normalise them. Zero weights contribute no mass. Empty or nonfinite paths are rejected, including nonfinite values on zero-weight paths, so a failed prediction cannot silently become a false event. Invalid `from_paths` inputs are rejected before quantiles are computed.

`path_interval(coverage)` accepts a scalar strictly between zero and one and returns pointwise weighted quantiles. It is not a simultaneous band: use a whole-path event for a question such as staying within limits throughout the horizon. See [Reading a forecast](forecasts.md) for interpolation and the distinction between stored head summaries and current path summaries after a tilt.

### From probability to an assured decision

Probabilities describe the finite sampled predictive distribution. Zero means no positive-weight sample satisfied the event; it does not prove the event impossible. Rare events need sufficient sample support, and reweighting cannot create unobserved scenarios. ESS measures weight concentration, not calibration or the number of distinct tail scenarios.

Validate event probabilities against held-out outcomes for the asset, operating regime and forecast horizon. Check reliability and event scores alongside the costs of missed events and unnecessary interventions. Record the event definition, units, model version, seed, path count and any reweighting when evaluating a decision rule. Assurance comes from that application-specific evidence.
