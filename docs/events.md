# Events

An event is a yes/no question about one path. Bantham answers it on every sample path and adds up the weights, so `fc.prob(event)` is a probability per series. Build an event in two steps: **a condition** (true or false at each step) and **when** it has to hold.

```python
from bantham.events import above, below, between, rises_by, peak, trough, total, mean, final

hot = above("temp", 80)                 # a condition
fc.prob(hot)                            # used alone: at some step of the horizon
fc.prob(hot.for_at_least(6))            # for 6 consecutive steps
```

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
# Transformer: hot-spot over 98 °C for two hours in the next day, or any step over 110 °C
risk = above("hot_spot", 98).during(0, 24).for_at_least(2) | above("hot_spot", 110)

# River gauge: level over the flood mark while flow is still rising
flood = above("level", 3.1) & rises_by("flow", 5, over=2)

# Battery: state of charge never falls below 20% across the shift
safe = ~below("soc", 0.2).anywhere()

# Wind farm: a day's energy below contract
short = total("power", 0, 144) < 2_400
```

## Events drive the tilt too

The same objects say what the site knows ([maxent](maxent.md)):

```python
from bantham import event_probability, expected
tilted, info = fc.tilt([
    event_probability(above("temp", 80).for_at_least(6), 0.05),   # P(sustained overheat) = 5%
    expected(total("energy", 0, 24), 410.0),                      # day-one energy = 410
])
```

## Writing your own

Anything you can compute on the paths works: `event(lambda p: (p[0] - p[1]).max(0) > 15)` takes one series' paths `(V, H, S)` and returns `(S,)` booleans; so does a bare callable passed to `prob`. Prefer the builders where they fit: they read better and know your target names.
