# The maximum-entropy tilt

## Why

The path lane gives you a cloud: `K` sample paths per window, an empirical
predictive distribution. Two things are regularly true of it in practice.

First, you know something the model does not. Years of records say the alarm
limit is exceeded on 2% of shifts at this site; the schedule says mean demand over
the next shift is 340 units; the operator says a 90% interval on this asset has
historically covered about 90%. None of that is in the window.

Second, the cloud's tails are noisy. With 64 paths a 2% event is one path or
none, and the 98th percentile read off the cloud wanders from one seed to the
next far more than the median does.

The tilt fixes both with one operation: it reweights the paths so that the cloud
satisfies what you know, changing it as little as possible.

## What

Given base weights `w⁰` (uniform unless the graph says otherwise), feature
functions `g_j` of a path and target values `c_j`, find weights

    w_k ∝ w⁰_k · exp(λ · g(x_k))      such that    Σ_k w_k g_j(x_k) = c_j   for every j.

This is the distribution closest to `w⁰` in Kullback–Leibler divergence among all
those satisfying the constraints — the maximum-entropy solution, equivalently the
exponential tilting of the cloud. The multipliers `λ` minimise the convex dual

    ψ(λ) = log Σ_k w⁰_k exp(λ · g_k) − λ · c,

whose gradient is the constraint residual `E_w[g] − c` and whose Hessian is the
covariance of `g` under `w`. A damped Newton iteration converges in a handful of
steps; `bantham.maxent.tilt` runs it vectorised over the batch.

A target the cloud cannot reach by reweighting — a mean beyond the paths' range,
an exceedance probability for a level no path exceeds — is **infeasible**, and the
solve says so (`InfeasibleConstraint`) rather than returning a bad fit. That is a
feature: it tells you the model's cloud and your knowledge disagree about what is
possible, which is worth knowing.

## How

```python
from bantham import event_probability, expected, exceedance, mean_at
from bantham.events import above, total

tilted, info = fc.tilt([
    event_probability(above("temp", alarm).for_at_least(4), 0.02),  # P(an hour over the alarm) = 2%
    expected(total("energy", 0, 24), 410.0),                        # day-one energy = 410
    mean_at(target=0, step=0, value=last_reading),                  # continuity with the present
])

info.converged      # per series
info.ess            # effective sample size: how many paths the cloud is still worth
info.kl             # how far the tilt moved the cloud
info.multipliers    # λ, one per constraint per series

tilted.prob(above("temp", alarm).for_at_least(4))   # 0.02
tilted.path_quantiles([0.05, 0.5, 0.95])            # quantiles of the corrected cloud
bantham.crps(tilted.paths, y, weights=tilted.weights)
```

The constraints that read best are built from [events](events.md):
`event_probability(event, p)` pins the probability of any event — a sustained
exceedance, a joint condition, a peak over a level — and `expected(feature, value)`
pins the expectation of any feature of the path (`peak`, `total`, `mean`, …).
Variates are named by the forecast's `target_names`. The step-wise constructors
pin a **mean** (`mean_at`), an **exceedance probability** (`exceedance`), a
**quantile** (`quantile_at`, i.e. `P(x ≤ v) = q`) or an **interval's coverage**
(`interval_coverage`) at one horizon step of one target. A target may be one
number for every series or an array of one per series. Any function of the paths
is a valid feature: `Constraint(feature, target)` with `feature(paths) -> (B, S)`
over paths `(B, S, V, H)`.

Keep an eye on the effective sample size. A tilt that moves a 64-path cloud to an
ESS of 6 has met the constraint by leaning on six paths; it is exact, but the
cloud now says less than it did. More paths (`num_paths=512`), or a less extreme
target, is the cure. `Forecast.resample` draws equal-weight paths from the tilted
cloud for tools that expect plain samples.

## Where it stops

The tilt changes the *weights* of the paths, never the paths themselves. It can
move probability toward paths the model already drew; it cannot invent a path the
model did not. For constraints that should change what the model draws — steering
the recursion, not reweighting its output — the Uncertainty Engine's guided
inference is the tool: there a potential like the ones here is applied *during*
sampling, with resampling, so the cloud is regenerated where the constraint wants
it rather than thinned. See [uncertainty-engine.md](uncertainty-engine.md).
