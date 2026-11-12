# API reference

Every public object carries a numpy-style docstring; `help()` is the long form. `B` series, `V` targets, `H` horizon steps, `S` paths, `Q` levels.

## `bantham.Forecaster`

- `Forecaster.from_pretrained(source="digiLab-ai/bantham", *, revision=None, device=None, providers=None, threads=None, cache_dir=None, scaling=None)` — a `.onnx` file, a directory holding `bantham.onnx`, or a Hub repo id. `scaling` is `"relative"` (the default: forecasts do not depend on the series' units) or `"absolute"` (the map the weights were trained with, for reproducing training-time evaluations); see [inputs](inputs.md#units-do-not-matter).
- `forecast(context, prediction_length=None, observation_mask=None, past_covariates=None, known_covariates=None, *, floor=None, ceiling=None, num_paths=None, seed=None, batch_size=256, target_names=None) -> Forecast` — Timestral's positional arguments; `context` is `(B, V, T)`, `(B, T)`, `(T,)` or a `Context`; any horizon.
- `forecast_window(values, roles, *, lower=None, upper=None, horizon=None, num_paths=None, seed=None) -> Forecast` — one graph pass on an assembled window `(length, channels)`, a batch of them, or a `Window`.
- `predict_quantiles(inputs, prediction_length, quantile_levels=(0.1, 0.5, 0.9), **kw) -> (quantiles, means)` — Chronos-2's call.
- `predict_df(df, future_df=None, prediction_length=None, *, id_column="item_id", timestamp_column="timestamp", target="target", quantile_levels=(0.1, 0.5, 0.9), **kw) -> DataFrame` — Chronos-2 / AutoGluon's call.
- `to_gluonts_predictor(prediction_length, num_paths=128, batch_size=256, **kw)` — a GluonTS predictor.
- `spec: ModelSpec`, `runtime: OnnxRuntime`, `scaling`, `has_paths`; `quantile_levels`, `max_context`, `native_horizon`, `patch_size`, `supports_covariates`, `supports_known_covariates`.

## `bantham.Forecast`

Attributes `quantiles (B, V, H, Q)`, `levels`, `paths (B, S, V, H)`, `samples (B, V, H, S)`, `weights (B, S)`, `scores`, `targets`, `lower (B, V)`, `upper (B, V)`, `last_observed (B, V)`, `target_names`; `n_windows`, `n_targets`, `horizon`, `n_paths`.

- `quantile(level, *, interpolate=True)`, `median`, `mean`, `interval(coverage)`, `path_quantiles(levels=None)`.
- `path_interval(coverage) -> (lower, upper)` — central pointwise intervals from the current weighted paths, each `(B, V, H)`; coverage strictly between zero and one.
- `event_probability(event) -> (B,)` — a named event/condition or a batch callable `(B, S, V, H) -> (B, S)` Boolean; uses normalised current path weights. `prob(fn)` retains its per-series callable layout `(V, H, S) -> (S,)`.
- `prob(event)`, `prob_by(condition)`, `first_time(condition)`, `exceedance(threshold, variate=0, *, anywhere=True)`, `resample(n=None, seed=None)`.
- `constrain(lower=None, upper=None, *, max_change=None) -> Forecast`, `tilt(constraints, **kw) -> (Forecast, TiltResult)`, `violation_rate()`.
- `Forecast.from_paths(paths, *, weights=None, levels=..., target_names=(), lower=None, upper=None)`; `fc[i]`, `len(fc)`.

## `bantham.context`

`Context(context, past_covariates, known_covariates, floor, ceiling, prediction_length, item_ids, target_names, past_names, known_names, timestamps, future_timestamps)` with `as_kwargs()`, `describe()`, `n_series`, `n_targets`, `length`; `build_context(df, target, *, past=(), known=(), id_column=None, timestamp_column="timestamp", prediction_length=64, future_df=None, context_length=512, calendar=False, floor=None, ceiling=None, infer_floor=False)`; `stack_series(series, length=None, *, align="right")`; `calendar_features(timestamps, prediction_length=0, features=("hour", "dow", "doy"), freq=None)`; `future_index(timestamps, prediction_length, freq=None)`; `regularise(df, timestamp_column="timestamp", freq=None, id_column=None, agg="mean")`; `infer_bounds(context, *, nonnegative=True, ceiling_from_max=None)`; `backtest_windows(y, context_length, prediction_length, stride=None, *, past=None, known=None, target_names=())`.

## `bantham.events`

Conditions `above(v, x)`, `below(v, x)`, `between(v, lo, hi)`, `rises_by(v, amount, over=1)`, `condition(fn)`, combined with `& | ~`, restricted with `.during(a, b)`; qualifiers `.anywhere()`, `.everywhere()`, `.at(h)`, `.within(a, b)`, `.for_at_least(k)`, `.count_at_least(k)` make an `Event`; events combine with `& | ~`; `event(fn)`, `as_event(x)`. Features `peak`, `trough`, `total`, `mean` (each `(v, start=0, stop=None)`), `final(v)`, `at_step(v, step)`, compared with `> >= < <=`.

## `bantham.constraints`

`Bounds(lower, upper)`, `RateLimit(max_change)`, `project_quantiles`, `project_paths`, `rate_limit_paths`, `violation_rate`.

## `bantham.maxent`

`tilt(paths, constraints, *, weights=None, names=None, tol=1e-8, max_iter=100, ridge=1e-12, strict=True) -> TiltResult`; constructors `event_probability(event, p)`, `expected(feature, value)`, `mean_at(target, step, value)`, `exceedance(target, step, threshold, probability)`, `quantile_at(target, step, level, value)`, `interval_coverage(target, step, lower, upper, probability)`; `Constraint(feature, target, name, named)`, `InfeasibleConstraint`, `TiltResult` (`weights`, `multipliers`, `achieved`, `residual`, `converged`, `iterations`, `kl`, `ess`), `effective_sample_size`, `weighted_quantiles`.

## `bantham.scoring`

`crps(paths, y, *, weights=None)`, `pinball(quantiles, levels, y)`, `coverage(lower, upper, y)`, `interval_width(lower, upper)` — each per forecast point `(B, V, H)` — and `skill(score, reference)` in percent.

## `bantham.adapters`

`chronos.from_chronos_inputs`, `pandas.predict_df`, `gluonts.BanthamPredictor`, `fev.predict_fev_window`.

## Lower level

`bantham.spec.ModelSpec` (the graph's metadata), `bantham.runtime.OnnxRuntime`, `bantham.scaling.scale_windows` / `ScaledWindows` (`scaling="relative"` or `"absolute"`, `clip=30`), `bantham.tokens.patchify`, `bantham.windows.Window` / `stack`, `bantham.hub.resolve`, `bantham.synthetic.persistence_graph` / `default_spec`, and the CLI `bantham info` / `bantham forecast` (`--scaling`).
