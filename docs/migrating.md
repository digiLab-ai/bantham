# Coming from another model

| | Timestral | Chronos-2 | TimesFM 2.5 | Toto | Bantham |
|---|---|---|---|---|---|
| Load | `TimestralForecaster.from_pretrained(id)` | `Chronos2Pipeline.from_pretrained(id)` | `from_pretrained(id)` + `compile(ForecastConfig)` | `Toto.from_pretrained(id)` + `TotoForecaster` | `Forecaster.from_pretrained(id)` |
| Arrays | `forecast(context, prediction_length, observation_mask, past_covariates, known_covariates)` | `predict_quantiles(inputs, prediction_length, quantile_levels)` | `forecast(horizon, inputs)` | `forecast(MaskedTimeseries, ...)` | `forecast(...)` as Timestral; `predict_quantiles(...)` as Chronos-2 |
| DataFrame | — | `predict_df(df, future_df, ...)` | — | — | `predict_df(...)` |
| Output | quantiles `(B, V, H, Q)` | `(quantiles, mean)` | `(point, quantiles)` | samples `(B, V, H, S)` | `quantiles`, `median`, `mean`, `paths` / `samples`, and `prob(event)` |

## From Timestral

Same positional arguments and shapes. Change the import and the class:

```diff
- from timestral import TimestralForecaster
- model = TimestralForecaster.from_pretrained("...")
+ from bantham import Forecaster
+ model = Forecaster.from_pretrained("digiLab-ai/bantham-1.2M")
  fc = model.forecast(context, 64, past_covariates=p, known_covariates=k)
  fc.quantiles, fc.median
```

Timestral's `clip_nonnegative=True` becomes `floor=0.0` (or `infer_bounds`), enforced inside the graph rather than clipped afterwards. `model.quantile_levels`, `max_context` and `native_horizon` carry the same names.

## From Chronos-2

```python
quantiles, mean = model.predict_quantiles(inputs, prediction_length=24, quantile_levels=[0.1, 0.5, 0.9])
pred_df = model.predict_df(df, future_df=future_df, prediction_length=24,
                           id_column="id", timestamp_column="timestamp", target="target")
```

The dict format is Chronos-2's: `{"target", "past_covariates", "future_covariates"}`, with a covariate that appears in both dicts known over the horizon. Levels outside the model's emitted range are read off the sample paths.

## From Toto or other sample-based models

`fc.samples` is `(B, V, H, S)` as in Toto (`fc.paths` is the same cloud as `(B, S, V, H)`); Toto's `num_samples` is `num_paths`. Bantham's paths carry weights after a tilt; call `fc.resample()` for equal-weight samples.

## From GluonTS and the benchmark harnesses

`model.to_gluonts_predictor(prediction_length)` is a GluonTS predictor whose `predict(dataset)` yields `SampleForecast` objects, so GIFT-Eval and anything built on GluonTS score Bantham unchanged; `bantham.adapters.fev.predict_fev_window` is the `predict_with_model`-style function for fev-bench ([benchmarks](benchmarks.md)).
