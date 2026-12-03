# Benchmarks

## Inference performance

The source repository includes `benchmarks/inference.py` to measure warm
end-to-end inference latency and peak Python/NumPy allocations:

```sh
poetry run python benchmarks/inference.py --threads 1 --output /tmp/inference.json
poetry run python benchmarks/inference.py --model /path/to/bantham.onnx --threads 1
```

The default uses a synthetic persistence graph to exercise the serving pipeline;
use `--model` for trained-model performance. It covers single and batched series,
short horizons, quantiles only, and long-horizon rollout with different history
lengths. Allocation measurements exclude ONNX Runtime's native allocations and
are collected separately from latency. The source file
`benchmarks/inference-performance.md` records the initial review and measurements.

## Forecast quality

The v0 results are in the technical report (arXiv link to follow). This page gives the headline figures and how they are measured.

### What is scored

48 test sets of real engineering data: turbomachinery and process plant, batteries, water, wind, power systems and buildings. Test windows come from later periods or from units the model has not seen. Every model is scored zero-shot on identical windows, and none is fine-tuned on a set before being scored on it. Models that read covariates are given them; models that do not forecast from the target's own history.

Accuracy is **CRPS relative to Timestral-5M**, the strongest model of comparable size, averaged geometrically over the sets so that no one dataset's units dominate. Lower is better. Single runs.

| Model | Parameters | CRPS, 48 real sets |
|---|--:|--:|
| **Bantham-1.2M** | 1.2M | ×0.974 |
| **Bantham-1.2M with guide** | 1.2M | ×0.932 to ×0.922 |
| **Bantham-4.7M** | 4.7M | ×0.905 |
| **Bantham-4.7M with guide** | 4.7M | ×0.883 to ×0.876 |
| Timestral-5M | 5.2M | ×1.000 |
| Timestral-28M | 28M | ×0.910 |
| Chronos-2 | 120M | ×0.971 |
| Timestral-123M | 123M | ×0.868 |
| Timestral-209M | 209M | ×0.853 |
| *Forecasting from the target's own history* | | |
| TiRex | 35M | ×1.197 |
| TimesFM-2.5 | 200M | ×1.177 |
| Toto 2.0 | 2.5B | ×1.299 |

The guide range runs from the pre-trained guide on datasets it has not seen, which is what the released guided graphs give on new data, to a guide fitted on earlier windows of the same asset, which is not part of this release.

### The paths

A forecast that is accurate on average and impossible in detail is not much use to an engineer, so the sample paths are scored as well. On the same 48 sets, for the backbones' paths:

| | Bantham-1.2M | Bantham-4.7M |
|---|--:|--:|
| Values inside the physical bounds the data source supplies | 100% on every set | 100% on every set |
| 90% interval of the paths: share of outcomes covered, median over sets | 90.8% | 90.4% |
| Sets where that coverage is between 85% and 95% | 41 of 48 | 43 of 48 |
| Variogram score (how well values hang together across steps and channels), relative to Timestral-5M | ×0.824 | ×0.754 |

### What is held out

Public benchmark collections are **excluded from Bantham's training data**, as datasets, not just as test splits. We say so because the question of whether public time-series foundation models have seen their benchmarks is a live one.

### Scope

Bantham is not a general-purpose forecaster and is not tuned to a leaderboard. Its training is a prior over the functions that physical systems produce, so series with no physical process behind them, such as retail sales or web traffic, are not well represented, and on kinds of data it has not seen it is less accurate and less well calibrated than on engineering data. For that kind of data, use a general-purpose model.

## Scoring your own data

The package carries the same scores — `bantham.crps`, `bantham.pinball`,
`bantham.coverage`, `bantham.interval_width`, `bantham.skill`,
`Forecast.violation_rate` — so Bantham can be measured on your own record the
way it is measured above. `bantham.backtest_windows` cuts rolling origins out of
one long record.

The public harnesses run through the adapters:

| Harness | Run with |
|---|---|
| GIFT-Eval, and anything built on GluonTS | `model.to_gluonts_predictor(prediction_length)` |
| fev-bench | `bantham.adapters.fev.predict_fev_window` |
| Chronos-2-style evaluation code | `model.predict_quantiles(inputs, prediction_length)` |
| Your own record | `bantham.backtest_windows(record, context_length, prediction_length)` |

```python
predictor = model.to_gluonts_predictor(prediction_length=48, num_paths=128)
for forecast in predictor.predict(test_data.input):
    ...
```
