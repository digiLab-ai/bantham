# Changelog

All notable changes to Bantham are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions follow
[Semantic Versioning](https://semver.org/). A change to the ONNX contract's
input or output names, dtypes or shapes is a major version.

## [Unreleased]

### Added

- The v0 set on the Hub, one repo per member: `digiLab-ai/bantham-1.2M` and
  `digiLab-ai/bantham-4.7M`, each holding `<name>-guided.onnx` and `<name>.onnx`.
  `bantham.hub.RELEASES` lists them and `graph_filename` names a member's graphs.
- `Forecaster.from_pretrained(..., guided=)` and `hub.resolve(..., guided=)`: which of a
  model's two graphs to load from a repo or a folder. Unset, the guided graph when the
  model has one; `guided=False` loads the backbone alone. From the Hub a guided graph's
  backbone is fetched with it, for rollouts past the native horizon. `bantham info` and
  `bantham forecast` take `--unguided`.
- A folder holding one model's graphs resolves like its Hub repo, whatever the files
  are called; a folder holding several members' graphs asks for the file. The spec
  sidecar may be named after its graph (`<graph stem>.config.json`).
- Model cards for both members and the Hub layout in `hub/`; `docs/models.md`; the v0
  results in the README and `docs/benchmarks.md`.

- `scaling="v0"`: the per-window map the v0 weights were trained with (targets on
  `sqrt(var + (1e-3·mean|x|)² + (1e-4)²)`, other channels on `sqrt(var + ρ²)`, no
  clipping). The v0 graphs declare it in their metadata, so `Forecaster` picks it up
  without being told.
- Guided graphs. A graph with `guided = true` in its metadata returns quantiles and
  paths already steered by its guide; `Forecast.guide_weights` (`(B, V, E, H)`) and
  `Forecast.guide_spread` (`(B, V)`) report what the guide decided, and are `None` on
  an unguided graph. The contract gains the optional outputs `guide_weights` and
  `guide_spread` and the metadata keys `max_channels`, `guided`, `guide_candidates`
  and `guide_min_history`; `scores` is now optional.
- `Forecaster(..., continuation=)` and `Forecaster.from_pretrained(..., continuation=)`:
  a second graph for the chunks after the first when a horizon is longer than the
  native one. A guided graph named `<name>-guided.onnx` picks up `<name>.onnx` from
  the same folder, so the guide acts on the first native horizon, where it is
  evaluated, and the rollout continues unguided. A guided graph with no companion
  warns when it rolls out. `Forecaster.guided` says whether a graph is guided.
- `Forecast.interval(coverage, source="paths")`: the central interval read from the path
  cloud rather than the quantile lane. The two lanes are different distributions; an
  interval that must agree with `prob`, `first_time` or a tilt should come from the paths.
- `benchmarks/release_check.py`: the release gate for an exported graph (contract, shapes,
  target order, bounds in both lanes, seeded repeat, gaps, covariates, MaxEnt tilt).
- The inference-time package: `Forecaster`, the ONNX runtime wrapper, per-window
  scaling and tokenisation matching the model's training, hard constraints
  (bounds and rate limits), the maximum-entropy tilt, proper scores, a Hugging Face
  Hub loader and a CLI.
- The ONNX contract (`docs/onnx-contract.md`), the model card and the docs.
- `bantham.synthetic`: a stand-in graph with the real model's interface — the last
  observed value or, with `period`, seasonal-naive with level adjustment; a spread
  growing like the square root of the lead time; random-walk paths; hard projection
  onto the bounds — for tests, the baseline, and dry runs before the weights.
- `examples/transformer_top_oil.ipynb`: the IEEE C57.91 power-transformer example,
  executed end to end on the stand-in, and the VS Code workspace (`.vscode/`,
  `poetry.toml`, `Makefile`) that opens it with no setup.

- The contract's `targets` input (the target channels' indices), which the released
  graphs take; `Forecast.quantile` interpolates between emitted levels so
  `interval(0.5)` works on a model that emits 0.2 and 0.3 but not 0.25.
- `Forecaster.forecast(context, prediction_length, observation_mask, past_covariates,
  known_covariates, *, floor, ceiling, num_paths, seed)`: Timestral's positional
  arguments and `(B, V, T)` shapes as the main entry point, with any horizon — past
  the native one the sample paths are rolled out, each continuing from its own
  history, inside the bounds. The one-pass call on an assembled window is now
  `forecast_window(values, roles, ...)`.
- `bantham.events`: conditions (`above`, `below`, `between`, `rises_by`), time
  qualifiers (`for_at_least`, `within`, `during`, `everywhere`, `at`,
  `count_at_least`), features of a path (`peak`, `trough`, `total`, `mean`, `final`,
  `at_step`) and the `& | ~` algebra, read off the joint paths by
  `Forecast.prob`, `prob_by`, `first_time` and `exceedance`; variates by name.
- `event_probability(event, p)` and `expected(feature, value)`: the same events pin
  the maximum-entropy tilt; constraint targets may differ per series.
- `bantham.context`: `Context`, `build_context` (long or wide DataFrames, ids,
  known-future covariates from a `future_df`, calendar cycles, inferred floors),
  `stack_series`, `calendar_features`, `future_index`, `regularise`, `infer_bounds`
  and `backtest_windows`.
- Per-series bounds: `floor`/`ceiling` (and `lower`/`upper`) accept a scalar, one
  entry per target, or a `(B, V)` array; `Forecast.lower`/`upper` are `(B, V)`.
- `Forecast.samples` (Toto's `(B, V, H, S)` layout), `mean`, `resample`, slicing,
  `target_names`, and `Forecast.from_paths` to wrap a cloud from elsewhere.
- The calls other libraries make: `predict_quantiles` and `predict_df` (Chronos-2),
  `to_gluonts_predictor` (GluonTS, GIFT-Eval) and `bantham.adapters.fev`
  (fev-bench); `quantile_levels`, `max_context`, `native_horizon` and `patch_size`
  on the forecaster; `device="cuda"` in `from_pretrained`.
- `bantham.skill`: percentage improvement over a reference as one minus the
  geometric mean of score ratios, the benchmark protocol's aggregate.
- `scaling` on `Forecaster.from_pretrained` (and `bantham forecast --scaling`, and
  the graph metadata's `scaling` key): `"relative"`, the default, or `"absolute"`,
  the map the released weights were trained with, for reproducing training-time
  evaluations.
- The documentation site (`mkdocs.yml`, `make docs`), with pages on reading a
  forecast, events, long horizons and migrating from Timestral, Chronos-2, TimesFM
  and Toto.

### Changed

- The default weights are `digiLab-ai/bantham-1.2M` (was the placeholder
  `digiLab-ai/bantham`), and loading a repo or a folder now prefers the guided graph.
- Sessions are created with ONNX Runtime's buffer-reuse planning off. On the v0 graphs
  that planning was nearly all of the load time (17 s and about 80 s in ONNX Runtime
  1.29, against 1.5 s and 5 s without it); forecasts are identical.
- `MODEL_CARD.md` is replaced by one card per member in `hub/`. `CITATION.cff` cites
  the v0 report and its authors.

### Fixed

- Forecasts no longer depend on the series' units. Windows were put on the
  training map's scale, `sqrt(var + reference_scale²)` with the reference in the
  series' own units, which squashes a series that varies by much less than half a
  unit towards a flat line and returns a band in the wrong units: on the held-out
  battery-ageing set (capacities moving by about 0.01 Ah within a window) the CRPS
  was seven times what the same weights score on the same series in
  milliampere-hours, and the docs' "scale is handled for you" was not true for
  small-valued series.
  The default is now unit-free, the context's standard deviation times
  `sqrt(1 + reference_scale²)`: multiplying a series or a covariate by a constant,
  or adding one, changes its forecast by exactly that, so held-out scores are
  identical under any rescaling, as Timestral's are. Scaled inputs are clipped to
  ±30 as in training, and a known-future covariate that is flat over the context is
  measured against its whole known window, so a setpoint step reaches the model as
  a step.
- Outputs are snapped to the bounds in float64 after the graph's float32
  projection, so a violation rate reads exactly zero.
- `Bounds` accepts arrays and NaN for "no bound", as a `Forecast` carries them.
- The tilt's line search no longer stalls just above the tolerance when the dual's
  decrease falls below floating-point resolution.

## [0.1.0] — to accompany the first weights
