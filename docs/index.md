# Bantham

**Small, open forecasting for engineering decisions.**

Ask whether a limit will be crossed for a sustained period, whether two signals will breach their operating limits together, or whether cumulative demand will exceed a budget. These statistical events turn Bantham's joint forecasts into probabilities engineers can evaluate when making decisions. Application-specific validation supplies the evidence for assurance.

Bantham forecasts several channels of one asset at once — a pump's flow and pressure, a transformer's oil and winding temperatures, a river's level and discharge — from their recent history and the covariates known ahead (a setpoint, a schedule, a weather forecast). It returns quantiles and joint sample paths in the series' own units, inside the physical limits you give it, from a ~1.2M-parameter model served through ONNX Runtime on a CPU.

```python
import bantham
from bantham.events import above

model = bantham.Forecaster.from_pretrained("digiLab-ai/bantham")
fc = model.forecast(history, prediction_length=48, known_covariates=schedule,
                    target_names=["temp"])  # one temperature target, 15-minute steps

fc.median                                      # (B, V, H) the central forecast
fc.quantile(0.05), fc.quantile(0.95)           # a 90% band
fc.paths                                       # (B, S, V, H) joint sample paths
fc.event_probability(above("temp", 80).for_at_least(2))  # P(two consecutive steps above 80)
fc.path_interval(0.9)                           # weighted pointwise intervals
```

## Why Bantham

| | |
|---|---|
| **Small** | ~1.2M parameters, a few MB of ONNX, milliseconds on a laptop CPU, no PyTorch |
| **Multivariate** | several targets forecast jointly, with past-only and known-future covariates |
| **Physical** | hard floors and ceilings enforced inside the graph on every path and quantile |
| **Paths, not only quantiles** | sustained exceedances, joint conditions, time to threshold, read off joint sample paths |
| **Correctable** | fold in what the site knows with a maximum-entropy tilt: exact, convex, and honest about infeasibility |
| **Familiar** | the same calls as Timestral and Chronos-2, a GluonTS predictor for the benchmarks |
| **Open** | Apache-2.0, code and weights; the ONNX graph is a documented contract |

## Where to start

- [Quickstart](quickstart.md) — install and a first forecast.
- [Preparing inputs](inputs.md) — from your arrays or DataFrame to a forecast-ready context.
- [Reading a forecast](forecasts.md) — quantiles, paths, bands and labels.
- [Events](events.md) — turning engineering questions into probabilities.
- [Hard constraints](constraints.md) and [the maximum-entropy tilt](maxent.md) — tailoring one model to one asset.
- [Coming from another model](migrating.md) — side by side with Timestral, Chronos-2, TimesFM and Toto.
- [The ONNX contract](onnx-contract.md) — to serve Bantham from anything that runs ONNX.
