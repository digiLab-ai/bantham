# The models

Version 0 is a set of two models on one architecture and one interface. Each has its own repo on the Hugging Face Hub.

| Model | Parameters | Hub repo | Graph, guided · backbone |
|---|--:|---|--:|
| **Bantham-1.2M** | 1,194,522 | `digiLab-ai/bantham-1.2M` | 6.5 MB · 5.7 MB |
| **Bantham-4.7M** | 4,696,650 | `digiLab-ai/bantham-4.7M` | 20.2 MB · 19.4 MB |

Both read up to 512 steps of history and up to 32 channels in a window, and forecast 64 steps in one pass; longer horizons [roll out](runtime.md).

```python
import bantham

model = bantham.Forecaster.from_pretrained("digiLab-ai/bantham-1.2M")   # the default
model = bantham.Forecaster.from_pretrained("digiLab-ai/bantham-4.7M")
```

`bantham.hub.RELEASES` maps each member to its repo, and `from_pretrained()` with no argument loads Bantham-1.2M.

## Which one

| | Bantham-1.2M | Bantham-4.7M |
|---|--:|--:|
| CRPS on 48 real engineering test sets, relative to Timestral-5M: backbone | ×0.974 | ×0.905 |
| The same with the pre-trained guide, on datasets the guide has not seen | ×0.932 | ×0.883 |
| One guided forecast, single signal, 32 paths, one CPU thread | 55 ms | 118 ms |
| One guided forecast, nine channels, 32 paths, one CPU thread | 0.21 s | 0.56 s |
| Memory of a forecasting process, guided | about 0.3 GB | about 0.4 GB |

Bantham-4.7M is the more accurate; Bantham-1.2M is two to three times faster and a third of the size. Timings are ONNX Runtime on an AMD EPYC 9554, graph only; pass a graph to `benchmarks/inference.py` to measure your own hardware.

## Guided and backbone

Each repo holds two graphs with the same inputs.

| File | What it is |
|---|---|
| `<name>-guided.onnx` | The model with its pre-trained guide inside the graph. Loaded by default. |
| `<name>.onnx` | The backbone alone. |

```python
model = bantham.Forecaster.from_pretrained("digiLab-ai/bantham-1.2M")                # guided
model = bantham.Forecaster.from_pretrained("digiLab-ai/bantham-1.2M", guided=False)  # backbone only
model.guided                                                                        # True or False
```

**What the guide does.** A small network outside the frozen backbone looks at how the backbone and four simple strategies (a fit on the planned inputs, a seasonal copy, a straight-line drift, the last observed value) would have done on the window's own recent past. It then moves the centre of the forecast towards what that evidence supports and sets its spread. It is about 6,000 parameters per lane, and it is what lifts a small model most: 4.3% in CRPS for Bantham-1.2M and 2.4% for Bantham-4.7M, on datasets the guide has never seen.

A guided forecast is the same call as an unguided one. The forecast also says what the guide decided:

```python
fc = model.forecast(context, prediction_length=64)
fc.guide_weights     # (B, V, 5, 64): share of the centre given to each candidate at each step
fc.guide_spread      # (B, V): the factor applied to the spread
model.spec.extra["guide_candidates"]    # "backbone,arx,copy,drift,pers"
```

Three things to know.

- **It costs about one more backbone pass.** A guided forecast takes roughly twice the time of an unguided one. When speed matters more than the last few per cent, load the backbone.
- **It needs history.** A window whose targets have fewer than 128 steps between their first observed value and the forecast origin is returned unguided: the backbone has all the weight and the spread factor is 1.
- **It acts on the first 64 steps.** For a longer horizon the first 64 steps come from the guided graph and the paths are rolled out with the backbone, which is why the two graphs are fetched together. A guided graph loaded on its own, with no backbone beside it, warns when it rolls out.

The pre-trained guide is the one in the graph. Fitting a guide to your own asset is not part of this release; see [the Uncertainty Engine](uncertainty-engine.md).

## Loading from disk

For an air-gapped install, put one member's files in a folder, named as they are on the Hub, and pass the folder:

```
bantham-1.2M/
├── bantham-1.2M-guided.onnx
├── bantham-1.2M-guided.config.json
├── bantham-1.2M.onnx
└── bantham-1.2M.config.json
```

```python
model = bantham.Forecaster.from_pretrained("/models/bantham-1.2M")                  # guided, with its backbone for rollout
model = bantham.Forecaster.from_pretrained("/models/bantham-1.2M", guided=False)
model = bantham.Forecaster.from_pretrained("/models/bantham-1.2M/bantham-1.2M.onnx")  # or the file itself
```

Keep one member per folder: a folder holding both members' graphs does not say which one you mean, and `from_pretrained` asks for the file. The `.config.json` files repeat each graph's metadata for tooling that cannot read ONNX; the package does not need them.

Loading a graph takes a few seconds (about 1.5 s for a backbone and 5 s for a guided graph on a two-core machine), so load a model once and keep it.
