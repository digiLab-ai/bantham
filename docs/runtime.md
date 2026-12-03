# Long horizons and performance

## Horizons beyond the native one

The graph forecasts `model.native_horizon` steps in one pass (64 for the released models). For a longer `prediction_length`, `forecast` rolls the forecast out **path by path**: after the first pass, each of the `S` sample paths is extended from its own history — the context plus that path's own continuation — in a batch of `B × S` single-path series, as many times as the horizon needs. Each path therefore stays a coherent future: joint across targets, continuous in time, and inside the floor and ceiling at every step, because every pass projects inside the graph as the first did. Known-future covariates are read over the whole horizon; past-only covariates are unknown beyond the context, as they should be.

Two things follow. The quantile lane covers only the first native horizon, so beyond it `fc.quantiles` are read off the rolled-out path cloud (with `S` paths, read the tails with that in mind, or raise `num_paths`). And the cost is about `S` single-path passes, batched, per extra native horizon: cheap for the released model on a CPU, but worth knowing when `B × S` is large.

A guided graph steers the first native horizon only: the chunks after it come from the model's backbone graph, which `from_pretrained` loads alongside ([the models](models.md#guided-and-backbone)).

A quantile-only graph, or `num_paths=0`, cannot roll out; a longer horizon raises `NotImplementedError`.

## Speed knobs

The serving pipeline builds only the context needed for each rollout batch and
fills one preallocated path cloud. Older history does not get duplicated for
every sample path. The inference microbenchmark and measured optimization
results are described under [inference performance](benchmarks.md#inference-performance);
pass the benchmark a trained ONNX export to measure model latency on your hardware.

| Knob | Default | Effect |
|---|---|---|
| `num_paths` | the spec's (128) | fewer paths are faster; tail events and the tilt want more |
| `batch_size` | 256 | series per graph call; the rollout batches `B × S` single-path series the same way |
| `threads` in `from_pretrained` | all cores | ONNX Runtime intra-op threads |
| `device="cuda"` in `from_pretrained` | `"cpu"` | the CUDA execution provider, when `onnxruntime-gpu` is installed |
| `providers` in `from_pretrained` | — | any ONNX Runtime provider list, when the shorthand is not enough |

The released models are small enough that one CPU thread forecasts a single signal with 32 paths in 27 to 118 ms, depending on the member and on whether the guide is on ([the models](models.md#which-one)); batching series is where the speed comes from.

## Loading

Creating an ONNX Runtime session on a released graph takes about 1.5 s for a backbone and about 5 s for a guided graph on a two-core machine, so load a model once and keep it. The package turns off ONNX Runtime's buffer-reuse planning (`SessionOptions.enable_mem_reuse = False`), which is nearly all of the load time on graphs of this many nodes and changes no output. A client that serves the graphs from its own ONNX Runtime binding should do the same: with the default setting the same loads took 17 s and about 80 s in ONNX Runtime 1.29, and 5 s and 21 s in 1.23.

## Reproducibility

The path lane's noise is an input to the graph, drawn in numpy from `seed`, so the same inputs and seed give the same paths on any machine and any execution provider (up to the float32 arithmetic of the provider). Pass a `numpy.random.Generator` as `seed` to draw several forecasts from one stream.

## One runtime

Bantham is served from ONNX only. There is no PyTorch in this package and no second backend to keep in step: the graph's inputs and outputs are a [documented contract](onnx-contract.md), the training-side export is checked against the PyTorch model to float32 precision before a release, and anything that runs ONNX can serve the same graph.
