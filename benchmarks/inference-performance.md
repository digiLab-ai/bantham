# Inference performance review

Measured on 12 November 2026, macOS arm64, Python 3.12, NumPy 2.5.4 and ONNX
Runtime 1.31.1, CPU provider, one intra-op thread. The baseline is commit
`5b7b895837ad9b215920e00befe2e6291711cb35`. The graph is the synthetic
persistence stand-in with context 512, horizon 64, patch 16 and 128 paths.
Every case has two targets, one past covariate and one known covariate.
Each timing is the median of 15 calls after three warmups, with the same seed.
Small latency differences should be treated as measurement noise.

| Case | Before (ms) | After (ms) | Speedup | Peak allocations before/after (MiB) |
|---|---:|---:|---:|---:|
| One series, 64 steps | 0.260 | 0.252 | 1.03× | 0.51 / 0.39 |
| 32 series, 64 steps | 4.982 | 4.663 | 1.07× | 12.24 / 8.46 |
| 32 series, 4 steps | 4.604 | 3.593 | 1.28× | 11.86 / 7.77 |
| 32 series, quantiles only | 1.171 | 0.627 | 1.87× | 2.91 / 2.44 |
| 4 series, 256-step rollout | 63.979 | 34.067 | 1.88× | 40.05 / 29.45 |
| Same rollout, 8,192 history steps | 69.665 | 33.827 | 2.06× | 265.59 / 29.45 |

Peak allocations are Python/NumPy allocations from a separate `tracemalloc`
call, excluding ONNX Runtime's native allocations. They are not total process
memory. Raw measurements: [`before`](results/inference-before.json) and
[`after`](results/inference-after.json). Reproduce with
`poetry run python benchmarks/inference.py --threads 1`.

## Changes

- **Contiguous time within channels.** Internally assembled windows keep each
  channel's time axis contiguous, so context statistics and patchification need
  less strided memory access. The public window shape remains `(B, length, C)`.
- **Bounded rollout histories.** Each continuation builds just the last context
  window for the current inference batch. The previous code repeated the entire
  history and covariates for all `B × S` paths at every continuation, including
  history the model discarded. The final path cloud is allocated once and
  filled by horizon slice instead of concatenated repeatedly.
- **Fewer temporary arrays.** Tokens are filled directly into one contiguous
  float32 allocation. Scaling reuses owned buffers. Outputs are sliced to the
  requested horizon before inverse scaling, then clipped in place in the newly
  allocated arrays. Caller-owned inputs and graph outputs remain untouched.
- **Uniform path quantiles.** Equal path weights use NumPy's `hazen` quantile,
  which implements the existing midpoint convention using partitioning. This
  avoids the general weighted routine's sorting indices, sorted weight tensor,
  cumulative weights and repeated scans. Nonuniform weights and non-finite paths
  retain the general routine.

## Correctness

The offline suite has 124 passing tests, including a full-history rollout
reference that compares every graph feed and returned path across short and
long histories, both scaling modes, missing data, horizon-only known covariates,
setpoint changes and inference batches that split a series' sample paths.
Additional checks cover uniform quantile endpoints, a single path, non-finite
paths, strided token inputs and read-only scaling inputs. Ruff lint and format
checks pass.

A separate differential check against the original source compared 96 seeded
forecasts across empty/short/native/long histories, native and extended horizons,
both scaling modes, covariates, bounds, one/five paths and multiple batches.
All arrays agreed to `rtol=atol=1e-12`; the largest absolute difference was
`2.22e-15`. Random generator continuations were identical. The changed reduction
layout and quantile calculation can change the last few float64 bits, so
bitwise equivalence across these implementations is not promised.

## Further opportunities

These require representative workloads or the trained ONNX export to assess:

1. **Noise generation.** `_standard_normal` currently generates float64 noise
   and then casts to the declared dtype. The real contract's `noise` input can
   be much larger than the stand-in's. Direct float32 generation could reduce
   work and memory but changes the seeded random stream, so it was left alone.
2. **Output selection in rollout.** Each continuation currently constructs a
   complete `Forecast`, including quantiles, scores and metadata that rollout
   discards. A private paths-only continuation could avoid decoding these, with
   any graph execution savings measured against the actual ONNX export.
3. **Chronos adapter batching.** `predict_quantiles` calls `forecast` separately
   for every input dict. Grouping compatible series could improve throughput;
   ragged contexts, covariate roles, per-series bounds and seed behavior need an
   explicit batching policy.
4. **Runtime tuning and graph optimization.** Sweep `threads`, `batch_size` and
   path counts using the trained graph and deployment hardware. Profile its
   operators before assessing quantization, graph rewrites or accelerator
   providers. The stand-in cannot establish a speed or accuracy benefit for
   those changes.

The repository contains no trained export or training architecture to inspect.
These results establish improvements to the serving pipeline; the trained
model's end-to-end speedup remains to be measured.
