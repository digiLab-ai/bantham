# The ONNX contract

A released Bantham graph is a plain ONNX file. This package is one client of it;
anything that runs ONNX — a Java service, a C++ controller, a browser — can serve
Bantham by honouring the contract below. The reference implementation of the
preprocessing is `bantham.scaling` and `bantham.tokens`; of the postprocessing,
`ScaledWindows.quantiles_to_series_units` and `paths_to_series_units`.

Dimensions: `n` windows, `C` channels, `T` target channels, `L` context steps,
`H` horizon steps, `P = (L + H) / patch` tokens per channel, `Q` quantile levels,
`K` sample paths.

## Metadata

The graph's `metadata_props` carry its spec. A `config.json` beside the graph with
the same keys is the fallback for tooling that cannot read ONNX metadata.

| key               | type         | meaning                                              |
|-------------------|--------------|------------------------------------------------------|
| `name`            | str          | model name                                           |
| `context_length`  | int          | `L`                                                  |
| `horizon`         | int          | `H`                                                  |
| `patch`           | int          | steps per token; divides `L` and `L + H`             |
| `quantile_levels` | JSON list    | the `Q` levels, ascending, in output order           |
| `reference_scale` | float        | `ρ` in the preprocessing below                       |
| `scaling`         | str          | `relative` (also when absent), `absolute` or `v0`: how the scale is formed |
| `scale_target_rel`, `scale_target_abs` | float | the two floors on a target's scale under `scaling = v0` |
| `num_paths`       | int          | default `K`; 0 when the graph has no path lane       |
| `channel_agnostic`| bool         | one set of weights for any `C`                       |
| `parameters`      | int          | parameter count (informational)                      |
| `max_channels`    | int          | the most channels `C` one window may carry (32 in the v0 graphs) |
| `guided`          | bool         | the graph applies a guide inside (see *Guided graphs*); absent means no |
| `guide_candidates`| str          | the candidates behind `guide_weights`, comma-separated, in output order |
| `guide_min_history` | int        | steps a target needs between its first observed value and the forecast origin for the guide to act |

## Inputs

| name      | dtype   | shape            | meaning                                                                 |
|-----------|---------|------------------|-------------------------------------------------------------------------|
| `tokens`  | float32 | `(n, C, P, 2·patch)` | each token: `patch` scaled values then `patch` observed flags (0/1)  |
| `roles`   | int64   | `(C,)`           | 0 target, 1 past-only, 2 known-future                                   |
| `targets` | int64   | `(T,)`           | indices of the target channels, ascending (the released graphs take this; a graph may instead derive it from `roles`) |
| `floor`   | float32 | `(n, T)`         | lower bound per target, in **scaled** units; `-inf` for none            |
| `ceiling` | float32 | `(n, T)`         | upper bound per target, in scaled units; `+inf` for none                |
| `eps`     | float32 | `(n, K, noise_dim)` | one standard-normal draw per particle, entering the path lane's prompt |
| `noise`   | float32 | `(n, K, S·M, T, Hp, d)` | standard-normal draws for the recursion: one `(T·Hp, d)` tensor per inner call, `S` outer steps × `M` inner cycles, `Hp = H / patch`, `d` the model width |

`tokens` are built as follows. For each window and channel, with the context rows
`x[0:L]`: `loc` is the mean of the observed context values and `sd` their
population standard deviation (`loc = 0`, `sd = 0` when none is observed). With
`scaling = relative`:

- a known-future channel whose `sd ≤ 1e-6·|loc|` (flat, or never observed, over
  the context) takes `sd` from all its observed rows, context and horizon
  together, and, when none of its context is observed, `loc` from them too;
- `scale = max(sd, 1e-6·|loc|) · sqrt(1 + ρ²)`, or `scale = 1` where that is zero.

With `scaling = absolute`, `scale = sqrt(sd² + ρ²)`, `ρ` in the series' units —
the map the released weights were trained with; it depends on the units, so this
package uses it only on request. Either way `ρ` is `reference_scale`. Then
`scaled = clip((x − loc) / scale, −30, 30)`, the range seen in training.

With `scaling = v0`, the map the v0 weights were trained with and the one their
graphs declare: `loc` as above; for a target channel
`scale = sqrt(sd² + (r·a)² + e²)`, with `a` the mean absolute observed context
value, `r = scale_target_rel` and `e = scale_target_abs`; for every other channel
`scale = sqrt(sd² + ρ²)`; and `scaled = (x − loc) / scale` with no clipping.

In every mode the *visible* mask is the observed mask with the horizon rows of every channel but
the known-future ones set to false; values are zeroed where not visible; and
`(n, L + H, C)` values and flags are folded into `(n, C, P, 2·patch)` tokens,
values first. `floor = (lower − loc) / scale` and `ceiling = (upper − loc) / scale`
for the target channels, unclipped.

The symbolic dimension names in `eps` and `noise` (`n`, `K`, `T`, `H`, `C`) are
how this package sizes the draws; every other dimension is concrete in the graph.
The released graphs carry `noise_dim`, `outer_steps`, `inner_cycles` and `d_model`
in their metadata as well, for the record.

## Outputs

| name        | dtype   | shape           | meaning                                                            |
|-------------|---------|-----------------|--------------------------------------------------------------------|
| `quantiles` | float32 | `(n, T, H, Q)`  | the quantile lane in scaled units; levels never cross              |
| `paths`     | float32 | `(n, K, T, H)`  | sample paths in scaled units, each inside `[floor, ceiling]`       |
| `scores`    | float32 | `(n, 3)`        | optional, and not in the v0 graphs: the quantile lane's heads (predicted pinball loss in log space, convergence logit, coverage logit) |
| `guide_weights` | float32 | `(n, T, E, H)` | guided graphs only: the share of the centre given to each of the `E` candidates at each step; sums to one over `E` |
| `guide_spread`  | float32 | `(n, T)`       | guided graphs only: the factor applied to the spread about the centre |

Back to the series' units: `quantiles · scale[target] + loc[target]`, and the same
for `paths`.

## Guided graphs

A guided graph (`guided = true`) takes the same inputs and returns `quantiles`
and `paths` already guided, so a client serves it exactly as it serves an
unguided one. Inside, the graph runs the backbone a second time on the window
shifted one horizon back (the backcast, with the same `eps` and `noise`), scores
the backbone and four simple candidates against what was then observed, and two
small networks, one per lane, set the centre and the spread: the centre is a
weighted mix of the backbone's median and the candidates (`guide_candidates`:
the backbone, an input-response fit on the known-future channels, a seasonal
copy, a straight-line drift, the last observed value), and the spread about it
is the backbone's own times `guide_spread`. `guide_weights` and `guide_spread`
report what the path lane's guide decided.

A window whose targets have fewer than `guide_min_history` steps between their
first observed value and the forecast origin has too little history for a
backcast. The graph returns it unguided: the backbone has all the weight and the
spread factor is 1.

The guide acts on one native horizon. For a longer horizon this package forecasts
the first chunk with the guided graph and rolls the paths out with the unguided
graph of the same model (`Forecaster(..., continuation=)`); a client doing its own
rollout should do the same.

## Serving notes

The v0 graphs have 10,000 to 21,000 nodes. ONNX Runtime's buffer-reuse planning at
session creation grows faster than the node count and dominates their load time;
turn it off (`SessionOptions.enable_mem_reuse = False`, as this package does) and a
graph loads in seconds with identical outputs. See
[loading](runtime.md#loading).

## Guarantees a client can rely on

- `quantiles` are monotone in the level for every point.
- Every value of `paths` lies within the floor and ceiling passed in.
- The graph is deterministic given its inputs; all randomness enters through
  `eps` and `noise`, so a seed is a seed.
- Only `tokens`, `roles`, `targets`, `floor` and `ceiling` feed the quantile lane;
  a client that wants no paths may skip the `paths` output (and must still feed
  `eps` and `noise` of a valid shape, with `K = 1`, if the graph declares them).
- One graph fixes one geometry (`context_length`, `horizon`). A shorter history is
  left-padded with gaps by this package; a shorter horizon is read off the front of
  the output.
- A window may carry at most `max_channels` channels when the graph declares it.

## Versioning

The contract is versioned with the package: a change to an input or output name,
dtype or shape is a major version. New optional inputs, outputs or metadata keys
are minor.
