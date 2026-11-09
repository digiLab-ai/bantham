# Inputs: windows, roles, gaps and bounds

## A window

A window is one asset's channels on one clock: a `(length, channels)` array in the
series' own units, with `NaN` wherever a value is missing. Rows are consecutive
steps at the asset's own sampling interval — Bantham has no notion of wall-clock
time, only of steps, so resample to a regular grid first and leave gaps as `NaN`.

`length` is one of two things:

- **`context_length`** — history only; nothing is known about the horizon.
- **`context_length + horizon`** — history, plus the horizon rows of the channels
  that are known ahead. The horizon rows of every other channel are ignored, so
  leave them `NaN`.

A shorter history (fewer than `context_length` rows) is accepted and left-padded
with gaps. Any other length is an error, because it is ambiguous which rows are
history and which are horizon.

## Roles

| role     | what the model reads                              | examples                                            |
|----------|---------------------------------------------------|-----------------------------------------------------|
| `target` | its history; forecast over the horizon            | flow, temperature, level, vibration RMS, demand     |
| `past`   | its history only                                  | a second sensor, a derived state, an upstream value |
| `future` | its history and its horizon rows                  | a setpoint, a schedule, a weather forecast, a tariff|

At least one channel must be a target. Several targets are forecast jointly — the
sample paths are joint draws across targets, so a function of two targets (a
difference, a ratio, an efficiency) can be read off the paths consistently.

## Gaps are gaps

Every token the model reads carries an observed flag beside each value, so a
missing reading is seen as *missing*, not as zero and not as the previous value.
Do not fill gaps before forecasting; the model is trained on them.

## Scale is handled for you

Each channel of each window is centred on its observed context mean and divided
by `sqrt(var_context + reference_scale**2)` before the model sees it, and the
forecast is mapped back afterwards. `reference_scale` comes from the model's spec
and keeps a flat channel on a sensible scale. There is nothing to configure; the
point of recording it here is that the map is affine and monotone per channel, so

- bounds given in the series' units pass through it exactly, and
- a forecast's quantiles come back in the series' units with no approximation.

A channel that is entirely missing in the context is centred on zero with scale
`reference_scale`.

## Bounds

`lower` and `upper` take one entry per channel (``None`` for no bound) in the
series' units. Only the target channels' bounds are used. They are passed to the
graph, which keeps every sample path inside them, and recorded on the `Forecast`
so `constrain()` can tighten them later. See [constraints.md](constraints.md).
