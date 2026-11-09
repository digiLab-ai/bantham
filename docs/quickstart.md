# Quickstart

```sh
pip install "bantham[hub]"
```

## One window

```python
import numpy as np
import bantham

model = bantham.Forecaster.from_pretrained("digiLab-ai/bantham")
print(model)   # context, horizon, patch, quantile levels, whether it has a path lane

# A pump: flow is the target, the speed setpoint is known ahead, the inlet
# pressure is only observed up to now.
L, H = model.spec.context_length, model.spec.horizon
window = np.full((L + H, 3), np.nan)
window[:L, 0] = flow[-L:]                 # history of the target
window[:, 1] = setpoint[-(L + H):]        # history *and* the scheduled future
window[:L, 2] = inlet_pressure[-L:]       # history only

fc = model.forecast(
    window,
    roles=["target", "future", "past"],
    lower=[0.0, None, None],              # flow is never negative
    seed=0,
)

fc.median[0, 0]            # (H,)   median flow over the horizon
lo, hi = fc.interval(0.9)  # (1, 1, H) each: the central 90% interval
fc.paths[0, :, 0]          # (n_paths, H) sample paths, every one >= 0
fc.scores                  # the graph's score heads, if it has them
```

Pass only the history (`(L, channels)`) when nothing is known ahead; pass fewer than `L` rows and the window is left-padded with gaps.

## A batch

Windows of one asset type (same channels, same roles, same bounds) batch along a leading axis:

```python
batch = np.stack([window_a, window_b, window_c])    # (3, L + H, 3)
fc = model.forecast(batch, roles=["target", "future", "past"], lower=[0.0, None, None])
fc.quantiles.shape        # (3, 1, H, n_levels)
```

Or build `Window` objects — handy with pandas — and `stack` them:

```python
w = bantham.Window.from_frame(df, targets=["flow"], future=["setpoint"], lower={"flow": 0.0})
fc = model.forecast(w)
```

## Tailor the forecast to the asset

```python
# Tighten the limits after the fact; the paths are rate-limited from the last reading.
fc = fc.constrain(upper=[tank_volume], max_change=[max_pump_ramp])

# Fold in what you know: the alarm limit is exceeded 2% of the time at this site.
tilted, info = fc.tilt([bantham.exceedance(target=0, step=H - 1, threshold=alarm, probability=0.02)])
tilted.path_quantiles([0.05, 0.5, 0.95])   # read the corrected cloud
info.ess                                     # how many paths the tilt is still worth
```

## Score it

```python
y = actual_flow[:H].reshape(1, 1, H)
bantham.crps(fc.paths, y).mean()
bantham.pinball(fc.quantiles, fc.levels, y).mean()
bantham.coverage(lo, hi, y).mean()           # should be about 0.9
```

## From the shell

```sh
bantham info digiLab-ai/bantham
bantham forecast pump.csv --targets flow --future setpoint --lower flow=0 --out forecast.csv
```
