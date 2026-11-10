"""Forecast a pump's flow from its history and the scheduled speed setpoint.

Run with a released graph:

    python examples/quickstart.py --model digiLab-ai/bantham

or, to see the whole pipeline work before the weights are out, against the
stand-in graph from `bantham.synthetic`:

    python examples/quickstart.py --synthetic
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import numpy as np

import bantham
from bantham.events import above, peak


def synthetic_graph() -> Path:
    from bantham.synthetic import persistence_graph

    return persistence_graph(Path(tempfile.mkdtemp()) / "bantham.onnx")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=bantham.hub.DEFAULT_REPO)
    ap.add_argument("--synthetic", action="store_true")
    args = ap.parse_args()

    model = bantham.Forecaster.from_pretrained(
        synthetic_graph() if args.synthetic else args.model
    )
    print(model)
    T, H = model.max_context, model.native_horizon

    rng = np.random.default_rng(0)
    t = np.arange(T + H)
    setpoint = 50 + 10 * np.sin(2 * np.pi * t / 24)  # known over the horizon
    flow = 0.8 * setpoint[:T] + rng.normal(scale=1.0, size=T)  # the target's history
    flow[T // 3 : T // 3 + 3] = np.nan  # a dropped sensor reading: a gap

    # Timestral's shapes: context (B, V, T), known covariates (B, Ck, T + H).
    fc = model.forecast(
        flow[None, None],
        prediction_length=H,
        known_covariates=setpoint[None, None],
        floor=0.0,  # a flow is not negative
        seed=0,
        target_names=["flow"],
    )

    lo, hi = fc.interval(0.9)
    print(f"\nmedian flow over the next {fc.horizon} steps:")
    print(np.round(fc.median[0, 0], 2))
    print(
        "90% interval, first step:",
        round(float(lo[0, 0, 0]), 2),
        "to",
        round(float(hi[0, 0, 0]), 2),
    )
    print("violation rate against flow >= 0:", fc.violation_rate())

    if fc.paths is not None:
        high = float(fc.quantile(0.9)[0, 0].max())
        print(
            f"\nP(flow > {high:.1f} at some step):     ",
            round(float(fc.prob(above("flow", high))[0]), 3),
        )
        print(
            f"P(flow > {high:.1f} for 3+ steps):      ",
            round(float(fc.prob(above("flow", high).for_at_least(3))[0]), 3),
        )
        print(
            f"P(peak flow > {high + 2:.1f}):            ",
            round(float(fc.prob(peak("flow") > high + 2)[0]), 3),
        )
        print(
            "P(happened by step 4, 8, last):",
            np.round(fc.prob_by(above("flow", high))[0, [3, 7, -1]], 3),
        )

        tight = fc.constrain(upper=[float(np.nanmax(flow)) * 1.1], max_change=[5.0])
        print("\npaths after a ceiling and a 5-unit ramp limit:", tight.paths.shape)

        # The site's records say the level is exceeded on 30% of shifts: fold that in.
        tilted, info = fc.tilt([bantham.event_probability(above("flow", high), 0.3)])
        print(
            f"tilt to P(flow > {high:.1f} at some step) = 0.3:",
            f"converged={bool(info.converged.all())}, ess={float(info.ess[0]):.1f} of {fc.n_paths}",
        )
        print(
            "corrected median at the last step:",
            round(float(tilted.path_quantiles([0.5])[0, 0, -1, 0]), 2),
        )

        # Any horizon: beyond the native one the paths are rolled out one by one.
        longer = model.forecast(
            flow[None, None], prediction_length=2 * H, floor=0.0, seed=0
        )
        print(
            f"\n{2 * H}-step forecast by rollout: paths {longer.paths.shape}, all >= 0: {bool(longer.paths.min() >= 0)}"
        )


if __name__ == "__main__":
    main()
