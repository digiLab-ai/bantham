"""Forecast a pump's flow from its history and the scheduled speed setpoint.

Run with a released graph:

    python examples/quickstart.py --model digiLab-ai/bantham

or, to see the whole pipeline work before the weights are out, against the
synthetic contract graph the tests build:

    python examples/quickstart.py --synthetic
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np

import bantham


def synthetic_graph() -> Path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
    from conftest import build_graph, make_spec

    folder = Path(tempfile.mkdtemp())
    return build_graph(folder / "bantham.onnx", make_spec())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=bantham.hub.DEFAULT_REPO)
    ap.add_argument("--synthetic", action="store_true")
    args = ap.parse_args()

    model = bantham.Forecaster.from_pretrained(
        synthetic_graph() if args.synthetic else args.model
    )
    print(model)
    L, H = model.spec.context_length, model.spec.horizon

    rng = np.random.default_rng(0)
    t = np.arange(L + H)
    setpoint = 50 + 10 * np.sin(2 * np.pi * t / 24)  # known over the horizon
    flow = 0.8 * setpoint + rng.normal(scale=1.0, size=L + H)  # the target
    flow[L // 3 : L // 3 + 3] = np.nan  # a dropped sensor reading: a gap

    window = np.column_stack([flow, setpoint])
    window[L:, 0] = np.nan  # the target's horizon is unknown
    fc = model.forecast(window, roles=["target", "future"], lower=[0.0, None], seed=0)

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
        tight = fc.constrain(upper=[float(np.nanmax(flow)) * 1.1], max_change=[5.0])
        print("paths after a ceiling and a 5-unit ramp limit:", tight.paths.shape)
        cap = float(fc.median[0, 0, -1])
        tilted, info = fc.tilt([bantham.exceedance(0, fc.horizon - 1, cap, 0.3)])
        print(
            "tilt to P(flow > median at last step) = 0.3:",
            f"converged={bool(info.converged.all())}, ess={float(info.ess[0]):.1f} of {fc.paths.shape[1]}",
        )
        print(
            "corrected median at last step:",
            round(float(tilted.path_quantiles([0.5])[0, 0, -1, 0]), 2),
        )


if __name__ == "__main__":
    main()
