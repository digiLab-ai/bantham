"""Answer engineering questions using four illustrative, hand-counted scenarios.

Run from an installed checkout: python examples/statistical_events.py
No model weights or network access are needed. This verifies event calculations,
not forecasting skill or calibration.
"""

import numpy as np

from bantham import Forecast
from bantham.events import above


def main() -> None:
    # Four scenarios, each with four 15-minute steps. These are illustrative
    # temperature (degrees Celsius) and power (kW) paths, not model predictions.
    temperature = [[90, 90, 70, 70], [90, 70, 90, 70], [70] * 4, [90] * 4]
    power = [[12, 12, 4, 4], [4, 12, 4, 12], [12] * 4, [12] * 4]
    paths = np.stack([temperature, power], axis=1)  # (S, V, H)
    uniform = Forecast.from_paths(paths, target_names=("temperature", "power"))
    weighted = Forecast.from_paths(
        paths,
        weights=np.array([[0.1, 0.2, 0.3, 0.4]]),
        target_names=("temperature", "power"),
    )
    hot = above("temperature", 80)
    events = {
        "Temperature above 80 C for 2+ consecutive steps": hot.for_at_least(2),
        "Temperature above 80 C and power above 10 kW together": hot
        & above("power", 10),
        "Energy above 10 kWh over the next hour": lambda p: (
            p[:, :, 1].sum(-1) * 0.25 > 10
        ),
    }
    print("Illustrative scenarios: reference probabilities, not model performance.\n")
    for label, event in events.items():
        a = uniform.event_probability(event)[0]
        b = weighted.event_probability(event)[0]
        print(f"{label}: uniform={a:.2f}, weighted={b:.2f}")
    lo, hi = weighted.path_interval(0.9)
    print(
        f"\n90% pointwise temperature interval at step 0: [{lo[0, 0, 0]:.1f}, {hi[0, 0, 0]:.1f}] C"
    )
    print("Pointwise intervals do not give whole-horizon event probabilities.")


if __name__ == "__main__":
    main()
