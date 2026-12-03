"""Bantham: digiLab's small zero-shot time-series foundation model.

This package is the inference-time half of Bantham. It loads a released ONNX
graph, prepares history the way the model was trained to see it, decodes
probabilistic forecasts — quantiles and joint sample paths — in the series' own
units, and answers the questions engineers ask of a forecast: a band, the
probability of an event, the time to a threshold, a hard constraint, a
maximum-entropy correction.

>>> import bantham
>>> from bantham.events import above
>>> model = bantham.Forecaster.from_pretrained("digiLab-ai/bantham-1.2M") # doctest: +SKIP
>>> fc = model.forecast(history, prediction_length=48, floor=0.0)          # doctest: +SKIP
>>> fc.median.shape                                                        # doctest: +SKIP
(1, 1, 48)
>>> fc.prob(above(0, 80.0).for_at_least(6))                                 # doctest: +SKIP
array([0.0625])
"""

from importlib.metadata import PackageNotFoundError, version

from . import events
from .constraints import Bounds, RateLimit
from .context import (
    Context,
    backtest_windows,
    build_context,
    calendar_features,
    future_index,
    infer_bounds,
    regularise,
    stack_series,
)
from .forecaster import Forecast, Forecaster
from .maxent import (
    Constraint,
    InfeasibleConstraint,
    TiltResult,
    event_probability,
    exceedance,
    expected,
    interval_coverage,
    mean_at,
    quantile_at,
    tilt,
    weighted_quantiles,
)
from .runtime import OnnxRuntime
from .scaling import ScaledWindows, scale_windows
from .scoring import coverage, crps, interval_width, pinball, skill
from .spec import ModelSpec, Role
from .tokens import patchify
from .windows import Window, stack

try:
    __version__ = version("bantham")
except PackageNotFoundError:  # pragma: no cover - source checkout
    __version__ = "0.0.0"

__all__ = [
    "Bounds",
    "Constraint",
    "Context",
    "Forecast",
    "Forecaster",
    "InfeasibleConstraint",
    "ModelSpec",
    "OnnxRuntime",
    "RateLimit",
    "Role",
    "ScaledWindows",
    "TiltResult",
    "Window",
    "__version__",
    "backtest_windows",
    "build_context",
    "calendar_features",
    "coverage",
    "crps",
    "event_probability",
    "events",
    "exceedance",
    "expected",
    "future_index",
    "infer_bounds",
    "interval_coverage",
    "interval_width",
    "mean_at",
    "patchify",
    "pinball",
    "quantile_at",
    "regularise",
    "scale_windows",
    "skill",
    "stack",
    "stack_series",
    "tilt",
    "weighted_quantiles",
]
