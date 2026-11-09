"""Bantham: digiLab's small zero-shot time-series foundation model.

This package is the inference-time half of Bantham. It loads a released ONNX
graph, prepares windows the way the model was trained to see them, decodes
probabilistic forecasts in the series' own units, and offers two post-processing
steps that tailor one model to one asset: hard constraints (:mod:`bantham.constraints`)
and the maximum-entropy tilt (:mod:`bantham.maxent`).

>>> import bantham
>>> model = bantham.Forecaster.from_pretrained("digiLab-ai/bantham")  # doctest: +SKIP
>>> fc = model.forecast(window, roles=["target", "future"])              # doctest: +SKIP
>>> fc.median.shape                                                      # doctest: +SKIP
(1, 1, 24)
"""

from importlib.metadata import PackageNotFoundError, version

from .constraints import Bounds, RateLimit
from .forecaster import Forecast, Forecaster
from .maxent import (
    Constraint,
    InfeasibleConstraint,
    TiltResult,
    exceedance,
    interval_coverage,
    mean_at,
    quantile_at,
    tilt,
    weighted_quantiles,
)
from .runtime import OnnxRuntime
from .scaling import ScaledWindows, scale_windows
from .scoring import coverage, crps, interval_width, pinball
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
    "coverage",
    "crps",
    "exceedance",
    "interval_coverage",
    "interval_width",
    "mean_at",
    "patchify",
    "pinball",
    "quantile_at",
    "scale_windows",
    "stack",
    "tilt",
    "weighted_quantiles",
]
