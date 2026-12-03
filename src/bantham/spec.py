"""What a released Bantham graph says about itself.

A Bantham ONNX file carries its own configuration in the graph's metadata
properties (``context_length``, ``horizon``, ``patch``, ``quantile_levels``,
...), so the package can prepare windows exactly as the model was trained to see
them without a sidecar. A ``config.json`` next to the graph is accepted as a
fallback and takes the same keys.

The full set of inputs and outputs the graph exposes is written up in
``docs/onnx-contract.md``; this module is the typed form of its header.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

Role = Literal["target", "past", "future"]
"""A channel's role in a window.

``target``
    Forecast over the horizon; its history is seen.
``past``
    A covariate observed only up to now (a sensor with no schedule).
``future``
    A covariate known over the horizon too (a setpoint, a schedule, a weather
    forecast).
"""

ROLE_CODES: dict[str, int] = {"target": 0, "past": 1, "future": 2}
"""Integer codes the graph takes for each role."""

#: Graph input names. See ``docs/onnx-contract.md``.
INPUT_TOKENS = "tokens"
INPUT_ROLES = "roles"
INPUT_TARGETS = "targets"
INPUT_FLOOR = "floor"
INPUT_CEILING = "ceiling"
INPUT_EPS = "eps"
INPUT_NOISE = "noise"

#: Graph output names.
OUTPUT_QUANTILES = "quantiles"
OUTPUT_PATHS = "paths"
OUTPUT_SCORES = "scores"
#: Outputs a guided graph adds: how far each candidate was trusted, and the spread factor.
OUTPUT_GUIDE_WEIGHTS = "guide_weights"
OUTPUT_GUIDE_SPREAD = "guide_spread"

_REQUIRED = ("context_length", "horizon", "patch", "quantile_levels")

SCALINGS = ("relative", "absolute", "v0")
"""How a graph's ``reference_scale`` is read; see :mod:`bantham.scaling`."""


@dataclass(frozen=True)
class ModelSpec:
    """The configuration a Bantham graph was exported with.

    Parameters
    ----------
    context_length : int
        Steps of history the model reads.
    horizon : int
        Steps it forecasts in one pass.
    patch : int
        Steps per token; divides ``context_length + horizon``.
    quantile_levels : tuple of float
        The levels of the quantile lane, ascending, in the order the graph
        emits them.
    reference_scale : float
        The share added in quadrature to each channel's context spread when a
        window is put on its own scale (see :mod:`bantham.scaling`).
    scaling : {"relative", "absolute"}
        How ``reference_scale`` is read. ``"relative"`` (the default) takes it as
        a fraction of the window's own spread, so forecasts do not depend on the
        series' units; ``"absolute"`` takes it in the series' units, the map the
        released models were trained with.
    name : str
        The model's name, e.g. ``"bantham-low-tide"``.
    num_paths : int
        Sample paths drawn per window by default; 0 when the graph has no path
        lane.
    channel_agnostic : bool
        Whether one set of weights serves any number of channels.
    parameters : int, optional
        Parameter count, for the record.
    """

    context_length: int
    horizon: int
    patch: int
    quantile_levels: tuple[float, ...]
    reference_scale: float = 1.0
    scaling: str = "relative"
    name: str = "bantham"
    num_paths: int = 0
    channel_agnostic: bool = True
    parameters: int | None = None
    extra: dict[str, str] = field(default_factory=dict, compare=False)

    def __post_init__(self) -> None:
        if self.context_length <= 0 or self.horizon <= 0 or self.patch <= 0:
            raise ValueError("context_length, horizon and patch must be positive")
        if self.window_length % self.patch:
            raise ValueError(
                f"patch={self.patch} must divide context_length + horizon = "
                f"{self.window_length}"
            )
        if self.context_length % self.patch:
            raise ValueError(
                f"patch={self.patch} must divide context_length = {self.context_length}"
            )
        levels = tuple(float(q) for q in self.quantile_levels)
        if not levels or any(not 0.0 < q < 1.0 for q in levels):
            raise ValueError("quantile_levels must lie strictly inside (0, 1)")
        if list(levels) != sorted(levels):
            raise ValueError("quantile_levels must be ascending")
        object.__setattr__(self, "quantile_levels", levels)
        if self.reference_scale <= 0:
            raise ValueError("reference_scale must be positive")
        if self.scaling not in SCALINGS:
            raise ValueError(f"scaling must be one of {SCALINGS}; got {self.scaling!r}")

    # -- derived ---------------------------------------------------------------

    @property
    def window_length(self) -> int:
        """Rows in a full window: ``context_length + horizon``."""
        return self.context_length + self.horizon

    @property
    def n_patches(self) -> int:
        """Tokens per channel in a full window."""
        return self.window_length // self.patch

    @property
    def median_index(self) -> int | None:
        """Position of the 0.5 level in ``quantile_levels``, if it is there."""
        for i, q in enumerate(self.quantile_levels):
            if abs(q - 0.5) < 1e-9:
                return i
        return None

    def level_index(self, level: float, *, tol: float = 1e-9) -> int:
        """Position of ``level`` in ``quantile_levels``.

        Parameters
        ----------
        level : float
            A quantile level the graph emits.
        tol : float
            Matching tolerance.

        Returns
        -------
        int
            Its index along the quantile axis.

        Raises
        ------
        KeyError
            If the graph does not emit that level.
        """
        for i, q in enumerate(self.quantile_levels):
            if abs(q - level) < tol:
                return i
        raise KeyError(f"level {level} is not one of {self.quantile_levels}")

    # -- (de)serialisation -----------------------------------------------------

    @classmethod
    def from_metadata(cls, props: Mapping[str, str]) -> ModelSpec:
        """Build a spec from an ONNX graph's ``metadata_props``.

        Parameters
        ----------
        props : mapping of str to str
            Key-value metadata as ONNX stores it (every value a string;
            ``quantile_levels`` as a JSON list).

        Returns
        -------
        ModelSpec
            The parsed spec.

        Raises
        ------
        KeyError
            If a required key is missing.
        """
        missing = [k for k in _REQUIRED if k not in props]
        if missing:
            raise KeyError(f"model metadata lacks {missing}")
        known = {
            "context_length": int(props["context_length"]),
            "horizon": int(props["horizon"]),
            "patch": int(props["patch"]),
            "quantile_levels": tuple(json.loads(props["quantile_levels"])),
            "reference_scale": float(props.get("reference_scale", 1.0)),
            "scaling": str(props.get("scaling", "relative")),
            "name": str(props.get("name", props.get("model_name", "bantham"))),
            "num_paths": int(props.get("num_paths", 0)),
            "channel_agnostic": _as_bool(props.get("channel_agnostic", "true")),
            "parameters": (
                int(props["parameters"]) if props.get("parameters") else None
            ),
        }
        consumed = set(known) | {"model_name"}
        extra = {k: str(v) for k, v in props.items() if k not in consumed}
        return cls(**known, extra=extra)

    @classmethod
    def from_json(cls, path: str | Path) -> ModelSpec:
        """Build a spec from a ``config.json`` sidecar.

        Parameters
        ----------
        path : str or Path
            The JSON file. Values may be typed (ints, lists) or strings.

        Returns
        -------
        ModelSpec
            The parsed spec.
        """
        with open(path, encoding="utf-8") as fh:
            raw = json.load(fh)
        props = {
            k: (json.dumps(v) if isinstance(v, (list, tuple)) else str(v))
            for k, v in raw.items()
        }
        return cls.from_metadata(props)

    def to_metadata(self) -> dict[str, str]:
        """Serialise to the string key-value form ONNX metadata takes.

        Returns
        -------
        dict of str to str
            Keys and string values; ``quantile_levels`` as a JSON list.
        """
        out = {
            "name": self.name,
            "context_length": str(self.context_length),
            "horizon": str(self.horizon),
            "patch": str(self.patch),
            "quantile_levels": json.dumps(list(self.quantile_levels)),
            "reference_scale": repr(self.reference_scale),
            "scaling": self.scaling,
            "num_paths": str(self.num_paths),
            "channel_agnostic": "true" if self.channel_agnostic else "false",
        }
        if self.parameters is not None:
            out["parameters"] = str(self.parameters)
        out.update(self.extra)
        return out

    def to_dict(self) -> dict:
        """Plain-dict view, for logging and tests.

        Returns
        -------
        dict
            The dataclass fields.
        """
        return asdict(self)


def encode_roles(roles) -> list[int]:
    """Turn role names (or codes) into the integer codes the graph takes.

    Parameters
    ----------
    roles : sequence of str or int
        One of ``"target"``, ``"past"``, ``"future"`` (or 0, 1, 2) per channel.

    Returns
    -------
    list of int
        The codes.

    Raises
    ------
    ValueError
        On an unknown role, or if no channel is a target.
    """
    codes: list[int] = []
    for r in roles:
        if isinstance(r, str):
            if r not in ROLE_CODES:
                raise ValueError(
                    f"unknown role {r!r}; expected one of {list(ROLE_CODES)}"
                )
            codes.append(ROLE_CODES[r])
        else:
            code = int(r)
            if code not in ROLE_CODES.values():
                raise ValueError(f"unknown role code {code}; expected 0, 1 or 2")
            codes.append(code)
    if not codes:
        raise ValueError("a window needs at least one channel")
    if 0 not in codes:
        raise ValueError("a window needs at least one target channel")
    return codes


def _as_bool(value: str) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "y"}
