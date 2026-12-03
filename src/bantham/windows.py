"""A window: the recent past of one asset's channels, and what is known ahead.

Bantham forecasts several channels of one asset at once. A :class:`Window` holds
them on one clock: ``values`` is ``(length, channels)`` in the series' own units
with NaN where a value is missing, ``roles`` says which channels are targets,
which are covariates observed only up to now and which are known over the horizon
too, and ``lower``/``upper`` carry each channel's physical limits.

``length`` is either the model's ``context_length`` (nothing known ahead) or
``context_length + horizon`` (the known-future covariates filled in over the
horizon; the horizon rows of every other channel are ignored, so leave them NaN).
A shorter history is accepted and left-padded with gaps.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from .spec import Role, encode_roles

if TYPE_CHECKING:  # pragma: no cover
    import pandas as pd

__all__ = ["Window", "stack"]


@dataclass
class Window:
    """One asset's channels on one clock.

    Parameters
    ----------
    values : ndarray of shape (length, channels)
        The series in their own units, NaN where missing.
    roles : sequence of str
        ``"target"``, ``"past"`` or ``"future"`` per channel.
    lower, upper : sequence of float or None, optional
        Each channel's floor and ceiling; ``None`` for none.
    channels : sequence of str, optional
        Channel names, for labelling outputs.
    """

    values: np.ndarray
    roles: Sequence[Role]
    lower: Sequence[float | None] | None = None
    upper: Sequence[float | None] | None = None
    channels: Sequence[str] | None = None
    _codes: list[int] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.values = np.asarray(self.values, dtype=np.float64)
        if self.values.ndim != 2:
            raise ValueError("values must be (length, channels)")
        n_channels = self.values.shape[1]
        self._codes = encode_roles(self.roles)
        if len(self._codes) != n_channels:
            raise ValueError(
                f"roles has {len(self._codes)} entries for {n_channels} channels"
            )
        for name, bound in (("lower", self.lower), ("upper", self.upper)):
            if bound is not None and len(bound) != n_channels:
                raise ValueError(f"{name} must have one entry per channel")
        if self.channels is not None and len(self.channels) != n_channels:
            raise ValueError("channels must have one name per channel")

    @property
    def length(self) -> int:
        """Rows in the window."""
        return int(self.values.shape[0])

    @property
    def n_channels(self) -> int:
        """Channels in the window."""
        return int(self.values.shape[1])

    @property
    def targets(self) -> list[int]:
        """Indices of the target channels."""
        return [i for i, c in enumerate(self._codes) if c == 0]

    @property
    def target_names(self) -> list[str]:
        """Names of the target channels (indices as strings when unnamed)."""
        names = self.channels or [str(i) for i in range(self.n_channels)]
        return [names[i] for i in self.targets]

    @classmethod
    def from_frame(
        cls,
        frame: pd.DataFrame,
        *,
        targets: Sequence[str],
        future: Sequence[str] = (),
        past: Sequence[str] | None = None,
        lower: dict[str, float] | None = None,
        upper: dict[str, float] | None = None,
    ) -> Window:
        """Build a window from a pandas frame with one column per channel.

        Parameters
        ----------
        frame : DataFrame
            Rows in time order, one column per channel, NaN where missing.
        targets : sequence of str
            Columns to forecast.
        future : sequence of str
            Columns known over the horizon.
        past : sequence of str, optional
            Columns observed only up to now. Defaults to every other column.
        lower, upper : dict of str to float, optional
            Bounds by column name.

        Returns
        -------
        Window
            The window, with channels ordered targets, then future, then past.
        """
        targets = list(targets)
        future = list(future)
        if past is None:
            past = [c for c in frame.columns if c not in targets and c not in future]
        columns = targets + future + list(past)
        roles: list[Role] = (
            ["target"] * len(targets) + ["future"] * len(future) + ["past"] * len(past)
        )
        lo = [None if lower is None else lower.get(c) for c in columns]
        hi = [None if upper is None else upper.get(c) for c in columns]
        values = frame[columns].to_numpy(dtype=np.float64)
        return cls(values, roles, lower=lo, upper=hi, channels=list(map(str, columns)))


def stack(windows: Sequence[Window]) -> dict[str, Any]:
    """Batch windows that share roles, bounds and length.

    Parameters
    ----------
    windows : sequence of Window
        Windows of one asset type: same channels in the same roles.

    Returns
    -------
    dict
        ``values`` of shape ``(n, length, channels)`` plus the shared ``roles``,
        ``lower`` and ``upper``, ready for :meth:`Forecaster.forecast`.

    Raises
    ------
    ValueError
        If the windows differ in roles, bounds or length.
    """
    if not windows:
        raise ValueError("no windows")
    first = windows[0]
    for w in windows[1:]:
        if w._codes != first._codes:
            raise ValueError("every window must have the same roles")
        if w.length != first.length:
            raise ValueError("every window must have the same length")
        if (w.lower, w.upper) != (first.lower, first.upper):
            raise ValueError("every window must have the same bounds")
    return {
        "values": np.stack([w.values for w in windows]),
        "roles": list(first.roles),
        "lower": first.lower,
        "upper": first.upper,
    }
