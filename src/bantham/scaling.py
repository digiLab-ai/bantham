"""Put every window on its own scale, the way the model was trained to see it.

Each channel of a window is centred on its observed context mean and divided by
``sqrt(var_context + reference_scale**2)``: the reference scale keeps a flat
channel on a sensible scale instead of blowing it up. The map is affine and
monotone in each channel, so a floor or ceiling in the series' units travels
through it exactly, and a forecast in scaled units comes back through its inverse
without approximation.

Over the horizon only known-future covariates stay visible; the horizon rows of
targets and past-only covariates are hidden from the model, whatever they hold.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .spec import encode_roles

__all__ = ["ScaledWindows", "bounds_array", "bounds_matrix", "scale_windows"]


@dataclass
class ScaledWindows:
    """Windows on their own scale, with what is needed to come back.

    Attributes
    ----------
    values : ndarray of shape (n, length, channels)
        Scaled values, zero wherever the model may not look.
    observed : ndarray of shape (n, length, channels), bool
        Which values the model may look at.
    loc : ndarray of shape (n, channels)
        Each channel's context mean.
    scale : ndarray of shape (n, channels)
        Each channel's ``sqrt(var_context + reference_scale**2)``.
    floor, ceiling : ndarray of shape (n, n_targets)
        The target channels' bounds in scaled units, ``-inf``/``inf`` for none.
    lower, upper : ndarray of shape (n, n_targets)
        The same bounds in the series' units.
    roles : ndarray of shape (channels,), int
        Role codes: 0 target, 1 past-only, 2 known-future.
    targets : ndarray of shape (n_targets,), int
        Indices of the target channels.
    context_length : int
        Steps of history in each window.
    """

    values: np.ndarray
    observed: np.ndarray
    loc: np.ndarray
    scale: np.ndarray
    floor: np.ndarray
    ceiling: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    roles: np.ndarray
    targets: np.ndarray
    context_length: int

    @property
    def n_windows(self) -> int:
        """Number of windows."""
        return int(self.values.shape[0])

    @property
    def horizon(self) -> int:
        """Steps after the context in each window."""
        return int(self.values.shape[1]) - self.context_length

    def quantiles_to_series_units(self, scaled: np.ndarray) -> np.ndarray:
        """Undo the scaling on a quantile-lane output.

        Parameters
        ----------
        scaled : ndarray of shape (n, n_targets, horizon, n_levels)
            Quantiles in scaled units.

        Returns
        -------
        ndarray of shape (n, n_targets, horizon, n_levels)
            Quantiles in the series' units.
        """
        loc = self.loc[:, self.targets][:, :, None, None]
        scale = self.scale[:, self.targets][:, :, None, None]
        return scaled * scale + loc

    def paths_to_series_units(self, scaled: np.ndarray) -> np.ndarray:
        """Undo the scaling on a path-lane output.

        Parameters
        ----------
        scaled : ndarray of shape (n, n_paths, n_targets, horizon)
            Sample paths in scaled units.

        Returns
        -------
        ndarray of shape (n, n_paths, n_targets, horizon)
            Sample paths in the series' units.
        """
        loc = self.loc[:, self.targets][:, None, :, None]
        scale = self.scale[:, self.targets][:, None, :, None]
        return scaled * scale + loc


def bounds_array(
    bounds: Sequence[float | None] | np.ndarray | None,
    channels: int,
    *,
    default: float,
    name: str,
) -> np.ndarray:
    """Normalise a per-channel bound list to a float array.

    Parameters
    ----------
    bounds : sequence of float or None, optional
        One entry per channel; ``None`` (or a missing list) means no bound.
    channels : int
        Number of channels.
    default : float
        The value standing for "no bound" (``-inf`` or ``inf``).
    name : str
        The argument's name, for the error message.

    Returns
    -------
    ndarray of shape (channels,)
        The bounds as floats.
    """
    if bounds is None:
        return np.full(channels, default, dtype=np.float64)
    out = np.array(
        [default if b is None else float(b) for b in bounds], dtype=np.float64
    )
    if out.shape != (channels,):
        raise ValueError(f"{name} must have one entry per channel ({channels})")
    return np.where(np.isnan(out), default, out)


def bounds_matrix(
    bounds,
    n: int,
    channels: int,
    *,
    default: float,
    name: str,
) -> np.ndarray:
    """Normalise a bound given in any of the accepted forms to ``(n, channels)``.

    Parameters
    ----------
    bounds : None, float, sequence of float or None, or ndarray
        ``None`` for no bound anywhere; a scalar for the same bound on every
        channel of every window; one entry per channel (``None`` or NaN for no
        bound on that channel), shared by every window; or an ``(n, channels)``
        array with a bound per window and channel.
    n : int
        Number of windows.
    channels : int
        Number of channels.
    default : float
        The value standing for "no bound" (``-inf`` or ``inf``).
    name : str
        The argument's name, for the error message.

    Returns
    -------
    ndarray of shape (n, channels)
        The bounds as floats.
    """
    if bounds is None:
        return np.full((n, channels), default, dtype=np.float64)
    if np.ndim(bounds) == 0:
        value = default if bounds is None or np.isnan(bounds) else float(bounds)
        return np.full((n, channels), value, dtype=np.float64)
    if np.ndim(bounds) == 1:
        row = bounds_array(bounds, channels, default=default, name=name)
        return np.broadcast_to(row[None, :], (n, channels)).copy()
    if isinstance(bounds, np.ndarray):
        out = bounds.astype(np.float64)
    else:
        out = np.array(
            [[np.nan if b is None else float(b) for b in row] for row in bounds],
            dtype=np.float64,
        )
    if out.shape != (n, channels):
        raise ValueError(
            f"{name} must be a scalar, one entry per channel ({channels}) or an "
            f"array of shape ({n}, {channels}); got shape {out.shape}"
        )
    return np.where(np.isnan(out), default, out)


def scale_windows(
    X: np.ndarray,
    roles: Sequence[str | int],
    *,
    context_length: int,
    reference_scale: float,
    lower: Sequence[float | None] | None = None,
    upper: Sequence[float | None] | None = None,
) -> ScaledWindows:
    """Put windows on each channel's own scale.

    Parameters
    ----------
    X : ndarray of shape (n, length, channels) or (length, channels)
        Windows in the series' units, NaN where a value is missing. ``length``
        is ``context_length`` plus however many horizon rows are supplied.
    roles : sequence of str or int
        Each channel's role: ``"target"``, ``"past"`` or ``"future"``.
    context_length : int
        Steps of history.
    reference_scale : float
        The share added in quadrature to every channel's context spread.
    lower, upper : float, sequence of float or None, or ndarray, optional
        Each channel's floor and ceiling in the series' units: a scalar for
        every channel, one entry per channel (``None`` for no bound), or an
        ``(n, channels)`` array with a bound per window. Only the target
        channels' bounds are used.

    Returns
    -------
    ScaledWindows
        The scaled windows and the inverse map.

    Raises
    ------
    ValueError
        On a shape or role mismatch, or a context shorter than the window.
    """
    X = np.asarray(X, dtype=np.float64)
    if X.ndim == 2:
        X = X[None]
    if X.ndim != 3:
        raise ValueError(f"X must be (n, length, channels); got shape {X.shape}")
    n, length, channels = X.shape
    if length < context_length:
        raise ValueError(
            f"windows have {length} rows but the context is {context_length} steps"
        )
    codes = np.asarray(encode_roles(roles), dtype=np.int64)
    if codes.shape != (channels,):
        raise ValueError(
            f"roles has {codes.shape[0]} entries but the windows have {channels} channels"
        )

    ctx = X[:, :context_length]
    obs = ~np.isnan(ctx)
    count = np.maximum(obs.sum(axis=1), 1)
    filled = np.where(obs, ctx, 0.0)
    loc = filled.sum(axis=1) / count
    centred = np.where(obs, ctx - loc[:, None, :], 0.0)
    var = (centred**2).sum(axis=1) / count
    scale = np.sqrt(var + float(reference_scale) ** 2)

    scaled = (X - loc[:, None, :]) / scale[:, None, :]
    observed = ~np.isnan(X)
    visible = observed.copy()
    future = codes == 2
    visible[:, context_length:] &= future[None, None, :]
    values = np.where(visible, scaled, 0.0)

    targets = np.flatnonzero(codes == 0)
    lower_arr = bounds_matrix(lower, n, channels, default=-np.inf, name="lower")
    upper_arr = bounds_matrix(upper, n, channels, default=np.inf, name="upper")
    if np.any(lower_arr >= upper_arr):
        raise ValueError("every lower bound must sit below its upper bound")
    floor = ((lower_arr - loc) / scale)[:, targets]
    ceiling = ((upper_arr - loc) / scale)[:, targets]

    return ScaledWindows(
        values=values,
        observed=visible,
        loc=loc,
        scale=scale,
        floor=floor,
        ceiling=ceiling,
        lower=lower_arr[:, targets],
        upper=upper_arr[:, targets],
        roles=codes,
        targets=targets,
        context_length=int(context_length),
    )
