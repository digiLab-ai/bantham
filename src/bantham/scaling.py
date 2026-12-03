r"""Put every window on its own scale before the model sees it.

Each channel of a window is centred on its observed context mean :math:`\mu` and
divided by a scale :math:`s` fitted on the same context, in one of three ways:

``"relative"`` (the default)
    :math:`s = \sigma \sqrt{1 + \rho^2}`, where :math:`\sigma` is the context's
    standard deviation and :math:`\rho` the model's ``reference_scale``. The map
    is the same for a series in volts or in millivolts, so a forecast does not
    depend on the series' units: multiply a series by any positive constant, or
    add one to it, and its forecast is multiplied, or shifted, by exactly the
    same amount.
``"absolute"``
    :math:`s = \sqrt{\sigma^2 + \rho^2}`, with :math:`\rho` in the series' own
    units: the map the released models were trained with. Its behaviour depends
    on the units — a series whose context varies by much less than :math:`\rho`
    is squashed towards a flat line — so it is there to reproduce training-time
    evaluations, not for new data.

``"v0"``
    The map the v0 graphs (``bantham-1.2M``, ``bantham-4.7M``) were trained with,
    named in their metadata. ``loc`` is the mean of the observed context. A target
    is scaled by ``sqrt(var + (1e-3 * mean|x|)**2 + 1e-4**2)``; every other channel
    by ``sqrt(var + rho**2)`` with ``rho`` the model's ``reference_scale``. Scaled
    values are not clipped.

In every mode the map is affine and monotone in each channel, so a floor or ceiling
in the series' units travels through it exactly, and a forecast in scaled units
comes back through its inverse without approximation. In ``"relative"`` scaling a
channel with no variation at all in its context is scaled by a millionth of its
level (by one if that is zero too), so it reads as flat — except a known-future
channel, whose horizon is known: one that is flat over the context (a setpoint
held steady) or missing from it takes its spread, and if it has no context its
level too, from every row of it supplied, so a step after a quiet spell reaches
the model as a step. Scaled values beyond :data:`CLIP` are clipped, as they were
in training, so a spike or a scheduled step never reaches the model at a size it
has not seen.

Over the horizon only known-future covariates stay visible; the horizon rows of
targets and past-only covariates are hidden from the model, whatever they hold.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .spec import SCALINGS, encode_roles

__all__ = [
    "CLIP",
    "RELATIVE_FLOOR",
    "V0_TARGET_ABS",
    "V0_TARGET_REL",
    "ScaledWindows",
    "bounds_array",
    "bounds_matrix",
    "scale_windows",
]

CLIP = 30.0
"""Scaled inputs are clipped to ``[-CLIP, CLIP]``, the range the model was trained on."""

RELATIVE_FLOOR = 1e-6
"""In ``"relative"`` scaling, a context spread below this share of the level counts as none."""

V0_TARGET_REL = 1e-3
"""In ``"v0"`` scaling, the share of a target's mean absolute level added to its spread."""

V0_TARGET_ABS = 1e-4
"""In ``"v0"`` scaling, the absolute floor on a target's scale, in the series' units."""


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
        Each channel's scale (see the module docstring).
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
        out = scaled * scale
        out += loc
        return out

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
        out = scaled * scale
        out += loc
        return out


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
    scaling: str = "relative",
    clip: float | None = CLIP,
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
        The share added in quadrature to every channel's context spread: a
        fraction of that spread (``"relative"``) or an amount in the series'
        units (``"absolute"``).
    scaling : {"relative", "absolute", "v0"}
        See the module docstring. ``"v0"`` is the map the v0 graphs were trained
        with and is what their metadata asks for; it applies no clip. ``"relative"`` makes forecasts independent of
        the series' units.
    clip : float or None
        Scaled values are clipped to ``[-clip, clip]`` before they reach the
        model; ``None`` turns that off.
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
    del filled
    centred = np.where(obs, ctx - loc[:, None, :], 0.0)
    np.square(centred, out=centred)
    var = centred.sum(axis=1) / count
    del centred
    rho = float(reference_scale)
    if scaling == "relative":
        sd = np.sqrt(var)
        flat = ~(sd > RELATIVE_FLOOR * np.abs(loc)) & (codes == 2)[None, :]
        if flat.any():
            # A known-future channel with no spread over the context (a setpoint
            # held steady) or no context at all is measured against every row of
            # it supplied: its horizon is known, and is the only spread it has.
            # A step after a quiet spell then reaches the model as a step, not as
            # a spike at the clip.
            win = X[:, :, codes == 2]
            wobs = ~np.isnan(win)
            wcount = np.maximum(wobs.sum(axis=1), 1)
            wloc = np.where(wobs, win, 0.0).sum(axis=1) / wcount
            wvar = (np.where(wobs, win - wloc[:, None, :], 0.0) ** 2).sum(
                axis=1
            ) / wcount
            empty = ~obs.any(axis=1)[:, codes == 2]
            f_loc, f_sd = loc[:, codes == 2], sd[:, codes == 2]
            f_flat = flat[:, codes == 2]
            loc[:, codes == 2] = np.where(f_flat & empty, wloc, f_loc)
            sd[:, codes == 2] = np.where(f_flat, np.maximum(f_sd, np.sqrt(wvar)), f_sd)
        # A spread below a millionth of the level is floating-point noise; a
        # channel with none at all (and a level of zero) is scaled by one.
        sd = np.maximum(sd, RELATIVE_FLOOR * np.abs(loc))
        scale = np.where(sd > 0, sd * np.sqrt(1.0 + rho**2), 1.0)
    elif scaling == "absolute":
        scale = np.sqrt(var + rho**2)
    elif scaling == "v0":
        # The map the v0 graphs were trained with. Targets: the context spread plus
        # a small share of the mean absolute level, so a smooth series in small
        # units is not flattened. Every other channel: the spread plus rho, in the
        # channel's own units. Nothing is clipped, as nothing was in training.
        level = np.where(obs, np.abs(ctx), 0.0).sum(axis=1) / count
        target_scale = np.sqrt(var + (V0_TARGET_REL * level) ** 2 + V0_TARGET_ABS**2)
        scale = np.where((codes == 0)[None, :], target_scale, np.sqrt(var + rho**2))
        clip = None
    else:
        raise ValueError(f"scaling must be one of {SCALINGS}; got {scaling!r}")

    scaled = X - loc[:, None, :]
    scaled /= scale[:, None, :]
    if clip is not None:
        np.clip(scaled, -float(clip), float(clip), out=scaled)
    visible = ~np.isnan(X)
    future = codes == 2
    visible[:, context_length:] &= future[None, None, :]
    np.copyto(scaled, 0.0, where=~visible)

    targets = np.flatnonzero(codes == 0)
    lower_arr = bounds_matrix(lower, n, channels, default=-np.inf, name="lower")
    upper_arr = bounds_matrix(upper, n, channels, default=np.inf, name="upper")
    if np.any(lower_arr >= upper_arr):
        raise ValueError("every lower bound must sit below its upper bound")
    floor = ((lower_arr - loc) / scale)[:, targets]
    ceiling = ((upper_arr - loc) / scale)[:, targets]

    return ScaledWindows(
        values=scaled,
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
