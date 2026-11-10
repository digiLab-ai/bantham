"""Hard constraints on a forecast.

An asset's physical limits are not statistics to be learned; they are facts. A
pump's flow is not negative, a tank does not hold more than its volume, a valve
does not travel faster than its actuator. This module makes a forecast *admissible*
by projecting it onto those limits:

- :class:`Bounds` — a floor and a ceiling per target channel, applied by clipping.
  Because the model's own scaling is affine and monotone per channel, clipping in
  the series' units is the same operation the graph performs internally on its
  sample paths; applying it again here is idempotent and lets a caller tighten
  the limits per asset without re-running the model.
- :class:`RateLimit` — a cap on the change between consecutive steps, applied
  sequentially along the horizon from the last observed value.

Everything here is a projection: the forecast is moved the least distance needed
to satisfy the constraint, nothing else about it changes. For a *soft* constraint
or one that should reshape the whole predictive rather than clip it, see the
Uncertainty Engine's guided inference (``docs/uncertainty-engine.md``).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

__all__ = [
    "Bounds",
    "RateLimit",
    "project_paths",
    "project_quantiles",
    "rate_limit_paths",
    "violation_rate",
]


@dataclass(frozen=True)
class Bounds:
    """A floor and a ceiling per target channel, in the series' units.

    Parameters
    ----------
    lower : sequence of float or None
        Floor per target channel; ``None`` for none.
    upper : sequence of float or None
        Ceiling per target channel; ``None`` for none.
    """

    lower: tuple[float, ...]
    upper: tuple[float, ...]

    def __init__(
        self,
        lower: Sequence[float | None] | None = None,
        upper: Sequence[float | None] | None = None,
        *,
        n_targets: int | None = None,
    ) -> None:
        if lower is None and upper is None and n_targets is None:
            raise ValueError("give lower, upper, or n_targets")
        n = n_targets
        for name, b in (("lower", lower), ("upper", upper)):
            if b is not None:
                if n is None:
                    n = len(b)
                elif len(b) != n:
                    raise ValueError(f"{name} has {len(b)} entries; expected {n}")
        assert n is not None
        lower = [None] * n if lower is None else list(lower)
        upper = [None] * n if upper is None else list(upper)
        lo = tuple(-np.inf if b is None or np.isnan(b) else float(b) for b in lower)
        hi = tuple(np.inf if b is None or np.isnan(b) else float(b) for b in upper)
        if any(a >= b for a, b in zip(lo, hi, strict=True)):
            raise ValueError("every lower bound must sit below its upper bound")
        object.__setattr__(self, "lower", lo)
        object.__setattr__(self, "upper", hi)

    @property
    def n_targets(self) -> int:
        """Number of target channels."""
        return len(self.lower)

    def arrays(self) -> tuple[np.ndarray, np.ndarray]:
        """Return the bounds as float arrays.

        Returns
        -------
        tuple of ndarray
            ``(lower, upper)``, each of shape ``(n_targets,)``.
        """
        return np.asarray(self.lower, dtype=np.float64), np.asarray(
            self.upper, dtype=np.float64
        )


@dataclass(frozen=True)
class RateLimit:
    """A cap on the absolute change between consecutive horizon steps.

    Parameters
    ----------
    max_change : sequence of float or None
        Per target channel, the largest step-to-step change allowed, in the
        series' units per step; ``None`` for no limit.
    """

    max_change: tuple[float, ...]

    def __init__(self, max_change: Sequence[float | None]) -> None:
        caps = tuple(np.inf if c is None else float(c) for c in max_change)
        if any(c <= 0 for c in caps):
            raise ValueError("max_change must be positive")
        object.__setattr__(self, "max_change", caps)

    @property
    def n_targets(self) -> int:
        """Number of target channels."""
        return len(self.max_change)


def _broadcast(bound: np.ndarray, n_targets: int, name: str) -> np.ndarray:
    bound = np.asarray(bound, dtype=np.float64)
    if bound.ndim == 1:
        bound = bound[None, :]
    if bound.ndim != 2 or bound.shape[1] != n_targets:
        raise ValueError(
            f"{name} must be (n_targets,) or (n, n_targets) with n_targets={n_targets}"
        )
    return bound


def project_quantiles(
    quantiles: np.ndarray, lower: np.ndarray, upper: np.ndarray
) -> np.ndarray:
    """Clip quantiles to a floor and ceiling per target channel.

    Parameters
    ----------
    quantiles : ndarray of shape (n, n_targets, horizon, n_levels)
        Quantiles in the series' units.
    lower, upper : ndarray of shape (n_targets,) or (n, n_targets)
        Floor and ceiling; ``-inf``/``inf`` for none.

    Returns
    -------
    ndarray of shape (n, n_targets, horizon, n_levels)
        The clipped quantiles. Levels that never cross stay that way.
    """
    q = np.asarray(quantiles, dtype=np.float64)
    lo = _broadcast(lower, q.shape[1], "lower")[:, :, None, None]
    hi = _broadcast(upper, q.shape[1], "upper")[:, :, None, None]
    return np.clip(q, lo, hi)


def project_paths(
    paths: np.ndarray, lower: np.ndarray, upper: np.ndarray
) -> np.ndarray:
    """Clip sample paths to a floor and ceiling per target channel.

    Parameters
    ----------
    paths : ndarray of shape (n, n_paths, n_targets, horizon)
        Sample paths in the series' units.
    lower, upper : ndarray of shape (n_targets,) or (n, n_targets)
        Floor and ceiling; ``-inf``/``inf`` for none.

    Returns
    -------
    ndarray of shape (n, n_paths, n_targets, horizon)
        The clipped paths.
    """
    p = np.asarray(paths, dtype=np.float64)
    lo = _broadcast(lower, p.shape[2], "lower")[:, None, :, None]
    hi = _broadcast(upper, p.shape[2], "upper")[:, None, :, None]
    return np.clip(p, lo, hi)


def rate_limit_paths(
    paths: np.ndarray,
    max_change: np.ndarray,
    *,
    start: np.ndarray | None = None,
) -> np.ndarray:
    """Limit the step-to-step change of sample paths along the horizon.

    Each step is moved the least distance needed so that it lies within
    ``max_change`` of the (already limited) step before it. The first step is
    limited against ``start`` when given.

    Parameters
    ----------
    paths : ndarray of shape (n, n_paths, n_targets, horizon)
        Sample paths in the series' units.
    max_change : ndarray of shape (n_targets,)
        The largest change allowed per step; ``inf`` for none.
    start : ndarray of shape (n, n_targets), optional
        The last observed value of each target, which the first horizon step is
        limited against. When omitted the first step is left alone.

    Returns
    -------
    ndarray of shape (n, n_paths, n_targets, horizon)
        The rate-limited paths.
    """
    p = np.array(paths, dtype=np.float64, copy=True)
    cap = np.asarray(max_change, dtype=np.float64)
    if cap.shape != (p.shape[2],):
        raise ValueError("max_change must have one entry per target channel")
    cap = cap[None, None, :]
    if start is not None:
        s = np.asarray(start, dtype=np.float64)[:, None, :]
        p[..., 0] = np.clip(p[..., 0], s - cap, s + cap)
    for h in range(1, p.shape[-1]):
        prev = p[..., h - 1]
        p[..., h] = np.clip(p[..., h], prev - cap, prev + cap)
    return p


def violation_rate(
    values: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    *,
    target_axis: int,
) -> np.ndarray:
    """Fraction of forecast values outside a floor or ceiling, per target.

    Parameters
    ----------
    values : ndarray
        Quantiles ``(n, n_targets, horizon, n_levels)`` or paths
        ``(n, n_paths, n_targets, horizon)``.
    lower, upper : ndarray of shape (n_targets,) or (n, n_targets)
        Floor and ceiling; ``-inf``/``inf`` for none.
    target_axis : int
        Which axis of ``values`` indexes the target channels (1 for quantiles,
        2 for paths).

    Returns
    -------
    ndarray of shape (n_targets,)
        The violation rate per target channel, over everything else.
    """
    v = np.asarray(values, dtype=np.float64)
    n_targets = v.shape[target_axis]
    lo = _broadcast(lower, n_targets, "lower")
    hi = _broadcast(upper, n_targets, "upper")
    # Bring the bounds to (n, n_targets, 1, ...) against values with the window
    # axis first and the target axis second.
    v = np.moveaxis(v, target_axis, 1)
    tail = (1,) * (v.ndim - 2)
    bad = (v < lo.reshape(*lo.shape, *tail)) | (v > hi.reshape(*hi.shape, *tail))
    return np.moveaxis(bad, 1, 0).reshape(n_targets, -1).mean(axis=1)
