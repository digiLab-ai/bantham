"""Proper scores and calibration checks for probabilistic forecasts.

Every function returns a score per forecast point — shape ``(n, n_targets,
horizon)`` — and leaves the averaging to the caller, so a score can be cut by
asset, by channel or by lead time without recomputing it.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

__all__ = ["coverage", "crps", "interval_width", "pinball", "skill"]


def pinball(
    quantiles: np.ndarray, levels: Sequence[float], y: np.ndarray
) -> np.ndarray:
    """Mean pinball (quantile) loss over the levels, per forecast point.

    Parameters
    ----------
    quantiles : ndarray of shape (n, n_targets, horizon, n_levels)
        Forecast quantiles.
    levels : sequence of float
        Their levels, in the order of the last axis.
    y : ndarray of shape (n, n_targets, horizon)
        What happened. NaN where unknown; those points score NaN.

    Returns
    -------
    ndarray of shape (n, n_targets, horizon)
        The pinball loss averaged over levels.
    """
    q = np.asarray(quantiles, dtype=np.float64)
    tau = np.asarray(levels, dtype=np.float64)
    if q.shape[-1] != tau.shape[0]:
        raise ValueError("quantiles' last axis must match the number of levels")
    diff = np.asarray(y, dtype=np.float64)[..., None] - q
    loss = np.maximum(tau * diff, (tau - 1.0) * diff)
    return loss.mean(axis=-1)


def crps(
    paths: np.ndarray, y: np.ndarray, *, weights: np.ndarray | None = None
) -> np.ndarray:
    r"""Continuous ranked probability score of a sample cloud, per forecast point.

    For uniform weights the fair (unbiased) estimator

    .. math::

        \frac{1}{K}\sum_k |x_k - y| - \frac{1}{2K(K-1)} \sum_{k \ne l} |x_k - x_l|

    is used; with weights the plug-in form
    :math:`\sum_k w_k |x_k - y| - \tfrac12 \sum_{k,l} w_k w_l |x_k - x_l|`.
    Both are computed from the sorted sample in :math:`O(K \log K)`.

    Parameters
    ----------
    paths : ndarray of shape (n, n_paths, n_targets, horizon)
        Sample paths.
    y : ndarray of shape (n, n_targets, horizon)
        What happened.
    weights : ndarray of shape (n, n_paths), optional
        Normalised path weights (a tilted cloud). Uniform when omitted.

    Returns
    -------
    ndarray of shape (n, n_targets, horizon)
        CRPS in the series' units.
    """
    p = np.asarray(paths, dtype=np.float64)
    if p.ndim == 3:
        p = p[None]
    n, k = p.shape[:2]
    obs = np.asarray(y, dtype=np.float64)
    if obs.ndim == 2:
        obs = obs[None]
    if weights is None:
        w = np.full((n, k), 1.0 / k)
        fair = k / (k - 1) if k > 1 else 1.0
    else:
        w = np.asarray(weights, dtype=np.float64)
        w = w / w.sum(axis=1, keepdims=True)
        fair = 1.0
    w_b = np.broadcast_to(w[:, :, None, None], p.shape)

    term1 = np.sum(w_b * np.abs(p - obs[:, None]), axis=1)

    order = np.argsort(p, axis=1)
    xs = np.take_along_axis(p, order, axis=1)
    ws = np.take_along_axis(w_b, order, axis=1)
    cum = np.cumsum(ws, axis=1)
    below = cum - ws  # weight strictly below each sorted sample
    above = 1.0 - cum  # weight strictly above
    # sum_{k,l} w_k w_l |x_k - x_l| = 2 * sum_k w_k x_k (W_<k - W_>k)
    spread = 2.0 * np.sum(ws * xs * (below - above), axis=1)
    return term1 - 0.5 * fair * spread


def coverage(lower: np.ndarray, upper: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Whether each observation fell inside its interval.

    Parameters
    ----------
    lower, upper : ndarray of shape (n, n_targets, horizon)
        Interval bounds.
    y : ndarray of shape (n, n_targets, horizon)
        What happened.

    Returns
    -------
    ndarray of shape (n, n_targets, horizon), float
        1.0 inside, 0.0 outside, NaN where ``y`` is NaN. Its mean is the
        empirical coverage.
    """
    lo = np.asarray(lower, dtype=np.float64)
    hi = np.asarray(upper, dtype=np.float64)
    obs = np.asarray(y, dtype=np.float64)
    inside = ((obs >= lo) & (obs <= hi)).astype(np.float64)
    return np.where(np.isnan(obs), np.nan, inside)


def interval_width(lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
    """Width of each interval.

    Parameters
    ----------
    lower, upper : ndarray of shape (n, n_targets, horizon)
        Interval bounds.

    Returns
    -------
    ndarray of shape (n, n_targets, horizon)
        ``upper - lower``.
    """
    return np.asarray(upper, dtype=np.float64) - np.asarray(lower, dtype=np.float64)


def skill(score: np.ndarray, reference: np.ndarray) -> float:
    r"""Skill against a reference forecast, in percent.

    .. math::

        100 \left(1 - \exp \overline{\log (s_i / r_i)}\right)

    — one minus the geometric mean of the score ratios, so each series or test set
    counts the same whatever its units, and zero means "no better than the
    reference". The reference is usually the seasonal naive forecast; the
    benchmark protocol (``docs/benchmarks.md``) reports this number.

    Parameters
    ----------
    score : array-like
        The model's mean score (e.g. CRPS) per series or test set.
    reference : array-like
        The reference's mean score on the same cases, same order.

    Returns
    -------
    float
        The skill in percent; positive is better than the reference.
    """
    s = np.asarray(score, dtype=np.float64).ravel()
    r = np.asarray(reference, dtype=np.float64).ravel()
    if s.shape != r.shape:
        raise ValueError("score and reference must have the same shape")
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.log(s / r)
    ratio = ratio[np.isfinite(ratio)]
    if ratio.size == 0:
        raise ValueError("no finite score ratios")
    return float(100.0 * (1.0 - np.exp(ratio.mean())))
