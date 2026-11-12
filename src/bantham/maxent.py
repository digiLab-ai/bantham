r"""The maximum-entropy tilt: correct a forecast cloud with what you know.

The path lane gives a cloud of sample paths — an empirical predictive. Often an
operator knows something about the quantity the cloud does not: the 1-in-50
exceedance of an alarm limit from years of records, the mean demand over the next
shift from a schedule, the coverage an interval should have on this asset. The
Monte Carlo estimate of a tail is also just noisy — with 64 paths a 2% event is
one path, or none.

The tilt folds that knowledge in with the smallest possible change to the cloud.
Given base weights :math:`w^0` (uniform unless the graph says otherwise), feature
functions :math:`g_j` of a path and targets :math:`c_j`, it finds the weights

.. math::

    w_k \propto w^0_k \exp\!\big(\lambda \cdot g(x_k)\big),
    \qquad \sum_k w_k\, g_j(x_k) = c_j \quad \forall j,

which minimise the Kullback–Leibler divergence from :math:`w^0` subject to the
constraints — the maximum-entropy, or exponential-family, solution. The
multipliers :math:`\lambda` solve the convex dual

.. math::

    \psi(\lambda) = \log \sum_k w^0_k \exp(\lambda \cdot g_k) - \lambda \cdot c,

whose gradient is the constraint residual :math:`\mathbb{E}_w[g] - c` and whose
Hessian is the covariance of :math:`g` under :math:`w`, so a damped Newton
iteration converges in a handful of steps. A target outside the range the cloud
spans is infeasible and is reported as such rather than fitted badly.

The tilted cloud is read out through :func:`weighted_quantiles`, or scored
directly with the weighted forms in :mod:`bantham.scoring`.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

__all__ = [
    "Constraint",
    "InfeasibleConstraint",
    "TiltResult",
    "effective_sample_size",
    "event_probability",
    "exceedance",
    "expected",
    "interval_coverage",
    "mean_at",
    "quantile_at",
    "tilt",
    "weighted_quantiles",
]

Feature = Callable[..., np.ndarray]
"""Maps paths ``(n, n_paths, n_targets, horizon)`` to a feature ``(n, n_paths)``.

A *named* feature (see :class:`Constraint`) takes the target names as a second
argument, so it can refer to a target as ``"temp"`` rather than ``0``.
"""


class InfeasibleConstraint(ValueError):
    """A target lies outside the range the cloud can reach by reweighting."""


@dataclass(frozen=True)
class Constraint:
    """One moment constraint on the tilted cloud.

    Parameters
    ----------
    feature : callable
        Maps paths of shape ``(n, n_paths, n_targets, horizon)`` to a feature per
        path, shape ``(n, n_paths)``. A named feature also takes the sequence of
        target names (or ``None``) as a second argument.
    target : float or ndarray of shape (n,)
        The value the feature's weighted mean must take, for every window or
        per window.
    name : str
        A label, for messages.
    named : bool
        Whether ``feature`` takes the target names as its second argument.
    """

    feature: Feature
    target: float | np.ndarray
    name: str = "constraint"
    named: bool = False

    def evaluate(self, paths: np.ndarray, names=None) -> np.ndarray:
        """Evaluate the feature on a batch of path clouds.

        Parameters
        ----------
        paths : ndarray of shape (n, n_paths, n_targets, horizon)
            Sample paths.
        names : sequence of str, optional
            The target names, for a named feature.

        Returns
        -------
        ndarray of shape (n, n_paths)
            The feature per path.
        """
        out = self.feature(paths, names) if self.named else self.feature(paths)
        return np.asarray(out, dtype=np.float64)


def _per_window(fn: Callable[..., np.ndarray]) -> Feature:
    """Lift a per-window rule ``(n_targets, horizon, n_paths) -> (n_paths,)`` to a batch."""

    def feature(paths: np.ndarray, names=None) -> np.ndarray:
        # Paths arrive as (n, n_paths, n_targets, horizon); the events module
        # reads one window as (n_targets, horizon, n_paths).
        return np.stack(
            [
                np.asarray(fn(p.transpose(1, 2, 0), names), dtype=np.float64)
                for p in paths
            ]
        )

    return feature


# -- the common constraints -------------------------------------------------------


def mean_at(target: int, step: int, value: float) -> Constraint:
    """Pin the weighted mean of a target at one horizon step.

    Parameters
    ----------
    target : int
        Index of the target channel.
    step : int
        Horizon step (0 is the first forecast step).
    value : float
        The mean to hit, in the series' units.

    Returns
    -------
    Constraint
        The constraint.
    """
    return Constraint(
        lambda p: p[:, :, target, step], float(value), f"mean[{target},{step}]={value}"
    )


def exceedance(
    target: int, step: int, threshold: float, probability: float
) -> Constraint:
    """Pin the probability that a target exceeds a threshold at one step.

    Parameters
    ----------
    target : int
        Index of the target channel.
    step : int
        Horizon step.
    threshold : float
        The level, in the series' units.
    probability : float
        The required ``P(x > threshold)``, strictly inside (0, 1).

    Returns
    -------
    Constraint
        The constraint.
    """
    _check_probability(probability)
    return Constraint(
        lambda p: (p[:, :, target, step] > threshold).astype(np.float64),
        float(probability),
        f"P[x[{target},{step}] > {threshold}]={probability}",
    )


def quantile_at(target: int, step: int, level: float, value: float) -> Constraint:
    """Pin a quantile of a target at one step: ``P(x <= value) = level``.

    Parameters
    ----------
    target : int
        Index of the target channel.
    step : int
        Horizon step.
    level : float
        The quantile level, strictly inside (0, 1).
    value : float
        The quantile's value, in the series' units.

    Returns
    -------
    Constraint
        The constraint.
    """
    _check_probability(level)
    return Constraint(
        lambda p: (p[:, :, target, step] <= value).astype(np.float64),
        float(level),
        f"P[x[{target},{step}] <= {value}]={level}",
    )


def interval_coverage(
    target: int, step: int, lower: float, upper: float, probability: float
) -> Constraint:
    """Pin the probability that a target lies inside an interval at one step.

    Parameters
    ----------
    target : int
        Index of the target channel.
    step : int
        Horizon step.
    lower, upper : float
        The interval, in the series' units.
    probability : float
        The required ``P(lower <= x <= upper)``, strictly inside (0, 1).

    Returns
    -------
    Constraint
        The constraint.
    """
    _check_probability(probability)
    if lower >= upper:
        raise ValueError("lower must sit below upper")

    def inside(p: np.ndarray) -> np.ndarray:
        x = p[:, :, target, step]
        return ((x >= lower) & (x <= upper)).astype(np.float64)

    return Constraint(
        inside, float(probability), f"P[{lower} <= x[{target},{step}] <= {upper}]"
    )


def event_probability(event, probability: float | np.ndarray) -> Constraint:
    """Pin the probability of an event built with :mod:`bantham.events`.

    Parameters
    ----------
    event : Event, Condition or callable
        The event; a condition means "at some step of the horizon"; a plain
        callable maps one window's paths ``(n_targets, horizon, n_paths)`` to
        ``(n_paths,)`` booleans.
    probability : float or ndarray of shape (n,)
        The required probability, strictly inside (0, 1), for every window or
        per window.

    Returns
    -------
    Constraint
        The constraint.

    Examples
    --------
    >>> from bantham.events import above
    >>> c = event_probability(above("temp", 80).for_at_least(6), 0.05)
    """
    from .events import as_event

    for p in np.atleast_1d(np.asarray(probability, dtype=np.float64)):
        _check_probability(float(p))
    e = as_event(event)
    return Constraint(
        _per_window(lambda p, names: e(p, names)),
        probability if np.ndim(probability) else float(probability),
        f"P({e.label})={probability}",
        named=True,
    )


def expected(feature, value: float | np.ndarray) -> Constraint:
    """Pin the expectation of a feature of the path.

    Parameters
    ----------
    feature : Feature or callable
        A feature from :mod:`bantham.events` (``peak``, ``total``, ...), or a
        plain callable mapping one window's paths ``(n_targets, horizon,
        n_paths)`` to ``(n_paths,)``.
    value : float or ndarray of shape (n,)
        The expectation to hit, for every window or per window.

    Returns
    -------
    Constraint
        The constraint.

    Examples
    --------
    >>> from bantham.events import total
    >>> c = expected(total("energy", 0, 24), 410.0)
    """
    from .events import Feature as EventFeature

    if isinstance(feature, EventFeature):
        fn = feature
        label = feature.label
    elif callable(feature):

        def fn(p, names=None):
            return feature(p)

        label = getattr(feature, "__name__", "feature")
    else:
        raise TypeError(f"not a feature: {feature!r}")
    return Constraint(
        _per_window(fn),
        value if np.ndim(value) else float(value),
        f"E[{label}]={value}",
        named=True,
    )


def _check_probability(value: float) -> None:
    if not 0.0 < value < 1.0:
        raise ValueError("a probability constraint must lie strictly inside (0, 1)")


# -- the solve ----------------------------------------------------------------------


@dataclass
class TiltResult:
    r"""The tilted cloud.

    Attributes
    ----------
    weights : ndarray of shape (n, n_paths)
        The tilted weights; each row sums to one.
    multipliers : ndarray of shape (n, n_constraints)
        The Lagrange multipliers :math:`\lambda`.
    achieved : ndarray of shape (n, n_constraints)
        The constraints' weighted means under the tilted weights.
    residual : ndarray of shape (n,)
        Largest absolute constraint residual per window.
    converged : ndarray of shape (n,), bool
        Whether each window met the tolerance.
    iterations : int
        Newton steps taken.
    kl : ndarray of shape (n,)
        KL divergence of the tilted weights from the base weights.
    """

    weights: np.ndarray
    multipliers: np.ndarray
    achieved: np.ndarray
    residual: np.ndarray
    converged: np.ndarray
    iterations: int
    kl: np.ndarray

    @property
    def ess(self) -> np.ndarray:
        """Effective sample size of the tilted weights, per window."""
        return effective_sample_size(self.weights)


def effective_sample_size(weights: np.ndarray) -> np.ndarray:
    """Kish's effective sample size, ``1 / sum(w**2)``, per row.

    Parameters
    ----------
    weights : ndarray of shape (n, n_paths)
        Normalised weights.

    Returns
    -------
    ndarray of shape (n,)
        How many equally weighted paths the cloud is worth.
    """
    w = np.asarray(weights, dtype=np.float64)
    return 1.0 / np.sum(w**2, axis=-1)


def tilt(
    paths: np.ndarray,
    constraints: Sequence[Constraint],
    *,
    weights: np.ndarray | None = None,
    names: Sequence[str] | None = None,
    tol: float = 1e-8,
    max_iter: int = 100,
    ridge: float = 1e-12,
    strict: bool = True,
) -> TiltResult:
    """Tilt a cloud of sample paths to satisfy moment constraints.

    Parameters
    ----------
    paths : ndarray of shape (n, n_paths, n_targets, horizon) or (n_paths, n_targets, horizon)
        Sample paths in the series' units.
    constraints : sequence of Constraint
        The constraints to satisfy. Each applies to every window, with one target
        for all or a target per window.
    weights : ndarray of shape (n, n_paths), optional
        Base weights; uniform when omitted.
    names : sequence of str, optional
        The target names, for constraints built from named events.
    tol : float
        Convergence tolerance on the largest absolute constraint residual.
    max_iter : int
        Newton iteration cap.
    ridge : float
        Added to the Hessian's diagonal for numerical safety.
    strict : bool
        Raise on an infeasible or unconverged window (default) rather than
        return it flagged.

    Returns
    -------
    TiltResult
        The tilted weights and diagnostics.

    Raises
    ------
    InfeasibleConstraint
        If a target lies outside the range the cloud spans (``strict``).
    RuntimeError
        If Newton does not converge within ``max_iter`` (``strict``).
    """
    p = np.asarray(paths, dtype=np.float64)
    if p.ndim == 3:
        p = p[None]
    if p.ndim != 4:
        raise ValueError("paths must be (n, n_paths, n_targets, horizon)")
    if not constraints:
        raise ValueError("give at least one constraint")
    n, k = p.shape[:2]

    G = np.stack([c.evaluate(p, names) for c in constraints], -1)
    if G.shape != (n, k, len(constraints)):
        raise ValueError("every feature must return an array of shape (n, n_paths)")
    try:
        c = np.stack(
            [
                np.broadcast_to(np.asarray(c.target, dtype=np.float64), (n,))
                for c in constraints
            ],
            -1,
        )
    except ValueError as err:
        raise ValueError(
            "a constraint's target must be a scalar or one value per window"
        ) from err

    if weights is None:
        logw0 = np.full((n, k), -np.log(k))
    else:
        w0 = np.asarray(weights, dtype=np.float64)
        if w0.shape != (n, k) or np.any(w0 < 0):
            raise ValueError("weights must be non-negative with shape (n, n_paths)")
        w0 = w0 / w0.sum(axis=1, keepdims=True)
        with np.errstate(divide="ignore"):
            logw0 = np.log(w0)

    # Feasibility: the target must lie strictly inside the hull of the feature
    # values that carry weight (a target on the edge needs an infinite tilt).
    carried = np.isfinite(logw0)
    lo = np.where(carried[..., None], G, np.inf).min(axis=1)
    hi = np.where(carried[..., None], G, -np.inf).max(axis=1)
    degenerate = np.isclose(lo, hi)
    infeasible = ((c <= lo) | (c >= hi)) & ~(degenerate & np.isclose(c, lo))
    if np.any(infeasible):
        bad = [
            (int(i), constraints[int(j)].name, float(lo[i, j]), float(hi[i, j]))
            for i, j in zip(*np.nonzero(infeasible), strict=True)
        ]
        if strict:
            i, name, a, b = bad[0]
            raise InfeasibleConstraint(
                f"window {i}: {name} asks for a value the cloud cannot reach "
                f"(its paths span [{a:.4g}, {b:.4g}]); {len(bad)} such case(s)"
            )

    lam = np.zeros((n, len(constraints)))
    eye = np.eye(len(constraints))[None]
    active = ~infeasible.any(axis=1)
    iterations = 0
    while iterations < max_iter:
        iterations += 1
        w, logz = _weights(logw0, G, lam)
        m = np.einsum("nk,nkj->nj", w, G)
        r = m - c
        residual = np.abs(r).max(axis=1)
        active &= residual > tol
        if not active.any():
            break
        d = G - m[:, None, :]
        cov = np.einsum("nk,nkj,nkl->njl", w, d, d) + ridge * eye
        step = np.linalg.solve(cov, r[..., None])[..., 0]
        # Backtracking on the dual, per window. Near the solution the decrease
        # in the dual falls below floating-point resolution, so the Armijo test
        # carries a slack of that size; a window whose residual is already small
        # is in Newton's quadratic phase and takes the full step regardless.
        psi0 = logz - np.einsum("nj,nj->n", lam, c)
        slope = -np.einsum("nj,nj->n", r, step)
        slack = 1e-12 * (1.0 + np.abs(psi0))
        quadratic = residual < 1e-4
        t = np.ones(n)
        trial = lam.copy()
        for _ in range(40):
            trial = np.where(active[:, None], lam - t[:, None] * step, lam)
            _, logz_t = _weights(logw0, G, trial)
            psi_t = logz_t - np.einsum("nj,nj->n", trial, c)
            ok = (psi_t <= psi0 + 1e-4 * t * slope + slack) | quadratic | ~active
            if ok.all():
                break
            t = np.where(ok, t, t * 0.5)
        lam = trial

    w, _ = _weights(logw0, G, lam)
    m = np.einsum("nk,nkj->nj", w, G)
    r = m - c
    residual = np.abs(r).max(axis=1)
    converged = (residual <= tol) & ~infeasible.any(axis=1)
    if strict and not converged.all():
        i = int(np.argmax(~converged))
        raise RuntimeError(
            f"window {i}: the tilt did not converge in {max_iter} steps "
            f"(residual {residual[i]:.3g})"
        )
    with np.errstate(divide="ignore", invalid="ignore"):
        kl = np.where(w > 0, w * (np.log(w) - logw0), 0.0).sum(axis=1)
    return TiltResult(
        weights=w,
        multipliers=lam,
        achieved=m,
        residual=residual,
        converged=converged,
        iterations=iterations,
        kl=kl,
    )


def _weights(
    logw0: np.ndarray, G: np.ndarray, lam: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Normalised tilted weights and the log-normaliser, per window."""
    logits = logw0 + np.einsum("nkj,nj->nk", G, lam)
    top = logits.max(axis=1, keepdims=True)
    top = np.where(np.isfinite(top), top, 0.0)
    ex = np.exp(logits - top)
    z = ex.sum(axis=1, keepdims=True)
    return ex / z, (np.log(z) + top)[:, 0]


# -- reading the cloud out -------------------------------------------------------------


def weighted_quantiles(
    paths: np.ndarray, weights: np.ndarray | None, levels: Sequence[float]
) -> np.ndarray:
    """Quantiles of a (weighted) cloud of sample paths.

    The weighted empirical distribution is read at each level with linear
    interpolation between the midpoints of consecutive weight steps, which
    reduces to numpy's ``"hazen"`` quantile for uniform weights.

    Parameters
    ----------
    paths : ndarray of shape (n, n_paths, n_targets, horizon)
        Sample paths.
    weights : ndarray of shape (n, n_paths), optional
        Normalised weights; uniform when omitted.
    levels : sequence of float
        Quantile levels in (0, 1).

    Returns
    -------
    ndarray of shape (n, n_targets, horizon, n_levels)
        The quantiles, in the paths' units.
    """
    p = np.asarray(paths, dtype=np.float64)
    if p.ndim == 3:
        p = p[None]
    n, k = p.shape[:2]
    if weights is None:
        w = np.full((n, k), 1.0 / k)
    else:
        w = np.asarray(weights, dtype=np.float64)
        w = w / w.sum(axis=1, keepdims=True)
    # Equal weights need neither an argsort nor a sorted weight/CDF tensor.
    # Keep non-finite paths on the general route to preserve its handling of
    # NaNs and infinities rather than NumPy's NaN-propagating convention.
    if (weights is None or np.all(w == w[:, :1])) and np.isfinite(p).all():
        return np.moveaxis(np.quantile(p, levels, axis=1, method="hazen"), 0, -1)
    order = np.argsort(p, axis=1)
    sorted_p = np.take_along_axis(p, order, axis=1)
    w_b = np.broadcast_to(w[:, :, None, None], p.shape)
    sorted_w = np.take_along_axis(w_b, order, axis=1)
    cum = np.cumsum(sorted_w, axis=1)
    carries = sorted_w > 0
    # Midpoint of each weight step; samples with no weight take no part.
    pos = np.where(carries, cum - 0.5 * sorted_w, np.inf)
    # For every position, the latest weight-carrying sample at or before it.
    index = np.broadcast_to(np.arange(k)[None, :, None, None], p.shape)
    prev = np.maximum.accumulate(np.where(carries, index, -1), axis=1)

    def take(a: np.ndarray, j: np.ndarray) -> np.ndarray:
        return np.take_along_axis(a, j[:, None], axis=1)[:, 0]

    last = prev[:, -1]  # the heaviest-valued carrying sample
    out = np.empty(p.shape[:1] + p.shape[2:] + (len(levels),))
    for li, q in enumerate(levels):
        above = carries & (pos >= q)
        has_above = above.any(axis=1)
        j = np.where(has_above, np.argmax(above, axis=1), last)
        j_prev = take(prev, np.clip(j - 1, 0, k - 1))
        has_prev = (j > 0) & (j_prev >= 0) & has_above
        j_prev = np.where(has_prev, j_prev, j)
        x1, x0 = take(sorted_p, j), take(sorted_p, j_prev)
        p1, p0 = take(pos, j), take(pos, j_prev)
        span = p1 - p0
        frac = np.where(span > 0, (q - p0) / np.where(span > 0, span, 1.0), 1.0)
        frac = np.clip(frac, 0.0, 1.0)
        out[..., li] = np.where(has_prev, x0 + frac * (x1 - x0), x1)
    return out
