"""Events: plain-language questions about the forecast paths, built from small pieces.

A quantile answers "how high could it be at 14:00?". It cannot answer "will it stay
above the limit all afternoon?" or "will both pumps be overloaded at once?" — a 95th
percentile at every step is not a path anything will follow. Those questions need
the joint sample paths, and this module is how they are asked:

>>> from bantham.events import above, below, peak, total
>>> hot = above("temp", 80)                  # a condition: true or false at each step
>>> fc.prob(hot)                             # P(above 80 at some step)         # doctest: +SKIP
>>> fc.prob(hot.for_at_least(6))             # ... for 6 consecutive steps       # doctest: +SKIP
>>> fc.prob(hot.within(0, 24))               # ... at some step in the first 24  # doctest: +SKIP
>>> fc.prob(above("flow", 120) & below("level", 0.2))   # both at the same step  # doctest: +SKIP
>>> fc.prob(peak("flow") > 150)              # a feature of the whole path       # doctest: +SKIP
>>> fc.prob_by(hot)                          # P(it has happened by step h)      # doctest: +SKIP
>>> fc.first_time(hot)                       # first step on each path, -1 never # doctest: +SKIP

Variates are named (the target names a forecast carries) or indexed (0, 1, ...).
A condition used where an event is expected means "at some step of the horizon".
Everything here is a pure function of one series' paths, shaped ``(V, H, S)``:
``V`` targets, ``H`` horizon steps, ``S`` paths.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

__all__ = [
    "Condition",
    "Event",
    "Feature",
    "above",
    "as_event",
    "at_step",
    "below",
    "between",
    "condition",
    "event",
    "final",
    "mean",
    "peak",
    "rises_by",
    "total",
    "trough",
]

Var = int | str
Names = Sequence[str] | None


def _boolean_result(value, shape: tuple[int, ...], label: str) -> np.ndarray:
    result = np.asarray(value)
    if result.shape != shape:
        raise ValueError(f"{label} must return Boolean outcomes with shape {shape}")
    if result.dtype != np.bool_:
        raise TypeError(f"{label} outcomes must be Boolean")
    return result


def _index(v: Var, names: Names) -> int:
    if isinstance(v, (int, np.integer)):
        return int(v)
    if not names or v not in names:
        raise KeyError(
            f"unknown variate {v!r}; the targets are {list(names or [])} (or use an index)"
        )
    return list(names).index(v)


# -- conditions: true or false at each step of each path ------------------------------


class Condition:
    """A step-wise rule on one series' paths: ``(V, H, S)`` → ``(H, S)`` bool.

    Combine conditions at the same step with ``&``, ``|`` and ``~``; turn one into
    an :class:`Event` with a time qualifier (:meth:`anywhere`, :meth:`for_at_least`,
    ...). Used where an event is expected, a condition means :meth:`anywhere`.

    Parameters
    ----------
    fn : callable
        ``(paths, names) -> (H, S)`` boolean array.
    label : str
        How the condition reads, for messages and ``repr``.
    """

    def __init__(
        self, fn: Callable[[np.ndarray, Names], np.ndarray], label: str
    ) -> None:
        self.fn, self.label = fn, label

    def mask(self, paths: np.ndarray, names: Names = None) -> np.ndarray:
        """Evaluate the rule.

        Parameters
        ----------
        paths : ndarray of shape (V, H, S)
            One series' paths.
        names : sequence of str, optional
            Target names, for named variates.

        Returns
        -------
        ndarray of shape (H, S), bool
            True where the rule holds.
        """
        return _boolean_result(self.fn(paths, names), paths.shape[1:], "condition")

    def __and__(self, other):
        if isinstance(other, Condition):
            return Condition(
                lambda p, n: self.mask(p, n) & other.mask(p, n),
                f"({self.label} and {other.label})",
            )
        return self.anywhere() & other

    def __or__(self, other):
        if isinstance(other, Condition):
            return Condition(
                lambda p, n: self.mask(p, n) | other.mask(p, n),
                f"({self.label} or {other.label})",
            )
        return self.anywhere() | other

    def __invert__(self):
        return Condition(lambda p, n: ~self.mask(p, n), f"not {self.label}")

    def __repr__(self) -> str:
        return f"Condition({self.label})"

    def during(self, start: int, stop: int | None = None) -> Condition:
        """Count only the steps in ``[start, stop)``; still a condition, so it chains.

        Parameters
        ----------
        start : int
            First step counted.
        stop : int, optional
            One past the last step counted; the end of the horizon when omitted.

        Returns
        -------
        Condition
            The restricted condition, e.g. ``above("t", 80).during(0, 24).for_at_least(2)``.
        """

        def f(p, n):
            m = self.mask(p, n)
            keep = np.zeros(m.shape[0], bool)
            keep[start:stop] = True
            return m & keep[:, None]

        end = stop if stop is not None else "end"
        return Condition(f, f"{self.label} during steps {start}-{end}")

    # -- time qualifiers: a condition becomes an event -----------------------------

    def anywhere(self) -> Event:
        """Require the condition at some step.

        Returns
        -------
        Event
            One truth value per path.
        """
        return Event(lambda p, n: self.mask(p, n).any(0), f"{self.label} at some step")

    def everywhere(self) -> Event:
        """Require the condition at every step.

        Returns
        -------
        Event
            One truth value per path.
        """
        return Event(lambda p, n: self.mask(p, n).all(0), f"{self.label} at every step")

    def at(self, step: int) -> Event:
        """Require the condition at one step.

        Parameters
        ----------
        step : int
            The horizon step (0 is the first forecast step).

        Returns
        -------
        Event
            One truth value per path.
        """
        return Event(lambda p, n: self.mask(p, n)[step], f"{self.label} at step {step}")

    def within(self, start: int, stop: int) -> Event:
        """Require the condition at some step in ``[start, stop)``.

        Parameters
        ----------
        start, stop : int
            The step range.

        Returns
        -------
        Event
            One truth value per path.
        """
        return Event(
            lambda p, n: self.mask(p, n)[start:stop].any(0),
            f"{self.label} within steps {start}-{stop}",
        )

    def for_at_least(self, k: int) -> Event:
        """Require the condition for ``k`` or more consecutive steps.

        A sustained exceedance rather than a spike: the question an operator
        usually means.

        Parameters
        ----------
        k : int
            Consecutive steps required.

        Returns
        -------
        Event
            One truth value per path.
        """

        def run(p, n):
            m = self.mask(p, n).astype(np.int32)
            best = np.zeros(m.shape[1], np.int32)
            cur = np.zeros(m.shape[1], np.int32)
            for row in m:
                cur = (cur + 1) * row
                best = np.maximum(best, cur)
            return best >= k

        return Event(run, f"{self.label} for {k}+ consecutive steps")

    def count_at_least(self, k: int) -> Event:
        """Require the condition on ``k`` or more steps in total, consecutive or not.

        Parameters
        ----------
        k : int
            Steps required.

        Returns
        -------
        Event
            One truth value per path.
        """
        return Event(
            lambda p, n: self.mask(p, n).sum(0) >= k, f"{self.label} on {k}+ steps"
        )


def above(v: Var, threshold: float) -> Condition:
    """Flag the steps at which the variate is above a threshold.

    Parameters
    ----------
    v : int or str
        Target index or name.
    threshold : float
        The level, in the series' units.

    Returns
    -------
    Condition
        True at a step when ``v > threshold``.
    """
    return Condition(lambda p, n: p[_index(v, n)] > threshold, f"{v} > {threshold}")


def below(v: Var, threshold: float) -> Condition:
    """Flag the steps at which the variate is below a threshold.

    Parameters
    ----------
    v : int or str
        Target index or name.
    threshold : float
        The level, in the series' units.

    Returns
    -------
    Condition
        True at a step when ``v < threshold``.
    """
    return Condition(lambda p, n: p[_index(v, n)] < threshold, f"{v} < {threshold}")


def between(v: Var, lo: float, hi: float) -> Condition:
    """Flag the steps at which the variate lies inside an interval.

    Parameters
    ----------
    v : int or str
        Target index or name.
    lo, hi : float
        The interval, in the series' units.

    Returns
    -------
    Condition
        True at a step when ``lo <= v <= hi``.
    """
    return Condition(
        lambda p, n: (p[_index(v, n)] >= lo) & (p[_index(v, n)] <= hi),
        f"{lo} <= {v} <= {hi}",
    )


def rises_by(v: Var, amount: float, over: int = 1) -> Condition:
    """Flag the steps at which the variate has climbed more than ``amount`` in ``over`` steps.

    Parameters
    ----------
    v : int or str
        Target index or name.
    amount : float
        The rise, in the series' units.
    over : int
        Steps the rise is measured over.

    Returns
    -------
    Condition
        True at a step when ``v[h] - v[h - over] > amount``.
    """

    def f(p, n):
        x = p[_index(v, n)]
        d = np.zeros(x.shape, bool)
        d[over:] = (x[over:] - x[:-over]) > amount
        return d

    return Condition(f, f"{v} rises > {amount} in {over} steps")


def condition(
    fn: Callable[[np.ndarray], np.ndarray], label: str = "custom"
) -> Condition:
    """Any step-wise rule you can write.

    Parameters
    ----------
    fn : callable
        ``paths (V, H, S) -> (H, S)`` bool.
    label : str
        How it reads.

    Returns
    -------
    Condition
        The rule as a condition.
    """
    return Condition(lambda p, n: fn(p), label)


# -- events: one truth value per path ---------------------------------------------------


class Event:
    """A yes/no question about a whole path: ``(V, H, S)`` → ``(S,)`` bool.

    Combine events with ``&``, ``|`` and ``~``. ``Forecast.prob(event)`` is its
    weighted probability.

    Parameters
    ----------
    fn : callable
        ``(paths, names) -> (S,)`` boolean array.
    label : str
        How the event reads.
    """

    def __init__(
        self, fn: Callable[[np.ndarray, Names], np.ndarray], label: str
    ) -> None:
        self.fn, self.label = fn, label

    def __call__(self, paths: np.ndarray, names: Names = None) -> np.ndarray:
        """Evaluate the event on one series' paths ``(V, H, S)``: ``(S,)`` bool."""
        return _boolean_result(self.fn(paths, names), (paths.shape[-1],), "event")

    def __and__(self, other):
        o = as_event(other)
        return Event(
            lambda p, n: self(p, n) & o(p, n), f"({self.label}) and ({o.label})"
        )

    def __or__(self, other):
        o = as_event(other)
        return Event(
            lambda p, n: self(p, n) | o(p, n), f"({self.label}) or ({o.label})"
        )

    def __invert__(self):
        return Event(lambda p, n: ~self(p, n), f"not ({self.label})")

    def __repr__(self) -> str:
        return f"Event({self.label})"


def event(fn: Callable[[np.ndarray], np.ndarray], label: str = "custom") -> Event:
    """Any rule on a whole path set.

    Parameters
    ----------
    fn : callable
        ``paths (V, H, S) -> (S,)`` bool.
    label : str
        How it reads.

    Returns
    -------
    Event
        The rule as an event.
    """
    return Event(lambda p, n: fn(p), label)


# -- features: one number per path --------------------------------------------------------


@dataclass
class Feature:
    """One number per path: ``(V, H, S)`` → ``(S,)``.

    Compare a feature to a value to make an :class:`Event` (``peak("flow") > 150``),
    or pin its expectation with the maximum-entropy tilt
    (``expected(total("energy"), 410.0)``).

    Parameters
    ----------
    fn : callable
        ``(paths, names) -> (S,)`` float array.
    label : str
        How the feature reads.
    """

    fn: Callable[[np.ndarray, Names], np.ndarray]
    label: str

    def __call__(self, paths: np.ndarray, names: Names = None) -> np.ndarray:
        """Evaluate the feature on one series' paths ``(V, H, S)``: ``(S,)`` float."""
        return np.asarray(self.fn(paths, names), float)

    def _cmp(self, op, x, sym) -> Event:
        return Event(lambda p, n: op(self(p, n), x), f"{self.label} {sym} {x}")

    def __gt__(self, x):
        return self._cmp(np.greater, x, ">")

    def __ge__(self, x):
        return self._cmp(np.greater_equal, x, ">=")

    def __lt__(self, x):
        return self._cmp(np.less, x, "<")

    def __le__(self, x):
        return self._cmp(np.less_equal, x, "<=")


def peak(v: Var, start: int = 0, stop: int | None = None) -> Feature:
    """Take the variate's maximum over the steps ``[start, stop)``.

    Parameters
    ----------
    v : int or str
        Target index or name.
    start, stop : int, optional
        The step range; the whole horizon by default.

    Returns
    -------
    Feature
        One value per path.
    """
    return Feature(lambda p, n: p[_index(v, n), start:stop].max(0), f"peak({v})")


def trough(v: Var, start: int = 0, stop: int | None = None) -> Feature:
    """Take the variate's minimum over the steps ``[start, stop)``.

    Parameters
    ----------
    v : int or str
        Target index or name.
    start, stop : int, optional
        The step range; the whole horizon by default.

    Returns
    -------
    Feature
        One value per path.
    """
    return Feature(lambda p, n: p[_index(v, n), start:stop].min(0), f"trough({v})")


def total(v: Var, start: int = 0, stop: int | None = None) -> Feature:
    """Sum the variate over the steps ``[start, stop)``.

    Energy over a day, volume through a gauge: multiply by the step length
    yourself.

    Parameters
    ----------
    v : int or str
        Target index or name.
    start, stop : int, optional
        The step range; the whole horizon by default.

    Returns
    -------
    Feature
        One value per path.
    """
    return Feature(lambda p, n: p[_index(v, n), start:stop].sum(0), f"total({v})")


def mean(v: Var, start: int = 0, stop: int | None = None) -> Feature:
    """Average the variate over the steps ``[start, stop)``.

    Parameters
    ----------
    v : int or str
        Target index or name.
    start, stop : int, optional
        The step range; the whole horizon by default.

    Returns
    -------
    Feature
        One value per path.
    """
    return Feature(lambda p, n: p[_index(v, n), start:stop].mean(0), f"mean({v})")


def final(v: Var) -> Feature:
    """Take the variate's value at the last step of the horizon.

    Parameters
    ----------
    v : int or str
        Target index or name.

    Returns
    -------
    Feature
        One value per path.
    """
    return Feature(lambda p, n: p[_index(v, n), -1], f"final({v})")


def at_step(v: Var, step: int) -> Feature:
    """Take the variate's value at one step.

    Parameters
    ----------
    v : int or str
        Target index or name.
    step : int
        The horizon step.

    Returns
    -------
    Feature
        One value per path.
    """
    return Feature(lambda p, n: p[_index(v, n), step], f"{v}[{step}]")


# -- helpers --------------------------------------------------------------------------------


def as_event(x) -> Event:
    """Coerce to an :class:`Event`.

    Parameters
    ----------
    x : Event, Condition or callable
        An event; a condition (taken to mean "at some step"); or a plain callable
        ``paths (V, H, S) -> (S,)``.

    Returns
    -------
    Event
        The event.

    Raises
    ------
    TypeError
        If ``x`` is none of those.
    """
    if isinstance(x, Event):
        return x
    if isinstance(x, Condition):
        return x.anywhere()
    if callable(x):
        return Event(lambda p, n: x(p), getattr(x, "__name__", "custom"))
    raise TypeError(f"not an event: {x!r}")
