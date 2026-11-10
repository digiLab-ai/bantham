"""From the data people actually have to the inputs :meth:`Forecaster.forecast` takes.

The model wants ``(B, V, T)`` arrays: ``B`` series, ``V`` targets forecast jointly,
``T`` steps of history, with past-only covariates ``(B, Cp, T)`` and known-future
covariates ``(B, Ck, T + H)`` beside them. Data rarely arrives that way. This
module does the reshaping:

>>> ctx = build_context(df, target=["flow", "level"], past=["rain_obs"],
...                     known=["rain_fcst"], id_column="site", timestamp_column="time",
...                     prediction_length=48, future_df=rain_forecast, calendar=True,
...                     infer_floor=True)                                 # doctest: +SKIP
>>> fc = model.forecast(ctx)                 # a Context unpacks itself    # doctest: +SKIP
>>> ctx.future_timestamps                    # (B, H), to label the forecast  # doctest: +SKIP

Also here: :func:`stack_series` (ragged arrays to ``(B, V, T)``),
:func:`calendar_features` (clock cycles as known covariates), :func:`regularise`
(irregular rows onto a regular grid, gaps left as NaN), :func:`infer_bounds` (a floor
of zero where the history never went negative) and :func:`backtest_windows` (rolling
origins over one long record, to score before trusting).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

import numpy as np

__all__ = [
    "CYCLES",
    "Context",
    "backtest_windows",
    "build_context",
    "calendar_features",
    "future_index",
    "infer_bounds",
    "regularise",
    "stack_series",
]

CYCLES: dict[str, float] = {
    "hour": 24.0,
    "dow": 7.0,
    "doy": 365.25,
    "minute": 60.0,
    "month": 12.0,
}
"""The clock cycles :func:`calendar_features` knows, and their periods in their own units."""

_PERIOD_HOURS = {
    "hour": 24.0,
    "dow": 168.0,
    "doy": 8766.0,
    "minute": 1.0,
    "month": 8766.0,
}
_DEFAULT_CALENDAR = ("hour", "dow", "doy")


# -- the container ------------------------------------------------------------------------


@dataclass
class Context:
    """Everything one :meth:`Forecaster.forecast` call needs, already shaped.

    ``model.forecast(ctx)`` reads it directly; anything passed to ``forecast``
    explicitly overrides the matching field.

    Attributes
    ----------
    context : ndarray of shape (B, V, T)
        The targets' history, NaN where missing.
    past_covariates : ndarray of shape (B, Cp, T) or None
        Covariates observed only up to now.
    known_covariates : ndarray of shape (B, Ck, T + H) or None
        Covariates known over the horizon too.
    floor, ceiling : ndarray of shape (B, V) or None
        Physical bounds per series and target, ``-inf``/``inf`` for none.
    prediction_length : int or None
        The horizon the context was built for.
    item_ids : list or None
        One id per series.
    target_names, past_names, known_names : list of str
        Channel names, so events can say ``above("flow", 80)``.
    timestamps : ndarray of shape (B, T), datetime64, or None
        The context's clock, NaT where padded.
    future_timestamps : ndarray of shape (B, H), datetime64, or None
        The horizon's clock, to label a forecast.
    """

    context: np.ndarray
    past_covariates: np.ndarray | None = None
    known_covariates: np.ndarray | None = None
    floor: np.ndarray | None = None
    ceiling: np.ndarray | None = None
    prediction_length: int | None = None
    item_ids: list | None = None
    target_names: list[str] = field(default_factory=list)
    past_names: list[str] = field(default_factory=list)
    known_names: list[str] = field(default_factory=list)
    timestamps: np.ndarray | None = None
    future_timestamps: np.ndarray | None = None

    def __post_init__(self) -> None:
        self.context = np.asarray(self.context, dtype=np.float64)
        if self.context.ndim == 1:
            self.context = self.context[None, None]
        elif self.context.ndim == 2:
            self.context = self.context[:, None]
        if self.context.ndim != 3:
            raise ValueError("context must be (B, V, T)")
        B, _, T = self.context.shape
        for name in ("past_covariates", "known_covariates"):
            a = getattr(self, name)
            if a is not None:
                a = np.asarray(a, dtype=np.float64)
                if a.ndim != 3 or a.shape[0] != B:
                    raise ValueError(f"{name} must be (B, C, length) with B={B}")
                setattr(self, name, a)
        if self.past_covariates is not None and self.past_covariates.shape[2] != T:
            raise ValueError("past_covariates must cover the context length")
        if self.known_covariates is not None:
            extra = self.known_covariates.shape[2] - T
            if extra < 0:
                raise ValueError(
                    "known_covariates must cover the context and the horizon"
                )
            if self.prediction_length is None:
                self.prediction_length = extra
            elif extra != self.prediction_length:
                raise ValueError(
                    f"known_covariates run {extra} steps past the context but "
                    f"prediction_length is {self.prediction_length}"
                )
        if self.future_timestamps is not None:
            self.future_timestamps = np.asarray(self.future_timestamps)
            if self.prediction_length is None:
                self.prediction_length = int(self.future_timestamps.shape[-1])

    @property
    def n_series(self) -> int:
        """Number of series."""
        return int(self.context.shape[0])

    @property
    def n_targets(self) -> int:
        """Targets per series."""
        return int(self.context.shape[1])

    @property
    def length(self) -> int:
        """Steps of history."""
        return int(self.context.shape[2])

    def __len__(self) -> int:
        return self.n_series

    def as_kwargs(self) -> dict:
        """Return the keyword arguments for :meth:`Forecaster.forecast`.

        Returns
        -------
        dict
            ``context``, ``past_covariates``, ``known_covariates`` and, when set,
            ``floor``, ``ceiling`` and ``prediction_length``.
        """
        kw = {
            "context": self.context,
            "past_covariates": self.past_covariates,
            "known_covariates": self.known_covariates,
        }
        if self.floor is not None:
            kw["floor"] = self.floor
        if self.ceiling is not None:
            kw["ceiling"] = self.ceiling
        if self.prediction_length is not None:
            kw["prediction_length"] = self.prediction_length
        return kw

    def describe(self) -> str:
        """Summarise the context in one line.

        Returns
        -------
        str
            Series, targets, steps, missing share, covariates and bounds.
        """
        B, V, T = self.context.shape
        missing = float(np.isnan(self.context).mean())
        return (
            f"{B} series x {V} targets x {T} steps ({missing:.1%} missing); "
            f"past {self.past_names or '-'}; known {self.known_names or '-'}; "
            f"floor {'set' if self.floor is not None else '-'}; "
            f"ceiling {'set' if self.ceiling is not None else '-'}"
        )


# -- arrays ----------------------------------------------------------------------------------


def stack_series(
    series: Sequence, length: int | None = None, *, align: str = "right"
) -> np.ndarray:
    """Stack ragged series into ``(B, V, T)``.

    Parameters
    ----------
    series : sequence of array-like
        One series per item, shaped ``(T_i,)`` or ``(V, T_i)``; every item has the
        same number of variates.
    length : int, optional
        ``T``; the longest series by default. Longer series keep their last
        ``length`` steps.
    align : {"right", "left"}
        ``"right"`` pads shorter series with NaN on the left, so every series ends
        at the forecast origin; ``"left"`` pads on the right.

    Returns
    -------
    ndarray of shape (B, V, T)
        The stacked series.
    """
    arrays = [np.atleast_2d(np.asarray(s, dtype=np.float64)) for s in series]
    if not arrays:
        raise ValueError("no series")
    variates = {a.shape[0] for a in arrays}
    if len(variates) != 1:
        raise ValueError(
            f"every series needs the same number of variates; got {sorted(variates)}"
        )
    T = int(length or max(a.shape[1] for a in arrays))
    out = np.full((len(arrays), variates.pop(), T), np.nan)
    for i, a in enumerate(arrays):
        a = a[:, -T:]
        if align == "right":
            out[i, :, T - a.shape[1] :] = a
        elif align == "left":
            out[i, :, : a.shape[1]] = a
        else:
            raise ValueError("align must be 'right' or 'left'")
    return out


def infer_bounds(
    context: np.ndarray,
    *,
    nonnegative: bool = True,
    ceiling_from_max: float | None = None,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Bounds a physical series usually has, read off its history.

    Parameters
    ----------
    context : ndarray of shape (B, V, T), (V, T) or (T,)
        The history.
    nonnegative : bool
        Put a floor of zero on every series whose history never went negative
        (the counterpart of Timestral's ``clip_nonnegative``).
    ceiling_from_max : float, optional
        Put a ceiling at this multiple of the observed maximum, e.g. ``1.0`` for a
        capacity the history has already reached.

    Returns
    -------
    tuple of (ndarray or None, ndarray or None)
        ``(floor, ceiling)``, each ``(B, V)`` with ``-inf``/``inf`` for none, or
        ``None`` when that bound was not asked for.
    """
    y = np.asarray(context, dtype=np.float64)
    y = y.reshape((1,) * (3 - y.ndim) + y.shape)
    with np.errstate(all="ignore"):
        lo, hi = np.nanmin(y, axis=-1), np.nanmax(y, axis=-1)
    floor = np.where(lo >= 0, 0.0, -np.inf) if nonnegative else None
    ceiling = (
        None
        if ceiling_from_max is None
        else np.where(np.isfinite(hi), hi * float(ceiling_from_max), np.inf)
    )
    return floor, ceiling


def backtest_windows(
    y: np.ndarray,
    context_length: int,
    prediction_length: int,
    stride: int | None = None,
    *,
    past: np.ndarray | None = None,
    known: np.ndarray | None = None,
    target_names: Sequence[str] = (),
) -> tuple[Context, np.ndarray]:
    """Cut rolling origins out of one long record, to score before trusting.

    Parameters
    ----------
    y : ndarray of shape (V, N) or (N,)
        The record.
    context_length : int
        Steps of history per window.
    prediction_length : int
        Steps of horizon per window.
    stride : int, optional
        Steps between origins; ``prediction_length`` by default (no overlap of
        horizons).
    past : ndarray of shape (Cp, N), optional
        Past-only covariates over the record.
    known : ndarray of shape (Ck, N), optional
        Known-future covariates over the record.
    target_names : sequence of str
        Names for the targets.

    Returns
    -------
    tuple of (Context, ndarray)
        The windows as a :class:`Context` and the truth ``(W, V, H)`` over each
        window's horizon.
    """
    y = np.atleast_2d(np.asarray(y, dtype=np.float64))
    N = y.shape[1]
    L = context_length + prediction_length
    stride = stride or prediction_length
    starts = list(range(0, N - L + 1, stride))
    if not starts:
        raise ValueError(
            f"a record of {N} steps is shorter than context + horizon ({L})"
        )

    def take(a, n):
        if a is None:
            return None
        a = np.atleast_2d(np.asarray(a, dtype=np.float64))
        return np.stack([a[:, s : s + n] for s in starts])

    ctx = Context(
        take(y, context_length),
        take(past, context_length),
        take(known, L),
        prediction_length=prediction_length,
        target_names=list(target_names),
    )
    truth = np.stack([y[:, s + context_length : s + L] for s in starts])
    return ctx, truth


# -- time --------------------------------------------------------------------------------------


def future_index(timestamps, prediction_length: int, freq=None) -> np.ndarray:
    """Extend a clock by ``H`` steps past its last timestamp.

    Parameters
    ----------
    timestamps : array-like of datetime64
        The context's clock.
    prediction_length : int
        ``H``.
    freq : str or Timedelta, optional
        The step; the series' own median step by default.

    Returns
    -------
    ndarray of shape (H,), datetime64[ns]
        The horizon's clock.
    """
    ts = np.asarray(timestamps, dtype="datetime64[ns]")
    if freq is not None:
        step = np.timedelta64(_pd().Timedelta(freq).value, "ns")
    elif len(ts) > 1:
        step = np.median(np.diff(ts)).astype("timedelta64[ns]")
    else:
        raise ValueError("give freq: the step cannot be read from a single timestamp")
    return ts[-1] + step * np.arange(1, prediction_length + 1)


def calendar_features(
    timestamps,
    prediction_length: int = 0,
    features: Iterable[str] = _DEFAULT_CALENDAR,
    freq=None,
) -> np.ndarray:
    """Clock cycles as sine/cosine pairs, over the context and the horizon.

    Known covariates by construction: the calendar is known ahead. Cycles shorter
    than twice the sampling step are dropped (an hour-of-day cycle carries nothing
    on daily data).

    Parameters
    ----------
    timestamps : array-like of datetime64
        The context's clock.
    prediction_length : int
        Horizon steps to extend over.
    features : iterable of str
        From :data:`CYCLES`: ``"hour"``, ``"dow"``, ``"doy"``, ``"minute"``,
        ``"month"``.
    freq : str or Timedelta, optional
        The step, when it cannot be read from the timestamps.

    Returns
    -------
    ndarray of shape (2 * n_features_kept, T + H)
        Sine then cosine per kept cycle.
    """
    pd = _pd()
    ts = pd.DatetimeIndex(np.asarray(timestamps, dtype="datetime64[ns]"))
    if prediction_length:
        ts = ts.append(
            pd.DatetimeIndex(future_index(ts.values, prediction_length, freq))
        )
    if len(ts) > 1:
        step_h = (
            float(np.median(np.diff(ts.values)).astype("timedelta64[s]").astype(float))
            / 3600.0
        )
    else:
        step_h = 1.0
    phase = {
        "hour": ts.hour + ts.minute / 60.0,
        "dow": ts.dayofweek + ts.hour / 24.0,
        "doy": ts.dayofyear - 1 + ts.hour / 24.0,
        "minute": ts.minute + ts.second / 60.0,
        "month": ts.month - 1 + (ts.day - 1) / 31.0,
    }
    rows = []
    for f in features:
        if f not in CYCLES:
            raise ValueError(
                f"unknown calendar feature {f!r}; choose from {sorted(CYCLES)}"
            )
        if _PERIOD_HOURS[f] < 2 * step_h:
            continue
        angle = 2 * np.pi * np.asarray(phase[f], dtype=np.float64) / CYCLES[f]
        rows += [np.sin(angle), np.cos(angle)]
    return np.stack(rows) if rows else np.zeros((0, len(ts)))


def regularise(
    df,
    timestamp_column: str = "timestamp",
    freq: str | None = None,
    id_column: str | None = None,
    agg: str = "mean",
):
    """Put irregular or gappy rows on a regular grid, one row per step per id.

    Missing steps become NaN and stay that way: the model reads NaN as missing,
    so interpolating would only invent data.

    Parameters
    ----------
    df : DataFrame
        Long or wide frame with a timestamp column.
    timestamp_column : str
        The timestamp column.
    freq : str, optional
        The grid step; the median spacing by default.
    id_column : str, optional
        Group by this column first.
    agg : str
        How to combine several rows that fall in one step.

    Returns
    -------
    DataFrame
        The regular frame, numeric columns only.
    """
    pd = _pd()

    def one(g):
        g = g.sort_values(timestamp_column).set_index(timestamp_column)
        f = freq or pd.Timedelta(np.median(np.diff(g.index.values)))
        return g.select_dtypes("number").resample(f).agg(agg)

    if id_column is None:
        return one(df).reset_index()
    parts = []
    for item, g in df.groupby(id_column, sort=False):
        part = one(g.drop(columns=id_column)).reset_index()
        part.insert(0, id_column, item)
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


# -- DataFrames -----------------------------------------------------------------------------


def build_context(
    df,
    target: str | Sequence[str],
    *,
    past: Sequence[str] = (),
    known: Sequence[str] = (),
    id_column: str | None = None,
    timestamp_column: str = "timestamp",
    prediction_length: int = 64,
    future_df=None,
    context_length: int = 512,
    calendar: bool | Sequence[str] = False,
    floor=None,
    ceiling=None,
    infer_floor: bool = False,
) -> Context:
    """Build a :class:`Context` from a long or wide DataFrame.

    Parameters
    ----------
    df : DataFrame
        One row per timestamp (wide: one series) or per (id, timestamp) (long).
    target : str or sequence of str
        Columns to forecast, jointly.
    past : sequence of str
        Columns known over the context only.
    known : sequence of str
        Columns known over the horizon too; their future rows come from
        ``future_df``.
    id_column : str, optional
        The series id column of a long frame.
    timestamp_column : str
        The timestamp column.
    prediction_length : int
        ``H``.
    future_df : DataFrame, optional
        The known columns over the horizon: the same columns, ``H`` rows per id.
    context_length : int
        Keep the last this many rows per series.
    calendar : bool or sequence of str
        Add clock cycles as known covariates: ``True`` for hour, weekday and
        day-of-year, or a selection from :data:`CYCLES`.
    floor, ceiling : float, sequence of float or ndarray, optional
        Bounds per target (``(V,)``) or per series and target (``(B, V)``).
    infer_floor : bool
        Put a floor of zero on targets whose history never went negative, where
        ``floor`` is not given.

    Returns
    -------
    Context
        Series right-aligned at their own last timestamp and NaN-padded to a
        common length, with names, ids and timestamps attached.
    """
    targets = [target] if isinstance(target, str) else list(target)
    past, known = list(past), list(known)
    if known and future_df is None:
        raise ValueError(
            "known covariates need future_df with their values over the horizon"
        )
    cycles = (
        list(_DEFAULT_CALENDAR)
        if calendar is True
        else ([] if calendar is False else list(calendar))
    )
    groups = (
        [(None, df)] if id_column is None else list(df.groupby(id_column, sort=False))
    )
    H = int(prediction_length)
    ys, ps, ks, tss, fts, ids = [], [], [], [], [], []
    for item, g in groups:
        g = g.sort_values(timestamp_column).tail(context_length)
        ts = g[timestamp_column].to_numpy(dtype="datetime64[ns]")
        if future_df is not None:
            f = (
                future_df
                if id_column is None
                else future_df[future_df[id_column] == item]
            )
            f = f.sort_values(timestamp_column).head(H)
            if len(f) < H:
                raise ValueError(
                    f"future_df has {len(f)} rows for {item!r}; {H} are needed"
                )
            fut = f[timestamp_column].to_numpy(dtype="datetime64[ns]")
        else:
            f, fut = None, future_index(ts, H)
        ys.append(g[targets].to_numpy(dtype=np.float64).T)
        if past:
            ps.append(g[past].to_numpy(dtype=np.float64).T)
        k = []
        if known:
            k.append(
                np.concatenate(
                    [
                        g[known].to_numpy(dtype=np.float64),
                        f[known].to_numpy(dtype=np.float64),
                    ]
                ).T
            )
        if cycles:
            k.append(calendar_features(np.concatenate([ts, fut]), 0, cycles))
        if k:
            ks.append(np.concatenate(k))
        tss.append(ts)
        fts.append(fut)
        ids.append(item)

    T = max(y.shape[1] for y in ys)
    y = stack_series(ys, T)
    pc = stack_series(ps, T) if ps else None
    kc = _pad_known(ks, T, H) if ks else None
    cal_names = [f"{c}_{t}" for c in cycles for t in ("sin", "cos")]
    nat = np.datetime64("NaT", "ns")
    ctx = Context(
        y,
        pc,
        kc,
        prediction_length=H,
        item_ids=ids,
        target_names=[str(c) for c in targets],
        past_names=[str(c) for c in past],
        known_names=[str(c) for c in known] + cal_names,
        timestamps=np.stack(
            [
                np.concatenate([np.full(T - len(t), nat, "datetime64[ns]"), t])
                for t in tss
            ]
        ),
        future_timestamps=np.stack(fts),
    )
    if infer_floor and floor is None:
        floor, _ = infer_bounds(y)
    B, V = y.shape[:2]
    if floor is not None:
        ctx.floor = _bound_matrix(floor, B, V)
    if ceiling is not None:
        ctx.ceiling = _bound_matrix(ceiling, B, V)
    return ctx


def _bound_matrix(bound, B: int, V: int) -> np.ndarray:
    b = np.asarray(bound, dtype=np.float64)
    if b.ndim == 0:
        b = np.full((B, V), float(b))
    elif b.ndim == 1:
        b = np.broadcast_to(b[None, :], (B, V))
    if b.shape != (B, V):
        raise ValueError(
            f"a bound must be a scalar, ({V},) or ({B}, {V}); got {b.shape}"
        )
    return np.array(b, dtype=np.float64)


def _pad_known(arrays, T: int, H: int) -> np.ndarray:
    """Left-pad known covariates, which span ``T_i + H`` each, to ``T + H``."""
    C = arrays[0].shape[0]
    out = np.full((len(arrays), C, T + H), np.nan)
    for i, a in enumerate(arrays):
        out[i, :, T + H - a.shape[1] :] = a
    return out


def _pd():
    try:
        import pandas as pd
    except ImportError as err:  # pragma: no cover - exercised without pandas only
        raise ImportError("this needs pandas: pip install 'bantham[pandas]'") from err
    return pd
