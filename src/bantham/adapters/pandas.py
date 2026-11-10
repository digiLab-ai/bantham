"""Long-format DataFrames in and out (Chronos-2 ``predict_df``, AutoGluon's layout)."""

from __future__ import annotations

from collections.abc import Sequence

from ..context import build_context

__all__ = ["predict_df"]


def predict_df(
    model,
    df,
    future_df=None,
    prediction_length: int | None = None,
    *,
    id_column: str = "item_id",
    timestamp_column: str = "timestamp",
    target: str | Sequence[str] = "target",
    quantile_levels: Sequence[float] = (0.1, 0.5, 0.9),
    **kwargs,
):
    """Forecast a long DataFrame and return a long DataFrame.

    Parameters
    ----------
    model : Forecaster
        The model.
    df : DataFrame
        One row per (id, timestamp): the target column(s) and any covariates.
    future_df : DataFrame, optional
        The known covariates over the horizon, ``H`` rows per id. Covariates
        absent from it are past-only.
    prediction_length : int, optional
        ``H``; the rows per id in ``future_df`` by default.
    id_column, timestamp_column : str
        Column names. ``id_column`` may be absent for a single series.
    target : str or sequence of str
        The target column(s).
    quantile_levels : sequence of float
        Quantile columns to return.
    **kwargs
        Passed to :meth:`Forecaster.forecast`.

    Returns
    -------
    DataFrame
        One row per id, timestamp and target: ``predictions`` (the median),
        ``mean`` and one column per level, named by the level.
    """
    import pandas as pd

    targets = [target] if isinstance(target, str) else list(target)
    has_ids = id_column in df.columns
    covariates = [
        c for c in df.columns if c not in (id_column, timestamp_column, *targets)
    ]
    known = [c for c in covariates if future_df is not None and c in future_df.columns]
    past = [c for c in covariates if c not in known]
    if prediction_length is None:
        if future_df is None:
            raise ValueError("give prediction_length or a future_df")
        counts = (
            future_df.groupby(id_column).size()
            if has_ids
            else pd.Series([len(future_df)])
        )
        prediction_length = int(counts.min())
    ctx = build_context(
        df,
        targets,
        past=past,
        known=known,
        id_column=id_column if has_ids else None,
        timestamp_column=timestamp_column,
        prediction_length=int(prediction_length),
        future_df=future_df,
        context_length=model.max_context,
    )
    fc = model.forecast(ctx, **kwargs)
    median, mean = fc.median, fc.mean
    columns = {q: fc.quantile(q) for q in quantile_levels}
    rows = []
    for b, item in enumerate(ctx.item_ids):
        for v, name in enumerate(targets):
            out = {}
            if has_ids:
                out[id_column] = item
            out[timestamp_column] = ctx.future_timestamps[b]
            out["target_name"] = name
            out["predictions"] = median[b, v]
            out["mean"] = mean[b, v]
            for q, values in columns.items():
                out[str(q)] = values[b, v]
            rows.append(pd.DataFrame(out))
    return pd.concat(rows, ignore_index=True)
