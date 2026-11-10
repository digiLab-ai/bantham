"""fev-bench: a ``predict_with_model``-style function over a task's windows."""

from __future__ import annotations

import numpy as np

__all__ = ["predict_fev_window"]


def predict_fev_window(model, past_data, future_data, task, **kwargs) -> dict:
    """Forecast one fev evaluation window.

    Parameters
    ----------
    model : Forecaster
        The model.
    past_data, future_data : iterable of dict
        As a fev ``Task`` yields them: one dict per series, with the target and
        covariate columns.
    task : fev.Task
        Supplies ``target``, ``past_dynamic_columns``, ``known_dynamic_columns``,
        ``horizon`` and ``quantile_levels``.
    **kwargs
        Passed to :meth:`Forecaster.forecast`.

    Returns
    -------
    dict
        ``"predictions"`` (the median per series) and one key per quantile level,
        the layout fev's ``evaluate_predictions`` reads.
    """
    inputs = []
    for p, f in zip(past_data, future_data, strict=True):
        d = {"target": np.asarray(p[task.target], dtype=np.float64)}
        past = {
            c: np.asarray(p[c], dtype=np.float64)
            for c in list(task.past_dynamic_columns) + list(task.known_dynamic_columns)
        }
        future = {
            c: np.asarray(f[c], dtype=np.float64) for c in task.known_dynamic_columns
        }
        if past:
            d["past_covariates"] = past
        if future:
            d["future_covariates"] = future
        inputs.append(d)
    quantiles, _ = model.predict_quantiles(
        inputs, task.horizon, quantile_levels=task.quantile_levels, **kwargs
    )
    out = {
        "predictions": [q[0, :, _index(task.quantile_levels, 0.5)] for q in quantiles]
    }
    for j, level in enumerate(task.quantile_levels):
        out[str(level)] = [q[0, :, j] for q in quantiles]
    return out


def _index(levels, level: float) -> int:
    """Position of ``level`` in ``levels``, or of the level closest to it."""
    arr = np.asarray(list(levels), dtype=np.float64)
    return int(np.argmin(np.abs(arr - level)))
