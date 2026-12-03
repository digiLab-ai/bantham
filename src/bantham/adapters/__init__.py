"""Adapters to the input and output conventions of other forecasting libraries.

- :mod:`bantham.adapters.chronos` — Chronos-2's list-of-dicts inputs.
- :mod:`bantham.adapters.pandas` — long-format DataFrames in and out
  (Chronos-2 ``predict_df``, AutoGluon's ``TimeSeriesDataFrame`` layout).
- :mod:`bantham.adapters.gluonts` — a GluonTS predictor, for GIFT-Eval.
- :mod:`bantham.adapters.fev` — a ``predict_with_model``-style function for fev-bench.

:class:`bantham.Forecaster` exposes the first three as ``predict_quantiles``,
``predict_df`` and ``to_gluonts_predictor``.
"""
