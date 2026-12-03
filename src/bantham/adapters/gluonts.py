"""A GluonTS predictor, so GIFT-Eval and anything built on GluonTS can score Bantham.

>>> predictor = model.to_gluonts_predictor(prediction_length=48)   # doctest: +SKIP
>>> for forecast in predictor.predict(test_data.input): ...        # doctest: +SKIP
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

__all__ = ["BanthamPredictor"]


class BanthamPredictor:
    """GluonTS's predictor interface over a :class:`Forecaster`.

    Parameters
    ----------
    model : Forecaster
        The model.
    prediction_length : int
        ``H``.
    num_paths : int
        Sample paths per series; the ``SampleForecast`` carries that many.
    batch_size : int
        Series per graph call.
    **forecast_kwargs
        Passed to :meth:`Forecaster.forecast`.
    """

    def __init__(
        self,
        model,
        prediction_length: int,
        num_paths: int = 128,
        batch_size: int = 256,
        **forecast_kwargs,
    ) -> None:
        self.model = model
        self.prediction_length = int(prediction_length)
        self.num_paths = int(num_paths)
        self.batch_size = int(batch_size)
        self.forecast_kwargs = forecast_kwargs

    def predict(self, dataset, **_) -> Iterator:
        """Forecast every entry of a GluonTS dataset.

        Parameters
        ----------
        dataset : iterable of dict
            Entries with ``"target"`` ``(T,)`` or ``(V, T)``, ``"start"`` (a
            pandas Period) and optionally ``"item_id"``.

        Yields
        ------
        gluonts.model.forecast.SampleForecast
            ``num_paths`` equal-weight paths per entry.
        """
        from gluonts.model.forecast import SampleForecast  # pip install gluonts

        batch: list[dict] = []
        for entry in dataset:
            batch.append(entry)
            if len(batch) == self.batch_size:
                yield from self._flush(batch, SampleForecast)
                batch = []
        if batch:
            yield from self._flush(batch, SampleForecast)

    def _flush(self, batch: list[dict], SampleForecast) -> Iterator:
        from ..context import stack_series

        targets = [
            np.atleast_2d(np.asarray(e["target"], dtype=np.float64)) for e in batch
        ]
        context = stack_series(
            targets, min(self.model.max_context, max(t.shape[1] for t in targets))
        )
        fc = self.model.forecast(
            context,
            self.prediction_length,
            num_paths=self.num_paths,
            **self.forecast_kwargs,
        )
        draws = fc.resample(self.num_paths)  # (B, V, H, S), equal weights
        for i, entry in enumerate(batch):
            samples = draws[i].transpose(2, 1, 0)  # (S, H, V)
            if samples.shape[-1] == 1:
                samples = samples[..., 0]
            yield SampleForecast(
                samples,
                start_date=entry["start"] + targets[i].shape[1],
                item_id=entry.get("item_id"),
            )
