"""Chronos-2's input format: one dict per series."""

from __future__ import annotations

from collections.abc import Iterator, Sequence

import numpy as np

__all__ = ["from_chronos_inputs"]


def from_chronos_inputs(
    inputs: Sequence[dict], prediction_length: int
) -> Iterator[tuple[np.ndarray, np.ndarray | None, np.ndarray | None]]:
    """Turn Chronos-2 input dicts into ``(context, past_covariates, known_covariates)``.

    Parameters
    ----------
    inputs : sequence of dict
        Each ``{"target": (V, T) or (T,), "past_covariates": {name: (T,)},
        "future_covariates": {name: (H,) or (T + H,)}}``. A covariate that appears
        in both dicts is known over the horizon; one in ``past_covariates`` alone
        is past-only.
    prediction_length : int
        ``H``.

    Yields
    ------
    tuple of (ndarray, ndarray or None, ndarray or None)
        ``context`` ``(1, V, T)``, ``past_covariates`` ``(1, Cp, T)`` and
        ``known_covariates`` ``(1, Ck, T + H)`` for one series.
    """
    H = int(prediction_length)
    for d in inputs:
        y = np.atleast_2d(np.asarray(d["target"], dtype=np.float64))[None]
        T = y.shape[-1]
        past_in = d.get("past_covariates") or {}
        future_in = d.get("future_covariates") or {}
        known, past = [], []
        for name, values in past_in.items():
            v = np.asarray(values, dtype=np.float64)[-T:]
            if name in future_in:
                f = np.asarray(future_in[name], dtype=np.float64)[-H:]
                if f.shape[0] != H:
                    raise ValueError(
                        f"future_covariates[{name!r}] has {f.shape[0]} horizon values; "
                        f"{H} are needed"
                    )
                known.append(np.concatenate([v, f]))
            else:
                past.append(v)
        for name in future_in:
            if name not in past_in:
                raise ValueError(
                    f"future_covariates[{name!r}] has no past in past_covariates"
                )
        yield (
            y,
            np.stack(past)[None] if past else None,
            np.stack(known)[None] if known else None,
        )
