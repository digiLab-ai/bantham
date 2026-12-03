"""Fold scaled windows into the tokens the graph reads.

A token is ``patch`` consecutive steps of one channel: its scaled values followed
by its observed flags, so the model tells a gap from an observed zero.
"""

from __future__ import annotations

import numpy as np

__all__ = ["patchify"]


def patchify(values: np.ndarray, observed: np.ndarray, patch: int) -> np.ndarray:
    """Fold ``(n, length, channels)`` values and flags into tokens.

    Parameters
    ----------
    values : ndarray of shape (n, length, channels)
        Scaled values, zero where the model may not look.
    observed : ndarray of shape (n, length, channels), bool
        Which values the model may look at.
    patch : int
        Steps per token; must divide ``length``.

    Returns
    -------
    ndarray of shape (n, channels, length // patch, 2 * patch), float32
        Each token's ``patch`` values followed by its ``patch`` flags.

    Raises
    ------
    ValueError
        If ``patch`` does not divide ``length``.
    """
    values = np.asarray(values)
    observed = np.asarray(observed, dtype=bool)
    if values.shape != observed.shape or values.ndim != 3:
        raise ValueError("values and observed must both be (n, length, channels)")
    n, length, channels = values.shape
    if length % patch:
        raise ValueError(f"patch={patch} does not divide window length {length}")
    count = length // patch
    v = values.transpose(0, 2, 1).reshape(n, channels, count, patch)
    m = observed.transpose(0, 2, 1).reshape(n, channels, count, patch)
    tokens = np.empty((n, channels, count, 2 * patch), dtype=np.float32)
    tokens[..., :patch] = v
    tokens[..., patch:] = m
    return tokens
