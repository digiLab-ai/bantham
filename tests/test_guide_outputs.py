from dataclasses import replace

import numpy as np

from bantham.forecaster import Forecast, _concat_forecasts


def _guided(B):
    rng = np.random.default_rng(B)
    fc = Forecast.from_paths(rng.normal(size=(B, 16, 2, 8)))
    w = rng.random((B, 2, 5, 8))
    w /= w.sum(axis=2, keepdims=True)
    return replace(fc, guide_weights=w, guide_spread=rng.random((B, 2)) + 0.5)


def test_guide_outputs_follow_the_series_axis():
    a, b = _guided(2), _guided(3)
    assert a[1].guide_weights.shape == (1, 2, 5, 8)
    np.testing.assert_array_equal(a[1].guide_spread, a.guide_spread[1:2])
    both = _concat_forecasts([a, b])
    assert both.guide_weights.shape == (5, 2, 5, 8)
    assert both.guide_spread.shape == (5, 2)
    np.testing.assert_array_equal(both.guide_weights[2:], b.guide_weights)
    np.testing.assert_array_equal(both.guide_spread[:2], a.guide_spread)


def test_an_unguided_forecast_has_no_guide_outputs():
    fc = Forecast.from_paths(np.zeros((3, 4, 1, 5)))
    assert fc.guide_weights is None and fc.guide_spread is None
    assert fc[0].guide_weights is None
    assert _concat_forecasts([fc, fc]).guide_spread is None
