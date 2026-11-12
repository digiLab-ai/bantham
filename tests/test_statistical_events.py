from dataclasses import replace

import numpy as np
import pytest

from bantham import Forecast, Forecaster, event_probability
from bantham.events import above, condition, event


@pytest.fixture
def engineering_cloud():
    # Four equally likely scenarios, two targets, four 15-minute steps.
    temperature = [[90, 90, 70, 70], [90, 70, 90, 70], [70] * 4, [90] * 4]
    power = [[12, 12, 4, 4], [4, 12, 4, 12], [12] * 4, [12] * 4]
    paths = np.stack([temperature, power], axis=1)
    return Forecast.from_paths(paths, target_names=("temperature", "power"))


def test_hand_counted_engineering_events(engineering_cloud):
    fc = engineering_cloud
    sustained = above("temperature", 80).for_at_least(2)
    coincident = above("temperature", 80) & above("power", 10)
    assert fc.event_probability(sustained) == pytest.approx([0.5])
    assert fc.event_probability(coincident) == pytest.approx([0.5])
    assert fc.event_probability(above("temperature", 80)) == pytest.approx([0.75])
    # Power in kW, each step 0.25 h: paths 2 and 3 exceed 10 kWh.
    assert fc.event_probability(
        lambda p: p[:, :, 1, :].sum(-1) * 0.25 > 10
    ) == pytest.approx([0.5])
    assert fc.event_probability(lambda p: np.ones(p.shape[:2], bool))[0] == 1.0
    assert fc.event_probability(lambda p: np.zeros(p.shape[:2], bool))[0] == 0.0


def test_batch_weights_and_callable_layouts(engineering_cloud):
    paths = np.repeat(engineering_cloud.paths, 2, axis=0)
    weights = np.array([[1, 2, 3, 4], [4, 1, 2, 3]], dtype=float)
    fc = Forecast.from_paths(
        paths, weights=weights, target_names=("temperature", "power")
    )
    expected = [0.7, 0.8]  # any hot step: paths 0, 1 and 3
    original_weights = weights.copy()
    np.testing.assert_allclose(fc.event_probability(above("temperature", 80)), expected)

    seen = []

    def batched(p):
        seen.append(p.shape)
        return (p[:, :, 0] > 80).any(-1)

    np.testing.assert_allclose(fc.event_probability(batched), expected)
    assert seen == [(2, 4, 2, 4)]  # one call for the whole batch
    # The existing prob() callable continues to take a single (V, H, S) array.
    np.testing.assert_allclose(fc.prob(lambda p: (p[0] > 80).any(0)), expected)
    np.testing.assert_allclose(fc.prob(above("temperature", 80)), expected)
    np.testing.assert_array_equal(weights, original_weights)
    np.testing.assert_array_equal(fc.paths, paths)


@pytest.mark.parametrize("weights", [None, [[1, 1, 1, 1]], [[1e308] * 4]])
def test_uniform_weights_are_normalised(engineering_cloud, weights):
    fc = replace(engineering_cloud, weights=weights)
    np.testing.assert_allclose(fc.event_probability(above(0, 80)), [0.75])
    lo, hi = fc.path_interval(0.5)
    expected = np.quantile(fc.paths, [0.25, 0.75], axis=1, method="hazen")
    np.testing.assert_allclose(lo, expected[0])
    np.testing.assert_allclose(hi, expected[1])


def test_zero_weights_remove_probability_mass(engineering_cloud):
    fc = replace(engineering_cloud, weights=np.array([[0, 0, 1, 0]]))
    assert fc.event_probability(above(0, 80)) == pytest.approx([0.0])
    lo, hi = fc.path_interval(0.9)
    np.testing.assert_array_equal(lo, fc.paths[:, 2])
    np.testing.assert_array_equal(hi, fc.paths[:, 2])


def test_events_preserve_temporal_and_cross_target_dependence():
    together = np.array([[[0, 0], [0, 0]], [[1, 1], [1, 1]]], float)
    separate_targets = together.copy()
    separate_targets[:, 1] = together[::-1, 1]
    separate_times = together.copy()
    separate_times[:, :, 1] = together[::-1, :, 1]
    a, b, c = [
        Forecast.from_paths(p) for p in (together, separate_targets, separate_times)
    ]
    np.testing.assert_array_equal(a.quantiles, b.quantiles)
    np.testing.assert_array_equal(a.quantiles, c.quantiles)
    joint = above(0, 0.5) & above(1, 0.5)
    assert a.event_probability(joint) == pytest.approx([0.5])
    assert b.event_probability(joint) == pytest.approx([0.0])
    sustained = above(0, 0.5).for_at_least(2)
    assert a.event_probability(sustained) == pytest.approx([0.5])
    assert c.event_probability(sustained) == pytest.approx([0.0])


def test_tilt_changes_event_probability_and_path_interval_only():
    fc = Forecast.from_paths(
        np.array([0, 10]).reshape(2, 1, 1), levels=(0.25, 0.5, 0.75)
    )
    high = above(0, 5)
    tilted, info = fc.tilt([event_probability(high, 0.75)])
    assert info.converged.all()
    assert tilted.event_probability(high) == pytest.approx([0.75])
    assert fc.event_probability(high) == pytest.approx([0.5])
    lo, hi = tilted.path_interval(0.5)
    # Weight midpoints 0.125, 0.625; the 0.25 quantile interpolates to 2.5.
    np.testing.assert_allclose(lo, 2.5, atol=1e-7)
    np.testing.assert_allclose(hi, 10)
    np.testing.assert_array_equal(tilted.median, fc.median)
    np.testing.assert_array_equal(tilted.interval(0.5), fc.interval(0.5))
    np.testing.assert_array_equal(tilted.paths, fc.paths)


def test_batched_path_intervals_and_numpy_levels(engineering_cloud):
    fc = Forecast.from_paths(
        np.repeat(engineering_cloud.paths, 2, axis=0),
        weights=np.array([[0, 0, 1, 0], [0, 0, 0, 1]]),
    )
    lo, hi = fc.path_interval(0.8)
    assert lo.shape == hi.shape == (2, 2, 4)
    np.testing.assert_array_equal(lo[0], fc.paths[0, 2])
    np.testing.assert_array_equal(lo[1], fc.paths[1, 3])
    np.testing.assert_array_equal(hi, lo)
    np.testing.assert_array_equal(fc.path_quantiles(np.array([0.1, 0.9]))[..., 0], lo)


def test_path_interval_near_full_coverage(engineering_cloud):
    lo, hi = engineering_cloud.path_interval(np.nextafter(1.0, 0.0))
    np.testing.assert_allclose(lo, engineering_cloud.paths.min(axis=1))
    np.testing.assert_allclose(hi, engineering_cloud.paths.max(axis=1))


@pytest.mark.parametrize("coverage", [0, 1, -0.1, 1.1, np.nan, np.inf, [0.9]])
def test_path_interval_rejects_invalid_coverage(engineering_cloud, coverage):
    with pytest.raises(ValueError, match="coverage"):
        engineering_cloud.path_interval(coverage)


@pytest.mark.parametrize("levels", [[], [0], [1], [np.nan], [[0.5]], 0.5])
def test_path_quantiles_reject_invalid_levels(engineering_cloud, levels):
    with pytest.raises(ValueError, match="levels"):
        engineering_cloud.path_quantiles(levels)


@pytest.mark.parametrize(
    "weights",
    [
        np.zeros((1, 4)),
        [[-1, 1, 1, 1]],
        [[np.nan, 1, 1, 1]],
        [[np.inf, 1, 1, 1]],
        [1] * 4,
        [[1, 1]],
    ],
)
def test_invalid_weights_fail_in_constructor_and_summaries(engineering_cloud, weights):
    with pytest.raises(ValueError, match="weights"):
        Forecast.from_paths(engineering_cloud.paths, weights=weights)
    bad = replace(engineering_cloud, weights=weights)
    with pytest.raises(ValueError, match="weights"):
        bad.event_probability(above(0, 80))
    with pytest.raises(ValueError, match="weights"):
        bad.path_interval(0.9)


def test_zero_mass_in_one_batch_row_is_rejected(engineering_cloud):
    with pytest.raises(ValueError, match="positive mass"):
        Forecast.from_paths(
            np.repeat(engineering_cloud.paths, 2, axis=0),
            weights=[[1, 1, 1, 1], [0, 0, 0, 0]],
        )


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_nonfinite_paths_fail_before_evaluating_event(engineering_cloud, value):
    paths = engineering_cloud.paths.copy()
    paths[0, 0, 0, 0] = value
    with pytest.raises(ValueError, match="finite"):
        Forecast.from_paths(paths)
    bad = replace(engineering_cloud, paths=paths)

    def must_not_run(p):
        pytest.fail("invalid paths reached the event callable")

    with pytest.raises(ValueError, match="finite"):
        bad.event_probability(must_not_run)
    with pytest.raises(ValueError, match="finite"):
        bad.path_interval(0.9)


@pytest.mark.parametrize(
    "shape", [(0, 4, 2, 4), (1, 0, 2, 4), (1, 4, 0, 4), (1, 4, 2, 0)]
)
def test_empty_cloud_is_rejected(engineering_cloud, shape):
    paths = np.empty(shape)
    with pytest.raises(ValueError, match="nonempty"):
        Forecast.from_paths(paths)
    with pytest.raises(ValueError, match="nonempty"):
        replace(engineering_cloud, paths=paths).event_probability(above(0, 80))


@pytest.mark.parametrize("shape", [(2, 4, 2, 4), (1, 4, 1, 4), (1, 4, 2, 3)])
def test_paths_must_match_forecast_dimensions(engineering_cloud, shape):
    with pytest.raises(ValueError, match="match the forecast"):
        replace(engineering_cloud, paths=np.ones(shape), weights=None).path_interval(
            0.9
        )


@pytest.mark.parametrize("result", [True, np.ones(4, bool), np.ones((1, 4, 1), bool)])
def test_event_requires_one_outcome_per_path(engineering_cloud, result):
    with pytest.raises(ValueError, match="shape"):
        engineering_cloud.event_probability(lambda p: result)


@pytest.mark.parametrize(
    "result", [np.ones((1, 4)), np.full((1, 4), np.nan), np.full((1, 4), "yes")]
)
def test_event_requires_boolean_outcomes(engineering_cloud, result):
    with pytest.raises(TypeError, match="Boolean"):
        engineering_cloud.event_probability(lambda p: result)


@pytest.mark.parametrize(
    "custom", [event(lambda p: np.ones(4)), condition(lambda p: np.ones((4, 4)))]
)
def test_event_builders_reject_numeric_outcomes(engineering_cloud, custom):
    with pytest.raises(TypeError, match="Boolean"):
        engineering_cloud.event_probability(custom)
    with pytest.raises(TypeError, match="Boolean"):
        engineering_cloud.prob(custom)


@pytest.mark.parametrize(
    "custom", [event(lambda p: True), condition(lambda p: np.ones((4, 1), bool))]
)
def test_event_builders_reject_broadcastable_shapes(engineering_cloud, custom):
    with pytest.raises(ValueError, match="shape"):
        engineering_cloud.event_probability(custom)


def test_noncallable_event_is_rejected(engineering_cloud):
    with pytest.raises(TypeError, match="callable"):
        engineering_cloud.event_probability(0.5)


def test_public_api_with_onnx_runtime_fixture(graph_path):
    model = Forecaster.from_pretrained(graph_path)
    fc = model.forecast(np.ones(model.max_context), model.native_horizon, seed=0)
    np.testing.assert_allclose(
        fc.event_probability(lambda p: (p[:, :, 0] > 1).any(-1)), fc.prob(above(0, 1))
    )
    assert fc.path_interval(0.9)[0].shape == (1, 1, model.native_horizon)
    head_only = model.forecast(
        np.ones(model.max_context), model.native_horizon, num_paths=0
    )
    with pytest.raises(ValueError, match="needs sample paths"):
        head_only.event_probability(above(0, 1))
    with pytest.raises(ValueError, match="needs sample paths"):
        head_only.path_interval(0.9)
