import numpy as np
import pytest

from bantham import Forecast, Forecaster, event_probability, expected
from bantham.events import (
    above,
    as_event,
    at_step,
    below,
    between,
    condition,
    event,
    final,
    mean,
    peak,
    rises_by,
    total,
    trough,
)


def toy() -> Forecast:
    # 1 series, 2 targets, 6 steps, 4 equally weighted paths
    temp = np.array(
        [
            [70, 81, 82, 83, 70, 70],  # path 0: 3 steps above 80, consecutive
            [81, 70, 81, 70, 81, 70],  # path 1: 3 steps above 80, never two in a row
            [70, 70, 70, 70, 70, 70],  # path 2: never
            [90, 90, 90, 90, 90, 90],  # path 3: always
        ],
        dtype=float,
    )  # (S, H)
    flow = np.tile(np.arange(6.0)[None, :], (4, 1))  # (S, H)
    paths = np.stack([temp, flow], axis=1)  # (S, V, H)
    return Forecast.from_paths(paths, target_names=("temp", "flow"))


def test_from_paths_builds_a_forecast():
    fc = toy()
    assert fc.paths.shape == (1, 4, 2, 6)
    assert fc.samples.shape == (1, 2, 6, 4)
    assert fc.quantiles.shape == (1, 2, 6, len(fc.levels))
    np.testing.assert_allclose(fc.weights, 0.25)
    np.testing.assert_allclose(fc.median[0, 1], np.arange(6.0))
    np.testing.assert_allclose(fc.mean[0, 0, 0], (70 + 81 + 70 + 90) / 4)
    assert len(fc) == 1 and fc[0].paths.shape == (1, 4, 2, 6)
    assert fc.target_names == ("temp", "flow")


def test_time_qualifiers():
    fc = toy()
    hot = above("temp", 80)
    assert fc.prob(hot) == 0.75  # a condition alone: at some step
    assert fc.prob(hot.anywhere()) == 0.75
    assert fc.prob(hot.for_at_least(3)) == 0.5  # paths 0 and 3
    assert fc.prob(hot.count_at_least(3)) == 0.75  # paths 0, 1, 3
    assert fc.prob(hot.within(0, 1)) == 0.5  # paths 1 and 3
    assert fc.prob(hot.at(0)) == 0.5
    assert fc.prob(hot.everywhere()) == 0.25
    assert fc.prob(hot.during(0, 3).for_at_least(2)) == 0.5  # paths 0 (steps 1-2) and 3
    assert "temp > 80" in repr(hot)


def test_combinators_features_and_indices():
    fc = toy()
    assert (
        fc.prob(above(0, 80) & below("flow", 1)) == 0.5
    )  # same step: step 0 on paths 1, 3
    assert fc.prob(~above("temp", 80).anywhere()) == 0.25
    assert fc.prob(above("temp", 80) | below("temp", 60)) == 0.75
    assert fc.prob((peak("temp") > 85) | (total("flow") > 100)) == 0.25
    assert fc.prob(peak("temp") >= 83) == 0.5
    assert fc.prob(trough("temp") < 71) == 0.75
    assert fc.prob(mean("temp") <= 70) == 0.25
    assert fc.prob(final("temp") > 80) == 0.25
    assert fc.prob(at_step("temp", 1) > 80) == 0.5
    assert fc.prob(between("temp", 80, 85).anywhere()) == 0.5
    assert fc.prob(rises_by("temp", 10, over=1)) == 0.5  # paths 0 (70->81) and 1
    assert fc.prob(condition(lambda p: p[0] - p[1] > 85)) == 0.25
    assert fc.prob(event(lambda p: p[0].max(0) > 85)) == 0.25
    assert fc.prob(lambda p: p[0].max(0) > 85) == 0.25
    assert fc.prob(above("temp", 80).anywhere() & (peak("flow") > 4)) == 0.75
    with pytest.raises(KeyError):
        fc.prob(above("pressure", 1.0))
    with pytest.raises(TypeError):
        as_event(3)


def test_time_to_threshold():
    fc = toy()
    t = fc.first_time(above("temp", 80))
    assert t.tolist() == [[1, 0, -1, 0]]
    np.testing.assert_allclose(
        fc.prob_by(above("temp", 80))[0], [0.5, 0.75, 0.75, 0.75, 0.75, 0.75]
    )
    np.testing.assert_allclose(fc.exceedance(80, "temp"), [0.75])
    np.testing.assert_allclose(
        fc.exceedance(80, "temp", anywhere=False)[0], [0.5, 0.5, 0.75, 0.5, 0.5, 0.25]
    )


def test_resample_and_slicing():
    fc = toy()
    draws = fc.resample(100, seed=0)
    assert draws.shape == (1, 2, 6, 100)
    assert set(np.unique(draws[0, 0, 0])) <= {70.0, 81.0, 90.0}
    tilted, _ = fc.tilt([event_probability(above("temp", 80).everywhere(), 0.6)])
    heavy = tilted.resample(2000, seed=1)
    assert abs((heavy[0, 0, 0] == 90.0).mean() - 0.6) < 0.05


def test_events_drive_the_tilt_by_name(graph_path, rng):
    model = Forecaster.from_pretrained(graph_path)
    L, H = model.max_context, model.native_horizon
    y = np.stack([20 + 5 * np.sin(np.arange(L) / 4), 3 + np.cos(np.arange(L) / 4)])
    base = model.forecast(
        y[None], H, num_paths=400, seed=0, target_names=["temp", "load"]
    )
    thr = float(np.median(base.paths[0, :, 0].max(-1)))
    e = above("temp", thr).for_at_least(2)
    load_total = float(base.paths[0, :, 1].sum(-1).mean())
    tilted, res = base.tilt(
        [event_probability(e, 0.1), expected(total("load"), load_total + 0.05)]
    )
    assert res.converged.all()
    assert abs(tilted.prob(e)[0] - 0.1) < 1e-6
    np.testing.assert_allclose(
        np.einsum("s,s->", tilted.weights[0], tilted.paths[0, :, 1].sum(-1)),
        load_total + 0.05,
    )
    # per-window targets
    two = Forecast.from_paths(
        np.concatenate([base.paths, base.paths]), target_names=("temp", "load")
    )
    t2, _ = two.tilt([event_probability(e, np.array([0.1, 0.3]))])
    np.testing.assert_allclose(t2.prob(e), [0.1, 0.3], atol=1e-6)
    with pytest.raises(ValueError):
        event_probability(e, 1.5)
    with pytest.raises(TypeError):
        expected(3, 1.0)
