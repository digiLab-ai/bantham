"""The rollout past the native horizon can hand over to a second graph."""

import warnings

import numpy as np
import onnx
import pytest

from bantham import Forecaster
from bantham.synthetic import persistence_graph
from conftest import make_spec


def _guided(path):
    """Mark a stand-in graph as guided, as a released guided graph's metadata does."""
    model = onnx.load(str(path))
    entry = model.metadata_props.add()
    entry.key, entry.value = "guided", "true"
    onnx.save(model, str(path))
    return path


@pytest.fixture
def series(rng):
    t = np.arange(200)
    return (np.sin(2 * np.pi * t / 8) + 0.05 * rng.normal(size=t.size))[None, None]


def test_later_chunks_come_from_the_continuation(tmp_path, series, monkeypatch):
    main = Forecaster.from_pretrained(
        persistence_graph(tmp_path / "a.onnx", make_spec())
    )
    other = Forecaster.from_pretrained(
        persistence_graph(tmp_path / "b.onnx", make_spec(), period=8)
    )
    both = Forecaster.from_pretrained(tmp_path / "a.onnx", continuation=other)
    Hn = main.native_horizon
    calls = {"main": 0, "other": 0}
    for name, model in (("main", both), ("other", other)):
        shot = model._shot

        def counted(*args, _shot=shot, _name=name, **kwargs):
            calls[_name] += 1
            return _shot(*args, **kwargs)

        monkeypatch.setattr(model, "_shot", counted)
    fc = both.forecast(series, 2 * Hn + 3, num_paths=8, seed=1)
    assert fc.paths.shape == (1, 8, 1, 2 * Hn + 3)
    assert calls["main"] == 1 and calls["other"] >= 2
    alone = main.forecast(series, Hn, num_paths=8, seed=1)
    np.testing.assert_array_equal(fc.paths[..., :Hn], alone.paths)
    np.testing.assert_array_equal(fc.quantiles[:, :, :Hn], alone.quantiles)
    rolled = main.forecast(series, 2 * Hn + 3, num_paths=8, seed=1)
    assert not np.allclose(fc.paths[..., Hn:], rolled.paths[..., Hn:])


def test_the_continuation_must_share_the_geometry(tmp_path):
    other = Forecaster.from_pretrained(
        persistence_graph(
            tmp_path / "b.onnx", make_spec(context_length=64, horizon=8, patch=4)
        )
    )
    with pytest.raises(ValueError, match="context length, horizon"):
        Forecaster.from_pretrained(
            persistence_graph(tmp_path / "a.onnx", make_spec()), continuation=other
        )


def test_a_guided_graph_picks_up_its_unguided_companion(tmp_path, series):
    persistence_graph(tmp_path / "m.onnx", make_spec())
    _guided(persistence_graph(tmp_path / "m-guided.onnx", make_spec()))
    model = Forecaster.from_pretrained(tmp_path / "m-guided.onnx")
    assert model.guided and model.continuation is not None
    assert not model.continuation.guided
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model.forecast(series, model.native_horizon + 4, num_paths=4, seed=0)


def test_a_guided_graph_alone_warns_past_the_native_horizon(tmp_path, series):
    model = Forecaster.from_pretrained(
        _guided(persistence_graph(tmp_path / "only-guided.onnx", make_spec()))
    )
    assert model.guided and model.continuation is None
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model.forecast(series, model.native_horizon, num_paths=4, seed=0)
    with pytest.warns(UserWarning, match="no unguided continuation"):
        model.forecast(series, model.native_horizon + 4, num_paths=4, seed=0)
