import numpy as np
import pytest

from bantham import Forecaster, OnnxRuntime, Window, exceedance, mean_at
from bantham.spec import INPUT_EPS, OUTPUT_PATHS, OUTPUT_QUANTILES
from conftest import OFFSETS


def window(rng, L, H, C, *, loc, scale):
    X = rng.normal(size=(L + H, C)) * scale + loc
    return X


def test_runtime_reads_spec_and_contract(graph_path, spec):
    rt = OnnxRuntime(graph_path)
    assert rt.spec == spec
    assert rt.has_input("tokens") and rt.has_input(INPUT_EPS)
    assert rt.has_output(OUTPUT_QUANTILES) and rt.has_output(OUTPUT_PATHS)
    assert rt.inputs["tokens"].dtype is np.float32
    assert rt.inputs["roles"].dtype is np.int64
    assert "CPUExecutionProvider" in rt.providers
    assert "tokens" in repr(rt)
    with pytest.raises(KeyError):
        rt.run({"tokens": np.zeros((1, 1, spec.n_patches, 2 * spec.patch), np.float32)})


def test_runtime_falls_back_to_sidecar(sidecar_graph_path, spec):
    rt = OnnxRuntime(sidecar_graph_path)
    assert rt.spec == spec


def test_runtime_without_any_spec_errors(tmp_path, graph_path):
    import onnx

    model = onnx.load(str(graph_path))
    del model.metadata_props[:]
    bare = tmp_path / "bare.onnx"
    onnx.save(model, str(bare))
    with pytest.raises(ValueError, match="no Bantham spec"):
        OnnxRuntime(bare)
    with pytest.raises(FileNotFoundError):
        OnnxRuntime(tmp_path / "missing.onnx")


def test_forecast_comes_back_in_series_units(graph_path, spec, rng):
    model = Forecaster.from_pretrained(graph_path)
    L, H = spec.context_length, spec.horizon
    loc, scale = np.array([100.0, -5.0]), np.array([10.0, 0.1])
    X = window(rng, L, H, 2, loc=loc, scale=scale)
    fc = model.forecast(X, ["target", "target"], seed=1)

    assert fc.quantiles.shape == (1, 2, H, len(spec.quantile_levels))
    assert fc.paths.shape == (1, spec.num_paths, 2, H)
    assert fc.weights.shape == (1, spec.num_paths)
    ctx = X[:L]
    ctx_scale = np.sqrt(ctx.var(axis=0) + spec.reference_scale**2)
    # the test graph's median is the scaled zero -> the context mean
    np.testing.assert_allclose(fc.median[0, :, 0], ctx.mean(axis=0))
    # and each level sits offset * scale away from it
    for li, off in enumerate(OFFSETS):
        np.testing.assert_allclose(
            fc.quantiles[0, :, 0, li], ctx.mean(axis=0) + off * ctx_scale, rtol=1e-5
        )
    lo, hi = fc.interval(0.9)
    np.testing.assert_allclose(lo, fc.quantiles[..., 0])
    np.testing.assert_allclose(hi, fc.quantiles[..., -1])
    # paths are median + 0.1 * eps in scaled units
    spread = fc.paths[0, :, :, 0].std(axis=0)
    np.testing.assert_allclose(spread, 0.1 * ctx_scale, rtol=0.5)
    np.testing.assert_allclose(fc.last_observed[0], X[L - 1])


def test_bounds_are_honoured_inside_the_graph(graph_path, spec, rng):
    model = Forecaster.from_pretrained(graph_path)
    L, H = spec.context_length, spec.horizon
    X = window(rng, L, H, 1, loc=50.0, scale=5.0)
    ceiling = float(X[:L].mean()) - 1.0  # below the median: everything clips
    fc = model.forecast(X, ["target"], upper=[ceiling], seed=0)
    assert fc.quantiles.max() <= ceiling + 1e-5
    assert fc.violation_rate()[0] == 0.0
    # tighten further after the fact
    tighter = fc.constrain(upper=[ceiling - 1.0])
    assert tighter.quantiles.max() <= ceiling - 1.0 + 1e-9
    assert tighter.paths.max() <= ceiling - 1.0 + 1e-9
    assert fc.quantiles.max() > ceiling - 1.0  # original untouched


def test_roles_and_shorter_history(graph_path, spec, rng):
    model = Forecaster.from_pretrained(graph_path)
    L, H = spec.context_length, spec.horizon
    # a target, a past-only covariate and a known-future one: only the target
    # comes back
    X = window(rng, L, H, 3, loc=0.0, scale=1.0)
    fc = model.forecast(X, ["target", "past", "future"], seed=0)
    assert list(fc.targets) == [0]
    assert fc.quantiles.shape[1] == 1 and fc.paths.shape[2] == 1
    np.testing.assert_allclose(fc.median[0, 0, 0], X[:L, 0].mean())
    # only the context rows, and fewer of them: padded with gaps
    short = X[L // 2 : L]
    fc_short = model.forecast(short, ["target", "past", "future"], seed=0)
    assert fc_short.quantiles.shape[2] == H
    np.testing.assert_allclose(fc_short.median[0, 0, 0], short[:, 0].mean())
    with pytest.raises(ValueError):
        model.forecast(X[: L + 1], ["target", "past", "future"])
    with pytest.raises(NotImplementedError):
        model.forecast(X, ["target", "past", "future"], horizon=H + 1)
    assert model.forecast(X, ["target", "past", "future"], horizon=3).horizon == 3


def test_batches_windows_and_num_paths(graph_path, spec, rng):
    model = Forecaster.from_pretrained(graph_path)
    L, H = spec.context_length, spec.horizon
    X = rng.normal(size=(4, L + H, 2))
    fc = model.forecast(X, ["target", "target"], num_paths=5, seed=3)
    assert fc.n_windows == 4 and fc.paths.shape[1] == 5
    no_paths = model.forecast(X, ["target", "target"], num_paths=0)
    assert no_paths.paths is None and no_paths.weights is None
    same = model.forecast(X, ["target", "target"], num_paths=5, seed=3)
    np.testing.assert_array_equal(same.paths, fc.paths)


def test_quantile_only_graph(quantile_only_graph_path, rng):
    model = Forecaster.from_pretrained(quantile_only_graph_path)
    assert not model.has_paths
    X = rng.normal(size=(model.spec.window_length, 1))
    fc = model.forecast(X, ["target"])
    assert fc.paths is None
    with pytest.raises(ValueError):
        fc.tilt([mean_at(0, 0, 0.0)])
    with pytest.raises(ValueError):
        fc.path_quantiles()


def test_tilt_and_rate_limit_on_a_forecast(graph_path, spec, rng):
    model = Forecaster.from_pretrained(graph_path)
    L, H = spec.context_length, spec.horizon
    X = window(rng, L, H, 1, loc=20.0, scale=2.0)
    fc = model.forecast(X, ["target"], num_paths=400, seed=5)
    mu = float(fc.median[0, 0, 0])
    tilted, res = fc.tilt([mean_at(0, 0, mu + 0.1), exceedance(0, 1, mu, 0.6)])
    assert res.converged.all()
    pq = tilted.path_quantiles([0.5])
    assert pq.shape == (1, 1, H, 1)
    assert pq[0, 0, 0, 0] > fc.path_quantiles([0.5])[0, 0, 0, 0]
    limited = fc.constrain(max_change=[0.01])
    steps = np.abs(np.diff(limited.paths[0, :, 0], axis=-1))
    assert steps.max() <= 0.01 + 1e-9
    assert (
        np.abs(limited.paths[0, :, 0, 0] - fc.last_observed[0, 0]).max() <= 0.01 + 1e-9
    )


def test_window_object_and_from_frame(graph_path, spec, rng):
    model = Forecaster.from_pretrained(graph_path)
    L, H = spec.context_length, spec.horizon
    X = window(rng, L, H, 2, loc=0.0, scale=1.0)
    w = Window(
        X, ["target", "future"], lower=[-10.0, None], channels=["flow", "setpoint"]
    )
    assert w.targets == [0] and w.target_names == ["flow"]
    fc = model.forecast(w, seed=0)
    assert fc.lower[0] == -10.0
    pd = pytest.importorskip("pandas")
    frame = pd.DataFrame(X, columns=["flow", "setpoint"])
    w2 = Window.from_frame(
        frame, targets=["flow"], future=["setpoint"], lower={"flow": 0.0}
    )
    assert list(w2.roles) == ["target", "future"]
    assert w2.lower == [0.0, None]
    with pytest.raises(ValueError):
        Window(X, ["target"])
    with pytest.raises(ValueError):
        model.forecast(X)
