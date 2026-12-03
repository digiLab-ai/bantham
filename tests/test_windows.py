import numpy as np
import pytest

from bantham.windows import Window, stack


def test_stack_batches_matching_windows(rng):
    ws = [
        Window(rng.normal(size=(16, 2)), ["target", "past"], lower=[0.0, None])
        for _ in range(3)
    ]
    batch = stack(ws)
    assert batch["values"].shape == (3, 16, 2)
    assert batch["roles"] == ["target", "past"]
    assert batch["lower"] == [0.0, None] and batch["upper"] is None


def test_stack_rejects_mismatches(rng):
    a = Window(rng.normal(size=(16, 2)), ["target", "past"])
    with pytest.raises(ValueError):
        stack([])
    with pytest.raises(ValueError):
        stack([a, Window(rng.normal(size=(16, 2)), ["target", "future"])])
    with pytest.raises(ValueError):
        stack([a, Window(rng.normal(size=(8, 2)), ["target", "past"])])
    with pytest.raises(ValueError):
        stack(
            [a, Window(rng.normal(size=(16, 2)), ["target", "past"], upper=[1.0, None])]
        )


def test_window_validation(rng):
    X = rng.normal(size=(16, 2))
    with pytest.raises(ValueError):
        Window(X[:, 0], ["target"])
    with pytest.raises(ValueError):
        Window(X, ["target", "past"], lower=[0.0])
    with pytest.raises(ValueError):
        Window(X, ["target", "past"], channels=["only-one"])
    w = Window(X, ["past", "target"])
    assert w.length == 16 and w.n_channels == 2
    assert w.targets == [1] and w.target_names == ["1"]
    np.testing.assert_array_equal(w.values, X)
