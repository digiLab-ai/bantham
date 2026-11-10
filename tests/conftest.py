"""Fixtures: stand-in graphs from `bantham.synthetic`, which honour the ONNX contract.

The package never needs `onnx`; the tests build tiny graphs with it so the
runtime, the feeds and the inverse scaling are exercised end to end against a
model whose behaviour is known exactly (see `bantham.synthetic`): each target
holds its last observed value with a spread that grows like sqrt(lead time),
clipped to the floor and ceiling, and the paths are random walks from that value.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from bantham.spec import ModelSpec
from bantham.synthetic import default_spec, persistence_graph, quantile_offsets

LEVELS = (0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95)
OFFSETS = tuple(float(z) for z in quantile_offsets(LEVELS))


def make_spec(**overrides) -> ModelSpec:
    base = dict(name="bantham-test", parameters=1234, quantile_levels=LEVELS)
    base.update(overrides)
    return default_spec(**base)


@pytest.fixture(scope="session")
def spec() -> ModelSpec:
    return make_spec()


@pytest.fixture(scope="session")
def graph_path(tmp_path_factory, spec) -> Path:
    return persistence_graph(tmp_path_factory.mktemp("graph") / "bantham.onnx", spec)


@pytest.fixture(scope="session")
def quantile_only_graph_path(tmp_path_factory) -> Path:
    return persistence_graph(
        tmp_path_factory.mktemp("graph_q") / "bantham.onnx",
        make_spec(num_paths=0),
        with_paths=False,
    )


@pytest.fixture(scope="session")
def sidecar_graph_path(tmp_path_factory, spec) -> Path:
    """A graph with no metadata and a config.json beside it."""
    import onnx

    folder = tmp_path_factory.mktemp("graph_sidecar")
    path = persistence_graph(folder / "bantham.onnx", spec)
    model = onnx.load(str(path))
    del model.metadata_props[:]
    onnx.save(model, str(path))
    config = {k: v for k, v in spec.to_dict().items() if k != "extra"}
    (folder / "config.json").write_text(json.dumps(config), encoding="utf-8")
    return path


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(7)
