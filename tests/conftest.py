"""Synthetic Bantham graphs that honour the ONNX contract.

The package never needs `onnx`; the tests build tiny graphs with it so the
runtime, the feeds and the inverse scaling are exercised end to end against a
model whose behaviour is known exactly:

* the quantile lane returns, in scaled units, zero plus a fixed offset per
  level, clipped to the floor and ceiling inputs — so in the series' units the
  median is each channel's context mean and the spread is its context scale;
* the path lane returns the median plus 0.1 * eps.

The graphs pick the target channels out with `roles`, as the contract says, so
`n_targets` follows the roles exactly as it will with the real model.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from bantham.spec import ModelSpec

LEVELS = (0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95)
OFFSETS = (-1.645, -1.282, -0.674, 0.0, 0.674, 1.282, 1.645)


def make_spec(**overrides) -> ModelSpec:
    base = dict(
        name="bantham-test",
        context_length=32,
        horizon=8,
        patch=4,
        quantile_levels=LEVELS,
        reference_scale=0.5,
        num_paths=16,
        channel_agnostic=True,
        parameters=1234,
    )
    base.update(overrides)
    return ModelSpec(**base)


def build_graph(path: Path, spec: ModelSpec, *, with_paths: bool = True) -> Path:
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    H = spec.horizon
    Q = len(spec.quantile_levels)
    P = spec.n_patches
    W = 2 * spec.patch

    inputs = [
        helper.make_tensor_value_info("tokens", TensorProto.FLOAT, ["n", "C", P, W]),
        helper.make_tensor_value_info("roles", TensorProto.INT64, ["C"]),
        helper.make_tensor_value_info("floor", TensorProto.FLOAT, ["n", "T"]),
        helper.make_tensor_value_info("ceiling", TensorProto.FLOAT, ["n", "T"]),
    ]
    outputs = [
        helper.make_tensor_value_info("quantiles", TensorProto.FLOAT, ["n", "T", H, Q]),
    ]
    inits = [
        numpy_helper.from_array(np.zeros((), np.float32), "zero"),
        numpy_helper.from_array(np.zeros((), np.int64), "zero_i64"),
        numpy_helper.from_array(
            np.asarray(OFFSETS[:Q], np.float32).reshape(1, 1, 1, Q), "offsets"
        ),
        numpy_helper.from_array(np.asarray([1, 1, H, 1], np.int64), "expand_shape"),
        numpy_helper.from_array(np.asarray([2, 3], np.int64), "axes_23"),
        numpy_helper.from_array(np.asarray([1, 3], np.int64), "axes_13"),
        numpy_helper.from_array(np.asarray([0], np.int64), "axes_0"),
        numpy_helper.from_array(np.asarray([1], np.int64), "axes_1"),
        numpy_helper.from_array(np.asarray([3], np.int64), "axes_3"),
        numpy_helper.from_array(np.asarray(spec.median_index, np.int64), "median_idx"),
        numpy_helper.from_array(np.asarray(0.1, np.float32), "path_scale"),
    ]
    nodes = [
        # base: (n, C, 1, 1) of zeros that carry the batch and channel dims
        helper.make_node("ReduceMean", ["tokens", "axes_23"], ["mean"], keepdims=1),
        helper.make_node("Mul", ["mean", "zero"], ["base"]),
        # quantiles in scaled units: offsets per level, expanded over the horizon
        helper.make_node("Add", ["base", "offsets"], ["q_small"]),
        helper.make_node("Expand", ["q_small", "expand_shape"], ["q_all"]),
        # keep the target channels only, as the contract says
        helper.make_node("Equal", ["roles", "zero_i64"], ["is_target"]),
        helper.make_node("NonZero", ["is_target"], ["target_idx2"]),
        helper.make_node("Squeeze", ["target_idx2", "axes_0"], ["target_idx"]),
        helper.make_node("Gather", ["q_all", "target_idx"], ["q_raw"], axis=1),
        # hard projection onto the floor and ceiling
        helper.make_node("Unsqueeze", ["floor", "axes_23"], ["floor4"]),
        helper.make_node("Unsqueeze", ["ceiling", "axes_23"], ["ceiling4"]),
        helper.make_node("Max", ["q_raw", "floor4"], ["q_lo"]),
        helper.make_node("Min", ["q_lo", "ceiling4"], ["quantiles"]),
    ]
    if with_paths:
        inputs.append(
            helper.make_tensor_value_info("eps", TensorProto.FLOAT, ["n", "K", "T", H])
        )
        outputs.append(
            helper.make_tensor_value_info(
                "paths", TensorProto.FLOAT, ["n", "K", "T", H]
            )
        )
        nodes += [
            helper.make_node("Gather", ["quantiles", "median_idx"], ["median"], axis=3),
            helper.make_node("Unsqueeze", ["median", "axes_1"], ["median4"]),
            helper.make_node("Mul", ["eps", "path_scale"], ["eps_scaled"]),
            helper.make_node("Add", ["median4", "eps_scaled"], ["paths_raw"]),
            # every path is admissible: hard projection like the real path head
            helper.make_node("Unsqueeze", ["floor", "axes_13"], ["floor_p"]),
            helper.make_node("Unsqueeze", ["ceiling", "axes_13"], ["ceiling_p"]),
            helper.make_node("Max", ["paths_raw", "floor_p"], ["paths_lo"]),
            helper.make_node("Min", ["paths_lo", "ceiling_p"], ["paths"]),
        ]
    graph = helper.make_graph(nodes, "bantham_test", inputs, outputs, initializer=inits)
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 18)],
        producer_name="bantham-tests",
    )
    model.ir_version = 8
    for key, value in spec.to_metadata().items():
        entry = model.metadata_props.add()
        entry.key, entry.value = key, value
    onnx.checker.check_model(model)
    onnx.save(model, str(path))
    return path


@pytest.fixture(scope="session")
def spec() -> ModelSpec:
    return make_spec()


@pytest.fixture(scope="session")
def graph_path(tmp_path_factory, spec) -> Path:
    return build_graph(tmp_path_factory.mktemp("graph") / "bantham.onnx", spec)


@pytest.fixture(scope="session")
def quantile_only_graph_path(tmp_path_factory) -> Path:
    spec = make_spec(num_paths=0)
    return build_graph(
        tmp_path_factory.mktemp("graph_q") / "bantham.onnx", spec, with_paths=False
    )


@pytest.fixture(scope="session")
def sidecar_graph_path(tmp_path_factory, spec) -> Path:
    """A graph with no metadata and a config.json beside it."""
    import onnx

    folder = tmp_path_factory.mktemp("graph_sidecar")
    path = build_graph(folder / "bantham.onnx", spec)
    model = onnx.load(str(path))
    del model.metadata_props[:]
    onnx.save(model, str(path))
    config = {k: v for k, v in spec.to_dict().items() if k != "extra"}
    (folder / "config.json").write_text(json.dumps(config), encoding="utf-8")
    return path


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(7)
