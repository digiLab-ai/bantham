"""A stand-in graph that honours the ONNX contract, for tests and dry runs.

Until the released weights are on your disk — or when you want to see the whole
pipeline move before they are — :func:`persistence_graph` builds a tiny ONNX
graph with the same inputs, outputs and metadata as a real Bantham export. It
forecasts the way a careful engineer would with no model at all: every target
holds its **last observed value**, with a spread that grows like the square root
of the lead time (a scaled random walk), hard-projected onto the floor and
ceiling, and with sample paths that are random walks from the same point. It
reads the ``roles`` input to pick the target channels and the ``eps`` input for
its noise, exactly as the contract says. With ``period`` set, the stand-in is
seasonal-naive with level adjustment instead: the forecast follows the shape the
series had one period earlier, shifted to start from the last observed value.

Building a graph needs the ``onnx`` package (``pip install onnx``); running one
needs only ``onnxruntime``, as for the real model.

>>> from bantham import Forecaster, OnnxRuntime
>>> from bantham.synthetic import persistence_graph
>>> path = persistence_graph("/tmp/stand-in.onnx")          # doctest: +SKIP
>>> model = Forecaster(OnnxRuntime(path))                      # doctest: +SKIP
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from .spec import ModelSpec

__all__ = ["SIGMA", "default_spec", "persistence_graph", "quantile_offsets"]

SIGMA = 0.5
"""Spread of the stand-in at the end of the horizon, in scaled units."""


def default_spec(**overrides) -> ModelSpec:
    """Build a small spec for a stand-in graph.

    Parameters
    ----------
    **overrides
        Any :class:`ModelSpec` field, e.g. ``context_length=192, horizon=48``.

    Returns
    -------
    ModelSpec
        32 steps of context, an 8-step horizon, 4-step patches and the released
        model's eleven quantile levels unless overridden.
    """
    base = dict(
        name="bantham-stand-in",
        context_length=32,
        horizon=8,
        patch=4,
        quantile_levels=(0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95),
        reference_scale=0.5,
        num_paths=16,
        channel_agnostic=True,
        parameters=0,
    )
    base.update(overrides)
    return ModelSpec(**base)


def quantile_offsets(levels) -> np.ndarray:
    """Standard-normal quantiles of the levels: the stand-in's spread per unit sigma.

    Parameters
    ----------
    levels : sequence of float
        Quantile levels in (0, 1).

    Returns
    -------
    ndarray of shape (n_levels,)
        ``Phi^{-1}(level)`` for each level.
    """
    from statistics import NormalDist

    nd = NormalDist()
    return np.asarray([nd.inv_cdf(float(q)) for q in levels], dtype=np.float32)


def persistence_graph(
    path: str | Path,
    spec: ModelSpec | None = None,
    *,
    with_paths: bool = True,
    period: int = 0,
    targets_input: bool = False,
) -> Path:
    """Write a stand-in Bantham graph to ``path``.

    Parameters
    ----------
    path : str or Path
        Where to write the ``.onnx`` file.
    spec : ModelSpec, optional
        The spec to build for; :func:`default_spec` when omitted. Its values are
        written into the graph's metadata, as a real export's are.
    with_paths : bool
        Whether the graph has a path lane (``eps`` input, ``paths`` output).
    period : int
        0 for plain persistence (each target holds its last observed value). A
        positive value makes the stand-in *seasonal-naive with level adjustment*:
        the forecast follows the shape the series had one ``period`` earlier,
        shifted to start from the last observed value — the baseline every
        engineer already has for a series with a daily cycle. Needs
        ``period <= context_length``; where the earlier values are missing the
        forecast falls back to persistence.
    targets_input : bool
        Declare a ``targets`` input (the target channels' indices) and use it to
        pick the targets, as the released graphs do, instead of deriving them
        from ``roles`` inside the graph.

    Returns
    -------
    Path
        The written file.

    Raises
    ------
    ImportError
        If ``onnx`` is not installed.
    """
    try:
        import onnx
        from onnx import TensorProto, helper, numpy_helper
    except ImportError as err:  # pragma: no cover - depends on the install
        raise ImportError(
            "building a stand-in graph needs the onnx package: pip install onnx"
        ) from err

    spec = spec or default_spec()
    L, H, patch = spec.context_length, spec.horizon, spec.patch
    P, P_ctx, W = spec.n_patches, L // patch, 2 * patch
    if period < 0 or period > L:
        raise ValueError(f"period must lie in [0, context_length={L}]; got {period}")
    Q = len(spec.quantile_levels)
    growth = SIGMA * np.sqrt((np.arange(H, dtype=np.float32) + 1.0) / H)
    spread = (growth[:, None] * quantile_offsets(spec.quantile_levels)[None, :]).astype(
        np.float32
    )

    i64 = lambda *v: np.asarray(v, dtype=np.int64)  # noqa: E731
    inits = [
        numpy_helper.from_array(i64(0), "zero_i64"),
        numpy_helper.from_array(i64(0), "s0"),
        numpy_helper.from_array(i64(P_ctx), "s_pctx"),
        numpy_helper.from_array(i64(patch), "s_patch"),
        numpy_helper.from_array(i64(W), "s_w"),
        numpy_helper.from_array(i64(2), "ax2"),
        numpy_helper.from_array(i64(3), "ax3"),
        numpy_helper.from_array(i64(0), "axes_0"),
        numpy_helper.from_array(i64(1), "axes_1"),
        numpy_helper.from_array(i64(1, 3), "axes_13"),
        numpy_helper.from_array(i64(2, 3), "axes_23"),
        numpy_helper.from_array(i64(0, 0, -1), "flat_shape"),
        numpy_helper.from_array(np.asarray(1.0, np.float32), "one_f"),
        numpy_helper.from_array(np.asarray(L + 1.0, np.float32), "l_plus_one"),
        numpy_helper.from_array(spread.reshape(1, 1, H, Q), "spread"),
        numpy_helper.from_array(
            np.asarray(SIGMA / math.sqrt(H), np.float32), "step_sigma"
        ),
        numpy_helper.from_array(np.zeros((1, 1, H), np.float32), "zeros_h"),
    ]
    if period:
        inits += [
            numpy_helper.from_array(
                np.asarray([L - period + (h % period) for h in range(H)], np.int64),
                "season_idx",
            ),
            numpy_helper.from_array(i64(L - period), "season_anchor_idx"),
        ]
    inputs = [
        helper.make_tensor_value_info("tokens", TensorProto.FLOAT, ["n", "C", P, W]),
        helper.make_tensor_value_info("roles", TensorProto.INT64, ["C"]),
        helper.make_tensor_value_info("floor", TensorProto.FLOAT, ["n", "T"]),
        helper.make_tensor_value_info("ceiling", TensorProto.FLOAT, ["n", "T"]),
    ]
    outputs = [
        helper.make_tensor_value_info("quantiles", TensorProto.FLOAT, ["n", "T", H, Q])
    ]
    nodes = [
        # context tokens -> scaled values and observed flags, (n, C, L)
        helper.make_node("Slice", ["tokens", "s0", "s_pctx", "ax2"], ["ctx"]),
        helper.make_node("Slice", ["ctx", "s0", "s_patch", "ax3"], ["vals4"]),
        helper.make_node("Slice", ["ctx", "s_patch", "s_w", "ax3"], ["flags4"]),
        helper.make_node("Reshape", ["vals4", "flat_shape"], ["vals"]),
        helper.make_node("Reshape", ["flags4", "flat_shape"], ["flags"]),
        # the last observed step of each channel (0 when nothing was observed)
        helper.make_node("Range", ["one_f", "l_plus_one", "one_f"], ["pos"]),
        helper.make_node("Mul", ["flags", "pos"], ["score"]),
        helper.make_node("ArgMax", ["score"], ["last_idx"], axis=2, keepdims=1),
        helper.make_node("GatherElements", ["vals", "last_idx"], ["last"], axis=2),
    ]
    if period:
        # the shape of the series one period ago, shifted to start at the last value
        nodes += [
            helper.make_node("Gather", ["vals", "season_idx"], ["season_vals"], axis=2),
            helper.make_node(
                "Gather", ["flags", "season_idx"], ["season_flags"], axis=2
            ),
            helper.make_node(
                "Gather", ["vals", "season_anchor_idx"], ["season_anchor"], axis=2
            ),
            helper.make_node(
                "Gather", ["flags", "season_anchor_idx"], ["season_anchor_flag"], axis=2
            ),
            helper.make_node("Sub", ["season_vals", "season_anchor"], ["season_delta"]),
            helper.make_node("Mul", ["season_delta", "season_flags"], ["delta_seen"]),
            helper.make_node("Mul", ["delta_seen", "season_anchor_flag"], ["delta"]),
            helper.make_node("Add", ["last", "delta"], ["level"]),
        ]
    else:
        nodes += [helper.make_node("Add", ["last", "zeros_h"], ["level"])]
    nodes += [
        helper.make_node("Unsqueeze", ["level", "ax3"], ["level4"]),
        # keep the target channels only
    ]
    if targets_input:
        inputs.append(
            helper.make_tensor_value_info("targets", TensorProto.INT64, ["T"])
        )
        nodes += [helper.make_node("Identity", ["targets"], ["target_idx"])]
        # `roles` still has to be consumed: it drives the masks in the real model
        nodes += [
            helper.make_node("Equal", ["roles", "zero_i64"], ["is_target"]),
            helper.make_node(
                "Cast", ["is_target"], ["is_target_i"], to=TensorProto.INT64
            ),
            helper.make_node(
                "ReduceSum", ["is_target_i", "axes_0"], ["n_targets"], keepdims=0
            ),
            helper.make_node("Mul", ["n_targets", "zero_i64"], ["zero_t"]),
            helper.make_node("Add", ["target_idx", "zero_t"], ["target_idx_used"]),
        ]
    else:
        nodes += [
            helper.make_node("Equal", ["roles", "zero_i64"], ["is_target"]),
            helper.make_node("NonZero", ["is_target"], ["target_idx2"]),
            helper.make_node("Squeeze", ["target_idx2", "axes_0"], ["target_idx_used"]),
        ]
    nodes += [
        helper.make_node("Gather", ["level4", "target_idx_used"], ["anchor"], axis=1),
        # quantiles: the level plus a spread that grows with the lead time
        helper.make_node("Add", ["anchor", "spread"], ["q_raw"]),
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
            # random walks around the level, every one admissible
            helper.make_node("Squeeze", ["anchor", "ax3"], ["anchor3"]),
            helper.make_node("Unsqueeze", ["anchor3", "axes_1"], ["anchor_p"]),
            helper.make_node("CumSum", ["eps", "ax3"], ["walk"]),
            helper.make_node("Mul", ["walk", "step_sigma"], ["walk_scaled"]),
            helper.make_node("Add", ["anchor_p", "walk_scaled"], ["paths_raw"]),
            helper.make_node("Unsqueeze", ["floor", "axes_13"], ["floor_p"]),
            helper.make_node("Unsqueeze", ["ceiling", "axes_13"], ["ceiling_p"]),
            helper.make_node("Max", ["paths_raw", "floor_p"], ["paths_lo"]),
            helper.make_node("Min", ["paths_lo", "ceiling_p"], ["paths"]),
        ]

    graph = helper.make_graph(
        nodes, "bantham_stand_in", inputs, outputs, initializer=inits
    )
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 18)],
        producer_name="bantham.synthetic",
    )
    model.ir_version = 8
    for key, value in spec.to_metadata().items():
        entry = model.metadata_props.add()
        entry.key, entry.value = key, value
    onnx.checker.check_model(model)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(path))
    return path
