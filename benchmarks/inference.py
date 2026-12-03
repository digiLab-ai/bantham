"""Measure warm inference latency and Python/NumPy allocation peaks.

Run with an installed Bantham, e.g. ``poetry run python benchmarks/inference.py``.
The default graph is a stand-in: it measures the serving pipeline, not trained
model performance. Pass ``--model /path/to/bantham.onnx`` for the real export.
"""

from __future__ import annotations

import argparse
import cProfile
import json
import platform
import statistics
import tempfile
import time
import tracemalloc
from functools import partial
from pathlib import Path

import numpy as np
import onnxruntime as ort

from bantham import Forecaster
from bantham.synthetic import default_spec, persistence_graph


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--repeat", type=int, default=15)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--profile", type=Path)
    args = parser.parse_args()
    if args.repeat < 1 or args.warmup < 0:
        parser.error("repeat must be positive and warmup non-negative")

    with tempfile.TemporaryDirectory() as folder:
        path = args.model or persistence_graph(
            Path(folder) / "bantham.onnx",
            default_spec(context_length=512, horizon=64, patch=16, num_paths=128),
        )
        model = Forecaster.from_pretrained(path, threads=args.threads)
        L, H = model.max_context, model.native_horizon
        cases = [
            ("native_single", 1, L, H, 128),
            ("native_batch", 32, L, H, 128),
            ("short_horizon", 32, L, min(4, H), 128),
            ("quantiles_only", 32, L, H, 0),
            ("rollout", 4, L, 4 * H, 128),
            ("rollout_long_history", 4, 16 * L, 4 * H, 128),
        ]
        report = {
            "platform": platform.platform(),
            "numpy": np.__version__,
            "onnxruntime": ort.__version__,
            "graph": str(args.model) if args.model else "synthetic persistence",
            "threads": args.threads,
            "repeat": args.repeat,
            "warmup": args.warmup,
            "cases": [],
        }
        profiler = cProfile.Profile() if args.profile else None
        for name, B, T, horizon, S in cases:
            if horizon > H and not model.has_paths:
                continue
            rng = np.random.default_rng(7)
            y = rng.normal(size=(B, 2, T))
            pc = rng.normal(size=(B, 1, T))
            kc = rng.normal(size=(B, 1, T + horizon))

            forecast = partial(
                model.forecast,
                y,
                horizon,
                past_covariates=pc,
                known_covariates=kc,
                num_paths=S,
                seed=19,
            )

            for _ in range(args.warmup):
                forecast()
            elapsed = []
            for _ in range(args.repeat):
                start = time.perf_counter()
                forecast()
                elapsed.append(1000 * (time.perf_counter() - start))
            # Separate from latency: tracing allocations adds substantial overhead.
            tracemalloc.start()
            forecast()
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            if profiler:
                profiler.runcall(forecast)
            report["cases"].append(
                {
                    "name": name,
                    "batch": B,
                    "history": T,
                    "horizon": horizon,
                    "paths": S,
                    "median_ms": statistics.median(elapsed),
                    "p95_ms": float(np.percentile(elapsed, 95)),
                    "peak_mib": peak / 1024**2,
                }
            )
        if profiler:
            profiler.dump_stats(str(args.profile))
        result = json.dumps(report, indent=2)
        print(result)
        if args.output:
            args.output.write_text(result + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
