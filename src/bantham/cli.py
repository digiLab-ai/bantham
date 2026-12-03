"""``bantham`` on the command line.

Two commands: ``bantham info`` prints what a graph declares, ``bantham forecast``
reads a CSV of channels, forecasts the targets and writes the quantiles out in long
form (``channel, step, level, value``). Both run on the standard library plus
numpy; no pandas needed.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from .forecaster import Forecaster
from .hub import DEFAULT_REPO
from .runtime import OnnxRuntime
from .spec import SCALINGS, Role

__all__ = ["main"]


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point.

    Parameters
    ----------
    argv : sequence of str, optional
        Arguments; ``sys.argv[1:]`` when omitted.

    Returns
    -------
    int
        Exit status.
    """
    parser = _parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 1
    return int(args.func(args))


_UNGUIDED_HELP = (
    "from a repo or folder, take the backbone graph alone, not the guided one"
)


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="bantham",
        description="Bantham: zero-shot probabilistic forecasts for engineering series.",
    )
    sub = p.add_subparsers(dest="command")

    info = sub.add_parser("info", help="print what a graph declares")
    info.add_argument(
        "model", nargs="?", default=DEFAULT_REPO, help="path or Hub repo id"
    )
    info.add_argument("--unguided", action="store_true", help=_UNGUIDED_HELP)
    info.set_defaults(func=_info)

    fc = sub.add_parser("forecast", help="forecast the target columns of a CSV")
    fc.add_argument("csv", type=Path, help="rows in time order, one column per channel")
    fc.add_argument("--model", default=DEFAULT_REPO, help="path or Hub repo id")
    fc.add_argument("--unguided", action="store_true", help=_UNGUIDED_HELP)
    fc.add_argument("--targets", help="comma-separated target columns (default: all)")
    fc.add_argument("--future", default="", help="comma-separated known-future columns")
    fc.add_argument("--past", default="", help="comma-separated past-only columns")
    fc.add_argument("--lower", action="append", default=[], metavar="COL=VALUE")
    fc.add_argument("--upper", action="append", default=[], metavar="COL=VALUE")
    fc.add_argument("--horizon", type=int, default=None, help="steps to return")
    fc.add_argument("--paths", type=int, default=None, help="sample paths per window")
    fc.add_argument("--seed", type=int, default=None)
    fc.add_argument(
        "--scaling",
        choices=SCALINGS,
        default=None,
        help="per-window scaling (default: the graph's own, normally relative)",
    )
    fc.add_argument(
        "--out", type=Path, default=None, help="output CSV (default: stdout)"
    )
    fc.set_defaults(func=_forecast)
    return p


def _info(args: argparse.Namespace) -> int:
    from .hub import resolve

    runtime = OnnxRuntime(resolve(args.model, guided=False if args.unguided else None))
    spec = runtime.spec
    print(f"{spec.name}  ({runtime.path})")
    print(json.dumps(spec.to_dict(), indent=2, default=str))
    print("inputs:")
    for info in runtime.inputs.values():
        print(f"  {info.name:10s} {np.dtype(info.dtype).name:8s} {list(info.shape)}")
    print("outputs:")
    for info in runtime.outputs.values():
        print(f"  {info.name:10s} {np.dtype(info.dtype).name:8s} {list(info.shape)}")
    print(f"providers: {', '.join(runtime.providers)}")
    return 0


def _forecast(args: argparse.Namespace) -> int:
    header, values = _read_csv(args.csv)
    future = [c for c in args.future.split(",") if c]
    past = [c for c in args.past.split(",") if c]
    targets = (
        [c for c in args.targets.split(",") if c]
        if args.targets
        else [c for c in header if c not in future and c not in past]
    )
    for name, cols in (("targets", targets), ("future", future), ("past", past)):
        unknown = [c for c in cols if c not in header]
        if unknown:
            print(f"{name}: unknown column(s) {unknown}", file=sys.stderr)
            return 2
    columns = targets + future + past
    roles: list[Role] = (
        ["target"] * len(targets) + ["future"] * len(future) + ["past"] * len(past)
    )
    index = [header.index(c) for c in columns]
    X = values[:, index]
    lower = _bounds(args.lower, columns)
    upper = _bounds(args.upper, columns)

    model = Forecaster.from_pretrained(
        args.model, guided=False if args.unguided else None, scaling=args.scaling
    )
    fc = model.forecast_window(
        X,
        roles,
        lower=lower,
        upper=upper,
        horizon=args.horizon,
        num_paths=args.paths,
        seed=args.seed,
    )

    rows = []
    for ti, name in enumerate(targets):
        for h in range(fc.horizon):
            for li, level in enumerate(fc.levels):
                rows.append(
                    (name, h + 1, f"{level:g}", f"{fc.quantiles[0, ti, h, li]:.6g}")
                )
    out = open(args.out, "w", newline="", encoding="utf-8") if args.out else sys.stdout
    try:
        writer = csv.writer(out)
        writer.writerow(["channel", "step", "level", "value"])
        writer.writerows(rows)
    finally:
        if args.out:
            out.close()
    return 0


def _read_csv(path: Path) -> tuple[list[str], np.ndarray]:
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.reader(fh)
        header = next(reader)
        rows = []
        for row in reader:
            rows.append([float(x) if x.strip() else np.nan for x in row])
    if not rows:
        raise ValueError(f"{path} has no data rows")
    return [h.strip() for h in header], np.asarray(rows, dtype=np.float64)


def _bounds(items: list[str], columns: list[str]) -> list[float | None] | None:
    if not items:
        return None
    out: list[float | None] = [None] * len(columns)
    for item in items:
        col, _, val = item.partition("=")
        if col not in columns:
            raise SystemExit(f"bound on unknown column {col!r}")
        out[columns.index(col)] = float(val)
    return out


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
