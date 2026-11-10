import csv

import numpy as np
import pytest

from bantham.cli import main
from bantham.hub import resolve


def test_resolve_local_paths(graph_path, tmp_path):
    assert resolve(graph_path) == graph_path
    assert resolve(graph_path.parent) == graph_path
    with pytest.raises(FileNotFoundError):
        resolve(tmp_path)  # a directory with no bantham.onnx
    with pytest.raises(FileNotFoundError):
        resolve(tmp_path / "nope.onnx")
    with pytest.raises(FileNotFoundError):
        resolve("./relative/that/does/not/exist")


def test_resolve_needs_hub_client_for_repo_ids(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def no_hub(name, *args, **kwargs):
        if name.startswith("huggingface_hub"):
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_hub)
    with pytest.raises(ImportError, match=r"bantham\[hub\]"):
        resolve("digiLab-ai/bantham")


def test_cli_info(graph_path, capsys):
    assert main(["info", str(graph_path)]) == 0
    out = capsys.readouterr().out
    assert "bantham-test" in out and "tokens" in out and "quantiles" in out


def test_cli_forecast_round_trip(graph_path, spec, tmp_path, rng):
    L = spec.context_length
    src = tmp_path / "pump.csv"
    flow = rng.normal(size=L) * 2 + 40
    setpoint = np.linspace(0, 1, L)
    with open(src, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["flow", "setpoint"])
        for a, b in zip(flow, setpoint, strict=True):
            writer.writerow([f"{a:.5f}", f"{b:.5f}"])
    # blank out one reading: a gap, not a zero
    lines = src.read_text().splitlines()
    cells = lines[1 + 5].split(",")  # line 0 is the header
    cells[0] = ""
    lines[1 + 5] = ",".join(cells)
    src.write_text("\n".join(lines) + "\n")

    out = tmp_path / "forecast.csv"
    rc = main(
        [
            "forecast",
            str(src),
            "--model",
            str(graph_path),
            "--targets",
            "flow",
            "--future",
            "setpoint",
            "--lower",
            "flow=0",
            "--horizon",
            "4",
            "--out",
            str(out),
        ]
    )
    assert rc == 0
    with open(out, newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 4 * len(spec.quantile_levels)
    assert {r["channel"] for r in rows} == {"flow"}
    medians = [float(r["value"]) for r in rows if r["level"] == "0.5"]
    # the stand-in holds the last observed value (written with 5 decimals)
    assert medians[0] == pytest.approx(round(float(flow[-1]), 5), rel=1e-4)


def test_cli_rejects_unknown_columns(graph_path, tmp_path):
    src = tmp_path / "x.csv"
    src.write_text("a,b\n1,2\n3,4\n")
    assert (
        main(["forecast", str(src), "--model", str(graph_path), "--targets", "zz"]) == 2
    )
    assert main([]) == 1


def test_cli_scaling_option(graph_path, spec, tmp_path, rng, capsys):
    L = spec.context_length
    src = tmp_path / "cell.csv"
    capacity = 1.1 - 1e-3 * np.arange(L) / L + rng.normal(size=L) * 1e-4
    src.write_text("capacity\n" + "\n".join(f"{v:.7f}" for v in capacity) + "\n")
    widths = {}
    for scaling in ("relative", "absolute"):
        out = tmp_path / f"{scaling}.csv"
        args = ["forecast", str(src), "--model", str(graph_path), "--horizon", "4"]
        assert main([*args, "--scaling", scaling, "--out", str(out)]) == 0
        with open(out, newline="") as fh:
            rows = [r for r in csv.DictReader(fh) if r["step"] == "4"]
        by_level = {r["level"]: float(r["value"]) for r in rows}
        widths[scaling] = by_level["0.95"] - by_level["0.05"]
    # a series varying by ~1e-4 of its units: the training map's band is in units
    # of the reference scale, thousands of times wider than the unit-free one
    assert widths["absolute"] > 100 * widths["relative"]
    with pytest.raises(SystemExit):
        main(["forecast", str(src), "--model", str(graph_path), "--scaling", "log"])
    assert "invalid choice" in capsys.readouterr().err
