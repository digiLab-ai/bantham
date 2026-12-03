import csv

import numpy as np
import pytest

from bantham import Forecaster
from bantham.cli import main
from bantham.hub import DEFAULT_REPO, RELEASES, graph_filename, resolve
from bantham.synthetic import persistence_graph
from conftest import make_spec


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
        resolve("digiLab-ai/bantham-1.2M")


def _mark_guided(path):
    import onnx

    model = onnx.load(str(path))
    entry = model.metadata_props.add()
    entry.key, entry.value = "guided", "true"
    onnx.save(model, str(path))
    return path


@pytest.fixture
def member_folder(tmp_path):
    """One member's files laid out as in its Hub repo."""
    folder = tmp_path / "bantham-1.2M"
    folder.mkdir()
    spec = make_spec(name="bantham-1.2M")
    persistence_graph(folder / "bantham-1.2M.onnx", spec)
    _mark_guided(persistence_graph(folder / "bantham-1.2M-guided.onnx", spec))
    for stem in ("bantham-1.2M", "bantham-1.2M-guided"):
        (folder / f"{stem}.config.json").write_text("{}", encoding="utf-8")
    return folder


def test_release_names():
    assert DEFAULT_REPO == RELEASES["1.2M"] == "digiLab-ai/bantham-1.2M"
    assert RELEASES["4.7M"] == "digiLab-ai/bantham-4.7M"
    assert graph_filename("digiLab-ai/bantham-4.7M") == "bantham-4.7M-guided.onnx"
    assert (
        graph_filename("digiLab-ai/bantham-4.7M", guided=False) == "bantham-4.7M.onnx"
    )


def test_a_member_folder_resolves_to_the_guided_graph_by_default(member_folder):
    assert resolve(member_folder).name == "bantham-1.2M-guided.onnx"
    assert resolve(member_folder, guided=True).name == "bantham-1.2M-guided.onnx"
    assert resolve(member_folder, guided=False).name == "bantham-1.2M.onnx"
    assert (
        resolve(member_folder, filename="bantham-1.2M.onnx").name == "bantham-1.2M.onnx"
    )
    with pytest.raises(FileNotFoundError, match="holds no nope.onnx"):
        resolve(member_folder, filename="nope.onnx")


def test_a_folder_with_only_a_backbone_or_several_members(member_folder, tmp_path):
    alone = tmp_path / "alone"
    alone.mkdir()
    persistence_graph(alone / "anything.onnx", make_spec())
    assert resolve(alone).name == "anything.onnx"
    with pytest.raises(FileNotFoundError, match="no guided"):
        resolve(alone, guided=True)
    # two members in one folder: the folder alone does not say which
    persistence_graph(member_folder / "bantham-4.7M.onnx", make_spec())
    _mark_guided(
        persistence_graph(member_folder / "bantham-4.7M-guided.onnx", make_spec())
    )
    with pytest.raises(FileNotFoundError, match="more than one guided"):
        resolve(member_folder)
    with pytest.raises(FileNotFoundError, match="more than one unguided"):
        resolve(member_folder, guided=False)


def test_from_pretrained_on_a_member_folder(member_folder):
    model = Forecaster.from_pretrained(member_folder)
    assert model.guided and model.continuation is not None
    assert not model.continuation.guided
    backbone = Forecaster.from_pretrained(member_folder, guided=False)
    assert not backbone.guided and backbone.continuation is None
    with pytest.raises(ValueError, match="asks for the other kind"):
        Forecaster.from_pretrained(member_folder / "bantham-1.2M.onnx", guided=True)
    with pytest.raises(ValueError, match="asks for the other kind"):
        Forecaster.from_pretrained(
            member_folder / "bantham-1.2M-guided.onnx", guided=False
        )


@pytest.fixture
def fake_hub(member_folder, monkeypatch):
    """A stand-in for the Hub client that serves one repo from a folder."""
    import sys
    import types

    class EntryNotFoundError(Exception):
        pass

    asked: list[str] = []

    def hf_hub_download(repo_id, filename, revision=None, cache_dir=None):
        asked.append(filename)
        path = member_folder / filename
        if repo_id != "digiLab-ai/bantham-1.2M" or not path.is_file():
            raise EntryNotFoundError(filename)
        return str(path)

    hub = types.ModuleType("huggingface_hub")
    hub.hf_hub_download = hf_hub_download
    utils = types.ModuleType("huggingface_hub.utils")
    utils.EntryNotFoundError = EntryNotFoundError
    hub.utils = utils
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    monkeypatch.setitem(sys.modules, "huggingface_hub.utils", utils)
    return asked


def test_a_repo_id_fetches_the_guided_graph_and_its_companion(fake_hub):
    path = resolve("digiLab-ai/bantham-1.2M")
    assert path.name == "bantham-1.2M-guided.onnx"
    assert fake_hub == [
        "bantham-1.2M-guided.onnx",
        "bantham-1.2M-guided.config.json",
        "bantham-1.2M.onnx",
        "bantham-1.2M.config.json",
    ]
    model = Forecaster.from_pretrained("digiLab-ai/bantham-1.2M")
    assert model.guided and model.continuation is not None


def test_a_repo_id_unguided_fetches_the_backbone_only(fake_hub):
    path = resolve("digiLab-ai/bantham-1.2M", guided=False)
    assert path.name == "bantham-1.2M.onnx"
    assert fake_hub == ["bantham-1.2M.onnx", "bantham-1.2M.config.json"]
    assert not Forecaster.from_pretrained(
        "digiLab-ai/bantham-1.2M", guided=False
    ).guided


def test_a_repo_without_a_guided_graph_falls_back_to_its_backbone(
    fake_hub, member_folder
):
    (member_folder / "bantham-1.2M-guided.onnx").rename(member_folder / "hidden")
    assert resolve("digiLab-ai/bantham-1.2M").name == "bantham-1.2M.onnx"
    with pytest.raises(FileNotFoundError, match="bantham-1.2M-guided.onnx"):
        resolve("digiLab-ai/bantham-1.2M", guided=True)
    with pytest.raises(FileNotFoundError, match="holds no"):
        resolve("digiLab-ai/bantham-9M")


def test_cli_info_unguided(member_folder, capsys):
    assert main(["info", str(member_folder)]) == 0
    assert "bantham-1.2M-guided.onnx" in capsys.readouterr().out
    assert main(["info", str(member_folder), "--unguided"]) == 0
    out = capsys.readouterr().out
    assert "bantham-1.2M.onnx" in out and "guided.onnx" not in out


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
