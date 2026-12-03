"""Find the weights: a local file, a directory, or a Hugging Face Hub repo.

Released Bantham models live on the Hub under the ``digiLab-ai`` organisation,
one repo per member of the set:

==========================  ==========  ===========================================
repo                        parameters  graphs
==========================  ==========  ===========================================
``digiLab-ai/bantham-1.2M``   1.2M      ``bantham-1.2M-guided.onnx``, ``bantham-1.2M.onnx``
``digiLab-ai/bantham-4.7M``   4.7M      ``bantham-4.7M-guided.onnx``, ``bantham-4.7M.onnx``
==========================  ==========  ===========================================

Each repo holds two graphs with the same inputs. ``<name>-guided.onnx`` carries
the member's pre-trained guide inside the graph and is what loads by default;
``<name>.onnx`` is the backbone alone, and is also what a guided forecast rolls
out with past the native horizon, so the two are fetched together. Beside each
graph sits ``<graph stem>.config.json`` with the same spec, for readers without
ONNX tooling.

The Hub client is an optional dependency (``pip install "bantham[hub]"``):
without it only local paths resolve.
"""

from __future__ import annotations

from pathlib import Path

__all__ = [
    "DEFAULT_FILENAME",
    "DEFAULT_REPO",
    "GUIDED_SUFFIX",
    "RELEASES",
    "graph_filename",
    "resolve",
]

RELEASES: dict[str, str] = {
    "1.2M": "digiLab-ai/bantham-1.2M",
    "4.7M": "digiLab-ai/bantham-4.7M",
}
"""The released set: member → Hub repo."""

DEFAULT_REPO = RELEASES["1.2M"]
"""Hub repo the default weights are fetched from."""

GUIDED_SUFFIX = "-guided"
"""What a guided graph's file stem ends with; its backbone has the stem without it."""

DEFAULT_FILENAME = "bantham.onnx"
"""A single-graph folder's conventional file name (still resolved; see `resolve`)."""


def graph_filename(repo_id: str, *, guided: bool = True) -> str:
    """Name of a member's graph inside its Hub repo.

    Parameters
    ----------
    repo_id : str
        A Hub repo id such as ``"digiLab-ai/bantham-1.2M"``.
    guided : bool
        The guided graph (default) or the backbone alone.

    Returns
    -------
    str
        ``"bantham-1.2M-guided.onnx"`` or ``"bantham-1.2M.onnx"`` for that repo.
    """
    name = repo_id.rsplit("/", 1)[-1]
    return f"{name}{GUIDED_SUFFIX if guided else ''}.onnx"


def resolve(
    source: str | Path = DEFAULT_REPO,
    *,
    guided: bool | None = None,
    filename: str | None = None,
    revision: str | None = None,
    cache_dir: str | Path | None = None,
) -> Path:
    """Turn a model reference into the path of an ``.onnx`` file on disk.

    Parameters
    ----------
    source : str or Path
        A path to an ``.onnx`` file; a directory holding one model's graphs; or
        a Hugging Face Hub repo id such as ``"digiLab-ai/bantham-1.2M"``.
    guided : bool, optional
        Which of a model's two graphs to take from a directory or repo: the
        guided one (``True``), the backbone alone (``False``), or, left unset,
        the guided one when there is one and the backbone otherwise. Ignored for
        a path to a file.
    filename : str, optional
        An exact graph name inside the directory or repo, overriding ``guided``.
    revision : str, optional
        A Hub revision (branch, tag or commit) to pin.
    cache_dir : str or Path, optional
        Where the Hub client caches downloads.

    Returns
    -------
    Path
        The graph on disk. From the Hub, a guided graph's backbone companion and
        each graph's ``config.json`` are downloaded beside it.

    Raises
    ------
    FileNotFoundError
        If a local path does not exist, or a directory or repo holds no graph
        of the kind asked for, or more than one.
    ImportError
        If a Hub repo id is given but ``huggingface_hub`` is not installed.
    """
    candidate = Path(source)
    if candidate.is_file():
        return candidate
    if candidate.is_dir():
        return _from_directory(candidate, guided=guided, filename=filename)
    text = str(source)
    is_repo_id = (
        text.count("/") == 1
        and not text.endswith(".onnx")
        and not text.startswith((".", "/", "~"))
    )
    if not is_repo_id:
        raise FileNotFoundError(text)
    return _from_hub(
        text, guided=guided, filename=filename, revision=revision, cache_dir=cache_dir
    )


def _is_guided(path: Path) -> bool:
    return path.stem.endswith(GUIDED_SUFFIX)


def _from_directory(folder: Path, *, guided: bool | None, filename: str | None) -> Path:
    if filename is not None:
        graph = folder / filename
        if not graph.is_file():
            raise FileNotFoundError(f"{folder} holds no {filename}")
        return graph
    graphs = sorted(folder.glob("*.onnx"))
    with_guide = [g for g in graphs if _is_guided(g)]
    backbones = [g for g in graphs if not _is_guided(g)]
    if guided is None:
        wanted, kind = (with_guide, "guided") if with_guide else (backbones, "")
    elif guided:
        wanted, kind = with_guide, "guided"
    else:
        wanted, kind = backbones, "unguided"
    what = f"{kind} .onnx graph".strip()
    if not wanted:
        raise FileNotFoundError(f"{folder} holds no {what}")
    if len(wanted) > 1:
        names = ", ".join(g.name for g in wanted)
        raise FileNotFoundError(
            f"{folder} holds more than one {what} ({names}); pass the file itself"
        )
    return wanted[0]


def _from_hub(
    repo_id: str,
    *,
    guided: bool | None,
    filename: str | None,
    revision: str | None,
    cache_dir: str | Path | None,
) -> Path:
    try:
        from huggingface_hub import hf_hub_download
        from huggingface_hub.utils import EntryNotFoundError
    except ImportError as err:  # pragma: no cover - depends on the install
        raise ImportError(
            f"{repo_id!r} looks like a Hugging Face Hub repo id, and fetching from the "
            'Hub needs the optional dependency: pip install "bantham[hub]"'
        ) from err

    def fetch(name: str) -> Path | None:
        try:
            return Path(
                hf_hub_download(
                    repo_id,
                    name,
                    revision=revision,
                    cache_dir=str(cache_dir) if cache_dir else None,
                )
            )
        except EntryNotFoundError:
            return None

    def with_config(name: str) -> Path | None:
        graph = fetch(name)
        if graph is not None:
            fetch(f"{Path(name).stem}.config.json")
        return graph

    backbone_name = graph_filename(repo_id, guided=False)
    guided_name = graph_filename(repo_id, guided=True)
    if filename is not None:
        names = [filename]
    elif guided is None:
        names = [guided_name, backbone_name]
    else:
        names = [guided_name if guided else backbone_name]
    for name in names:
        graph = with_config(name)
        if graph is None:
            continue
        if _is_guided(graph):
            # the graph a guided forecast rolls out with past the native horizon
            with_config(f"{graph.stem.removesuffix(GUIDED_SUFFIX)}.onnx")
        return graph
    raise FileNotFoundError(f"{repo_id} holds no {' or '.join(names)}")
