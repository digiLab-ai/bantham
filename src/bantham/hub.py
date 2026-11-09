"""Find the weights: a local file, a directory, or a Hugging Face Hub repo.

Released Bantham graphs live on the Hub under the ``digiLab-ai`` organisation;
each repo holds a ``bantham.onnx`` and, for readers without ONNX tooling, a
``config.json`` with the same spec. The Hub client is an optional dependency
(``pip install "bantham[hub]"``): without it only local paths resolve.
"""

from __future__ import annotations

from pathlib import Path

__all__ = ["DEFAULT_FILENAME", "DEFAULT_REPO", "resolve"]

DEFAULT_REPO = "digiLab-ai/bantham"
"""Hub repo the default weights are fetched from."""

DEFAULT_FILENAME = "bantham.onnx"
"""Name of the graph inside a repo or directory."""


def resolve(
    source: str | Path = DEFAULT_REPO,
    *,
    filename: str = DEFAULT_FILENAME,
    revision: str | None = None,
    cache_dir: str | Path | None = None,
) -> Path:
    """Turn a model reference into the path of an ``.onnx`` file on disk.

    Parameters
    ----------
    source : str or Path
        A path to an ``.onnx`` file; a directory holding ``filename``; or a
        Hugging Face Hub repo id such as ``"digiLab-ai/bantham"``.
    filename : str
        The graph's name inside a directory or repo.
    revision : str, optional
        A Hub revision (branch, tag or commit) to pin.
    cache_dir : str or Path, optional
        Where the Hub client caches downloads.

    Returns
    -------
    Path
        The graph on disk. If the repo also carries a ``config.json`` it is
        downloaded beside the graph.

    Raises
    ------
    FileNotFoundError
        If a local path does not exist.
    ImportError
        If a Hub repo id is given but ``huggingface_hub`` is not installed.
    """
    candidate = Path(source)
    if candidate.is_file():
        return candidate
    if candidate.is_dir():
        graph = candidate / filename
        if not graph.is_file():
            raise FileNotFoundError(f"{candidate} holds no {filename}")
        return graph
    text = str(source)
    is_repo_id = (
        text.count("/") == 1
        and not text.endswith(".onnx")
        and not text.startswith((".", "/", "~"))
    )
    if not is_repo_id:
        raise FileNotFoundError(text)
    return _from_hub(text, filename=filename, revision=revision, cache_dir=cache_dir)


def _from_hub(
    repo_id: str, *, filename: str, revision: str | None, cache_dir: str | Path | None
) -> Path:
    try:
        from huggingface_hub import hf_hub_download
        from huggingface_hub.utils import EntryNotFoundError
    except ImportError as err:  # pragma: no cover - depends on the install
        raise ImportError(
            f"{repo_id!r} looks like a Hugging Face Hub repo id, and fetching from the "
            'Hub needs the optional dependency: pip install "bantham[hub]"'
        ) from err
    graph = hf_hub_download(
        repo_id,
        filename,
        revision=revision,
        cache_dir=str(cache_dir) if cache_dir else None,
    )
    try:
        hf_hub_download(
            repo_id,
            "config.json",
            revision=revision,
            cache_dir=str(cache_dir) if cache_dir else None,
        )
    except EntryNotFoundError:
        pass
    return Path(graph)
