"""A thin, inspectable wrapper around an ONNX Runtime session.

It reads the model's spec out of the graph's metadata (or a ``config.json``
beside it), exposes the declared inputs and outputs with their dtypes and
symbolic shapes, casts feeds to the declared dtypes, and drops any feed the graph
does not declare. Nothing in here knows about time series.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .spec import ModelSpec

__all__ = ["OnnxRuntime", "TensorInfo"]

_DTYPES: dict[str, type] = {
    "tensor(float)": np.float32,
    "tensor(float16)": np.float16,
    "tensor(double)": np.float64,
    "tensor(int64)": np.int64,
    "tensor(int32)": np.int32,
    "tensor(bool)": np.bool_,
}


@dataclass(frozen=True)
class TensorInfo:
    """One declared graph input or output.

    Attributes
    ----------
    name : str
        The tensor's name in the graph.
    dtype : type
        The numpy dtype the graph declares.
    shape : tuple of int or str or None
        Declared shape; a string is a symbolic (free) dimension.
    """

    name: str
    dtype: type
    shape: tuple[int | str | None, ...]


class OnnxRuntime:
    """A loaded Bantham graph.

    Parameters
    ----------
    path : str or Path
        The ``.onnx`` file.
    providers : sequence of str, optional
        ONNX Runtime execution providers, in order of preference. Defaults to
        CPU, which is where a 1M-parameter model belongs.
    threads : int, optional
        Intra-op threads. Defaults to the runtime's choice.
    spec : ModelSpec, optional
        Overrides the spec read from the graph's metadata.

    Raises
    ------
    FileNotFoundError
        If ``path`` does not exist.
    ValueError
        If the graph carries no usable spec and none is given.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        providers: Sequence[str] | None = None,
        threads: int | None = None,
        spec: ModelSpec | None = None,
    ) -> None:
        import onnxruntime as ort

        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(self.path)
        options = ort.SessionOptions()
        if threads is not None:
            options.intra_op_num_threads = int(threads)
        options.log_severity_level = 3
        # ONNX Runtime plans buffer reuse across the whole graph when a session is
        # created, and that planning grows faster than the node count: on the
        # released graphs (10k to 21k nodes) it is nearly all of the load time.
        # Forecasts are identical without it.
        options.enable_mem_reuse = False
        self._session = ort.InferenceSession(
            str(self.path),
            sess_options=options,
            providers=list(providers) if providers else ["CPUExecutionProvider"],
        )
        self.inputs: dict[str, TensorInfo] = {
            i.name: TensorInfo(i.name, _DTYPES.get(i.type, np.float32), tuple(i.shape))
            for i in self._session.get_inputs()
        }
        self.outputs: dict[str, TensorInfo] = {
            o.name: TensorInfo(o.name, _DTYPES.get(o.type, np.float32), tuple(o.shape))
            for o in self._session.get_outputs()
        }
        self.metadata: dict[str, str] = dict(
            self._session.get_modelmeta().custom_metadata_map
        )
        self.spec = spec if spec is not None else self._read_spec()

    def _read_spec(self) -> ModelSpec:
        try:
            return ModelSpec.from_metadata(self.metadata)
        except KeyError as missing:
            for name in (f"{self.path.stem}.config.json", "config.json"):
                sidecar = self.path.with_name(name)
                if sidecar.is_file():
                    return ModelSpec.from_json(sidecar)
            raise ValueError(
                f"{self.path.name} carries no Bantham spec in its metadata "
                f"({missing}) and neither {self.path.stem}.config.json nor "
                "config.json sits beside it"
            ) from None

    # -- introspection ---------------------------------------------------------

    @property
    def input_names(self) -> list[str]:
        """Names of the graph's inputs."""
        return list(self.inputs)

    @property
    def output_names(self) -> list[str]:
        """Names of the graph's outputs."""
        return list(self.outputs)

    def has_input(self, name: str) -> bool:
        """Whether the graph declares an input called ``name``.

        Parameters
        ----------
        name : str
            An input name.

        Returns
        -------
        bool
            True if the graph takes it.
        """
        return name in self.inputs

    def has_output(self, name: str) -> bool:
        """Whether the graph declares an output called ``name``.

        Parameters
        ----------
        name : str
            An output name.

        Returns
        -------
        bool
            True if the graph emits it.
        """
        return name in self.outputs

    @property
    def providers(self) -> list[str]:
        """Execution providers the session is using."""
        return list(self._session.get_providers())

    # -- execution ---------------------------------------------------------------

    def run(
        self,
        feeds: Mapping[str, np.ndarray],
        outputs: Sequence[str] | None = None,
    ) -> dict[str, np.ndarray]:
        """Run the graph.

        Parameters
        ----------
        feeds : mapping of str to ndarray
            Inputs by name. Feeds the graph does not declare are dropped; each
            kept feed is cast to the declared dtype.
        outputs : sequence of str, optional
            Which outputs to fetch. Defaults to all of them.

        Returns
        -------
        dict of str to ndarray
            Outputs by name.

        Raises
        ------
        KeyError
            If a declared input is not fed.
        """
        kept = {}
        for name, info in self.inputs.items():
            if name not in feeds:
                raise KeyError(f"graph input {name!r} was not fed")
            kept[name] = np.ascontiguousarray(feeds[name], dtype=info.dtype)
        names = list(outputs) if outputs is not None else self.output_names
        values = self._session.run(names, kept)
        return dict(zip(names, values, strict=True))

    def __repr__(self) -> str:
        ins = ", ".join(f"{i.name}{list(i.shape)}" for i in self.inputs.values())
        outs = ", ".join(f"{o.name}{list(o.shape)}" for o in self.outputs.values())
        return f"OnnxRuntime({self.path.name}: [{ins}] -> [{outs}])"
