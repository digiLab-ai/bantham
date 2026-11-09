"""From a window to a probabilistic forecast, in the series' own units.

:class:`Forecaster` owns a loaded graph and does the whole inference-time job:
scale the window the way the model expects, tokenise it, draw the path lane's
noise, run the graph, and map the outputs back. A :class:`Forecast` is what
comes out — quantiles always, sample paths when the graph has a path lane — with
the hard-constraint and maximum-entropy steps attached as methods so the usual
workflow reads top to bottom.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from . import constraints as _constraints
from .hub import DEFAULT_REPO, resolve
from .maxent import Constraint, TiltResult, tilt, weighted_quantiles
from .runtime import OnnxRuntime, TensorInfo
from .scaling import ScaledWindows, scale_windows
from .spec import (
    INPUT_CEILING,
    INPUT_EPS,
    INPUT_FLOOR,
    INPUT_NOISE,
    INPUT_ROLES,
    INPUT_TOKENS,
    OUTPUT_PATHS,
    OUTPUT_QUANTILES,
    OUTPUT_SCORES,
    ModelSpec,
    Role,
)
from .tokens import patchify
from .windows import Window

__all__ = ["Forecast", "Forecaster"]


@dataclass
class Forecast:
    """A probabilistic forecast for a batch of windows.

    Attributes
    ----------
    quantiles : ndarray of shape (n, n_targets, horizon, n_levels)
        The quantile lane, in the series' units.
    levels : tuple of float
        The quantile levels along the last axis.
    paths : ndarray of shape (n, n_paths, n_targets, horizon) or None
        Sample paths from the path lane, in the series' units.
    weights : ndarray of shape (n, n_paths) or None
        Path weights; uniform until a tilt is applied.
    scores : ndarray of shape (n, n_heads) or None
        The graph's score heads, if it has them.
    targets : ndarray of shape (n_targets,)
        Indices of the target channels in the window.
    lower, upper : ndarray of shape (n_targets,)
        The bounds the forecast was made under, in the series' units.
    last_observed : ndarray of shape (n, n_targets)
        Each target's last observed context value (NaN if the context had none),
        the anchor for a rate limit.
    """

    quantiles: np.ndarray
    levels: tuple[float, ...]
    paths: np.ndarray | None
    weights: np.ndarray | None
    scores: np.ndarray | None
    targets: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    last_observed: np.ndarray

    # -- reading ---------------------------------------------------------------------

    @property
    def n_windows(self) -> int:
        """Number of windows."""
        return int(self.quantiles.shape[0])

    @property
    def horizon(self) -> int:
        """Forecast steps."""
        return int(self.quantiles.shape[2])

    def quantile(self, level: float) -> np.ndarray:
        """One quantile level across the batch.

        Parameters
        ----------
        level : float
            A level in :attr:`levels`.

        Returns
        -------
        ndarray of shape (n, n_targets, horizon)
            That quantile, in the series' units.
        """
        for i, q in enumerate(self.levels):
            if abs(q - level) < 1e-9:
                return self.quantiles[..., i]
        raise KeyError(f"level {level} is not one of {self.levels}")

    @property
    def median(self) -> np.ndarray:
        """The 0.5 quantile, shape ``(n, n_targets, horizon)``."""
        return self.quantile(0.5)

    def interval(self, coverage: float) -> tuple[np.ndarray, np.ndarray]:
        """Return a central interval from the quantile lane.

        Parameters
        ----------
        coverage : float
            Nominal coverage, e.g. 0.9 for the 0.05–0.95 interval. Both levels
            must be in :attr:`levels`.

        Returns
        -------
        tuple of ndarray
            ``(lower, upper)``, each ``(n, n_targets, horizon)``.
        """
        alpha = (1.0 - coverage) / 2.0
        return self.quantile(alpha), self.quantile(1.0 - alpha)

    def path_quantiles(self, levels: Sequence[float] | None = None) -> np.ndarray:
        """Quantiles read off the (weighted) path cloud rather than the quantile lane.

        Parameters
        ----------
        levels : sequence of float, optional
            Levels to read; defaults to :attr:`levels`.

        Returns
        -------
        ndarray of shape (n, n_targets, horizon, n_levels)
            The cloud's quantiles, in the series' units.

        Raises
        ------
        ValueError
            If the forecast carries no paths.
        """
        if self.paths is None:
            raise ValueError("this forecast has no sample paths")
        return weighted_quantiles(self.paths, self.weights, levels or self.levels)

    # -- post-processing ---------------------------------------------------------------

    def constrain(
        self,
        lower: Sequence[float | None] | None = None,
        upper: Sequence[float | None] | None = None,
        *,
        max_change: Sequence[float | None] | None = None,
    ) -> Forecast:
        """Project the forecast onto hard constraints.

        Parameters
        ----------
        lower, upper : sequence of float or None, optional
            A floor and ceiling per target channel. Defaults to the bounds the
            forecast was made under, so ``constrain()`` with no arguments
            re-applies them (a no-op on an admissible forecast).
        max_change : sequence of float or None, optional
            A cap on the step-to-step change per target channel; applies to the
            sample paths, anchored at the last observed value.

        Returns
        -------
        Forecast
            A new forecast; this one is unchanged.
        """
        bounds = _constraints.Bounds(
            self.lower if lower is None else lower,
            self.upper if upper is None else upper,
            n_targets=len(self.targets),
        )
        lo, hi = bounds.arrays()
        quantiles = _constraints.project_quantiles(self.quantiles, lo, hi)
        paths = self.paths
        if paths is not None:
            if max_change is not None:
                cap = _constraints.RateLimit(max_change)
                paths = _constraints.rate_limit_paths(
                    paths, np.asarray(cap.max_change), start=self.last_observed
                )
            paths = _constraints.project_paths(paths, lo, hi)
        return replace(self, quantiles=quantiles, paths=paths, lower=lo, upper=hi)

    def tilt(
        self, constraints: Sequence[Constraint], **kwargs
    ) -> tuple[Forecast, TiltResult]:
        """Reweight the path cloud to satisfy moment constraints.

        See :func:`bantham.maxent.tilt`. The returned forecast carries the tilted
        weights; its quantile lane is left as the model produced it, so compare
        :meth:`path_quantiles` before and after.

        Parameters
        ----------
        constraints : sequence of Constraint
            The constraints to satisfy.
        **kwargs
            Passed to :func:`bantham.maxent.tilt`.

        Returns
        -------
        tuple of (Forecast, TiltResult)
            The reweighted forecast and the solve's diagnostics.

        Raises
        ------
        ValueError
            If the forecast carries no paths.
        """
        if self.paths is None:
            raise ValueError("a tilt needs sample paths; this graph has no path lane")
        result = tilt(self.paths, constraints, weights=self.weights, **kwargs)
        return replace(self, weights=result.weights), result

    def violation_rate(self) -> np.ndarray:
        """Fraction of forecast values outside the forecast's own bounds, per target.

        Returns
        -------
        ndarray of shape (n_targets,)
            Over the quantile lane (and the paths, when present).
        """
        rate = _constraints.violation_rate(
            self.quantiles, self.lower, self.upper, target_axis=1
        )
        if self.paths is not None:
            rate = 0.5 * (
                rate
                + _constraints.violation_rate(
                    self.paths, self.lower, self.upper, target_axis=2
                )
            )
        return rate


class Forecaster:
    """Bantham, loaded and ready.

    Parameters
    ----------
    runtime : OnnxRuntime
        A loaded graph.

    See Also
    --------
    Forecaster.from_pretrained : load from a path or a Hub repo id.
    """

    def __init__(self, runtime: OnnxRuntime) -> None:
        self.runtime = runtime
        self.spec: ModelSpec = runtime.spec
        for name in (INPUT_TOKENS,):
            if not runtime.has_input(name):
                raise ValueError(
                    f"the graph has no {name!r} input; is this a Bantham graph?"
                )
        if not runtime.has_output(OUTPUT_QUANTILES):
            raise ValueError(f"the graph has no {OUTPUT_QUANTILES!r} output")

    @classmethod
    def from_pretrained(
        cls,
        source: str | Path = DEFAULT_REPO,
        *,
        revision: str | None = None,
        providers: Sequence[str] | None = None,
        threads: int | None = None,
        cache_dir: str | Path | None = None,
    ) -> Forecaster:
        """Load a released graph from disk or the Hugging Face Hub.

        Parameters
        ----------
        source : str or Path
            A ``.onnx`` file, a directory holding ``bantham.onnx``, or a Hub repo
            id. Defaults to the current release.
        revision : str, optional
            A Hub revision to pin.
        providers : sequence of str, optional
            ONNX Runtime execution providers.
        threads : int, optional
            Intra-op threads.
        cache_dir : str or Path, optional
            Where Hub downloads are cached.

        Returns
        -------
        Forecaster
            Ready to forecast.
        """
        path = resolve(source, revision=revision, cache_dir=cache_dir)
        return cls(OnnxRuntime(path, providers=providers, threads=threads))

    @property
    def has_paths(self) -> bool:
        """Whether the graph has a path lane."""
        return self.runtime.has_output(OUTPUT_PATHS)

    def __repr__(self) -> str:
        s = self.spec
        return (
            f"Forecaster({s.name}: context {s.context_length}, horizon {s.horizon}, "
            f"patch {s.patch}, levels {list(s.quantile_levels)}, "
            f"paths={'yes' if self.has_paths else 'no'})"
        )

    # -- the job --------------------------------------------------------------------------

    def forecast(
        self,
        values: np.ndarray | Window,
        roles: Sequence[Role | int] | None = None,
        *,
        lower: Sequence[float | None] | None = None,
        upper: Sequence[float | None] | None = None,
        horizon: int | None = None,
        num_paths: int | None = None,
        seed: int | np.random.Generator | None = None,
    ) -> Forecast:
        """Forecast one window or a batch.

        Parameters
        ----------
        values : ndarray of shape (length, channels) or (n, length, channels), or Window
            The windows in the series' units, NaN where missing. ``length`` is
            the model's context length (nothing known ahead) or context plus
            horizon (known-future covariates filled in). A shorter history is
            left-padded with gaps.
        roles : sequence of str or int
            Each channel's role. Taken from ``values`` when it is a Window.
        lower, upper : sequence of float or None, optional
            Each channel's floor and ceiling. Taken from a Window when given.
        horizon : int, optional
            Steps to return, up to the model's horizon.
        num_paths : int, optional
            Sample paths to draw per window; defaults to the spec's. 0 skips the
            path lane.
        seed : int or Generator, optional
            Seeds the path lane's noise.

        Returns
        -------
        Forecast
            Quantiles (and paths) in the series' units.
        """
        if isinstance(values, Window):
            roles = list(values.roles)
            lower = values.lower if lower is None else lower
            upper = values.upper if upper is None else upper
            values = values.values
        if roles is None:
            raise ValueError("roles are required unless values is a Window")
        spec = self.spec
        X = self._fit_length(np.asarray(values, dtype=np.float64))
        steps = spec.horizon if horizon is None else int(horizon)
        if not 0 < steps <= spec.horizon:
            raise NotImplementedError(
                f"this graph forecasts up to {spec.horizon} steps in one pass; "
                f"horizon={steps} was asked for"
            )

        scaled = scale_windows(
            X,
            roles,
            context_length=spec.context_length,
            reference_scale=spec.reference_scale,
            lower=lower,
            upper=upper,
        )
        k = spec.num_paths if num_paths is None else int(num_paths)
        feeds = self._feeds(scaled, k, seed)
        wanted = [
            name
            for name in self.runtime.output_names
            if not (name == OUTPUT_PATHS and k == 0)
        ]
        out = self.runtime.run(feeds, outputs=wanted)

        quantiles = scaled.quantiles_to_series_units(out[OUTPUT_QUANTILES])[
            :, :, :steps
        ]
        paths = None
        weights = None
        if OUTPUT_PATHS in out:
            paths = scaled.paths_to_series_units(out[OUTPUT_PATHS])[..., :steps]
            weights = np.full(paths.shape[:2], 1.0 / paths.shape[1])
        scores = out.get(OUTPUT_SCORES)
        return Forecast(
            quantiles=quantiles,
            levels=spec.quantile_levels,
            paths=paths,
            weights=weights,
            scores=None if scores is None else np.asarray(scores),
            targets=scaled.targets,
            lower=scaled.lower,
            upper=scaled.upper,
            last_observed=_last_observed(X, scaled),
        )

    # -- helpers ------------------------------------------------------------------------------

    def _fit_length(self, X: np.ndarray) -> np.ndarray:
        if X.ndim == 2:
            X = X[None]
        if X.ndim != 3:
            raise ValueError(
                "values must be (length, channels) or (n, length, channels)"
            )
        n, length, channels = X.shape
        L, H = self.spec.context_length, self.spec.horizon
        if length == L + H:
            return X
        if length <= L:
            pad_ctx = np.full((n, L - length, channels), np.nan)
            pad_hor = np.full((n, H, channels), np.nan)
            return np.concatenate([pad_ctx, X, pad_hor], axis=1)
        raise ValueError(
            f"windows have {length} rows; give the context ({L} rows, or fewer to be "
            f"padded) or the context plus the horizon ({L + H} rows)"
        )

    def _feeds(
        self,
        scaled: ScaledWindows,
        k: int,
        seed: int | np.random.Generator | None,
    ) -> dict[str, np.ndarray]:
        spec = self.spec
        n = scaled.n_windows
        feeds: dict[str, np.ndarray] = {
            INPUT_TOKENS: patchify(scaled.values, scaled.observed, spec.patch),
            INPUT_ROLES: scaled.roles,
            INPUT_FLOOR: scaled.floor.astype(np.float32),
            INPUT_CEILING: scaled.ceiling.astype(np.float32),
        }
        rng = (
            seed
            if isinstance(seed, np.random.Generator)
            else np.random.default_rng(seed)
        )
        dims = {
            "n": n,
            "batch": n,
            "windows": n,
            "k": max(k, 1),
            "paths": max(k, 1),
            "num_paths": max(k, 1),
            "channels": int(scaled.values.shape[2]),
            "c": int(scaled.values.shape[2]),
            "targets": int(len(scaled.targets)),
            "t": int(len(scaled.targets)),
            "horizon": spec.horizon,
            "h": spec.horizon,
        }
        for name in (INPUT_EPS, INPUT_NOISE):
            if self.runtime.has_input(name):
                feeds[name] = _standard_normal(self.runtime.inputs[name], dims, rng)
        return feeds


def _standard_normal(
    info: TensorInfo, dims: dict[str, int], rng: np.random.Generator
) -> np.ndarray:
    shape = []
    for d in info.shape:
        if isinstance(d, int):
            shape.append(d)
        elif isinstance(d, str) and d.lower() in dims:
            shape.append(dims[d.lower()])
        else:
            raise ValueError(
                f"cannot size the graph's {info.name!r} input: unknown dimension {d!r} "
                f"in declared shape {list(info.shape)}"
            )
    return rng.standard_normal(size=tuple(shape)).astype(info.dtype)


def _last_observed(X: np.ndarray, scaled: ScaledWindows) -> np.ndarray:
    """Each target's last observed context value, NaN when it had none."""
    ctx = X[:, : scaled.context_length][:, :, scaled.targets]
    seen = ~np.isnan(ctx)
    length = ctx.shape[1]
    last = length - 1 - np.argmax(seen[:, ::-1, :], axis=1)  # (n, T)
    picked = np.take_along_axis(ctx, last[:, None, :], axis=1)[:, 0, :]
    return np.where(seen.any(axis=1), picked, np.nan)
