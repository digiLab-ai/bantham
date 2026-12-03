"""From history to a probabilistic forecast, in the series' own units.

:class:`Forecaster` owns a loaded graph and does the whole inference-time job:
scale the window the way the model expects, tokenise it, draw the path lane's
noise, run the graph, and map the outputs back. A :class:`Forecast` is what
comes out — quantiles always, sample paths when the graph has a path lane — with
the questions people ask of a forecast attached as methods: a band, the
probability of an event, the time to a threshold, a hard constraint, a
maximum-entropy correction.

Two ways in:

- :meth:`Forecaster.forecast` takes history as ``(B, V, T)`` arrays (or a
  :class:`Context`) with covariates beside it, the way Timestral, Chronos-2 and
  Toto do, and handles any horizon: beyond the model's native horizon the paths
  are rolled out one by one, each conditioning on its own continuation.
- :meth:`Forecaster.forecast_window` takes one assembled window — rows of time,
  columns of channels with a role each — and runs the graph once. It is what
  ``forecast`` calls, and the right tool when the window is already built.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from . import constraints as _constraints
from .context import Context
from .hub import DEFAULT_REPO, resolve
from .maxent import Constraint, TiltResult, tilt, weighted_quantiles
from .runtime import OnnxRuntime, TensorInfo
from .scaling import ScaledWindows, bounds_matrix, scale_windows
from .spec import (
    INPUT_CEILING,
    INPUT_EPS,
    INPUT_FLOOR,
    INPUT_NOISE,
    INPUT_ROLES,
    INPUT_TARGETS,
    INPUT_TOKENS,
    OUTPUT_GUIDE_SPREAD,
    OUTPUT_GUIDE_WEIGHTS,
    OUTPUT_PATHS,
    OUTPUT_QUANTILES,
    OUTPUT_SCORES,
    SCALINGS,
    ModelSpec,
    Role,
)
from .tokens import patchify
from .windows import Window

__all__ = ["Forecast", "Forecaster"]

DEFAULT_LEVELS: tuple[float, ...] = (
    0.05,
    0.1,
    0.2,
    0.3,
    0.4,
    0.5,
    0.6,
    0.7,
    0.8,
    0.9,
    0.95,
)


@dataclass
class Forecast:
    """A probabilistic forecast for a batch of series.

    Attributes
    ----------
    quantiles : ndarray of shape (B, V, H, Q)
        The quantile lane, in the series' units. Beyond the model's native
        horizon, and for a forecast built from paths, these are read off the path
        cloud.
    levels : tuple of float
        The quantile levels along the last axis.
    paths : ndarray of shape (B, S, V, H) or None
        Joint sample paths from the path lane, in the series' units.
    weights : ndarray of shape (B, S) or None
        Path weights; uniform until a tilt is applied.
    scores : ndarray of shape (B, n_heads) or None
        The graph's score heads, if it has them.
    targets : ndarray of shape (V,)
        Indices of the target channels in the window the graph saw.
    lower, upper : ndarray of shape (B, V)
        The bounds the forecast was made under, in the series' units.
    last_observed : ndarray of shape (B, V)
        Each target's last observed context value (NaN if the context had none),
        the anchor for a rate limit.
    target_names : tuple of str
        Names for the targets, so an event can say ``above("temp", 80)``.
    guide_weights : ndarray of shape (B, V, E, H) or None
        From a guided graph: the share of each target's centre given to each of
        the ``E`` candidates at each native-horizon step. The candidates, in
        order, are in the graph's ``guide_candidates`` metadata (the backbone
        first); the shares sum to one. ``None`` on an unguided graph.
    guide_spread : ndarray of shape (B, V) or None
        From a guided graph: the factor the guide applied to the spread about the
        centre; 1 leaves the backbone's spread as it was.

    Notes
    -----
    ``B`` series, ``V`` targets, ``H`` horizon steps, ``S`` paths, ``Q`` levels.
    :attr:`samples` gives the paths as ``(B, V, H, S)``, Toto's layout.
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
    target_names: tuple[str, ...] = ()
    guide_weights: np.ndarray | None = None
    guide_spread: np.ndarray | None = None

    @classmethod
    def from_paths(
        cls,
        paths: np.ndarray,
        *,
        weights: np.ndarray | None = None,
        levels: Sequence[float] = DEFAULT_LEVELS,
        target_names: Sequence[str] = (),
        lower=None,
        upper=None,
    ) -> Forecast:
        """Wrap a cloud of sample paths as a forecast.

        For a cloud from somewhere else — an ensemble, a simulator, another model —
        so the events, the tilt and the scores apply to it too.

        Parameters
        ----------
        paths : ndarray of shape (B, S, V, H) or (S, V, H)
            The paths, in the series' units.
        weights : ndarray of shape (B, S), optional
            Path weights; uniform when omitted.
        levels : sequence of float
            Quantile levels to read off the cloud.
        target_names : sequence of str
            Names for the targets.
        lower, upper : float, sequence or ndarray, optional
            Bounds per target or per series and target; none by default.

        Returns
        -------
        Forecast
            With quantiles read off the cloud.
        """
        p = np.asarray(paths, dtype=np.float64)
        if p.ndim == 3:
            p = p[None]
        if p.ndim != 4:
            raise ValueError("paths must be (B, S, V, H) or (S, V, H)")
        B, S, V, _ = p.shape
        w = np.full((B, S), 1.0 / S) if weights is None else np.asarray(weights, float)
        w = w / w.sum(axis=1, keepdims=True)
        lv = tuple(float(x) for x in levels)
        return cls(
            quantiles=weighted_quantiles(p, w, lv),
            levels=lv,
            paths=p,
            weights=w,
            scores=None,
            targets=np.arange(V),
            lower=bounds_matrix(lower, B, V, default=-np.inf, name="lower"),
            upper=bounds_matrix(upper, B, V, default=np.inf, name="upper"),
            last_observed=np.full((B, V), np.nan),
            target_names=tuple(str(n) for n in target_names),
        )

    # -- shape ------------------------------------------------------------------------------

    @property
    def n_windows(self) -> int:
        """Number of series (windows)."""
        return int(self.quantiles.shape[0])

    @property
    def n_targets(self) -> int:
        """Targets per series."""
        return int(self.quantiles.shape[1])

    @property
    def horizon(self) -> int:
        """Forecast steps."""
        return int(self.quantiles.shape[2])

    @property
    def n_paths(self) -> int:
        """Sample paths per series (0 without a path lane)."""
        return 0 if self.paths is None else int(self.paths.shape[1])

    def __len__(self) -> int:
        return self.n_windows

    def __getitem__(self, item) -> Forecast:
        """Slice the series axis: ``fc[0]``, ``fc[2:5]``."""
        sl = slice(item, item + 1) if isinstance(item, int | np.integer) else item

        def cut(a):
            return None if a is None else a[sl]

        return replace(
            self,
            quantiles=self.quantiles[sl],
            paths=cut(self.paths),
            weights=cut(self.weights),
            scores=cut(self.scores),
            lower=self.lower[sl],
            upper=self.upper[sl],
            last_observed=self.last_observed[sl],
            guide_weights=cut(self.guide_weights),
            guide_spread=cut(self.guide_spread),
        )

    # -- reading the quantile lane ----------------------------------------------------------

    def quantile(self, level: float, *, interpolate: bool = True) -> np.ndarray:
        """One quantile level across the batch.

        Parameters
        ----------
        level : float
            A level in :attr:`levels`, or, with ``interpolate``, any level in
            (0, 1): between emitted levels the quantile function is interpolated
            linearly (it is monotone, so the result stays inside the bracketing
            quantiles); outside the emitted range the level is read off the path
            cloud when there is one.
        interpolate : bool
            ``False`` raises for a level the model does not emit.

        Returns
        -------
        ndarray of shape (B, V, H)
            That quantile, in the series' units.

        Raises
        ------
        KeyError
            If the level is not emitted and cannot be read any other way.
        """
        levels = np.asarray(self.levels)
        hit = np.flatnonzero(np.abs(levels - level) < 1e-9)
        if hit.size:
            return self.quantiles[..., int(hit[0])]
        if not interpolate:
            raise KeyError(f"level {level} is not one of {self.levels}")
        if levels[0] < level < levels[-1]:
            j = int(np.searchsorted(levels, level))
            lo, hi = levels[j - 1], levels[j]
            w = (level - lo) / (hi - lo)
            return (1 - w) * self.quantiles[..., j - 1] + w * self.quantiles[..., j]
        if self.paths is not None and 0.0 < level < 1.0:
            return self.path_quantiles([level])[..., 0]
        raise KeyError(
            f"level {level} lies outside the emitted levels {self.levels} and this "
            "forecast has no paths to read it from"
        )

    @property
    def median(self) -> np.ndarray:
        """The 0.5 quantile, shape ``(B, V, H)``."""
        return self.quantile(0.5)

    @property
    def mean(self) -> np.ndarray:
        """The weighted mean of the paths, shape ``(B, V, H)``.

        Without paths, the mean of the quantile function: the emitted quantiles
        integrated over the level by the trapezoid rule, flat beyond the extreme
        levels.
        """
        if self.paths is not None:
            return np.einsum("bsvh,bs->bvh", self.paths, self.weights)
        tau = np.asarray(self.levels)
        q = self.quantiles
        inner = 0.5 * ((q[..., 1:] + q[..., :-1]) * np.diff(tau)).sum(axis=-1)
        return tau[0] * q[..., 0] + inner + (1.0 - tau[-1]) * q[..., -1]

    def interval(
        self, coverage: float, *, source: str = "quantiles"
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return a central interval, from the quantile lane or from the paths.

        The two lanes are different predictive distributions and need not agree:
        the quantile lane is trained per step with a pinball loss, the paths are
        joint samples (and carry any tilt applied to them). An interval that has
        to be consistent with :meth:`prob`, :meth:`first_time` or a tilt should
        be read from the paths.

        Parameters
        ----------
        coverage : float
            Nominal coverage, e.g. 0.9 for the 0.05–0.95 interval. Levels the
            model does not emit are interpolated (see :meth:`quantile`).
        source : {"quantiles", "paths"}, default "quantiles"
            Which lane to read. ``"paths"`` uses the (weighted) path cloud and
            needs a forecast that carries paths.

        Returns
        -------
        tuple of ndarray
            ``(lower, upper)``, each ``(B, V, H)``.

        Raises
        ------
        ValueError
            If ``source`` is not one of the two lanes, or is ``"paths"`` on a
            forecast without paths.
        """
        alpha = (1.0 - coverage) / 2.0
        if source == "quantiles":
            return self.quantile(alpha), self.quantile(1.0 - alpha)
        if source == "paths":
            q = self.path_quantiles([alpha, 1.0 - alpha])
            return q[..., 0], q[..., 1]
        raise ValueError(f"source must be 'quantiles' or 'paths', got {source!r}")

    # -- reading the path cloud -------------------------------------------------------------

    @property
    def samples(self) -> np.ndarray | None:
        """The paths as ``(B, V, H, S)``, the layout Toto and GluonTS use."""
        return None if self.paths is None else self.paths.transpose(0, 2, 3, 1)

    def path_quantiles(self, levels: Sequence[float] | None = None) -> np.ndarray:
        """Quantiles read off the (weighted) path cloud rather than the quantile lane.

        Parameters
        ----------
        levels : sequence of float, optional
            Levels to read; defaults to :attr:`levels`.

        Returns
        -------
        ndarray of shape (B, V, H, n_levels)
            The cloud's quantiles, in the series' units.

        Raises
        ------
        ValueError
            If the forecast carries no paths.
        """
        self._need_paths("path quantiles")
        return weighted_quantiles(self.paths, self.weights, levels or self.levels)

    def prob(self, event) -> np.ndarray:
        """Compute the probability of an event, per series.

        Parameters
        ----------
        event : Event, Condition or callable
            Built with :mod:`bantham.events`, e.g.
            ``above("temp", 80).for_at_least(6)``. A condition alone means "at
            some step of the horizon"; a plain callable maps one series' paths
            ``(V, H, S)`` to ``(S,)`` booleans.

        Returns
        -------
        ndarray of shape (B,)
            The weighted share of paths on which the event happens.
        """
        from .events import as_event

        self._need_paths("an event probability")
        e = as_event(event)
        hits = np.stack([e(p, self._names) for p in self._per_series()])
        return np.einsum("bs,bs->b", hits.astype(np.float64), self.weights)

    def first_time(self, condition) -> np.ndarray:
        """Find the first step at which a condition holds on each path.

        Parameters
        ----------
        condition : Condition
            From :mod:`bantham.events`, e.g. ``above("level", 2.5)``.

        Returns
        -------
        ndarray of shape (B, S), int
            The step index per path, ``-1`` where the condition never holds.
        """
        self._need_paths("a first-passage time")
        masks = np.stack([condition.mask(p, self._names) for p in self._per_series()])
        return np.where(masks.any(axis=1), masks.argmax(axis=1), -1)

    def prob_by(self, condition) -> np.ndarray:
        """Compute the probability that a condition has held by each step.

        Parameters
        ----------
        condition : Condition
            From :mod:`bantham.events`.

        Returns
        -------
        ndarray of shape (B, H)
            ``P(first_time <= h)`` per step, a non-decreasing curve: the warning
            the forecast gives.
        """
        t = self.first_time(condition)
        steps = np.arange(self.horizon)
        hit = (t[:, None, :] >= 0) & (t[:, None, :] <= steps[None, :, None])
        return np.einsum("bhs,bs->bh", hit.astype(np.float64), self.weights)

    def exceedance(
        self, threshold: float, variate: int | str = 0, *, anywhere: bool = True
    ) -> np.ndarray:
        """Compute the probability that a target exceeds a threshold.

        Parameters
        ----------
        threshold : float
            The level, in the series' units.
        variate : int or str
            The target, by index or name.
        anywhere : bool
            ``True`` for the probability of exceeding it at some step, ``(B,)``;
            ``False`` for the probability at each step, ``(B, H)``.

        Returns
        -------
        ndarray
            The probability, ``(B,)`` or ``(B, H)``.
        """
        from .events import above

        cond = above(variate, threshold)
        if anywhere:
            return self.prob(cond)
        self._need_paths("an exceedance curve")
        masks = np.stack([cond.mask(p, self._names) for p in self._per_series()])
        return np.einsum("bhs,bs->bh", masks.astype(np.float64), self.weights)

    def resample(self, n: int | None = None, seed: int | None = None) -> np.ndarray:
        """Draw equal-weight paths from the (weighted) cloud.

        For tools that expect plain samples after a tilt has put weights on the
        paths.

        Parameters
        ----------
        n : int, optional
            Paths to draw; the cloud's size by default.
        seed : int, optional
            Seeds the draw.

        Returns
        -------
        ndarray of shape (B, V, H, n)
            Equal-weight paths, in the ``samples`` layout.
        """
        self._need_paths("resampling")
        rng = np.random.default_rng(seed)
        S = self.paths.shape[1]
        n = n or S
        idx = np.stack([rng.choice(S, n, p=w / w.sum()) for w in self.weights])
        return np.take_along_axis(self.samples, idx[:, None, None, :], axis=-1)

    # -- post-processing ---------------------------------------------------------------

    def constrain(
        self,
        lower=None,
        upper=None,
        *,
        max_change: Sequence[float | None] | None = None,
    ) -> Forecast:
        """Project the forecast onto hard constraints.

        Parameters
        ----------
        lower, upper : float, sequence of float or None, or ndarray, optional
            A floor and ceiling per target (``(V,)``, ``None`` for none) or per
            series and target (``(B, V)``). Defaults to the bounds the forecast
            was made under, so ``constrain()`` with no arguments re-applies them
            (a no-op on an admissible forecast).
        max_change : sequence of float or None, optional
            A cap on the step-to-step change per target channel; applies to the
            sample paths, anchored at the last observed value.

        Returns
        -------
        Forecast
            A new forecast; this one is unchanged.
        """
        B, V = self.lower.shape
        lo = (
            self.lower
            if lower is None
            else bounds_matrix(lower, B, V, default=-np.inf, name="lower")
        )
        hi = (
            self.upper
            if upper is None
            else bounds_matrix(upper, B, V, default=np.inf, name="upper")
        )
        if np.any(lo >= hi):
            raise ValueError("every lower bound must sit below its upper bound")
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
            The constraints to satisfy, e.g. from :func:`bantham.maxent.event_probability`
            or :func:`bantham.maxent.expected`.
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
        self._need_paths("a tilt")
        result = tilt(
            self.paths, constraints, weights=self.weights, names=self._names, **kwargs
        )
        return replace(self, weights=result.weights), result

    def violation_rate(self) -> np.ndarray:
        """Fraction of forecast values outside the forecast's own bounds, per target.

        Returns
        -------
        ndarray of shape (V,)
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

    # -- helpers ------------------------------------------------------------------------

    @property
    def _names(self) -> tuple[str, ...] | None:
        return self.target_names or None

    def _per_series(self):
        """Yield each series' paths as ``(V, H, S)``, the layout the events read."""
        for p in self.paths:
            yield p.transpose(1, 2, 0)

    def _need_paths(self, what: str) -> None:
        if self.paths is None:
            raise ValueError(f"{what} needs sample paths; this forecast has none")


class Forecaster:
    """Bantham, loaded and ready.

    Parameters
    ----------
    runtime : OnnxRuntime
        A loaded graph.
    scaling : {"relative", "absolute", "v0"}, optional
        How each window is put on its own scale (see :mod:`bantham.scaling`).
        Defaults to what the graph's metadata says, which is ``"relative"``
        unless it says otherwise: forecasts that do not depend on the series'
        units. ``"absolute"`` reproduces the training-time map exactly, for
        comparing with training evaluations.
    continuation : Forecaster, optional
        The model that forecasts the chunks after the first when a horizon is
        longer than the native one. A guided graph should be given its unguided
        companion: the guide was fitted, and is evaluated, on the first native
        horizon only. Must share this graph's context length, horizon and patch.

    See Also
    --------
    Forecaster.from_pretrained : load from a path or a Hub repo id.
    """

    supports_covariates = True
    supports_known_covariates = True

    def __init__(
        self,
        runtime: OnnxRuntime,
        *,
        scaling: str | None = None,
        continuation: Forecaster | None = None,
    ) -> None:
        self.runtime = runtime
        self.spec: ModelSpec = runtime.spec
        self.continuation: Forecaster | None = None
        self.scaling = self.spec.scaling if scaling is None else str(scaling)
        if self.scaling not in SCALINGS:
            raise ValueError(f"scaling must be one of {SCALINGS}; got {self.scaling!r}")
        for name in (INPUT_TOKENS,):
            if not runtime.has_input(name):
                raise ValueError(
                    f"the graph has no {name!r} input; is this a Bantham graph?"
                )
        if not runtime.has_output(OUTPUT_QUANTILES):
            raise ValueError(f"the graph has no {OUTPUT_QUANTILES!r} output")
        if continuation is not None:
            self._set_continuation(continuation)

    def _set_continuation(self, other: Forecaster) -> None:
        mine = (self.spec.context_length, self.spec.horizon, self.spec.patch)
        theirs = (other.spec.context_length, other.spec.horizon, other.spec.patch)
        if mine != theirs:
            raise ValueError(
                "the continuation must share this graph's context length, horizon "
                f"and patch {mine}; got {theirs}"
            )
        if self.has_paths and not other.has_paths:
            raise ValueError("the continuation has no path lane to roll out with")
        self.continuation = other

    @classmethod
    def from_pretrained(
        cls,
        source: str | Path = DEFAULT_REPO,
        *,
        guided: bool | None = None,
        revision: str | None = None,
        device: str | None = None,
        providers: Sequence[str] | None = None,
        threads: int | None = None,
        cache_dir: str | Path | None = None,
        scaling: str | None = None,
        continuation: str | Path | Forecaster | None = None,
    ) -> Forecaster:
        """Load a released graph from disk or the Hugging Face Hub.

        Parameters
        ----------
        source : str or Path
            A ``.onnx`` file, a directory holding one model's graphs, or a Hub
            repo id such as ``"digiLab-ai/bantham-4.7M"``. Defaults to
            Bantham-1.2M.
        guided : bool, optional
            Which of the model's two graphs to load from a repo or directory:
            the one with its pre-trained guide inside (``True``), or the backbone
            alone (``False``), which is about twice as fast. Left unset, the
            guided graph when the model has one. With a path to a file the file
            decides, and a ``guided`` that contradicts it is an error.
        revision : str, optional
            A Hub revision to pin.
        device : str, optional
            ``"cpu"`` (default) or ``"cuda"``: a shorthand for ``providers``.
        providers : sequence of str, optional
            ONNX Runtime execution providers, when the shorthand is not enough.
        threads : int, optional
            Intra-op threads.
        cache_dir : str or Path, optional
            Where Hub downloads are cached.
        scaling : {"relative", "absolute", "v0"}, optional
            See :class:`Forecaster`. Leave it unset unless you are reproducing a
            training-time evaluation.
        continuation : str, Path or Forecaster, optional
            The graph for the chunks after the first on a horizon longer than the
            native one (see :class:`Forecaster`), as a model or anything ``source``
            accepts. Left unset, a guided graph named ``<name>-guided.onnx`` picks
            up ``<name>.onnx`` from the same folder when it is there.

        Returns
        -------
        Forecaster
            Ready to forecast.
        """
        if providers is None and device is not None and device.startswith("cuda"):
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        path = resolve(source, guided=guided, revision=revision, cache_dir=cache_dir)
        model = cls(
            OnnxRuntime(path, providers=providers, threads=threads), scaling=scaling
        )
        if guided is not None and model.guided != guided:
            raise ValueError(
                f"{path.name} is {'a guided' if model.guided else 'an unguided'} graph; "
                f"guided={guided} asks for the other kind"
            )
        if continuation is None and model.guided and "-guided" in path.name:
            companion = path.with_name(path.name.replace("-guided", ""))
            if companion.is_file():
                continuation = companion
        if continuation is not None:
            if not isinstance(continuation, Forecaster):
                continuation = cls.from_pretrained(
                    continuation,
                    # from a repo or a folder the rollout wants the backbone
                    guided=None if Path(continuation).is_file() else False,
                    revision=revision,
                    providers=providers,
                    threads=threads,
                    cache_dir=cache_dir,
                    scaling=scaling,
                )
            model._set_continuation(continuation)
        return model

    # -- what the model is --------------------------------------------------------------------

    @property
    def has_paths(self) -> bool:
        """Whether the graph has a path lane."""
        return self.runtime.has_output(OUTPUT_PATHS)

    @property
    def guided(self) -> bool:
        """Whether the graph applies a guide inside (its metadata says so)."""
        return self.spec.extra.get("guided", "").strip().lower() == "true"

    @property
    def quantile_levels(self) -> tuple[float, ...]:
        """The levels the quantile lane emits."""
        return self.spec.quantile_levels

    @property
    def max_context(self) -> int:
        """Steps of history the model reads (older steps are dropped)."""
        return self.spec.context_length

    @property
    def native_horizon(self) -> int:
        """Steps the graph forecasts in one pass; longer horizons roll out."""
        return self.spec.horizon

    @property
    def patch_size(self) -> int:
        """Steps per token."""
        return self.spec.patch

    def __repr__(self) -> str:
        s = self.spec
        return (
            f"Forecaster({s.name}: context {s.context_length}, horizon {s.horizon}, "
            f"patch {s.patch}, levels {list(s.quantile_levels)}, "
            f"paths={'yes' if self.has_paths else 'no'}, scaling={self.scaling})"
        )

    # -- the main call --------------------------------------------------------------------------

    def forecast(
        self,
        context,
        prediction_length: int | None = None,
        observation_mask=None,
        past_covariates=None,
        known_covariates=None,
        *,
        floor=None,
        ceiling=None,
        num_paths: int | None = None,
        seed: int | np.random.Generator | None = None,
        batch_size: int = 256,
        target_names: Sequence[str] | None = None,
    ) -> Forecast:
        """Forecast ``prediction_length`` steps after the history.

        The positional arguments and shapes are Timestral's, so a call written for
        it runs here unchanged. A :class:`Context` from :func:`bantham.build_context`
        fills in whatever the call does not pass.

        Parameters
        ----------
        context : ndarray of shape (B, V, T), (B, T) or (T,), or Context
            The targets' history in their own units, NaN where missing. ``B``
            series, ``V`` targets forecast jointly, ``T`` steps. Only the last
            :attr:`max_context` steps are read.
        prediction_length : int, optional
            ``H``, the steps to forecast. Any length: beyond :attr:`native_horizon`
            the sample paths are rolled out, each path continuing from its own
            history, so long forecasts stay joint and inside the bounds. Defaults
            to the context's horizon, else the native horizon.
        observation_mask : ndarray, optional
            Same shape as ``context``; ``False`` marks a value as missing.
        past_covariates : ndarray of shape (B, Cp, T), optional
            Covariates observed up to now only. ``(Cp, T)`` for a single series.
        known_covariates : ndarray of shape (B, Ck, T + H), optional
            Covariates known over the horizon too. ``(Ck, T + H)`` for a single
            series.
        floor, ceiling : float, sequence of float or None, or ndarray, optional
            Hard bounds per target (``(V,)``) or per series and target
            (``(B, V)``), enforced inside the graph on every path and quantile.
        num_paths : int, optional
            Sample paths per series; the spec's default. 0 skips the path lane
            (then the horizon cannot exceed the native one).
        seed : int or Generator, optional
            Seeds the path lane's noise; the same seed gives the same forecast.
        batch_size : int
            Series per graph call.
        target_names : sequence of str, optional
            Names for the targets, for events; taken from a Context.

        Returns
        -------
        Forecast
            Quantiles ``(B, V, H, Q)`` and paths ``(B, S, V, H)`` in the series'
            units.
        """
        if isinstance(context, Window):
            return self.forecast_window(
                context, horizon=prediction_length, num_paths=num_paths, seed=seed
            )
        if isinstance(context, Context):
            ctx = context
            past_covariates = (
                ctx.past_covariates if past_covariates is None else past_covariates
            )
            known_covariates = (
                ctx.known_covariates if known_covariates is None else known_covariates
            )
            floor = ctx.floor if floor is None else floor
            ceiling = ctx.ceiling if ceiling is None else ceiling
            if prediction_length is None:
                prediction_length = ctx.prediction_length
            if target_names is None:
                target_names = ctx.target_names
            context = ctx.context
        y = _as_bvt(context, "context")
        B, V, T = y.shape
        if observation_mask is not None:
            mask = _as_bvt(observation_mask, "observation_mask").astype(bool)
            if mask.shape != y.shape:
                raise ValueError("observation_mask must have the context's shape")
            y = np.where(mask, y, np.nan)
        H = self.spec.horizon if prediction_length is None else int(prediction_length)
        if H < 1:
            raise ValueError(f"prediction_length must be at least 1; got {H}")
        pc = _as_bct(past_covariates, "past_covariates", B)
        kc = _as_bct(known_covariates, "known_covariates", B)
        if pc is not None and pc.shape[2] != T:
            raise ValueError(
                f"past_covariates cover {pc.shape[2]} steps; the context has {T}"
            )
        if kc is not None:
            if kc.shape[2] < T + H:
                raise ValueError(
                    f"known_covariates must cover the context and the horizon "
                    f"({T} + {H} = {T + H} steps); they cover {kc.shape[2]}"
                )
            kc = kc[..., : T + H]  # a context built for a longer horizon
        lo = bounds_matrix(floor, B, V, default=-np.inf, name="floor")
        hi = bounds_matrix(ceiling, B, V, default=np.inf, name="ceiling")
        S = self.spec.num_paths if num_paths is None else int(num_paths)
        if H > self.spec.horizon and (S == 0 or not self.has_paths):
            raise NotImplementedError(
                f"the graph forecasts {self.spec.horizon} steps in one pass; a longer "
                "horizon is rolled out along the sample paths, so it needs them"
            )
        rng = (
            seed
            if isinstance(seed, np.random.Generator)
            else np.random.default_rng(seed)
        )
        names = tuple(str(n) for n in (target_names or ()))
        if names and len(names) != V:
            raise ValueError(f"{len(names)} target names for {V} targets")

        parts = []
        for start in range(0, B, max(1, int(batch_size))):
            sl = slice(start, start + max(1, int(batch_size)))
            parts.append(
                self._rollout(
                    y[sl],
                    H,
                    None if pc is None else pc[sl],
                    None if kc is None else kc[sl],
                    lo[sl],
                    hi[sl],
                    S,
                    rng,
                    max(1, int(batch_size)),
                )
            )
        fc = parts[0] if len(parts) == 1 else _concat_forecasts(parts)
        return replace(fc, target_names=names)

    def forecast_window(
        self,
        values: np.ndarray | Window,
        roles: Sequence[Role | int] | None = None,
        *,
        lower=None,
        upper=None,
        horizon: int | None = None,
        num_paths: int | None = None,
        seed: int | np.random.Generator | None = None,
    ) -> Forecast:
        """Run the graph once on an assembled window or a batch of them.

        Parameters
        ----------
        values : ndarray of shape (length, channels) or (n, length, channels), or Window
            The windows in the series' units, NaN where missing. ``length`` is
            the model's context length (nothing known ahead) or context plus
            horizon (known-future covariates filled in over the horizon). A
            shorter history is left-padded with gaps.
        roles : sequence of str or int
            Each channel's role: ``"target"``, ``"past"`` or ``"future"``. Taken
            from ``values`` when it is a Window.
        lower, upper : float, sequence of float or None, or ndarray, optional
            Each channel's floor and ceiling: one entry per channel or
            ``(n, channels)``. Taken from a Window when given.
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
        names: tuple[str, ...] = ()
        if isinstance(values, Window):
            roles = list(values.roles)
            lower = values.lower if lower is None else lower
            upper = values.upper if upper is None else upper
            if values.channels is not None:
                names = tuple(values.target_names)
            values = values.values
        if roles is None:
            raise ValueError("roles are required unless values is a Window")
        spec = self.spec
        X = self._fit_length(np.asarray(values, dtype=np.float64))
        steps = spec.horizon if horizon is None else int(horizon)
        if not 0 < steps <= spec.horizon:
            raise NotImplementedError(
                f"this graph forecasts up to {spec.horizon} steps in one pass; "
                f"horizon={steps} was asked for (use forecast() for a longer one)"
            )

        scaled = scale_windows(
            X,
            roles,
            context_length=spec.context_length,
            reference_scale=spec.reference_scale,
            scaling=self.scaling,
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

        # The graph projects onto the bounds in float32 scaled units; snapping
        # again in float64 series units makes the guarantee exact, so a
        # violation rate reads zero rather than a rounding error.
        quantiles = scaled.quantiles_to_series_units(
            out[OUTPUT_QUANTILES][:, :, :steps]
        )
        np.clip(
            quantiles,
            scaled.lower[:, :, None, None],
            scaled.upper[:, :, None, None],
            out=quantiles,
        )
        paths = None
        weights = None
        if OUTPUT_PATHS in out:
            paths = scaled.paths_to_series_units(out[OUTPUT_PATHS][..., :steps])
            np.clip(
                paths,
                scaled.lower[:, None, :, None],
                scaled.upper[:, None, :, None],
                out=paths,
            )
            weights = np.full(paths.shape[:2], 1.0 / paths.shape[1])
        scores = out.get(OUTPUT_SCORES)
        guide_weights = out.get(OUTPUT_GUIDE_WEIGHTS)
        guide_spread = out.get(OUTPUT_GUIDE_SPREAD)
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
            target_names=names,
            guide_weights=(
                None
                if guide_weights is None
                else np.asarray(guide_weights)[..., :steps]
            ),
            guide_spread=None if guide_spread is None else np.asarray(guide_spread),
        )

    # -- the calls other libraries make -------------------------------------------------------

    def predict_quantiles(
        self,
        inputs: Sequence[dict],
        prediction_length: int,
        quantile_levels: Sequence[float] = (0.1, 0.5, 0.9),
        **kwargs,
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """Chronos-2's call: a list of input dicts in, quantiles and means out.

        Parameters
        ----------
        inputs : sequence of dict
            Each ``{"target": (V, T) or (T,), "past_covariates": {name: (T,)},
            "future_covariates": {name: (H,) or (T + H,)}}``; a covariate present
            in both dicts is known over the horizon.
        prediction_length : int
            ``H``.
        quantile_levels : sequence of float
            Levels to return.
        **kwargs
            Passed to :meth:`forecast`.

        Returns
        -------
        tuple of (list, list)
            Per input, quantiles ``(V, H, Q)`` and the mean ``(V, H)``.
        """
        from .adapters.chronos import from_chronos_inputs

        quantiles, means = [], []
        for y, pc, kc in from_chronos_inputs(inputs, prediction_length):
            fc = self.forecast(
                y, prediction_length, past_covariates=pc, known_covariates=kc, **kwargs
            )
            quantiles.append(np.stack([fc.quantile(q)[0] for q in quantile_levels], -1))
            means.append(fc.mean[0])
        return quantiles, means

    def predict_df(
        self,
        df,
        future_df=None,
        prediction_length: int | None = None,
        *,
        id_column: str = "item_id",
        timestamp_column: str = "timestamp",
        target: str | Sequence[str] = "target",
        quantile_levels: Sequence[float] = (0.1, 0.5, 0.9),
        **kwargs,
    ):
        """Chronos-2 / AutoGluon's call: a long DataFrame in, a long DataFrame out.

        Parameters
        ----------
        df : DataFrame
            One row per (id, timestamp); the target column(s) plus any covariates.
        future_df : DataFrame, optional
            The known covariates over the horizon, ``H`` rows per id. Covariates
            absent from it are treated as past-only.
        prediction_length : int, optional
            ``H``; the rows per id in ``future_df`` by default.
        id_column, timestamp_column : str
            Column names.
        target : str or sequence of str
            The target column(s).
        quantile_levels : sequence of float
            Quantile columns to return.
        **kwargs
            Passed to :meth:`forecast`.

        Returns
        -------
        DataFrame
            One row per id, timestamp and target: ``predictions`` (the median),
            ``mean`` and one column per level.
        """
        from .adapters.pandas import predict_df

        return predict_df(
            self,
            df,
            future_df,
            prediction_length,
            id_column=id_column,
            timestamp_column=timestamp_column,
            target=target,
            quantile_levels=quantile_levels,
            **kwargs,
        )

    def to_gluonts_predictor(
        self,
        prediction_length: int,
        num_paths: int = 128,
        batch_size: int = 256,
        **kwargs,
    ):
        """Wrap the model as a GluonTS predictor, for GIFT-Eval and anything built on GluonTS.

        Parameters
        ----------
        prediction_length : int
            ``H``.
        num_paths : int
            Sample paths per series.
        batch_size : int
            Series per graph call.
        **kwargs
            Passed to :meth:`forecast`.

        Returns
        -------
        BanthamPredictor
            ``predictor.predict(dataset)`` yields ``SampleForecast`` objects.
        """
        from .adapters.gluonts import BanthamPredictor

        return BanthamPredictor(
            self, prediction_length, num_paths, batch_size, **kwargs
        )

    # -- helpers ------------------------------------------------------------------------------

    def _rollout(
        self,
        y: np.ndarray,
        H: int,
        pc: np.ndarray | None,
        kc: np.ndarray | None,
        lo: np.ndarray,
        hi: np.ndarray,
        S: int,
        rng: np.random.Generator,
        batch_size: int,
    ) -> Forecast:
        """Forecast one batch, rolling the paths out past the native horizon."""
        B, V, T = y.shape
        Hn = self.spec.horizon
        h0 = min(H, Hn)
        first = self._shot(y, h0, pc, kc, lo, hi, S, rng)
        if H <= Hn:
            return first
        # Allocate the returned cloud once. Subsequent shots read only the last
        # context window, assembled per inference batch rather than repeating
        # the full input history and covariates B*S times at every step.
        later = self if self.continuation is None else self.continuation
        if later is self and self.guided:
            warnings.warn(
                "this guided graph has no unguided continuation, so every chunk past "
                f"the native horizon ({Hn} steps) is guided too; the guide is "
                "evaluated on the first chunk only. Pass continuation= to "
                "Forecaster.from_pretrained to roll out with the unguided graph.",
                stacklevel=3,
            )
        L = self.spec.context_length
        paths = np.empty((B, S, V, H), dtype=first.paths.dtype)
        paths[..., :h0] = first.paths
        flat_paths = paths.reshape(B * S, V, H)
        done = h0
        while done < H:
            h = min(Hn, H - done)
            begin = max(0, T + done - L)
            history_length = T + done - begin
            observed_length = max(0, T - begin)
            for start in range(0, B * S, batch_size):
                sl = slice(start, start + batch_size)
                origins = np.arange(start, min(start + batch_size, B * S)) // S
                hist = np.empty((len(origins), V, history_length), dtype=y.dtype)
                if observed_length:
                    hist[..., :observed_length] = y[origins, :, begin:T]
                hist[..., observed_length:] = flat_paths[sl, :, max(0, done - L) : done]
                pp = None
                if pc is not None:
                    pp = np.full((len(origins), pc.shape[1], history_length), np.nan)
                    if observed_length:
                        pp[..., :observed_length] = pc[origins, :, begin:T]
                kk = None if kc is None else kc[origins, :, begin : T + done + h]
                shot = later._shot(
                    hist,
                    h,
                    pp,
                    kk,
                    lo[origins],
                    hi[origins],
                    1,
                    rng,
                )
                flat_paths[sl, :, done : done + h] = shot.paths[:, 0]
            done += h
        # The quantile lane covers the native horizon; beyond it the levels are
        # read off the path cloud.
        tail = weighted_quantiles(paths[..., h0:], first.weights, first.levels)
        return replace(
            first,
            quantiles=np.concatenate([first.quantiles, tail], axis=2),
            paths=paths,
        )

    def _shot(
        self,
        y: np.ndarray,
        h: int,
        pc: np.ndarray | None,
        kc: np.ndarray | None,
        lo: np.ndarray,
        hi: np.ndarray,
        S: int,
        rng: np.random.Generator,
    ) -> Forecast:
        """One graph pass: assemble the windows from (B, C, T) arrays and run."""
        B, V, T = y.shape
        L, Hn = self.spec.context_length, self.spec.horizon
        Cp = 0 if pc is None else pc.shape[1]
        Ck = 0 if kc is None else kc.shape[1]
        C = V + Cp + Ck
        # Keep each channel's time axis contiguous for context statistics and
        # patchification, while exposing the usual (B, length, channels) view.
        W = np.full((B, C, L + Hn), np.nan).transpose(0, 2, 1)
        n = min(T, L)

        def tail(a):  # the last n context steps, (B, C_a, n)
            return a[..., T - n : T]

        W[:, L - n : L, :V] = tail(y).transpose(0, 2, 1)
        if pc is not None:
            W[:, L - n : L, V : V + Cp] = tail(pc).transpose(0, 2, 1)
        if kc is not None:
            W[:, L - n : L, V + Cp :] = tail(kc).transpose(0, 2, 1)
            W[:, L : L + h, V + Cp :] = kc[..., T : T + h].transpose(0, 2, 1)
        roles = ["target"] * V + ["past"] * Cp + ["future"] * Ck
        lower = np.concatenate([lo, np.full((B, Cp + Ck), -np.inf)], axis=1)
        upper = np.concatenate([hi, np.full((B, Cp + Ck), np.inf)], axis=1)
        return self.forecast_window(
            W, roles, lower=lower, upper=upper, horizon=h, num_paths=S, seed=rng
        )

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
            # The target channels' indices, for graphs that take them as an input
            # rather than deriving them from `roles` inside the graph.
            INPUT_TARGETS: scaled.targets.astype(np.int64),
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


def _as_bvt(x, name: str) -> np.ndarray:
    """Bring a context-like array to ``(B, V, T)``."""
    a = np.asarray(x, dtype=np.float64)
    if a.ndim == 1:
        a = a[None, None]
    elif a.ndim == 2:
        a = a[:, None]
    if a.ndim != 3:
        raise ValueError(
            f"{name} must be (B, V, T), (B, T) or (T,); got shape {a.shape}"
        )
    return a


def _as_bct(x, name: str, B: int) -> np.ndarray | None:
    """Bring a covariate array to ``(B, C, length)``."""
    if x is None:
        return None
    a = np.asarray(x, dtype=np.float64)
    if a.ndim == 1:
        a = a[None, None]
    elif a.ndim == 2:
        # (C, length) for a single series; (B, length) for one covariate per series.
        a = a[None] if B == 1 else a[:, None]
    if a.ndim != 3 or a.shape[0] != B:
        raise ValueError(
            f"{name} must be (B, C, length) with B={B}; got shape {np.shape(x)}"
        )
    return a


def _concat_forecasts(parts: Sequence[Forecast]) -> Forecast:
    """Join forecasts of consecutive batches along the series axis."""
    first = parts[0]

    def cat(attr):
        arrays = [getattr(p, attr) for p in parts]
        return None if arrays[0] is None else np.concatenate(arrays, axis=0)

    return replace(
        first,
        quantiles=cat("quantiles"),
        paths=cat("paths"),
        weights=cat("weights"),
        scores=cat("scores"),
        lower=cat("lower"),
        upper=cat("upper"),
        last_observed=cat("last_observed"),
        guide_weights=cat("guide_weights"),
        guide_spread=cat("guide_spread"),
    )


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
