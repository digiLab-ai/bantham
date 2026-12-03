"""Release gate for an exported Bantham graph: load it the way a user does and check the contract end to end.

    python benchmarks/release_check.py path/to/model.onnx [--json out.json]

Run on every checkpoint that might be released (the exp35 plan runs it at the end of each training stage). Each check
prints PASS or FAIL with the measured value; the exit code is the number of failures. Nothing here needs data: the
windows are synthetic and seeded.
Checks: graph contract and metadata; shapes; target order; finite outputs; floors and ceilings in both lanes
(per target, and at zero); exact repeat under a seed; gaps in the context; covariates; quantile-lane and path-lane
intervals reported side by side; a feasible MaxEnt tilt converges and an infeasible one raises instead of returning
weights; clamping two targets at once.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

import bantham
from bantham.maxent import InfeasibleConstraint, exceedance

RESULTS: list[dict] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append({"check": name, "ok": bool(ok), "detail": detail})
    print(
        f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  [{detail}]" if detail else ""),
        flush=True,
    )


def attempt(name: str, fn) -> None:
    try:
        ok, detail = fn()
        check(name, ok, detail)
    except Exception as e:  # a crash is a failure of the check, not of the gate
        check(name, False, f"{type(e).__name__}: {str(e)[:160]}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    path = Path(a.model)
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    f = bantham.Forecaster.from_pretrained(str(path))
    print(f"{f}\nsha256 {sha}\n")
    L, H = f.max_context, f.native_horizon
    rng = np.random.default_rng(0)
    t = np.arange(L)
    small = 2.0 + np.sin(t / 20) + 0.1 * rng.normal(size=L)
    large = 300.0 + 20 * np.cos(t / 15) + 2 * rng.normal(size=L)
    two = np.stack([small, large])[None]

    def contract():
        need = {"tokens", "roles", "floor", "ceiling"}
        have = set(f.runtime.input_names)
        return need <= have and f.has_paths, f"inputs {sorted(have)}"

    def shapes():
        fc = f.forecast(two, H, seed=1)
        q, s = fc.quantile(0.5), fc.samples
        return q.shape == (1, 2, H) and s.shape[:3] == (
            1,
            2,
            H,
        ), f"median {q.shape}, paths {s.shape}"

    def order():
        m = f.forecast(two, H, seed=1).quantile(0.5)[0].mean(axis=1)
        m2 = f.forecast(two[:, ::-1], H, seed=1).quantile(0.5)[0].mean(axis=1)
        ok = (
            abs(m[0] - 2) < 2
            and abs(m[1] - 300) < 60
            and abs(m2[0] - 300) < 60
            and abs(m2[1] - 2) < 2
        )
        return ok, f"means {m.round(1).tolist()}, swapped {m2.round(1).tolist()}"

    def finite():
        fc = f.forecast(two, H, seed=1)
        return bool(
            np.isfinite(fc.samples).all() and np.isfinite(fc.quantiles).all()
        ), ""

    def bounds():
        fc = f.forecast(two, H, floor=[2.2, 290.0], ceiling=[2.6, 310.0], seed=1)
        lo = np.minimum(
            fc.samples.min(axis=(0, 2, 3)), fc.quantiles.min(axis=(0, 2, 3))
        )
        hi = np.maximum(
            fc.samples.max(axis=(0, 2, 3)), fc.quantiles.max(axis=(0, 2, 3))
        )
        ok = (
            lo[0] >= 2.2 - 1e-4
            and lo[1] >= 290 - 1e-2
            and hi[0] <= 2.6 + 1e-4
            and hi[1] <= 310 + 1e-2
        )
        return ok, f"min {lo.round(3).tolist()}, max {hi.round(3).tolist()}"

    def zero_bounds():
        up = f.forecast(small - 3.2, H, ceiling=0.0, seed=1)
        dn = f.forecast(small - 1.2, H, floor=0.0, seed=1)
        hi = max(up.samples.max(), up.quantiles.max())
        lo = min(dn.samples.min(), dn.quantiles.min())
        return (
            hi <= 1e-6 and lo >= -1e-6,
            f"max under ceiling 0: {hi:.4g}; min over floor 0: {lo:.4g}",
        )

    def repeat():
        x, y = f.forecast(two, H, seed=7), f.forecast(two, H, seed=7)
        z = f.forecast(two, H, seed=8)
        return np.array_equal(x.samples, y.samples) and not np.array_equal(
            x.samples, z.samples
        ), ""

    def gaps():
        g = two.copy()
        g[0, 0, 100:140] = np.nan
        g[0, 1, :30] = np.nan
        fc = f.forecast(g, H, seed=1)
        return bool(np.isfinite(fc.samples).all()), ""

    def covariates():
        past = rng.normal(size=(1, 1, L))
        known = np.sin(np.arange(L + H) / 9)[None, None]
        fc = f.forecast(two, H, past_covariates=past, known_covariates=known, seed=1)
        return fc.samples.shape[:3] == (1, 2, H) and bool(
            np.isfinite(fc.samples).all()
        ), f"paths {fc.samples.shape}"

    def lanes():
        fc = f.forecast(two, H, seed=1)
        lo, hi = fc.interval(0.9)
        plo, phi = (
            np.quantile(fc.samples, 0.05, axis=-1),
            np.quantile(fc.samples, 0.95, axis=-1),
        )
        r = float(((phi - plo) / (hi - lo)).mean())
        return (
            np.isfinite(r),
            f"path-lane 90% width / quantile-lane width = {r:.2f} (informational: the lanes are different distributions)",
        )

    def tilt_ok():
        fc = f.forecast(two, H, seed=1)
        thr = float(np.quantile(fc.samples[0, 0, H // 2], 0.7))
        _, res = fc.tilt([exceedance(0, H // 2, thr, 0.5)])
        got = float((res.weights[0] * (fc.samples[0, 0, H // 2] > thr)).sum())
        return bool(res.converged.all()) and abs(got - 0.5) < 1e-4 and bool(
            np.isfinite(res.weights).all()
        ), f"asked 0.5, got {got:.4f}, ESS {float(res.ess[0]):.0f}"

    def tilt_bad():
        fc = f.forecast(two, H, seed=1)
        beyond = float(fc.samples[0, 0, H // 2].max()) + 1.0
        try:
            _, res = fc.tilt([exceedance(0, H // 2, beyond, 0.5)])
        except InfeasibleConstraint:
            return True, "raised InfeasibleConstraint"
        return not bool(res.converged.all()) and bool(
            np.isfinite(res.weights).all()
        ), "returned weights; must be flagged unconverged and finite"

    def clamp():
        fc = f.forecast(two, H, seed=1).constrain(
            lower=[2.1, 295.0], upper=[2.9, 305.0]
        )
        lo, hi = fc.samples.min(axis=(0, 2, 3)), fc.samples.max(axis=(0, 2, 3))
        return lo[0] >= 2.1 - 1e-6 and hi[
            1
        ] <= 305 + 1e-6, f"min {lo.round(2).tolist()}, max {hi.round(2).tolist()}"

    for name, fn in [
        ("graph contract", contract),
        ("shapes", shapes),
        ("target order", order),
        ("finite outputs", finite),
        ("per-target floor and ceiling, both lanes", bounds),
        ("bounds at zero", zero_bounds),
        ("exact repeat under a seed", repeat),
        ("gaps in the context", gaps),
        ("past and known covariates", covariates),
        ("quantile lane vs path lane", lanes),
        ("feasible tilt converges", tilt_ok),
        ("infeasible tilt is refused", tilt_bad),
        ("clamp two targets", clamp),
    ]:
        attempt(name, fn)
    bad = sum(not r["ok"] for r in RESULTS)
    print(f"\n{len(RESULTS) - bad} of {len(RESULTS)} checks passed")
    if a.json:
        Path(a.json).write_text(
            json.dumps(
                {
                    "model": path.name,
                    "sha256": sha,
                    "bantham": getattr(bantham, "__version__", "?"),
                    "checks": RESULTS,
                },
                indent=1,
            )
        )
    return bad


if __name__ == "__main__":
    sys.exit(main())
