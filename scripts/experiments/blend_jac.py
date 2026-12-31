"""Blend and blend-lite with exact derivatives: same residual, starts, bounds and evaluation limit as blend_fast.
The curve is evaluated once per point and the pieces are cached for the Jacobian.

Times both fits and the unchanged arbitrage-free SVI on the same 200 smiles per underlying, then scores all test smiles.
"""
import os, sys
os.environ["OMP_NUM_THREADS"] = "1"
if sys.platform == "darwin" and "DYLD_FALLBACK_LIBRARY_PATH" not in os.environ:
    os.environ["DYLD_FALLBACK_LIBRARY_PATH"] = "/opt/homebrew/lib:/usr/lib"
    os.execv(sys.executable, [sys.executable, *sys.argv])
import json, multiprocessing as mp, time, warnings
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares, approx_fprime
from scipy.special import ndtr
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT / "scripts/experiments")]
import two_ssvi_mixture as M
import blend_fast as F
import practical_metrics as P
import svi_repair_speed as SVI
from smilekan.parallel import fork_context
from smilekan import data as R, runlog

SYMS = ("NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY", "SPY")
STARTS = dict(blend=8, lite=3, lightest=1)


def curve(u, th, k, call):
    """Out-of-the-money prices and their derivatives with respect to the seven parameters."""
    pi = 1 / (1 + np.exp(-u[6]))
    J = np.empty((len(k), 7)); price = []
    for c, j in enumerate((0, 3)):
        a = th * np.exp(u[j]); t = np.tanh(u[j + 1]); rho = 0.999 * t; drho = 0.999 * (1 - t * t)
        s = a * (1 + abs(rho))
        if s > 4:
            pmax, dpmax = 0.999 * 4 / s, -0.999 * 4 / s ** 2
        else:
            pmax, dpmax = 0.999 * 2 / np.sqrt(s), -0.999 / s ** 1.5
        q = 1 / (1 + np.exp(-u[j + 2])); phi = pmax * q
        x = phi * k + rho; root = np.sqrt(x * x + 1 - rho * rho)
        w = a / 2 * (1 + rho * phi * k + root)
        sw = np.sqrt(w); d1 = -k / sw + sw / 2
        cp = np.where(call, 1.0, -1.0); ek = np.exp(k)
        price.append(cp * (ndtr(cp * d1) - ek * ndtr(cp * (d1 - sw))))
        weight = pi if c == 0 else 1 - pi
        vw = weight * np.exp(-d1 * d1 / 2) / (np.sqrt(2 * np.pi) * 2 * sw)          # weight * dprice/dw
        dphi = a / 2 * (rho * k + x * k / root)
        J[:, j] = vw * (w + dphi * q * dpmax * s)
        J[:, j + 1] = vw * (a / 2 * phi * k * (1 + 1 / root) * drho + dphi * q * dpmax * a * np.sign(rho) * drho)
        J[:, j + 2] = vw * dphi * pmax * q * (1 - q)
    J[:, 6] = (price[0] - price[1]) * pi * (1 - pi)
    return pi * price[0] + (1 - pi) * price[1], J


def fit(name, z, y, th, seed):
    n = STARTS[name]
    k = z * np.sqrt(th); s = np.sqrt(y); call = k >= 0
    target = M.otm(k, y * th)
    d1 = -k / (s * np.sqrt(th)) + s * np.sqrt(th) / 2
    wgt = 1 / (np.maximum(np.exp(-d1 ** 2 / 2) / np.sqrt(2 * np.pi), 1e-3) * np.sqrt(th))
    cache = {}

    def at(u):
        key = u.tobytes()
        if cache.get("key") != key:
            cache["key"], cache["val"] = key, curve(u, th, k, call)
        return cache["val"]

    res = lambda u: (at(u)[0] - target) * wgt
    jac = lambda u: at(u)[1] * wgt[:, None]
    lo, hi = M.CLIP[:, 0], M.CLIP[:, 1]
    rng = np.random.default_rng(seed)
    starts = (F.STARTS + [F.STARTS[0] + rng.normal(0, [.6, .8, 1.2, .6, .8, 1.2, 1]) for _ in range(5)])[:n]
    return min((least_squares(res, np.clip(u, lo, hi), jac=jac, bounds=(lo, hi), max_nfev=60) for u in starts),
               key=lambda r: r.cost).x


def job(a):
    return fit(*a)


def check_derivatives(d):
    rng = np.random.default_rng(1); worst = 0.0
    for i in rng.choice(len(d["theta"]), 20, replace=False):
        th = d["theta"][i]; k = d["z"][i][d["mask"][i]] * np.sqrt(th)
        u = rng.normal(0, 0.7, 7)
        val, J = curve(u, th, k, k >= 0)
        assert np.allclose(val, M.price(u, th, k), atol=1e-12)
        num = np.stack([(curve(u + h, th, k, k >= 0)[0] - curve(u - h, th, k, k >= 0)[0]) / 2e-6 for h in 1e-6 * np.eye(7)], 1)
        worst = max(worst, float(np.abs(num - J).max() / max(np.abs(num).max(), 1e-12)))
    return worst


def main():
    warnings.filterwarnings("ignore"); np.seterr(all="ignore")
    res = dict(derivative_error=check_derivatives(P.load("NIFTY", "test")))
    print("largest relative derivative error", res["derivative_error"], flush=True)
    for sym in SYMS:
        d = P.load(sym, "test"); masks = R.strike_holdout(d)
        idx = np.random.default_rng(0).choice(len(d["theta"]), min(200, len(d["theta"])), replace=False)
        args = lambda i: (d["z"][i][masks["fit"][i]], d["y"][i][masks["fit"][i]], d["theta"][i])
        out = {}
        for name, f in (("svi", lambda i: SVI.svi_repaired(*args(i), 1)),
                        ("lite", lambda i: fit("lite", *args(i), int(i))), ("blend", lambda i: fit("blend", *args(i), int(i)))):
            t = time.perf_counter()
            for i in idx:
                f(i)
            out[name] = dict(ms=round(1000 * (time.perf_counter() - t) / len(idx), 1))
        for name in ("blend", "lite"):
            with fork_context().Pool(8) as pool:
                U = pool.map(job, [(name, *args(i), i) for i in range(len(d["theta"]))], chunksize=8)
            pred = np.array([M.model_sqrt_y(u, th, z) for u, th, z in zip(U, d["theta"], d["z"])])
            for side in ("interp", "wing"):
                e = M.rmse(pred, d, masks[side]); out[name][side] = round(float(100 * np.median(e[np.isfinite(e)])), 3)
        res[sym] = out
        print(sym, json.dumps(out), flush=True)
    (ROOT / "results/blend_full/blend_jac.json").write_text(json.dumps(res, indent=1))
    runlog.log("blend_jac", {}, res)


def one_seed():
    """Blend with a single start, timed and scored like the others."""
    warnings.filterwarnings("ignore"); np.seterr(all="ignore")
    res = {}
    for sym in SYMS:
        d = P.load(sym, "test"); masks = R.strike_holdout(d)
        idx = np.random.default_rng(0).choice(len(d["theta"]), min(200, len(d["theta"])), replace=False)
        args = lambda i: (d["z"][i][masks["fit"][i]], d["y"][i][masks["fit"][i]], d["theta"][i])
        t = time.perf_counter()
        for i in idx:
            fit("lightest", *args(i), int(i))
        out = dict(ms=round(1000 * (time.perf_counter() - t) / len(idx), 1))
        with fork_context().Pool(8) as pool:
            U = pool.map(job, [("lightest", *args(i), i) for i in range(len(d["theta"]))], chunksize=8)
        pred = np.array([M.model_sqrt_y(u, th, z) for u, th, z in zip(U, d["theta"], d["z"])])
        for side in ("interp", "wing"):
            e = M.rmse(pred, d, masks[side]); out[side] = round(float(100 * np.median(e[np.isfinite(e)])), 3)
        res[sym] = out
        print(sym, json.dumps(out), flush=True)
    (ROOT / "results/blend_full/blend_one_seed.json").write_text(json.dumps(res, indent=1))
    runlog.log("blend_one_seed", {}, res)


if __name__ == "__main__":
    one_seed() if "one" in sys.argv else main()
