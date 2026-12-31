"""One-off: average other pairs of curves the way the blend averages two SSVI slices.

svi_svi (11 parameters), hyp_hyp (two symmetric hyperbolae without a linear term, 9), svi_ssvi (9), ssvi3 (three
SSVI slices, 11), ssvi_var (two SSVI slices averaged in total variance instead of price, 7). Same residual, holdout,
number of starts and evaluation limit as the blend. Also reports the share of fitted curves with butterfly arbitrage.
"""
import os, sys
os.environ["OMP_NUM_THREADS"] = "1"
if sys.platform == "darwin" and "DYLD_FALLBACK_LIBRARY_PATH" not in os.environ:
    os.environ["DYLD_FALLBACK_LIBRARY_PATH"] = "/opt/homebrew/lib:/usr/lib"
    os.execv(sys.executable, [sys.executable, *sys.argv])
import json, multiprocessing as mp, warnings
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT / "scripts/experiments")]
import two_ssvi_mixture as M
import practical_metrics as P
from smilekan.parallel import fork_context
from smilekan import data as R, runlog

SYMS = ("NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY", "SPY")
sig = lambda x: 1 / (1 + np.exp(-x))


def svi_w(u, th, k, sym=False):
    """Raw SVI in units of the at-the-money variance; sym drops the linear term."""
    a, lb = u[0], u[1]; rho = 0.0 if sym else 0.999 * np.tanh(u[2])
    m, ls = u[-2], u[-1]; x = k / np.sqrt(th) - m
    return th * np.maximum(a + np.exp(lb) * (rho * x + np.sqrt(x * x + np.exp(2 * ls))), 1e-8)


def ssvi_w(u, th, k):
    a = th * np.exp(u[0]); rho = 0.999 * np.tanh(u[1]); s = a * (1 + abs(rho))
    phi = 0.999 * min(4 / s, 2 / np.sqrt(s)) * sig(u[2])
    return a / 2 * (1 + rho * phi * k + np.sqrt((phi * k + rho) ** 2 + 1 - rho * rho))


def mix(parts, weights, k):
    return sum(p * M.otm(k, w) for p, w in zip(weights, parts))


def two(f, g, n, m):
    return lambda u, th, k: mix((f(u[:n], th, k), g(u[n:n + m], th, k)), (sig(u[-1]), 1 - sig(u[-1])), k)


def ssvi3(u, th, k):
    p = np.exp(np.r_[u[9:], 0]); p /= p.sum()
    return mix([ssvi_w(u[j:j + 3], th, k) for j in (0, 3, 6)], p, k)


def ssvi_var(u, th, k):
    return M.otm(k, sig(u[6]) * ssvi_w(u[:3], th, k) + (1 - sig(u[6])) * ssvi_w(u[3:6], th, k))


hyp = lambda u, th, k: svi_w(u, th, k, sym=True)
SVI0 = [0.6, -1.2, -0.3, 0.0, 0.0]; SVI1 = [0.6, -1.2, 0.3, 0.0, 0.0]
SB = [(-2, 3), (-7, 2), (-4, 4), (-5, 5), (-4, 3)]; HB = [SB[0], SB[1], SB[3], SB[4]]
S0, S1, SSB = [0.0, -0.3, -1.0], [0.0, 0.3, -1.0], [(-4, 4), (-3.5, 3.5), (-12, 12)]
W = [(-6, 6)]
MODELS = dict(
    svi_svi=(two(svi_w, svi_w, 5, 5), SVI0 + SVI1 + [0], SB * 2 + W),
    hyp_hyp=(two(hyp, hyp, 4, 4), [0.6, -1.2, -0.7, 0.0, 0.6, -1.2, 0.7, 0.0, 0], HB * 2 + W),
    svi_ssvi=(two(svi_w, ssvi_w, 5, 3), SVI0 + S1 + [0], SB + SSB + W),
    ssvi3=(ssvi3, S0 + S1 + [-0.5, 0.0, -2.0] + [0, 0], SSB * 3 + W * 2),
    ssvi_var=(ssvi_var, S0 + S1 + [0], SSB * 2 + W))


def fit(args):
    name, z, y, th, seed = args
    price, base, bounds = MODELS[name]
    base = np.array(base, float); lo, hi = np.array(bounds, float).T
    k = z * np.sqrt(th); s = np.sqrt(y)
    target = M.otm(k, y * th)
    d1 = -k / (s * np.sqrt(th)) + s * np.sqrt(th) / 2
    wgt = 1 / (np.maximum(np.exp(-d1 ** 2 / 2) / np.sqrt(2 * np.pi), 1e-3) * np.sqrt(th))
    res = lambda u: (price(u, th, k) - target) * wgt
    rng = np.random.default_rng(seed)
    starts = [base] + [base + rng.normal(0, 0.8, len(base)) for _ in range(7)]
    u = min((least_squares(res, np.clip(u, lo, hi), bounds=(lo, hi), max_nfev=60) for u in starts), key=lambda r: r.cost).x
    kmax = max(12 * np.sqrt(th), 1.5 * np.abs(z).max() * np.sqrt(th))
    x = np.linspace(np.exp(-min(kmax, 6)), np.exp(min(kmax, 6)), 6001)
    call = price(u, th, np.log(x)) + np.maximum(1 - x, 0)
    slope = np.diff(call) / np.diff(x)
    bad = bool((np.diff(slope) < -1e-7).any() or (slope < -1 - 1e-7).any() or (slope > 1e-7).any())
    return u, bad


def main():
    warnings.filterwarnings("ignore"); np.seterr(all="ignore")
    res = {}
    for sym in SYMS:
        d = P.load(sym, "test"); masks = R.strike_holdout(d)
        base = np.load(ROOT / f"results/blend_full/{sym}_test.npz"); assert (base["date"] == d["date"]).all()
        out = {"blend": {s: round(float(100 * np.nanmedian(base[f"blend_{s}"])), 3) for s in ("interp", "wing")},
               "svi": {s: round(float(100 * np.nanmedian(base[f"svi_{s}"])), 3) for s in ("interp", "wing")}}
        for name, (price, _, _) in MODELS.items():
            jobs = [(name, d["z"][i][masks["fit"][i]], d["y"][i][masks["fit"][i]], d["theta"][i], i) for i in range(len(d["theta"]))]
            with fork_context().Pool(8) as pool:
                got = pool.map(fit, jobs, chunksize=8)
            pred = []
            for (u, _), th, z in zip(got, d["theta"], d["z"]):
                k = z * np.sqrt(th)
                pred.append(np.sqrt(M.implied_w(k, price(u, th, k)) / th))
            out[name] = {}
            for side in ("interp", "wing"):
                e = M.rmse(np.array(pred), d, masks[side]); out[name][side] = round(float(100 * np.median(e[np.isfinite(e)])), 3)
            out[name]["arbitrage_pct"] = round(float(100 * np.mean([b for _, b in got])), 1)
            print(sym, name, json.dumps(out[name]), flush=True)
        res[sym] = out
        print(sym, "blend", out["blend"], "svi", out["svi"], flush=True)
    (ROOT / "results/blend_full/other_blends.json").write_text(json.dumps(res, indent=1))
    runlog.log("other_blends", {}, res)


if __name__ == "__main__":
    main()
