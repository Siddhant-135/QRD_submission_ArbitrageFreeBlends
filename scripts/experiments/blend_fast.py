"""Faster fits of the same blend. The slow part is inverting price to volatility inside every residual.
vega: residual = (model price - market price) / Black vega, which approximates the volatility error with no inversion.

Usage: blend_fast.py val | time | test VARIANT
"""
import json, os, sys, time, warnings
os.environ["OMP_NUM_THREADS"] = "1"
import multiprocessing as mp
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT / "scripts/experiments")]
import two_ssvi_mixture as M
from smilekan.parallel import fork_context
from smilekan import data as R, runlog

STARTS = [np.array(v, float) for v in ([0, -.3, -1, 0, .3, -1, 0], [-.3, -.5, -.5, .6, 0, -2, .5], [-1, 0, 0, .3, -.3, -1.5, -1])]
VARIANTS = dict(vega8=(8, 0), vega3=(3, 0), vega3p=(3, 8), vega1=(1, 0), vega1p=(1, 8))   # (starts, polish evaluations)


def fit(variant, z, y, th, seed):
    n, polish = VARIANTS[variant]
    k = z * np.sqrt(th); s = np.sqrt(y)
    target = M.otm(k, y * th)
    d1 = -k / (s * np.sqrt(th)) + s * np.sqrt(th) / 2
    wgt = 1 / (np.maximum(np.exp(-d1 ** 2 / 2) / np.sqrt(2 * np.pi), 1e-3) * np.sqrt(th))
    res = lambda u: (M.price(u, th, k) - target) * wgt
    lo, hi = M.CLIP[:, 0], M.CLIP[:, 1]
    rng = np.random.default_rng(seed)
    starts = (STARTS + [STARTS[0] + rng.normal(0, [.6, .8, 1.2, .6, .8, 1.2, 1]) for _ in range(5)])[:n]
    best = min((least_squares(res, np.clip(u, lo, hi), bounds=(lo, hi), max_nfev=60) for u in starts), key=lambda r: r.cost)
    if polish:
        best = least_squares(lambda u: M.model_sqrt_y(u, th, z) - s, best.x, bounds=(lo, hi), max_nfev=polish)
    return best.x


def job(a):
    return fit(*a)


def score(split, variants, syms):
    out = {}
    for sym in syms:
        data = R.load_slices(sym)
        d = R.subset(data, R.day_split(data)[split]); masks = R.strike_holdout(d)
        base = np.load(ROOT / f"results/mixture/{sym}_{split}.npz"); assert (base["date"] == d["date"]).all()
        for v in variants:
            jobs = [(v, d["z"][i][masks["fit"][i]], d["y"][i][masks["fit"][i]], d["theta"][i], i) for i in range(len(d["theta"]))]
            with fork_context().Pool(8) as pool:
                U = pool.map(job, jobs, chunksize=8)
            pred = np.array([M.model_sqrt_y(u, th, z) for u, th, z in zip(U, d["theta"], d["z"])])
            for s in ("interp", "wing"):
                e = M.rmse(pred, d, masks[s]); ref, svi = base[f"mix_{s}"], base[f"svi_{s}"]
                ok = np.isfinite(e) & np.isfinite(svi)
                out.setdefault(sym, {}).setdefault(v, {})[s] = dict(
                    median=round(float(100 * np.median(e[ok])), 3), ratio_vs_svi=round(float(np.median(e[ok] / svi[ok])), 3),
                    full_blend_median=round(float(100 * np.median(ref[ok])), 3))
            print(sym, v, json.dumps(out[sym][v]), flush=True)
    return out


def timing():
    data = R.load_slices("NIFTY"); d = R.subset(data, R.day_split(data)["test"])
    idx = np.random.default_rng(0).choice(len(d["theta"]), min(200, len(d["theta"])), replace=False)
    out = {}
    for v in VARIANTS:
        t = time.perf_counter()
        for i in idx:
            m = d["mask"][i]; fit(v, d["z"][i][m], d["y"][i][m], d["theta"][i], int(i))
        out[v] = round((time.perf_counter() - t) / len(idx), 4)
        print(v, out[v], flush=True)
    return out


if __name__ == "__main__":
    warnings.filterwarnings("ignore"); np.seterr(all="ignore")
    mode = sys.argv[1]
    if mode == "time":
        res = timing()
    elif mode == "val":
        res = score("val", list(VARIANTS), ("NIFTY", "BANKNIFTY"))
    else:
        res = score("test", sys.argv[2:], ("NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY"))
    (ROOT / f"results/practical/blend_fast_{mode}.json").write_text(json.dumps(res, indent=1))
    runlog.log("blend_fast", dict(mode=mode), res)
