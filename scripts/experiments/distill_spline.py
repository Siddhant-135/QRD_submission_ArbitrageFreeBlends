"""Distil the two-SSVI price blend into ONE constrained convex call-price spline, the way distill_ssvi.py does for SSVI.

The spline (fit_price_splines.convex_fit: 8 cubic B-spline coefficients, linear constraints for convexity, slope in
[-1, 0] and price bounds, exponential tails) has no butterfly arbitrage for any coefficients, like the SSVI slice.
Targets, as in distill_ssvi.py (same grid: 200 log-strikes over the fit range extended by 30% each side):
  mkt       market fit quotes only (the plain spline baseline of combine_slices.py)
  grid      the blend's call prices on the grid only
  both_L    quotes + grid, grid weight L times the quotes' total weight
Same vega weights as combine_slices.py. Scored on the usual strike holdout against the blend, and side by side with the
single-SSVI distillation (results/distill/{SYM}_{split}.npz, same smiles and holdout).

Usage: distill_spline.py val|test [SYM ...]   (SPY: pass spy SPY; scored on SPY 2022)
"""
import os, sys
os.environ["OMP_NUM_THREADS"] = "1"
if sys.platform == "darwin" and "DYLD_FALLBACK_LIBRARY_PATH" not in os.environ:
    os.environ["DYLD_FALLBACK_LIBRARY_PATH"] = "/opt/homebrew/lib:/usr/lib"
    os.execv(sys.executable, [sys.executable, *sys.argv])
import json, multiprocessing as mp, warnings
from pathlib import Path
import numpy as np
from scipy.stats import norm
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT / "scripts/experiments")]
import two_ssvi_mixture as M
import blend_fast as F
import practical_metrics as P
from smilekan.parallel import fork_context
from smilekan import data as R, evalstats as E, runlog
from smilekan.finance import black_price

CPS = P.CPS
OUT = ROOT / "results/distill"
LAMBDAS = (0.5, 1.0, 2.0)
VARIANTS = ("mkt", "grid") + tuple(f"both_{l}" for l in LAMBDAS)
CTX = {}


def weights(x, w, th):
    d1 = -np.log(x) / np.sqrt(w) + np.sqrt(w) / 2
    return 1 / (np.maximum(norm.pdf(d1), 1e-3) * np.sqrt(th))


def spline(x, c, wg, th):
    o = np.argsort(x); x, c, wg = x[o], c[o], wg[o]
    keep = np.r_[True, np.diff(x) > 1e-9]
    beta, rng, ok, _ = CPS.convex_fit(x[keep], c[keep], wg[keep], th)
    return beta, rng


def fit_one(i):
    d, masks = CTX["d"], CTX["masks"]
    th = d["theta"][i]; m = masks["fit"][i]
    z, y = d["z"][i][m], d["y"][i][m]
    k = z * np.sqrt(th)
    U = F.fit("vega8", z, y, th, i)
    lo, hi = k.min(), k.max(); pad = 0.3 * (hi - lo)
    kg = np.linspace(lo - pad, hi + pad, 200); xg = np.exp(kg)
    cg = M.price(U, th, kg) + np.maximum(1 - xg, 0)                      # blend call price
    wg_var = M.implied_w(kg, np.maximum(cg - np.maximum(1 - xg, 0), 1e-14))
    xq = np.exp(k); wq_var = y * th
    cq = black_price(1.0, xq, wq_var, True)
    Wq, Wg = weights(xq, wq_var, th), weights(xg, wg_var, th)
    out = {"blend": U}
    for v in VARIANTS:
        if v == "mkt":
            args = (xq, cq, Wq)
        elif v == "grid":
            args = (xg, cg, Wg)
        else:
            sc = np.sqrt(float(v.split("_")[1]) * len(xq) / len(xg))
            args = (np.r_[xq, xg], np.r_[cq, cg], np.r_[Wq, Wg * sc])
        out[v] = spline(*args, th)
    return out, kg


def eval_one(i):
    d, masks = CTX["d"], CTX["masks"]; F_ = CTX["fits"][i]; th = d["theta"][i]
    err = {}
    for s in ("interp", "wing"):
        hm = masks[s][i]
        if not hm.any():
            err[s] = {n: np.nan for n in ("blend",) + VARIANTS}; continue
        x = np.exp(d["z"][i][hm] * np.sqrt(th)); k = np.log(x); yh = d["y"][i][hm]
        e = {"blend": E.price_relative_vol_rmse(M.price(F_["blend"], th, k) + np.maximum(1 - x, 0), x, th, yh)[0]}
        for v in VARIANTS:
            e[v] = E.price_relative_vol_rmse(CPS.convex_eval(*F_[v], x), x, th, yh)[0]
        err[s] = e
    kg = CTX["grids"][i]
    yb = M.implied_w(kg, np.maximum(M.price(F_["blend"], th, kg), 1e-14))
    g = np.linspace(1e-6, 2 * np.exp(kg.max()), 2001)
    fid, bad = {}, {}
    for v in VARIANTS:
        cv = CPS.convex_eval(*F_[v], np.exp(kg))
        yv = M.implied_w(kg, np.maximum(cv - np.maximum(1 - np.exp(kg), 0), 1e-14))
        fid[v] = float(np.sqrt(np.mean((np.sqrt(yv / th) - np.sqrt(yb / th)) ** 2)))
        bad[v] = CPS.CP.static_grid_violation_count(g, CPS.convex_eval(*F_[v], g)) > 0
    return err, fid, bad


def run(split, syms):
    res = {}
    for sym in syms:
        if sym == "SPY":   # SPY 2022, the split the paper uses for SPY; the split argument is not used
            data = dict(np.load(ROOT / "results/spy/SPY.npz"))
            d = R.subset(data, data["date"] >= np.datetime64("2022-01-01"))
        else:
            data = R.load_slices(sym)
            d = R.subset(data, R.day_split(data)[split])
        masks = R.strike_holdout(d)
        CTX.clear(); CTX.update(d=d, masks=masks)
        ctx = fork_context()
        with ctx.Pool(8) as pool:
            out = pool.map(fit_one, range(len(d["theta"])), chunksize=8)
        CTX["fits"] = [o[0] for o in out]; CTX["grids"] = [o[1] for o in out]
        with ctx.Pool(8) as pool:
            ev = pool.map(eval_one, range(len(d["theta"])), chunksize=8)
        names = ("blend",) + VARIANTS
        arr = {s: {n: np.array([e[0][s][n] for e in ev]) for n in names} for s in ("interp", "wing")}
        fid = {v: np.array([e[1][v] for e in ev]) for v in VARIANTS}
        bad = {v: np.array([e[2][v] for e in ev]) for v in VARIANTS}
        np.savez_compressed(OUT / f"spline_{sym}_{split}.npz", date=d["date"],
                            **{f"err_{s}_{n}": arr[s][n] for s in arr for n in names},
                            **{f"fid_{v}": fid[v] for v in VARIANTS}, **{f"bad_{v}": bad[v] for v in VARIANTS})
        ssvi = np.load(OUT / f"{sym}_{split}.npz") if (OUT / f"{sym}_{split}.npz").exists() else None
        r = {}
        for s in ("interp", "wing"):
            a = arr[s]; ok = np.all([np.isfinite(a[n]) for n in names], axis=0)
            med = {n: float(np.median(a[n][ok])) for n in names}
            r[s] = {}
            for n in names:
                r[s][n] = dict(median=round(100 * med[n], 3), ratio_vs_blend=round(float(np.median(a[n][ok] / a["blend"][ok])), 3),
                               win_vs_mkt=round(float(np.mean(a[n][ok] < a["mkt"][ok])), 3))
                if n not in ("blend", "mkt"):
                    gain = med["mkt"] - med["blend"]
                    r[s][n]["retained_gain"] = round((med["mkt"] - med[n]) / gain, 3) if gain > 0 else None
                if ssvi is not None and n != "blend":
                    sv = ssvi[f"err_{s}_{n}"]; o2 = ok & np.isfinite(sv)
                    r[s][n]["median_ratio_vs_single_ssvi"] = round(float(np.median(a[n][o2] / sv[o2])), 3)
            r[s]["n"] = int(ok.sum())
        r["fidelity_to_blend_median"] = {v: round(float(100 * np.nanmedian(fid[v])), 3) for v in VARIANTS}
        r["grid_violating_pct"] = {v: round(float(100 * bad[v].mean()), 2) for v in VARIANTS}
        res[sym] = r
        print(sym, split, json.dumps(r), flush=True)
    (OUT / f"summary_spline_{split}_{'_'.join(syms)}.json").write_text(json.dumps(res, indent=1))
    runlog.log("distill_spline", dict(split=split, syms=list(syms)), res)


if __name__ == "__main__":
    warnings.filterwarnings("ignore"); np.seterr(all="ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    run(sys.argv[1], tuple(sys.argv[2:]) or ("NIFTY", "BANKNIFTY"))
