"""Distil the two-SSVI price blend into ONE SSVI slice, and measure what the compression costs.

1. Fit the blend (blend_fast `vega8`, fit quotes only).
2. Fit one SSVI slice (3 parameters, Gatheral-Jacquier constraints hard) to
     mkt        the market fit quotes only (the plain SSVI baseline)
     grid       the blend's prices on a dense strike grid only (pure distillation)
     both_L     the market fit quotes + the blend's grid prices; grid weight L times the quotes' total weight
   Same vega-weighted price residual, starts and bounds as ablation_baselines.py `ssvi`.
   Grid: 200 log-strikes over the fit-quote range extended by 30% of that range on each side (fixed in advance;
   the held-out wing quotes lie just beyond the fit range, so the blend's own extrapolation is what is distilled).
3. Score on the usual strike holdout (interp, wing): blend, mkt, grid, both_L. Also the distilled curve's distance
   to the blend on the grid (relative vol RMSE), grid-check violations, and the share of the blend's gain over the
   plain SSVI fit that the distilled curve keeps:  retained = (err_mkt - err_x) / (err_mkt - err_blend), per split, on medians.

An empirical question: the blend does not collapse to SSVI in general, so nothing here assumes it does.
Usage: distill_ssvi.py val|test [SYM ...]   (SPY: pass spy SPY; scored on SPY 2022)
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
import blend_fast as F
import practical_metrics as P
import ablation_baselines as AB
from smilekan.parallel import fork_context
from smilekan import data as R, evalstats as E, runlog

OUT = ROOT / "results/distill"
LAMBDAS = (0.5, 1.0, 2.0)
VARIANTS = ("mkt", "grid") + tuple(f"both_{l}" for l in LAMBDAS)
SSVI_BASE, SSVI_BOUND = AB.MODELS["ssvi"][1], AB.MODELS["ssvi"][2]
CTX = {}


def vega_weight(k, y, th):
    s = np.sqrt(y)
    d1 = -k / (s * np.sqrt(th)) + s * np.sqrt(th) / 2
    return 1 / (np.maximum(np.exp(-d1 ** 2 / 2) / np.sqrt(2 * np.pi), 1e-3) * np.sqrt(th))


def fit_one(i):
    d, masks = CTX["d"], CTX["masks"]
    th = d["theta"][i]; m = masks["fit"][i]
    z, y = d["z"][i][m], d["y"][i][m]
    k = z * np.sqrt(th)
    U = F.fit("vega8", z, y, th, i)                                     # the blend
    # dense grid, blend prices -> implied variance -> vega weights
    lo, hi = k.min(), k.max(); pad = 0.3 * (hi - lo)
    kg = np.linspace(lo - pad, hi + pad, 200)
    pg = M.price(U, th, kg)                                              # OTM price per unit forward
    yg = M.implied_w(kg, np.maximum(pg, 1e-14)) / th
    wq, wg = vega_weight(k, y, th), vega_weight(kg, yg, th)
    tq = M.otm(k, y * th)
    rng = np.random.default_rng(i)
    starts = [SSVI_BASE] + [SSVI_BASE + rng.normal(0, 0.8, 3) for _ in range(7)]
    out = {"blend": U}
    for v in VARIANTS:
        if v == "mkt":
            kk, tt, ww = k, tq, wq
        elif v == "grid":
            kk, tt, ww = kg, pg, wg
        else:
            lam = float(v.split("_")[1])
            sc = np.sqrt(lam * len(k) / len(kg))                         # grid mass = lam x quote mass
            kk, tt, ww = np.r_[k, kg], np.r_[tq, pg], np.r_[wq, wg * sc]
        res = lambda u: (AB.ssvi_price(u, th, kk) - tt) * ww
        best = min((least_squares(res, np.clip(u0, -SSVI_BOUND, SSVI_BOUND), bounds=(-SSVI_BOUND, SSVI_BOUND), max_nfev=60)
                    for u0 in starts), key=lambda r: r.cost)
        out[v] = best.x
    return out, kg


def eval_one(i):
    d, masks = CTX["d"], CTX["masks"]; P_ = CTX["fits"][i]
    th = d["theta"][i]
    err = {}
    for s in ("interp", "wing"):
        hm = masks[s][i]
        if not hm.any():
            err[s] = {n: np.nan for n in ("blend",) + VARIANTS}; continue
        x = np.exp(d["z"][i][hm] * np.sqrt(th)); k = np.log(x); yh = d["y"][i][hm]
        e = {"blend": E.price_relative_vol_rmse(M.price(P_["blend"], th, k) + np.maximum(1 - x, 0), x, th, yh)[0]}
        for v in VARIANTS:
            e[v] = E.price_relative_vol_rmse(AB.ssvi_price(P_[v], th, k) + np.maximum(1 - x, 0), x, th, yh)[0]
        err[s] = e
    # fidelity to the blend on the grid, and butterfly check of each distilled curve
    kg = CTX["grids"][i]; xg = np.exp(kg)
    yb = M.implied_w(kg, np.maximum(M.price(P_["blend"], th, kg), 1e-14))
    fid, bad = {}, {}
    g = np.linspace(1e-6, 2 * xg.max(), 2001)
    for v in VARIANTS:
        yv = M.implied_w(kg, np.maximum(AB.ssvi_price(P_[v], th, kg), 1e-14))
        fid[v] = float(np.sqrt(np.mean((np.sqrt(yv / th) - np.sqrt(yb / th)) ** 2)))
        c = AB.ssvi_price(P_[v], th, np.log(g)) + np.maximum(1 - g, 0)
        bad[v] = P.CPS.CP.static_grid_violation_count(g, c) > 0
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
        np.savez_compressed(OUT / f"{sym}_{split}.npz", date=d["date"],
                            **{f"params_{n}": np.array([f[n] for f in CTX["fits"]]) for n in names},
                            **{f"err_{s}_{n}": arr[s][n] for s in arr for n in names},
                            **{f"fid_{v}": fid[v] for v in VARIANTS}, **{f"bad_{v}": bad[v] for v in VARIANTS})
        r = {}
        for s in ("interp", "wing"):
            a = arr[s]; ok = np.all([np.isfinite(a[n]) for n in names], axis=0)
            med = {n: float(np.median(a[n][ok])) for n in names}
            r[s] = {}
            for n in names:
                r[s][n] = dict(median=round(100 * med[n], 3),
                               ratio_vs_blend=round(float(np.median(a[n][ok] / a["blend"][ok])), 3),
                               win_vs_mkt=round(float(np.mean(a[n][ok] < a["mkt"][ok])), 3))
                if n not in ("blend", "mkt"):
                    gain = med["mkt"] - med["blend"]
                    r[s][n]["retained_gain"] = round((med["mkt"] - med[n]) / gain, 3) if gain > 0 else None
            r[s]["n"] = int(ok.sum())
        r["fidelity_to_blend_median"] = {v: round(float(100 * np.nanmedian(fid[v])), 3) for v in VARIANTS}
        r["grid_violating_pct"] = {v: round(float(100 * bad[v].mean()), 2) for v in VARIANTS}
        res[sym] = r
        print(sym, split, json.dumps(r), flush=True)
    (OUT / f"summary_{split}_{'_'.join(syms)}.json").write_text(json.dumps(res, indent=1))
    runlog.log("distill_ssvi", dict(split=split, syms=list(syms)), res)


if __name__ == "__main__":
    warnings.filterwarnings("ignore"); np.seterr(all="ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    run(sys.argv[1], tuple(sys.argv[2:]) or ("NIFTY", "BANKNIFTY"))
