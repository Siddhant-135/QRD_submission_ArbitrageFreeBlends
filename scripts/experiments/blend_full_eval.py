"""Every paper test for the two fast blends: `blend` (vega residual, 8 starts) and `lite` (3 starts).

2026 (four NSE indices) and SPY 2022: strike holdout, >40 quotes, grid check, blend + spline (0.75).
NIFTY / BANKNIFTY 2023 to June 2025: strike holdout (never scored with any blend before).
2026 NSE: next-day error, day-to-day movement, calendar arbitrage, against the stored SVI results.
"""
import os, sys
os.environ["OMP_NUM_THREADS"] = "1"
if sys.platform == "darwin" and "DYLD_FALLBACK_LIBRARY_PATH" not in os.environ:
    os.environ["DYLD_FALLBACK_LIBRARY_PATH"] = "/opt/homebrew/lib:/usr/lib"
    os.execv(sys.executable, [sys.executable, *sys.argv])
import json, multiprocessing as mp, warnings
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT / "scripts/experiments")]
import two_ssvi_mixture as M
import blend_fast as F
import practical_metrics as P
from smilekan.parallel import fork_context
from smilekan import data as R, fit as L, extract as X, discover as D, evalstats as E, runlog

OUT = ROOT / "results/blend_full"
VAR = dict(blend="vega8", lite="vega3")
CTX = {}


def fit_all(d, mask):
    jobs = lambda v: [(v, d["z"][i][mask[i]], d["y"][i][mask[i]], d["theta"][i], i) for i in range(len(d["theta"]))]
    with fork_context().Pool(8) as pool:
        return {n: np.array(pool.map(F.job, jobs(v), chunksize=8)) for n, v in VAR.items()}


def extra_one(i):
    """Blend + spline errors and grid violations of each variant for smile i."""
    d, masks, U = CTX["d"], CTX["masks"], CTX["U"]
    th = d["theta"][i]; m = masks["fit"][i]
    beta, rng = P.cps_fit(d["z"][i][m], d["y"][i][m], th)
    err = np.full((2, 2), np.nan); bad = []
    g = np.linspace(1e-6, 2 * np.exp(d["z"][i][d["mask"][i]].max() * np.sqrt(th)), 2001)
    for j, n in enumerate(VAR):
        for s, name in enumerate(("interp", "wing")):
            hm = masks[name][i]
            if hm.any():
                k = d["z"][i][hm] * np.sqrt(th); x = np.exp(k)
                c = 0.75 * (M.price(U[n][i], th, k) + np.maximum(1 - x, 0)) + 0.25 * P.CPS.convex_eval(beta, rng, x)
                err[j, s] = E.price_relative_vol_rmse(c, x, th, d["y"][i][hm])[0]
        k = np.log(g)
        blend = M.price(U[n][i], th, k) + np.maximum(1 - g, 0)
        bad += [P.CPS.CP.static_grid_violation_count(g, blend) > 0,
                P.CPS.CP.static_grid_violation_count(g, 0.75 * blend + 0.25 * P.CPS.convex_eval(beta, rng, g)) > 0]
    return err, bad


def stats(v, base, keep):
    ok = np.isfinite(v) & np.isfinite(base) & keep
    return dict(n=int(ok.sum()), median=round(float(100 * np.median(v[ok])), 3), mean=round(float(100 * v[ok].mean()), 3),
                ratio=round(float(np.median(v[ok] / base[ok])), 3), win=round(float(np.mean(v[ok] < base[ok])), 3),
                svi_median=round(float(100 * np.median(base[ok])), 3))


def holdout(sym, split, d, base, spline):
    masks = R.strike_holdout(d)
    U = fit_all(d, masks["fit"])
    pred = {n: np.array([M.model_sqrt_y(u, th, z) for u, th, z in zip(U[n], d["theta"], d["z"])]) for n in VAR}
    out = dict(smiles=int(len(d["theta"])))
    errs = {}
    if spline:
        CTX.update(d=d, masks=masks, U=U)
        with fork_context().Pool(8) as pool:
            ex = pool.map(extra_one, range(len(d["theta"])), chunksize=8)
        E2 = np.array([e[0] for e in ex]); bad = np.array([e[1] for e in ex])
        for j, n in enumerate(VAR):
            out[f"{n}_grid_violating"] = int(bad[:, 2 * j].sum()); out[f"{n}_spline_grid_violating"] = int(bad[:, 2 * j + 1].sum())
    dense = d["mask"].sum(1) > 40; every = np.ones(len(dense), bool)
    for s, name in enumerate(("interp", "wing")):
        e = {n: M.rmse(pred[n], d, masks[name]) for n in VAR}
        e["hh"] = base[f"hh_{name}"]
        if spline:
            e.update({f"{n}_spline": E2[:, j, s] for j, n in enumerate(VAR)})
        svi = base[f"svi_{name}"]
        out[name] = {n: dict(all=stats(v, svi, every), dense=stats(v, svi, dense)) for n, v in e.items()}
        errs.update({f"{n}_{name}": v for n, v in e.items()})
        errs[f"svi_{name}"] = svi
    np.savez_compressed(OUT / f"{sym}_{split}.npz", date=d["date"], **errs, **{f"U_{n}": U[n] for n in VAR})
    return out


def past(sym):
    """2023-01 to 2025-06, with SVI and two-hyperbola fitted here by the same routine as everywhere else."""
    data = R.load_slices(sym)
    d = R.subset(data, (data["date"] >= np.datetime64("2023-01-01")) & (data["date"] <= np.datetime64("2025-06-30")))
    masks = R.strike_holdout(d); fit_d = dict(d, mask=masks["fit"])
    base = {}
    for name, fam in (("svi", L.SVI), ("hh", X.family(["hyp", "hyp"]))):
        p = P.parametric(fam, fit_d)
        for s in ("interp", "wing"):
            base[f"{name}_{s}"] = D.slice_rmse(fam, p, dict(d, mask=masks[s]))
    return holdout(sym, "past", d, base, spline=False)


def pair_one(args):
    i, j = args
    d = CTX["d"]; m = d["mask"][j]
    z, y = d["z"][j][m], d["y"][j][m]; zp = d["z"][i][d["mask"][i]]
    inside = (z >= zp.min()) & (z <= zp.max())
    if inside.sum() < 5:
        return None
    g = np.linspace(max(zp.min(), z.min()), min(zp.max(), z.max()), 101)
    out = []
    for n in VAR:
        U = CTX["U"][n]
        prev = M.model_sqrt_y(U[i], d["theta"][i], z[inside])
        mv = M.model_sqrt_y(U[i], d["theta"][i], g) - M.model_sqrt_y(U[j], d["theta"][j], g)
        out.append((np.sqrt(np.mean((prev - np.sqrt(y[inside])) ** 2)), np.sqrt(np.mean(mv ** 2))))
    return i, out


def calendar_one(args):
    i, j = args
    d = CTX["d"]
    ki = d["z"][i][d["mask"][i]] * np.sqrt(d["theta"][i]); kj = d["z"][j][d["mask"][j]] * np.sqrt(d["theta"][j])
    lo, hi = max(ki.min(), kj.min()), min(ki.max(), kj.max())
    if not lo < hi:
        return None
    k = np.linspace(lo, hi, 101); out = []
    for n in VAR:
        w = [M.model_sqrt_y(CTX["U"][n][s], d["theta"][s], k / np.sqrt(d["theta"][s])) ** 2 * d["theta"][s] for s in (i, j)]
        out.append(bool((w[1] < w[0] - 1e-6).any()))
    return out


def forward(sym):
    d = P.load(sym, "test")
    CTX.clear(); CTX.update(d=d, U=fit_all(d, d["mask"]))
    days = np.unique(d["date"]); where = {(a, b): i for i, (a, b) in enumerate(zip(d["date"], d["expiry"]))}
    pairs = [(i, where[(days[t + 1], e)]) for t in range(len(days) - 1)
             for i, e in zip(np.flatnonzero(d["date"] == days[t]), d["expiry"][d["date"] == days[t]]) if (days[t + 1], e) in where]
    cal = []
    for day in days:
        idx = np.flatnonzero(d["date"] == day); idx = idx[np.argsort(d["expiry"][idx])]
        cal += list(zip(idx[:-1], idx[1:]))
    with fork_context().Pool(8) as pool:
        Pn = [r for r in pool.map(pair_one, pairs, chunksize=8) if r is not None]
        C = np.array([r for r in pool.map(calendar_one, cal, chunksize=8) if r is not None]).reshape(-1, len(VAR))
    old = np.load(ROOT / f"results/practical/full_{sym}.npz")
    assert len(Pn) == len(old["nextday"])
    V = np.array([r[1] for r in Pn]); svi_n, svi_m = old["nextday"][:, 0], old["move"][:, 0]
    out = dict(pairs=len(Pn))
    for j, n in enumerate(VAR):
        e, mv = V[:, j, 0], V[:, j, 1]
        out[n] = dict(nextday_median=round(float(100 * np.median(e)), 3), nextday_ratio=round(float(np.median(e / svi_n)), 3),
                      nextday_win=round(float(np.mean(e < svi_n)), 3), move_ratio=round(float(np.median(mv / svi_m)), 3),
                      calendar_violating_pct=round(float(100 * C[:, j].mean()), 2))
    return out


def main():
    warnings.filterwarnings("ignore"); np.seterr(all="ignore")
    OUT.mkdir(exist_ok=True)
    res = dict(holdout={}, past={}, forward={})
    for sym in P.SYMS + ("SPY",):
        d = P.load(sym, "test")
        base = np.load(ROOT / f"results/mixture/{sym}_{'spy' if sym == 'SPY' else 'test'}.npz")
        assert (base["date"] == d["date"]).all()
        res["holdout"][sym] = holdout(sym, "test", d, base, spline=True)
        print("holdout", sym, json.dumps(res["holdout"][sym]), flush=True)
    for sym in P.SYMS:
        res["forward"][sym] = forward(sym)
        print("forward", sym, json.dumps(res["forward"][sym]), flush=True)
    for sym in ("NIFTY", "BANKNIFTY"):
        res["past"][sym] = past(sym)
        print("past", sym, json.dumps(res["past"][sym]), flush=True)
    (OUT / "summary.json").write_text(json.dumps(res, indent=1))
    runlog.log("blend_full_eval", VAR, res)


if __name__ == "__main__":
    main()
