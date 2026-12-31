"""Desk-facing measures beyond same-day held-out error, and the SVI + price-spline mix.

holdout val|test   price mix a*SVI + (1-a)*CPS on the usual strike holdout (a = share of SVI).
                   Choose a on val (NIFTY, BANKNIFTY), then score test.
full               every model fitted to ALL quotes of each 2026 smile, then
                     nextday : yesterday's normalised shape y(z), against today's quotes of the same expiry
                     move    : RMS change of the fitted sqrt(y) between consecutive days on the common quoted range
                     calendar: share of same-day adjacent-expiry pairs where the longer expiry has less total variance
"""
import os, sys
os.environ.setdefault("OMP_NUM_THREADS", "1")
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
import fit_price_splines as CPS
from smilekan.parallel import fork_context
from smilekan import data as R, fit as L, extract as X, discover as D, baselines as B, evalstats as E, runlog
from smilekan.finance import black_price

OUT = ROOT / "results/practical"
SYMS = ("NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY")
HH = X.family(["hyp", "hyp"])
MODELS = ("svi", "hh", "mix", "cps", "comb", "cpsvi")
CTX = {}


def cps_fit(z, y, th):
    o = np.argsort(z); z, y = z[o], y[o]
    x = np.exp(z * np.sqrt(th)); w = y * th
    d1 = -np.log(x) / np.sqrt(w) + np.sqrt(w) / 2
    beta, rng, _, _ = CPS.convex_fit(x, black_price(1.0, x, w, True),
                                     1 / (np.maximum(norm.pdf(d1), 1e-3) * np.sqrt(th)), th)
    return beta, rng


def svi_call(p, th, x):
    z = np.log(x) / np.sqrt(th)
    w = np.maximum(L.SVI.fn(z[None], p[None])[0], 1e-10) * th
    return black_price(1.0, x, w, True)


def parametric(fam, fit_d):
    p = B.multistart_fit(fam, fit_d, n_extra=12, rounds=3, max_blocks=6)[0]
    return L.constrain(fam, p, fit_d, D.violations)[0]


def calls(i, x, weight):
    """Call prices per unit forward of every model at strikes x for smile i."""
    c = CTX; th = c["d"]["theta"][i]; k = np.log(x)
    out = dict(svi=svi_call(c["svi"][i], th, x), cps=CPS.convex_eval(*c["cps"][i], x))
    if "U" in c:
        out["hh"] = black_price(1.0, x, np.maximum(HH.fn((k / np.sqrt(th))[None], c["hh"][i][None])[0], 1e-10) * th, True)
        out["mix"] = M.price(c["U"][i], th, k) + np.maximum(1 - x, 0)
        out["comb"] = 0.75 * out["mix"] + 0.25 * out["cps"]
        out["cpsvi"] = weight * out["svi"] + (1 - weight) * out["cps"]
    return out


def shape(i, z, weight):
    """sqrt(y) of every model at normalised log-moneyness z."""
    th = CTX["d"]["theta"][i]; x = np.exp(z * np.sqrt(th))
    out = {}
    for m, c in calls(i, x, weight).items():
        k = np.log(x); otm = np.maximum(c - np.maximum(1 - x, 0), 1e-14)
        out[m] = np.sqrt(M.implied_w(k, otm) / th)
    for m, fam in (("svi", L.SVI), ("hh", HH)):          # exact formulas, no price inversion
        out[m] = np.sqrt(np.maximum(fam.fn(z[None], CTX[m][i][None])[0], 0))
    return out


def load(sym, split):
    if sym == "SPY":
        data = dict(np.load(ROOT / "results/spy/SPY.npz"))
        return R.subset(data, data["date"] >= np.datetime64("2022-01-01"))
    data = R.load_slices(sym)
    return R.subset(data, R.day_split(data)[split])


# ---------------------------------------------------------------- SVI + spline mix on the strike holdout
WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0)


def holdout_one(i):
    d, masks = CTX["d"], CTX["masks"]
    th = d["theta"][i]; m = masks["fit"][i]
    CTX.setdefault("cps", {})[i] = cps_fit(d["z"][i][m], d["y"][i][m], th)
    err = np.full((len(WEIGHTS), 2), np.nan)
    for s, name in enumerate(("interp", "wing")):
        hm = masks[name][i]
        if hm.any():
            x = np.exp(d["z"][i][hm] * np.sqrt(th))
            c = calls(i, x, 0)
            for j, a in enumerate(WEIGHTS):
                err[j, s] = E.price_relative_vol_rmse(a * c["svi"] + (1 - a) * c["cps"], x, th, d["y"][i][hm])[0]
    g = np.linspace(1e-6, 2 * np.exp(d["z"][i][d["mask"][i]].max() * np.sqrt(th)), 2001)
    c = calls(i, g, 0)
    bad = [CPS.CP.static_grid_violation_count(g, a * c["svi"] + (1 - a) * c["cps"]) > 0 for a in WEIGHTS]
    return err, bad


def holdout(split):
    res = {}
    for sym in (("NIFTY", "BANKNIFTY") if split == "val" else SYMS + ("SPY",)):
        d = load(sym, split); masks = R.strike_holdout(d)
        CTX.clear(); CTX.update(d=d, masks=masks, svi=parametric(L.SVI, dict(d, mask=masks["fit"])))
        with fork_context().Pool(8) as pool:
            out = pool.map(holdout_one, range(len(d["theta"])), chunksize=8)
        err = np.array([o[0] for o in out]); bad = np.array([o[1] for o in out])
        np.savez_compressed(OUT / f"cpsvi_{sym}_{split}.npz", err=err, bad=bad, weights=WEIGHTS)
        r = {}
        for j, a in enumerate(WEIGHTS):
            e = dict(violating_pct=round(float(100 * bad[:, j].mean()), 2))
            for s, name in enumerate(("interp", "wing")):
                v, base = err[:, j, s], err[:, -1, s]; ok = np.isfinite(v) & np.isfinite(base)
                e[name] = dict(median=round(float(100 * np.median(v[ok])), 3), mean=round(float(100 * v[ok].mean()), 3),
                               ratio_vs_svi=round(float(np.median(v[ok] / base[ok])), 3),
                               win=round(float(np.mean(v[ok] < base[ok])), 3))
            r[f"svi_share_{a}"] = e
        res[sym] = r
        print(sym, split, json.dumps(r), flush=True)
    (OUT / f"cpsvi_{split}.json").write_text(json.dumps(res, indent=1))
    runlog.log("cps_svi_mix", dict(split=split), res)


# ---------------------------------------------------------------- full-quote fits: next day, movement, calendar
def cps_one(i):
    d = CTX["d"]; m = d["mask"][i]
    return cps_fit(d["z"][i][m], d["y"][i][m], d["theta"][i])


def pair_one(args):
    """i = earlier day, j = next day, same expiry."""
    i, j, weight = args
    d = CTX["d"]; m = d["mask"][j]
    z, y = d["z"][j][m], d["y"][j][m]
    zp = d["z"][i][d["mask"][i]]
    inside = (z >= zp.min()) & (z <= zp.max())
    if inside.sum() < 5:
        return None
    prev = shape(i, z[inside], weight)
    lo, hi = max(zp.min(), z.min()), min(zp.max(), z.max())
    g = np.linspace(lo, hi, 101)
    a, b = shape(i, g, weight), shape(j, g, weight)
    nxt = [np.sqrt(np.mean((prev[n] - np.sqrt(y[inside])) ** 2)) for n in MODELS]
    mv = [np.sqrt(np.mean((a[n] - b[n]) ** 2)) for n in MODELS]
    return i, j, nxt, mv


def calendar_one(args):
    i, j, weight = args                                   # same day, expiry i < expiry j
    d = CTX["d"]
    ki = d["z"][i][d["mask"][i]] * np.sqrt(d["theta"][i]); kj = d["z"][j][d["mask"][j]] * np.sqrt(d["theta"][j])
    lo, hi = max(ki.min(), kj.min()), min(ki.max(), kj.max())
    if not lo < hi:
        return None
    k = np.linspace(lo, hi, 101)
    w = []
    for s in (i, j):
        th = d["theta"][s]
        w.append({n: v ** 2 * th for n, v in shape(s, k / np.sqrt(th), weight).items()})
    return [bool((w[1][n] < w[0][n] - 1e-6).any()) for n in MODELS]


def full(weight):
    res = {}
    for sym in SYMS:
        d = load(sym, "test")
        CTX.clear(); CTX.update(d=d)
        n = len(d["theta"])
        ctx = fork_context()
        with ctx.Pool(8) as pool:
            jobs = [(d["z"][i][d["mask"][i]], d["y"][i][d["mask"][i]], d["theta"][i], i) for i in range(n)]
            U = np.array(pool.map(M.fit_one, jobs, chunksize=8))
            cps = pool.map(cps_one, range(n), chunksize=8)
        CTX.update(U=U, cps=cps, svi=parametric(L.SVI, d), hh=parametric(HH, d))
        days = np.unique(d["date"])
        where = {(a, b): i for i, (a, b) in enumerate(zip(d["date"], d["expiry"]))}
        nxt_pairs = [(i, where[(days[t + 1], e)], weight) for t in range(len(days) - 1)
                     for i, e in zip(np.flatnonzero(d["date"] == days[t]), d["expiry"][d["date"] == days[t]])
                     if (days[t + 1], e) in where]
        cal_pairs = []
        for day in days:
            idx = np.flatnonzero(d["date"] == day); idx = idx[np.argsort(d["expiry"][idx])]
            cal_pairs += [(a, b, weight) for a, b in zip(idx[:-1], idx[1:])]
        with ctx.Pool(8) as pool:
            P = [r for r in pool.map(pair_one, nxt_pairs, chunksize=8) if r is not None]
            C = np.array([r for r in pool.map(calendar_one, cal_pairs, chunksize=8) if r is not None]).reshape(-1, len(MODELS))
        nxt = np.array([r[2] for r in P]); mv = np.array([r[3] for r in P])
        np.savez_compressed(OUT / f"full_{sym}.npz", nextday=nxt, move=mv, calendar=C, models=MODELS,
                            pair_date=d["date"][[r[0] for r in P]], U=U)
        out = dict(pairs=len(P), calendar_pairs=len(C))
        for c, name in enumerate(MODELS):
            out[name] = dict(
                nextday_median=round(float(100 * np.median(nxt[:, c])), 3),
                nextday_ratio=round(float(np.median(nxt[:, c] / nxt[:, 0])), 3),
                nextday_win=round(float(np.mean(nxt[:, c] < nxt[:, 0])), 3),
                move_median=round(float(100 * np.median(mv[:, c])), 3),
                move_ratio=round(float(np.median(mv[:, c] / mv[:, 0])), 3),
                calendar_violating_pct=round(float(100 * C[:, c].mean()), 2))
        res[sym] = out
        print(sym, json.dumps(out), flush=True)
    (OUT / "full.json").write_text(json.dumps(res, indent=1))
    runlog.log("practical_full", dict(svi_share=weight), res)


if __name__ == "__main__":
    warnings.filterwarnings("ignore"); np.seterr(all="ignore")
    OUT.mkdir(exist_ok=True)
    if sys.argv[1] == "holdout":
        holdout(sys.argv[2])
    else:
        full(float(sys.argv[2]))
