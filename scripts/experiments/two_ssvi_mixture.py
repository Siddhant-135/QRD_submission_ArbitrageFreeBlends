"""Butterfly-free-by-construction 7-parameter slice: a weighted average of the option PRICES of two SSVI smiles.

Each component satisfies Gatheral-Jacquier Theorem 4.2 (theta*phi*(1+|rho|) < 4 and theta*phi^2*(1+|rho|) <= 4),
so its call price is convex and decreasing in strike; a convex combination with the same forward is too.
The constraints are built into the parametrisation, so no penalty and no refit.

Usage: two_ssvi_mixture.py val|test|spy   (settings were fixed on `val`; see results/mixture/)
Also scores the subset of India smiles whose RAW quotes pass the butterfly/spread check.
"""
import os, sys
os.environ.setdefault("OMP_NUM_THREADS", "1")
import json, multiprocessing as mp, time, warnings
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from scipy.special import ndtr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from smilekan.parallel import fork_context
from smilekan import data as R, fit as L, extract as X, discover as D, baselines as B, runlog
import market_violations as MV

OUT = ROOT / "results/mixture"
CLIP = np.array([[-4, 4], [-3.5, 3.5], [-12, 12]] * 2 + [[-6, 6]], float)


def components(u, th):
    out = []
    for j in (0, 3):
        a = th * np.exp(u[j]); rho = 0.999 * np.tanh(u[j + 1]); s = a * (1 + abs(rho))
        phimax = 0.999 * min(4 / s, 2 / np.sqrt(s))
        out.append((a, rho, phimax / (1 + np.exp(-u[j + 2]))))
    return out, 1 / (1 + np.exp(-u[6]))


def otm(k, w):
    """Undiscounted out-of-the-money Black price per unit forward."""
    s = np.sqrt(w); d1 = -k / s + s / 2; d2 = d1 - s
    return np.where(k >= 0, ndtr(d1) - np.exp(k) * ndtr(d2), np.exp(k) * ndtr(-d2) - ndtr(-d1))


def price(u, th, k):
    comps, pi = components(u, th)
    ws = [a / 2 * (1 + r * p * k + np.sqrt((p * k + r) ** 2 + 1 - r * r)) for a, r, p in comps]
    return pi * otm(k, ws[0]) + (1 - pi) * otm(k, ws[1])


def implied_w(k, c):
    lo, hi = np.full(k.shape, np.log(1e-10)), np.full(k.shape, np.log(100.0))
    for _ in range(48):
        mid = (lo + hi) / 2
        up = otm(k, np.exp(mid)) < c
        lo, hi = np.where(up, mid, lo), np.where(up, hi, mid)
    return np.exp((lo + hi) / 2)


def model_sqrt_y(u, th, z):
    k = z * np.sqrt(th)
    return np.sqrt(implied_w(k, price(u, th, k)) / th)


def fit_one(args):
    z, y, th, seed = args
    k = z * np.sqrt(th); target = np.sqrt(y)
    res = lambda u: model_sqrt_y(u, th, z) - target
    rng = np.random.default_rng(seed)
    base = np.array([0.0, -0.3, -1.0, 0.0, 0.3, -1.0, 0.0])
    starts = [base,
              np.array([-0.3, -0.5, -0.5, 0.6, 0.0, -2.0, 0.5]),
              np.array([-1.0, 0.0, 0.0, 0.3, -0.3, -1.5, -1.0])]
    starts += [base + rng.normal(0, [0.6, 0.8, 1.2, 0.6, 0.8, 1.2, 1.0]) for _ in range(5)]
    best = None
    for u0 in starts:
        u0 = np.clip(u0, CLIP[:, 0], CLIP[:, 1])
        r = least_squares(res, u0, bounds=(CLIP[:, 0], CLIP[:, 1]), max_nfev=60, x_scale=1.0)
        if best is None or r.cost < best.cost:
            best = r
    return best.x


def convex_violation(u, th, z):
    """Numerical confirmation: call price must be convex, with slope in [-1, 0], on a dense strike grid."""
    kmax = max(12 * np.sqrt(th), 1.5 * np.abs(z).max() * np.sqrt(th))
    x = np.linspace(np.exp(-min(kmax, 6)), np.exp(min(kmax, 6)), 6001)
    k = np.log(x)
    call = price(u, th, k) + np.where(k < 0, 1 - x, 0)
    slope = np.diff(call) / np.diff(x)
    return bool((np.diff(slope) < -1e-7).any() or (slope < -1 - 1e-7).any() or (slope > 1e-7).any())


def rmse(pred, d, mask):
    r = (pred - np.sqrt(np.where(mask, d["y"], 1))) * mask
    n = mask.sum(1)
    return np.where(n > 0, np.sqrt((r ** 2).sum(1) / np.maximum(n, 1)), np.nan)


def summary(e, keep):
    out = {}
    for s in ("interp", "wing"):
        base = e["svi"][s]
        for m, v in e.items():
            a = v[s][keep]; b = base[keep]; ok = np.isfinite(a) & np.isfinite(b)
            out.setdefault(m, {})[s] = dict(n=int(ok.sum()), median=round(float(100 * np.median(a[ok])), 3),
                                            mean=round(float(100 * np.mean(a[ok])), 3),
                                            ratio_vs_svi=round(float(np.median(a[ok] / b[ok])), 3),
                                            win=round(float(np.mean(a[ok] < b[ok])), 3))
    return out


def raw_clean(data):
    """True where the raw (pre-repair) quotes have no butterfly, call-spread or price-bound violation."""
    m = MV.market(data)
    return (m["butterfly"] == 0) & (m["spread"] == 0) & (m["no_iv"] == 0)


def main():
    warnings.filterwarnings("ignore"); np.seterr(all="ignore")
    split = sys.argv[1]
    OUT.mkdir(parents=True, exist_ok=True)
    results = {}
    syms = tuple(sys.argv[2:])          # optional: further indices, scored with the same frozen settings
    for sym in (("SPY",) if split == "spy" else syms or ("NIFTY", "BANKNIFTY")):
        if sym == "SPY":
            data = dict(np.load(ROOT / "results/spy/SPY.npz"))
            d_all = R.subset(data, data["date"] >= np.datetime64("2022-01-01"))
        else:
            data = R.load_slices(sym)
            d_all = R.subset(data, R.day_split(data)[split])
        masks = R.strike_holdout(d_all)
        fit_d = dict(d_all, mask=masks["fit"])
        path = OUT / f"{sym}_{split}.npz"
        if not path.exists():
            t = time.time()
            jobs = [(fit_d["z"][i][fit_d["mask"][i]], fit_d["y"][i][fit_d["mask"][i]], fit_d["theta"][i], i)
                    for i in range(len(fit_d["theta"]))]
            with fork_context().Pool(8) as pool:
                U = np.array(pool.map(fit_one, jobs, chunksize=8))
            seconds = time.time() - t
            pred = np.array([model_sqrt_y(u, th, z) for u, th, z in zip(U, d_all["theta"], d_all["z"])])
            out = {f"mix_{s}": rmse(pred, d_all, masks[s]) for s in ("interp", "wing")}
            out["mix_viol"] = np.array([convex_violation(u, th, z[m]) for u, th, z, m in
                                        zip(U, d_all["theta"], d_all["z"], d_all["mask"])])
            for name, fam in (("svi", L.SVI), ("hh", X.family(["hyp", "hyp"]))):
                p = B.multistart_fit(fam, fit_d, n_extra=12, rounds=3, max_blocks=6)[0]
                p, bad = L.constrain(fam, p, fit_d, D.violations)
                for s in ("interp", "wing"):
                    out[f"{name}_{s}"] = D.slice_rmse(fam, p, dict(d_all, mask=masks[s]))
                out[f"{name}_viol"] = bad
            np.savez_compressed(path, params=U, seconds=seconds, date=d_all["date"], **out)
        r = np.load(path)
        e = {m: {s: r[f"{m}_{s}"] for s in ("interp", "wing")} for m in ("svi", "hh", "mix")}
        every = np.ones(len(d_all["theta"]), bool)
        res = dict(all=summary(e, every), n=int(every.sum()),
                   mix_grid_violations=int(r["mix_viol"].sum()), mix_fit_seconds=round(float(r["seconds"])))
        if sym != "SPY":
            clean = raw_clean(d_all)
            res.update(clean_n=int(clean.sum()), clean_quotes=summary(e, clean))
        results[sym] = res
        print(sym, split, json.dumps(res), flush=True)
    (OUT / f"summary_{split}{'_' + '_'.join(syms) if syms else ''}.json").write_text(json.dumps(results, indent=1))
    runlog.log("two_ssvi_mixture", dict(split=split), results)


if __name__ == "__main__":
    main()
