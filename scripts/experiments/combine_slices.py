"""Two ways of combining slices, on the same strike holdout as two_ssvi_mixture.py.

cps_blend: call price = a * mixture + (1 - a) * constrained price spline (CPS). Convex for any a in [0, 1].
switch:    the unpenalised two-hyperbola fit if it passes the butterfly grid check, else the mixture.
The weight a is chosen on `val` (NIFTY and BANKNIFTY) and then held fixed.

Usage: combine_slices.py val|test [SYM ...]     (needs results/mixture/{SYM}_{split}.npz)
"""
import os, sys
os.environ.setdefault("OMP_NUM_THREADS", "1")
import json, multiprocessing as mp, warnings
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT / "scripts/experiments")]
import two_ssvi_mixture as M
import fit_price_splines as CPS
from smilekan.parallel import fork_context
from smilekan import data as R, fit as L, extract as X, discover as D, baselines as B, evalstats as E, runlog
from smilekan.finance import black_price
from scipy.stats import norm

OUT = ROOT / "results/combine"
WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0)          # share of the mixture in the price blend
CTX = {}


def one(i):
    d, masks, U = CTX["d"], CTX["masks"], CTX["U"]
    th = d["theta"][i]; m = masks["fit"][i]
    z, y = d["z"][i][m], d["y"][i][m]
    o = np.argsort(z); z, y = z[o], y[o]
    x = np.exp(z * np.sqrt(th)); w = y * th
    d1 = -np.log(x) / np.sqrt(w) + np.sqrt(w) / 2
    wgt = 1 / (np.maximum(norm.pdf(d1), 1e-3) * np.sqrt(th))
    beta, rng, _, _ = CPS.convex_fit(x, black_price(1.0, x, w, True), wgt, th)
    out = np.full((len(WEIGHTS), 2), np.nan)
    for s, name in enumerate(("interp", "wing")):
        hm = masks[name][i]
        if not hm.any():
            continue
        zh, yh = d["z"][i][hm], d["y"][i][hm]
        k = zh * np.sqrt(th); xh = np.exp(k)
        cps = CPS.convex_eval(beta, rng, xh)
        mix = M.price(U[i], th, k) + np.maximum(1 - xh, 0)
        for j, a in enumerate(WEIGHTS):
            out[j, s] = E.price_relative_vol_rmse(a * mix + (1 - a) * cps, xh, th, yh)[0]
    return out


def main():
    warnings.filterwarnings("ignore"); np.seterr(all="ignore")
    split, syms = sys.argv[1], tuple(sys.argv[2:]) or ("NIFTY", "BANKNIFTY")
    OUT.mkdir(exist_ok=True)
    res = {}
    for sym in syms:
        if split == "spy":
            data = dict(np.load(ROOT / "results/spy/SPY.npz"))
            d = R.subset(data, data["date"] >= np.datetime64("2022-01-01"))
        else:
            data = R.load_slices(sym)
            d = R.subset(data, R.day_split(data)[split])
        masks = R.strike_holdout(d)
        base = np.load(ROOT / f"results/mixture/{sym}_{split}.npz")
        assert (base["date"] == d["date"]).all()
        CTX.update(d=d, masks=masks, U=base["params"])
        with fork_context().Pool(6) as pool:
            E3 = np.array(pool.map(one, range(len(d["theta"])), chunksize=8))      # (smile, weight, split)
        fit_d = dict(d, mask=masks["fit"])
        fam = X.family(["hyp", "hyp"])
        p = B.multistart_fit(fam, fit_d, n_extra=12, rounds=3, max_blocks=6)[0]
        bad = D.violations(fam, p, d["theta"])
        raw = {s: D.slice_rmse(fam, p, dict(d, mask=masks[s])) for s in ("interp", "wing")}
        np.savez_compressed(OUT / f"{sym}_{split}.npz", blend=E3, weights=WEIGHTS, hh_raw_viol=bad,
                            **{f"hh_raw_{s}": raw[s] for s in raw})
        out = {}
        for s_i, s in enumerate(("interp", "wing")):
            svi = base[f"svi_{s}"]
            cand = {f"blend_{a}": E3[:, j, s_i] for j, a in enumerate(WEIGHTS)}
            cand["switch"] = np.where(bad, base[f"mix_{s}"], raw[s])
            cand["mix"] = base[f"mix_{s}"]
            for name, v in cand.items():
                ok = np.isfinite(v) & np.isfinite(svi)
                out.setdefault(name, {})[s] = dict(median=round(float(100 * np.median(v[ok])), 3),
                                                   ratio_vs_svi=round(float(np.median(v[ok] / svi[ok])), 3),
                                                   win=round(float(np.mean(v[ok] < svi[ok])), 3), n=int(ok.sum()))
        out["hh_raw_violating_pct"] = round(float(100 * np.mean(bad)), 1)
        res[sym] = out
        print(sym, split, json.dumps(out), flush=True)
    tag = "_".join(syms)
    (OUT / f"summary_{split}_{tag}.json").write_text(json.dumps(res, indent=1))
    runlog.log("combine_slices", dict(split=split, syms=tag), res)


if __name__ == "__main__":
    main()
