"""US single stocks (2022): arbitrage-free SVI and the price spline on the same strike holdout as the blends.

Usage: us_stocks_table.py STOCKS.pkl   (written by `us_stocks.py DIR --dump STOCKS.pkl`)
Blend, lite and penalised SVI errors are the stored ones in results/blend_full/<SYM>_test.npz. SPY is rerun first
as a check against the paper's main table.
"""
import os, sys
os.environ["OMP_NUM_THREADS"] = "1"
if sys.platform == "darwin" and "DYLD_FALLBACK_LIBRARY_PATH" not in os.environ:
    os.environ["DYLD_FALLBACK_LIBRARY_PATH"] = "/opt/homebrew/lib:/usr/lib"
    os.execv(sys.executable, [sys.executable, *sys.argv])
import json, multiprocessing as mp, pickle, warnings
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT / "scripts/experiments")]
import two_ssvi_mixture as M
import svi_repair_speed as S
import practical_metrics as P
from smilekan.parallel import fork_context
from smilekan import data as R, fit as L, evalstats as E
warnings.filterwarnings("ignore"); np.seterr(all="ignore")
CTX = {}


def one(i):
    d, masks = CTX["d"], CTX["masks"]; th = d["theta"][i]; m = masks["fit"][i]; z, y = d["z"][i], d["y"][i]
    beta, rng = P.cps_fit(z[m], y[m], th)
    p, stage = S.svi_repaired(z[m], y[m], th, 3)
    pred = np.sqrt(np.maximum(L.SVI.fn(z[None], p[None])[0], 1e-10))
    out = []
    for name in ("interp", "wing"):
        h = masks[name][i]
        if not h.any():
            out += [np.nan, np.nan]; continue
        x = np.exp(z[h] * np.sqrt(th))
        out += [E.price_relative_vol_rmse(P.CPS.convex_eval(beta, rng, x), x, th, y[h])[0],
                np.sqrt(np.mean((pred[h] - np.sqrt(y[h])) ** 2))]
    return out + [stage]


def med(v):
    return round(float(100 * np.median(v[np.isfinite(v)])), 3)


def run(d):
    CTX.clear(); CTX.update(d=d, masks=R.strike_holdout(d))
    with fork_context().Pool(8) as pool:
        a = np.array(pool.map(one, range(len(d["theta"])), chunksize=4))
    return dict(smiles=len(d["theta"]), interp=dict(spline=med(a[:, 0]), svi_af=med(a[:, 1])),
                wing=dict(spline=med(a[:, 2]), svi_af=med(a[:, 3])), failed=int((a[:, 4] == 4).sum()))


print("SPY check", run(P.load("SPY", "test")), flush=True)
res = {}
for sym, d in pickle.loads(Path(sys.argv[1]).read_bytes()).items():
    r = run(d); old = np.load(ROOT / f"results/blend_full/{sym}_test.npz")
    assert len(old["date"]) == r["smiles"] and (old["date"] == d["date"]).all()
    for s in ("interp", "wing"):
        r[s].update({m: med(old[f"{m}_{s}"]) for m in ("svi", "blend", "lite")})
    res[sym] = r; print(sym, json.dumps(r), flush=True)
(ROOT / "results/blend_full/us_stocks_table.json").write_text(json.dumps(res, indent=1))
