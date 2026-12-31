"""Held-out test with no leakage through the static-arbitrage repair (NSE, 2026).

The stored slices were repaired on the whole smile before the strike holdout. Here the repair sees only the fit
quotes' raw prices, and errors are scored against the raw (unrepaired) held-out quotes. The forward and discount
factor still come from the whole smile. SPY is skipped: its stored slices have no raw quotes.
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
import svi_repair_speed as S
import practical_metrics as P
from smilekan.parallel import fork_context
from smilekan import data as R, fit as L, evalstats as E
from smilekan.main.data import repair_calls, atm_total_var
from smilekan.finance import black_price
warnings.filterwarnings("ignore"); np.seterr(all="ignore")
CTX = {}


def one(i):
    d, masks = CTX["d"], CTX["masks"]; full = d["mask"][i]; raw = np.isfinite(d["y_raw"][i]) & full
    th0 = d["theta"][i]; k = d["z"][i] * np.sqrt(th0); w_raw = d["y_raw"][i] * th0
    fit = np.flatnonzero(masks["fit"][i] & raw); fit = fit[np.argsort(k[fit])]
    nan = [np.nan] * 6
    if len(fit) < 5:
        return nan
    x = np.exp(k[fit])
    c = repair_calls(x, black_price(1.0, x, w_raw[fit], True))
    if c is None:
        return nan
    # implied total variance of the repaired fit quotes, by bisection on the out-of-the-money price
    w = M.implied_w(k[fit], np.maximum(c - np.maximum(1 - x, 0), 1e-14))
    good = w > 2e-10
    kf, w = k[fit][good], w[good]
    if len(kf) < 5:
        return nan
    th = atm_total_var(kf, w)
    if not th > 0:
        return nan
    z, y = kf / np.sqrt(th), w / th
    p, _ = S.svi_repaired(z, y, th, 3)
    u = F.fit("vega8", z, y, th, int(i))
    beta, rng = P.cps_fit(z, y, th)
    out = []
    for name in ("interp", "wing"):
        h = masks[name][i] & raw
        if not h.any():
            out += [np.nan] * 3; continue
        kh = k[h]; zh = kh / np.sqrt(th); target = np.sqrt(w_raw[h] / th)
        svi = np.sqrt(np.maximum(L.SVI.fn(zh[None], p[None])[0], 1e-10))
        blend = M.model_sqrt_y(u, th, zh)
        spl = E.price_relative_vol_rmse(P.CPS.convex_eval(beta, rng, np.exp(kh)), np.exp(kh), th, w_raw[h] / th)[0]
        out += [np.sqrt(np.mean((svi - target) ** 2)), np.sqrt(np.mean((blend - target) ** 2)), spl]
    return out


res = {}
for sym in ("NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY"):
    d = R.load_slices(sym); d = R.subset(d, R.day_split(d)["test"])
    CTX.clear(); CTX.update(d=d, masks=R.strike_holdout(d))
    with fork_context().Pool(8) as pool:
        a = np.array(pool.map(one, range(len(d["theta"])), chunksize=8))
    r = {}
    for s, name in enumerate(("interp", "wing")):
        v = a[:, 3 * s:3 * s + 3]; ok = np.isfinite(v).all(1)
        r[name] = dict(n=int(ok.sum()), **{m: round(float(100 * np.median(v[ok, j])), 3) for j, m in enumerate(("svi_af", "blend", "spline"))},
                       blend_beats_svi=round(float(np.mean(v[ok, 1] < v[ok, 0])), 3))
    res[sym] = r; print(sym, json.dumps(r), flush=True)
(ROOT / "results/blend_full/leak_free.json").write_text(json.dumps(res, indent=1))
