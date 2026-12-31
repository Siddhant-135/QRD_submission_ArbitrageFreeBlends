"""Does SVI accuracy depend on 1, 3 or 8 starts? Held-out error on all five underlyings (unpenalised fits)."""
import os, sys, time, json, warnings
os.environ["OMP_NUM_THREADS"] = "1"
if sys.platform == "darwin" and "DYLD_FALLBACK_LIBRARY_PATH" not in os.environ:
    os.environ["DYLD_FALLBACK_LIBRARY_PATH"] = "/opt/homebrew/lib:/usr/lib"
    os.execv(sys.executable, [sys.executable, *sys.argv])
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT / "scripts/experiments")]
import two_ssvi_mixture as M
import blend_fast as F
import practical_metrics as P
from smilekan import data as R, fit as L, runlog

warnings.filterwarnings("ignore"); np.seterr(all="ignore")
d = P.load("NIFTY", "test")
idx = np.random.default_rng(0).choice(len(d["theta"]), min(200, len(d["theta"])), replace=False)


def svi(z, y, n):
    base = np.asarray(L.SVI.init)[0]; rng = np.random.default_rng(0)
    res = lambda p: np.sqrt(np.maximum(L.SVI.fn(z[None], p[None])[0], 1e-10)) - np.sqrt(y)
    return min((least_squares(res, base + rng.normal(0, 0.5, len(base)), max_nfev=60) for _ in range(n)), key=lambda r: r.cost).x


def clock(f):
    t = time.perf_counter()
    for i in idx:
        m = d["mask"][i]; f(i, m)
    return round((time.perf_counter() - t) / len(idx), 4)


out = {}
for sym in ("NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY", "SPY"):
    d = P.load(sym, "test"); masks = R.strike_holdout(d)
    for n in (1, 3, 8):
        U = np.array([svi(d["z"][i][masks["fit"][i]], d["y"][i][masks["fit"][i]], n) for i in range(len(d["theta"]))])
        pred = np.sqrt(np.maximum(L.SVI.fn(d["z"], U), 1e-10))
        for side in ("interp", "wing"):
            e = M.rmse(pred, d, masks[side]); out.setdefault(sym, {}).setdefault(f"svi{n}", {})[side] = round(float(100 * np.median(e[np.isfinite(e)])), 3)
    print(sym, out[sym], flush=True)
(ROOT / "results/blend_full/svi_starts_all.json").write_text(json.dumps(out, indent=1))
runlog.log("svi_starts_all", {}, out)
