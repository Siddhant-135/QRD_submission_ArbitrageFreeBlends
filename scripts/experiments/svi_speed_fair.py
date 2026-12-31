"""SVI in the same scipy solver with 1, 3 and 8 starts: seconds per smile (same 200 NIFTY smiles) and held-out error."""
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


out = dict(lite=clock(lambda i, m: F.fit("vega3", d["z"][i][m], d["y"][i][m], d["theta"][i], int(i))))
masks = R.strike_holdout(d)
for n in (1, 3, 8):
    r = dict(seconds=clock(lambda i, m: svi(d["z"][i][m], d["y"][i][m], n)))
    U = np.array([svi(d["z"][i][masks["fit"][i]], d["y"][i][masks["fit"][i]], n) for i in range(len(d["theta"]))])
    pred = np.sqrt(np.maximum(L.SVI.fn(d["z"], U), 1e-10))
    for s in ("interp", "wing"):
        e = M.rmse(pred, d, masks[s]); r[s] = round(float(100 * np.median(e[np.isfinite(e)])), 3)
    out[f"svi{n}"] = r
print(json.dumps(out))
(ROOT / "results/blend_full/svi_speed_fair.json").write_text(json.dumps(out, indent=1))
runlog.log("svi_speed_fair", {}, out)
