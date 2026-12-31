"""Keller-Ressel & Nikulski headline formula f4 on the same holdout as the blend (unpenalised and butterfly-refitted)."""
import json, os, sys, warnings
os.environ.setdefault("OMP_NUM_THREADS", "1")
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "src"))
from smilekan import data as R, discover as D, baselines as B, fit as L, runlog
from smilekan.main.formula_calibration import KR_F4

warnings.filterwarnings("ignore"); np.seterr(all="ignore")
res = {}
for sym in ("NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY", "SPY"):
    if sym == "SPY":
        data = dict(np.load(ROOT / "results/spy/SPY.npz")); d = R.subset(data, data["date"] >= np.datetime64("2022-01-01"))
    else:
        data = R.load_slices(sym); d = R.subset(data, R.day_split(data)["test"])
    masks = R.strike_holdout(d); fit_d = dict(d, mask=masks["fit"])
    p = B.multistart_fit(KR_F4, fit_d, n_extra=12, rounds=3, max_blocks=6)[0]
    raw_bad = D.violations(KR_F4, p, d["theta"])
    p, left = L.constrain(KR_F4, p, fit_d, D.violations)
    ours = np.load(ROOT / f"results/blend_full/{sym}_test.npz")
    out = dict(raw_violating_pct=round(float(100 * raw_bad.mean()), 1), refit_violating_pct=round(float(100 * np.mean(left)), 2))
    for s in ("interp", "wing"):
        e = D.slice_rmse(KR_F4, p, dict(d, mask=masks[s]))
        ok = np.isfinite(e) & np.isfinite(ours[f"svi_{s}"]) & np.isfinite(ours[f"blend_{s}"])
        out[s] = dict(f4=round(float(100 * np.median(e[ok])), 3), svi=round(float(100 * np.median(ours[f"svi_{s}"][ok])), 3),
                      blend=round(float(100 * np.median(ours[f"blend_{s}"][ok])), 3),
                      blend_beats_f4=round(float(np.mean(ours[f"blend_{s}"][ok] < e[ok])), 3))
    res[sym] = out
    print(sym, out, flush=True)
(ROOT / "results/blend_full/kr_f4.json").write_text(json.dumps(res, indent=1))
runlog.log("kr_f4_compare", {}, res)
