"""Share of 2026 smiles whose unpenalised SVI / two-hyperbola fit fails the butterfly grid check (same fitter settings)."""
import json, os, sys, warnings
os.environ.setdefault("OMP_NUM_THREADS", "1")
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "src"))
from smilekan import data as R, fit as L, extract as X, discover as D, baselines as B, runlog

warnings.filterwarnings("ignore"); np.seterr(all="ignore")
res = {}
for sym in ("NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY"):
    data = R.load_slices(sym)
    d = R.subset(data, R.day_split(data)["test"])
    fit_d = dict(d, mask=R.strike_holdout(d)["fit"])
    for name, fam in (("svi", L.SVI), ("hh", X.family(["hyp", "hyp"]))):
        p = B.multistart_fit(fam, fit_d, n_extra=12, rounds=3, max_blocks=6)[0]
        res.setdefault(sym, {})[name] = round(float(100 * np.mean(D.violations(fam, p, d["theta"]))), 1)
    print(sym, res[sym], flush=True)
(ROOT / "results/paper_blend").mkdir(parents=True, exist_ok=True)
(ROOT / "results/paper_blend/raw_violations.json").write_text(json.dumps(res, indent=1))
runlog.log("raw_violation_rates", {}, res)
