"""Single stocks (Kaggle kylegraupe, CC0), scored exactly like SPY: Wednesdays of 2022, same filters, same strike
holdout, nothing retuned. SVI and two hyperbolae under the butterfly penalty; blend, lite and blend + spline as frozen.

Usage: us_stocks.py DIR [--dump OUT.pkl]   (DIR holds one folder per ticker: aapl/, tsla/, nvda/ with the CSVs)
"""
import os, sys
os.environ["OMP_NUM_THREADS"] = "1"
if sys.platform == "darwin" and "DYLD_FALLBACK_LIBRARY_PATH" not in os.environ:
    os.environ["DYLD_FALLBACK_LIBRARY_PATH"] = "/opt/homebrew/lib:/usr/lib"
    os.execv(sys.executable, [sys.executable, *sys.argv])
import json, warnings
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT / "scripts/experiments")]
import build_spy as run_spy
import blend_full_eval as B
from smilekan import data as R, fit as L, extract as X, discover as D, baselines as Bs, runlog

warnings.filterwarnings("ignore"); np.seterr(all="ignore")
WANT = ["QUOTE_DATE", "UNDERLYING_LAST", "EXPIRE_DATE", "DTE", "STRIKE", "C_BID", "C_ASK", "P_BID", "P_ASK"]


def load(folder):
    parts = []
    for path in sorted(folder.glob("*.csv")):
        head = pd.read_csv(path, nrows=0).columns
        names = {c: c.strip().strip("[]") for c in head}
        for chunk in pd.read_csv(path, usecols=[c for c in head if names[c] in WANT], chunksize=500000, low_memory=False):
            chunk = chunk.rename(columns=names)
            chunk["QUOTE_DATE"] = pd.to_datetime(chunk.QUOTE_DATE.astype(str).str.strip(), errors="coerce")
            chunk = chunk[(chunk.QUOTE_DATE.dt.year == 2022) & (chunk.QUOTE_DATE.dt.dayofweek == 2)].copy()
            for c in WANT[1:]:
                if c != "EXPIRE_DATE":
                    chunk[c] = pd.to_numeric(chunk[c], errors="coerce")
            parts.append(chunk)
    return pd.concat(parts, ignore_index=True).drop_duplicates(["QUOTE_DATE", "EXPIRE_DATE", "STRIKE"])


if "--dump" in sys.argv:
    import pickle
    out = {f.name.upper(): run_spy.slices(load(f)) for f in sorted(Path(sys.argv[1]).iterdir())}
    Path(sys.argv[3]).write_bytes(pickle.dumps(out))
    sys.exit()
res = {}
for folder in sorted(Path(sys.argv[1]).iterdir()):
    sym = folder.name.upper()
    d = run_spy.slices(load(folder))
    fit_d = dict(d, mask=R.strike_holdout(d)["fit"])
    masks = R.strike_holdout(d)
    base, raw_bad = {}, {}
    for name, fam in (("svi", L.SVI), ("hh", X.family(["hyp", "hyp"]))):
        p = Bs.multistart_fit(fam, fit_d, n_extra=12, rounds=3, max_blocks=6)[0]
        raw_bad[name] = round(float(100 * np.mean(D.violations(fam, p, d["theta"]))), 1)
        p, _ = L.constrain(fam, p, fit_d, D.violations)
        for s in ("interp", "wing"):
            base[f"{name}_{s}"] = D.slice_rmse(fam, p, dict(d, mask=masks[s]))
    out = B.holdout(sym, "test", d, base, spline=True)
    out["raw_violating_pct"] = raw_bad
    out["median_quotes"] = float(np.median(d["mask"].sum(1)))
    res[sym] = out
    brief = {s: dict(svi=out[s]["blend"]["all"]["svi_median"], **{m: out[s][m]["all"]["median"] for m in ("hh", "blend", "lite", "blend_spline")},
                     blend_win=out[s]["blend"]["all"]["win"]) for s in ("interp", "wing")}
    print(sym, out["smiles"], out["median_quotes"], raw_bad, json.dumps(brief), flush=True)
(ROOT / "results/blend_full/us_stocks.json").write_text(json.dumps(res, indent=1))
runlog.log("us_stocks", dict(tickers=list(res), year=2022), res)
