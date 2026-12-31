"""Slices for two further NSE indices from the cached bhavcopy zips, with the same filters as NIFTY/BANKNIFTY."""
import datetime as dt, sys
import multiprocessing as mp
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts/main"))
import download_option_data as DL
from smilekan.parallel import fork_context
from smilekan import data as D
from smilekan.runlog import log

SYMS = ["FINNIFTY", "MIDCPNIFTY"]
DL.SYMS = SYMS                      # inherited by forked workers

if __name__ == "__main__":
    days = [dt.datetime.strptime(p.stem, "%Y%m%d").date() for p in sorted(DL.RAW.glob("*.zip"))]
    with fork_context().Pool(3) as pool:
        bhav = pd.concat(pool.map(DL.parse, days, chunksize=10), ignore_index=True)
    print(bhav.symbol.value_counts().to_dict(), flush=True)
    for sym in SYMS:
        path = ROOT / f"data/processed/slices/{sym}.npz"
        assert not path.exists(), path
        s, _, rejects = D.build_symbol(bhav, sym, progress=False)
        np.savez_compressed(path, **s)
        split = D.day_split(s)
        m = dict(slices=int(len(s["T"])), rejected=len(rejects), first=str(s["date"].min()), last=str(s["date"].max()),
                 median_quotes=float(np.median(s["mask"].sum(1))), **{f"n_{k}": int(v.sum()) for k, v in split.items()})
        log("build_new_indices", dict(symbol=sym), m)
        print(sym, m, flush=True)
