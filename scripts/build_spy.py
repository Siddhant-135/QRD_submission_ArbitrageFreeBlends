"""SPY slices (Wednesdays, 2020-2022) from the Kaggle CSV in data/raw -> results/spy/SPY.npz.

SPY options are American; only out-of-the-money mid quotes are used. Forwards and discount factors come from
put-call parity near the money.
"""
import glob, sys
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from smilekan import finance as F

def load():
    files = glob.glob("/kaggle/input/**/*.csv", recursive=True) + glob.glob(str(ROOT / "data/raw/spy*.csv"))
    path = [f for f in files if "spy" in Path(f).name.lower()][0]
    want = ["QUOTE_DATE", "UNDERLYING_LAST", "EXPIRE_DATE", "DTE", "STRIKE", "C_BID", "C_ASK", "P_BID", "P_ASK"]
    head = pd.read_csv(path, nrows=0).columns
    names = {c: c.strip().strip("[]") for c in head}
    parts = []
    for chunk in pd.read_csv(path, usecols=[c for c in head if names[c] in want], chunksize=500000, low_memory=False):
        chunk = chunk.rename(columns=names)
        chunk["QUOTE_DATE"] = pd.to_datetime(chunk.QUOTE_DATE.astype(str).str.strip())
        days = chunk.QUOTE_DATE.dt.dayofyear
        chunk = chunk[(chunk.QUOTE_DATE.dt.dayofweek == 2)].copy()      # one day a week (Wednesdays)
        for c in want[1:]:
            if c != "EXPIRE_DATE":
                chunk[c] = pd.to_numeric(chunk[c], errors="coerce")
        parts.append(chunk)
    return pd.concat(parts, ignore_index=True)

def slices(df, nmax=64):
    rows = []
    for (day, exp), g in df.groupby(["QUOTE_DATE", "EXPIRE_DATE"]):
        T = float(g.DTE.iloc[0]) / 365
        if not (2 / 365 <= T <= 2):
            continue
        g = g.dropna(subset=["STRIKE", "C_BID", "C_ASK", "P_BID", "P_ASK"]).sort_values("STRIKE")
        if len(g) < 10:
            continue
        S0 = float(g.UNDERLYING_LAST.iloc[0])
        near = g[(abs(g.STRIKE / S0 - 1) < 0.04) & (g.C_BID > 0) & (g.P_BID > 0)]
        if len(near) < 5:
            continue
        slope, icept = np.polyfit(near.STRIKE, (near.C_BID + near.C_ASK - near.P_BID - near.P_ASK) / 2, 1)
        disc = -slope
        if not 0.85 < disc < 1.02:
            continue
        fwd = icept / disc
        K_ = g.STRIKE.to_numpy(float); call = K_ >= fwd
        bid = np.where(call, g.C_BID, g.P_BID).astype(float); ask = np.where(call, g.C_ASK, g.P_ASK).astype(float)
        ok = (bid >= 0.05) & (ask >= bid) & (ask <= 3 * bid + 0.1)
        if ok.sum() < 10 or (ok & call).sum() < 3 or (ok & ~call).sum() < 3:
            continue
        K_, call, mid = K_[ok], call[ok], ((bid + ask) / 2)[ok]
        if len(K_) > nmax:
            keep = np.unique(np.linspace(0, len(K_) - 1, nmax).round().astype(int))
            K_, call, mid = K_[keep], call[keep], mid[keep]
        w = F.implied_total_var(mid / disc, fwd, K_, call)
        good = np.isfinite(w)
        k = np.log(K_[good] / fwd); w = w[good]
        if len(k) < 10 or k.min() > 0 or k.max() < 0:
            continue
        theta = float(np.interp(0.0, k, w))
        rows.append((day, T, theta, k / np.sqrt(theta), w / theta))
    n = len(rows)
    z = np.zeros((n, nmax)); y = np.ones((n, nmax)); mask = np.zeros((n, nmax), bool)
    for i, (_, _, _, zi, yi) in enumerate(rows):
        m = len(zi); z[i, :m], y[i, :m], mask[i, :m] = zi, yi, True
    return dict(z=z, y=y, mask=mask, theta=np.array([r[2] for r in rows]), T=np.array([r[1] for r in rows]),
                date=np.array([np.datetime64(r[0], "D") for r in rows]))


if __name__ == "__main__":
    out = ROOT / "results/spy"; out.mkdir(parents=True, exist_ok=True)
    data = slices(load())
    np.savez_compressed(out / "SPY.npz", **data)
    print("slices", len(data["theta"]))
