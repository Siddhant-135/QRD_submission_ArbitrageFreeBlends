"""Are SPY butterfly violations tradeable? Same 2022 Wednesday chains and quote filters as run_spy.py.

A violation at three adjacent quoted strikes of one option type:
  mid:        mid(K2) > lam*mid(K1) + (1-lam)*mid(K3) + 0.005
  executable: bid(K2) > lam*ask(K1) + (1-lam)*ask(K3)   (sell the body, buy the wings; no fees)
Convexity in strike holds for American calls and puts, so early exercise does not excuse a violation.
"""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from smilekan import runlog
import build_spy as run_spy


def main():
    df = run_spy.load()
    df = df[df.QUOTE_DATE.dt.year == 2022]
    smiles = hit_mid = hit_exe = triples = t_mid = t_exe = 0
    for (day, exp), g in df.groupby(["QUOTE_DATE", "EXPIRE_DATE"]):
        T = float(g.DTE.iloc[0]) / 365
        g = g.dropna(subset=["STRIKE", "C_BID", "C_ASK", "P_BID", "P_ASK"]).sort_values("STRIKE")
        if not (2 / 365 <= T <= 2) or len(g) < 10:
            continue
        spot = float(g.UNDERLYING_LAST.iloc[0])
        any_mid = any_exe = False; n = 0
        for side, keep in (("C", g.STRIKE >= spot), ("P", g.STRIKE < spot)):
            s = g[keep]
            bid, ask, k = s[f"{side}_BID"].to_numpy(float), s[f"{side}_ASK"].to_numpy(float), s.STRIKE.to_numpy(float)
            ok = (bid >= 0.05) & (ask >= bid) & (ask <= 3 * bid + 0.1)
            bid, ask, k = bid[ok], ask[ok], k[ok]
            if len(k) < 3:
                continue
            lam = (k[2:] - k[1:-1]) / (k[2:] - k[:-2]); mid = (bid + ask) / 2
            vm = mid[1:-1] - lam * mid[:-2] - (1 - lam) * mid[2:] > 0.005
            ve = bid[1:-1] - lam * ask[:-2] - (1 - lam) * ask[2:] > 1e-9
            n += len(lam); t_mid += int(vm.sum()); t_exe += int(ve.sum())
            any_mid |= bool(vm.any()); any_exe |= bool(ve.any())
        if n:
            smiles += 1; triples += n; hit_mid += any_mid; hit_exe += any_exe
    res = dict(smiles=smiles, triples=triples, smiles_violating_mid_pct=round(100 * hit_mid / smiles, 2),
               smiles_violating_executable_pct=round(100 * hit_exe / smiles, 2),
               triples_mid_pct=round(100 * t_mid / triples, 3), triples_executable_pct=round(100 * t_exe / triples, 4),
               triples_executable=t_exe)
    (ROOT / "results/mixture").mkdir(exist_ok=True)
    (ROOT / "results/mixture/spy_executable_arbitrage.json").write_text(json.dumps(res, indent=1))
    runlog.log("spy_executable_arbitrage", {}, res)
    print(res)


if __name__ == "__main__":
    main()
