"""Where does the single SSVI (distill_ssvi.py) lose to the blend? Per held-out strike, signed relative vol error of the
blend, the market-fit SSVI (mkt) and the grid-distilled SSVI (grid), grouped by
  z = k / sqrt(theta)   (position of the strike: left wing ... right wing)
  theta                 (expiry length: tertiles)
  fit quotes per smile  (tertiles)
  holdout kind          (interp / wing)
and the 10 worst smiles by the grid-distilled curve's error. Needs results/distill/{SYM}_{split}.npz with params_* (rerun distill_ssvi.py).

Usage: diagnose_distill.py val|test [SYM ...]
"""
import os, sys
os.environ["OMP_NUM_THREADS"] = "1"
if sys.platform == "darwin" and "DYLD_FALLBACK_LIBRARY_PATH" not in os.environ:
    os.environ["DYLD_FALLBACK_LIBRARY_PATH"] = "/opt/homebrew/lib:/usr/lib"
    os.execv(sys.executable, [sys.executable, *sys.argv])
import json, warnings
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT / "scripts/experiments")]
import two_ssvi_mixture as M
import ablation_baselines as AB
from smilekan import data as R

OUT = ROOT / "results/distill"
MODELS = ("blend", "mkt", "grid", "both_2.0")      # blend; plain SSVI (reference); the two distilled SSVI curves
D = 2                                               # column of the distilled curve the worst-smile ranking and wing share use ("grid")
ZBINS = [-np.inf, -3, -2, -1, -0.5, 0.5, 1, 2, np.inf]


def model_y(name, u, th, k):
    pr = M.price(u, th, k) if name == "blend" else AB.ssvi_price(u, th, k)
    return M.implied_w(k, np.maximum(pr, 1e-14)) / th


def main(split, syms):
    res = {}
    for sym in syms:
        data = R.load_slices(sym)
        d = R.subset(data, R.day_split(data)[split]); masks = R.strike_holdout(d)
        f = np.load(OUT / f"{sym}_{split}.npz")
        rows = []                                    # smile, z, kind, signed rel vol err per model
        for i in range(len(d["theta"])):
            th = d["theta"][i]
            for kind in ("interp", "wing"):
                hm = masks[kind][i]
                if not hm.any():
                    continue
                z, y = d["z"][i][hm], d["y"][i][hm]; k = z * np.sqrt(th)
                e = [np.sqrt(model_y(n, f[f"params_{n}"][i], th, k)) / np.sqrt(y) - 1 for n in MODELS]
                for j in range(len(z)):
                    rows.append((i, z[j], kind == "wing", *[x[j] for x in e]))
        A = np.array(rows)
        sm, z, wing = A[:, 0].astype(int), A[:, 1], A[:, 2] > 0
        E = A[:, 3:]
        th = d["theta"][sm]; nq = masks["fit"].sum(1)[sm]
        def table(groups):
            out = {}
            for g, sel in groups.items():
                if sel.sum() < 20:
                    continue
                out[g] = dict(n=int(sel.sum()), **{m: dict(bias=round(float(100 * np.median(E[sel, c])), 2),
                                                           abs=round(float(100 * np.median(np.abs(E[sel, c]))), 2))
                                                   for c, m in enumerate(MODELS)})
            return out
        zg = {f"z[{ZBINS[b]:g},{ZBINS[b+1]:g})": (z >= ZBINS[b]) & (z < ZBINS[b + 1]) for b in range(len(ZBINS) - 1)}
        q = np.quantile(d["theta"], [1 / 3, 2 / 3]); qn = np.quantile(masks["fit"].sum(1), [1 / 3, 2 / 3])
        tg = {"theta short": th <= q[0], "theta mid": (th > q[0]) & (th <= q[1]), "theta long": th > q[1]}
        ng = {"few quotes": nq <= qn[0], "mid quotes": (nq > qn[0]) & (nq <= qn[1]), "many quotes": nq > qn[1]}
        kg = {"interp": ~wing, "wing": wing}
        # worst smiles: per-smile RMS error of the grid-distilled SSVI
        per = {s: np.sqrt(np.mean(E[sm == s, D] ** 2)) for s in np.unique(sm)}
        worst = sorted(per, key=per.get)[-10:][::-1]
        res[sym] = dict(by_z=table(zg), by_theta=table(tg), by_quotes=table(ng), by_kind=table(kg),
                        worst_smiles=[dict(date=str(d["date"][s])[:10], expiry=str(d["expiry"][s])[:10], T=round(float(d["T"][s]), 3),
                                           theta=round(float(d["theta"][s]), 4), fit_quotes=int(masks["fit"][s].sum()),
                                           distilled_rms_pct=round(100 * per[s], 1), blend_rms_pct=round(100 * float(np.sqrt(np.mean(E[sm == s, 0] ** 2))), 1)) for s in worst],
                        share_of_total_sq_err_distilled_from_wing=round(float((E[wing, D] ** 2).sum() / (E[:, D] ** 2).sum()), 3))
        print(sym, json.dumps(res[sym], indent=1), flush=True)
    (OUT / f"diagnose_{split}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    warnings.filterwarnings("ignore"); np.seterr(all="ignore")
    main(sys.argv[1], tuple(sys.argv[2:]) or ("NIFTY", "BANKNIFTY"))
