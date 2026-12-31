"""Guaranteed baselines that isolate what the blend adds, and block-bootstrap intervals.

ssvi: one SSVI slice (3 parameters). ln2: two lognormals with different forwards (4). ln3: three lognormals (7,
the blend's parameter count). All butterfly-free for every parameter value. Same residual, starts and strike
holdout as the blend. Intervals: median per-smile error ratio, moving blocks of five days.

Usage: ablation_baselines.py STOCKS.pkl   (stock slices built by us_stocks.py --dump)
"""
import os, sys
os.environ["OMP_NUM_THREADS"] = "1"
if sys.platform == "darwin" and "DYLD_FALLBACK_LIBRARY_PATH" not in os.environ:
    os.environ["DYLD_FALLBACK_LIBRARY_PATH"] = "/opt/homebrew/lib:/usr/lib"
    os.execv(sys.executable, [sys.executable, *sys.argv])
import json, multiprocessing as mp, warnings
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT / "scripts/experiments")]
import two_ssvi_mixture as M
import practical_metrics as P
from smilekan.parallel import fork_context
from smilekan import data as R, evalstats as E, runlog
from smilekan.main.evaluation import block_bootstrap

OUT = ROOT / "results/blend_full"


def ssvi_price(u, th, k):
    a = th * np.exp(u[0]); rho = 0.999 * np.tanh(u[1]); s = a * (1 + abs(rho))
    phi = 0.999 * min(4 / s, 2 / np.sqrt(s)) / (1 + np.exp(-u[2]))
    return M.otm(k, a / 2 * (1 + rho * phi * k + np.sqrt((phi * k + rho) ** 2 + 1 - rho * rho)))


def ln_price(n):
    def price(u, th, k):
        v = th * np.exp(u[:n])
        pi = np.exp(np.r_[u[n:2 * n - 1], 0]); pi /= pi.sum()
        t = np.exp(np.r_[u[2 * n - 1:], 0]); t /= t.sum()          # share of the forward carried by each component
        call = sum(t[j] * (M.otm(k - np.log(t[j] / pi[j]), np.full(k.shape, v[j]))
                           + np.maximum(1 - np.exp(k - np.log(t[j] / pi[j])), 0)) for j in range(n))
        return call - np.maximum(1 - np.exp(k), 0)
    return price


MODELS = dict(
    ssvi=(ssvi_price, np.array([0.0, -0.3, -1.0]), np.array([4, 3.5, 12.0])),
    ln2=(ln_price(2), np.array([-0.3, 0.5, 0.0, 0.1]), np.array([5, 5, 6, 6.0])),
    ln3=(ln_price(3), np.array([-0.5, 0.0, 0.7, 0.0, 0.0, 0.1, 0.0]), np.array([5, 5, 5, 6, 6, 6, 6.0])))


def fit(args):
    name, z, y, th, seed = args
    price, base, bound = MODELS[name]
    k = z * np.sqrt(th); s = np.sqrt(y)
    target = M.otm(k, y * th)
    d1 = -k / (s * np.sqrt(th)) + s * np.sqrt(th) / 2
    wgt = 1 / (np.maximum(np.exp(-d1 ** 2 / 2) / np.sqrt(2 * np.pi), 1e-3) * np.sqrt(th))
    res = lambda u: (price(u, th, k) - target) * wgt
    rng = np.random.default_rng(seed)
    starts = [base] + [base + rng.normal(0, 0.8, len(base)) for _ in range(7)]
    return min((least_squares(res, np.clip(u, -bound, bound), bounds=(-bound, bound), max_nfev=60) for u in starts),
               key=lambda r: r.cost).x


def main():
    warnings.filterwarnings("ignore"); np.seterr(all="ignore")
    sets = {s: P.load(s, "test") for s in ("NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY", "SPY")}
    import pickle
    sets.update(pickle.loads(Path(sys.argv[1]).read_bytes()))
    res = {}
    for sym, d in sets.items():
        base = np.load(OUT / f"{sym}_test.npz"); assert (base["date"] == d["date"]).all()
        masks = R.strike_holdout(d)
        out, errs = {}, {}
        for name, (price, _, _) in MODELS.items():
            jobs = [(name, d["z"][i][masks["fit"][i]], d["y"][i][masks["fit"][i]], d["theta"][i], i) for i in range(len(d["theta"]))]
            with fork_context().Pool(8) as pool:
                U = pool.map(fit, jobs, chunksize=8)
            pred = []
            for u, th, z in zip(U, d["theta"], d["z"]):
                k = z * np.sqrt(th)
                pred.append(np.sqrt(M.implied_w(k, price(u, th, k)) / th))
            for side in ("interp", "wing"):
                errs[f"{name}_{side}"] = M.rmse(np.array(pred), d, masks[side])
        for side in ("interp", "wing"):
            svi, blend = base[f"svi_{side}"], base[f"blend_{side}"]
            for name in MODELS:
                e = errs[f"{name}_{side}"]; ok = np.isfinite(e) & np.isfinite(svi) & np.isfinite(blend)
                out.setdefault(side, {})[name] = dict(median=round(float(100 * np.median(e[ok])), 3),
                                                      blend_beats=round(float(np.mean(blend[ok] < e[ok])), 3))
            with np.errstate(all="ignore"):
                ratio = np.where(svi > 0, blend / svi, np.nan)
            out[side]["ratio_ci"] = [round(x, 3) for x in block_bootstrap(ratio, d["date"], stat="median")]
        np.savez_compressed(OUT / f"ablation_{sym}.npz", date=d["date"], **errs)
        res[sym] = out
        print(sym, json.dumps(out), flush=True)
    (OUT / "ablation.json").write_text(json.dumps(res, indent=1))
    runlog.log("ablation_baselines", {}, res)


if __name__ == "__main__":
    main()
