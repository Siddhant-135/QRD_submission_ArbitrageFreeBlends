"""Time and accuracy of an SVI calibration that always ends butterfly-free, against blend-lite.

SVI: (1) unconstrained fit, n starts; (2) Durrleman check in closed form (z in [-12, 12], 4801 points);
(3) if it fails, penalised refits with weights 1 ... 1e8 until it passes; (4) if still failing, Gatheral & Jacquier
(2014) section 5.1: keep ATM variance, ATM skew and put wing, set c' = p + 2 psi and v' = v 4pc'/(p+c')^2, then
polish under the penalty, keeping only passing results; (5) if that point is not admissible, an SSVI slice fitted
to the quotes, which satisfies Theorem 4.2 by construction. Same solver as blend-lite.
"""
import os, sys
os.environ["OMP_NUM_THREADS"] = "1"
if sys.platform == "darwin" and "DYLD_FALLBACK_LIBRARY_PATH" not in os.environ:
    os.environ["DYLD_FALLBACK_LIBRARY_PATH"] = "/opt/homebrew/lib:/usr/lib"
    os.execv(sys.executable, [sys.executable, *sys.argv])
import json, multiprocessing as mp, time, warnings
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT / "scripts/experiments")]
import two_ssvi_mixture as M
import blend_fast as F
import ablation_baselines as A
import practical_metrics as P
from smilekan.parallel import fork_context
from smilekan import data as R, fit as L, runlog

SYMS = ("NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY", "SPY")
FULL = np.linspace(-12, 12, 4801)
PEN = np.r_[np.linspace(-12, -4, 40), np.linspace(-4, 4, 161), np.linspace(4, 12, 40)]


def parts(p, z):
    a, b, r, m, s = p
    b, r, s = np.logaddexp(0, b), np.tanh(r), np.logaddexp(0, s) + 1e-3     # as in fit.SVI
    q = np.sqrt((z - m) ** 2 + s * s)
    return a + b * (r * (z - m) + q), b * (r + (z - m) / q), b * s * s / q ** 3


def check(p, th, z):
    y, d1, d2 = parts(p, z)
    pos = y.min() > 0
    y = np.maximum(y, 1e-10)
    g = (1 - z * d1 / (2 * y)) ** 2 - th * d1 ** 2 / 4 * (1 / (th * y) + 0.25) + d2 / 2
    return g, np.abs(d1) * np.sqrt(th), pos


def passes(p, th):
    g, lee, pos = check(p, th, FULL)
    return pos and g.min() >= -1e-4 and lee.max() <= 2


def fit_part(p, z):
    return np.sqrt(np.maximum(parts(p, z)[0], 1e-10))


def natural(p):
    a, b, r, m, s = p
    return np.array([a, np.logaddexp(0, b), np.tanh(r), m, np.logaddexp(0, s) + 1e-3])


def raw(q):
    a, b, r, m, s = q
    return np.array([a, np.log(np.expm1(max(b, 1e-9))), np.arctanh(np.clip(r, -0.999999, 0.999999)), m,
                     np.log(np.expm1(max(s - 1e-3, 1e-9)))])


def gj_point(p, th):
    """Section 5.1 point for parameters p (in z, y units). Returns params or None."""
    a, b, r, m, s = natural(p)
    A, B, M_, S = th * a, np.sqrt(th) * b, np.sqrt(th) * m, np.sqrt(th) * s
    h = np.hypot(M_, S); w = A + B * (-r * M_ + h)
    if not w > 0:
        return None
    psi = B / (2 * np.sqrt(w)) * (r - M_ / h); put = B * (1 - r) / np.sqrt(w)
    call = put + 2 * psi
    if not (call > 0 and put > 0):
        return None
    vt = w * 4 * put * call / (put + call) ** 2
    B2 = np.sqrt(w) / 2 * (call + put); r2 = 1 - put * np.sqrt(w) / B2
    beta = r2 - 2 * psi * np.sqrt(w) / B2
    if not (0 < abs(beta) <= 1 and abs(r2) < 1):
        return None
    alpha = np.sign(beta) * np.sqrt(1 / beta ** 2 - 1)
    den = B2 * (-r2 + np.sign(alpha) * np.sqrt(1 + alpha ** 2) - alpha * np.sqrt(1 - r2 ** 2))
    if not np.isfinite(den) or abs(den) < 1e-14:
        return None
    m2 = (w - vt) / den; s2 = alpha * m2; a2 = vt - B2 * s2 * np.sqrt(1 - r2 ** 2)
    if not s2 > 0:
        return None
    return raw((a2 / th, B2 / np.sqrt(th), r2, m2 / np.sqrt(th), s2 / np.sqrt(th)))


def penalised(q, z, s, th, lam):
    def res(x):
        g, lee, _ = check(x, th, PEN)
        return np.r_[fit_part(x, z) - s, np.sqrt(lam / len(PEN)) * np.maximum(2e-3 - g, 0),
                     np.sqrt(lam) * np.maximum(lee.max() - 1.99, 0)]
    return least_squares(res, q, max_nfev=60).x


def ssvi_fallback(z, y, th):
    u = A.fit(("ssvi", z, y, th, 0))
    a = th * np.exp(u[0]); rho = 0.999 * np.tanh(u[1]); c = a * (1 + abs(rho))
    phi = 0.999 * min(4 / c, 2 / np.sqrt(c)) / (1 + np.exp(-u[2]))
    A_, B, m, sig = a / 2 * (1 - rho ** 2), a * phi / 2, -rho / phi, np.sqrt(1 - rho ** 2) / phi
    return raw((A_ / th, B / np.sqrt(th), rho, m / np.sqrt(th), sig / np.sqrt(th)))


def svi_repaired(z, y, th, n):
    """Returns (params, stage): 0 passed at once, 1 penalty, 2 section 5.1, 3 SSVI, 4 failed."""
    base = np.asarray(L.SVI.init)[0]; rng = np.random.default_rng(0); s = np.sqrt(y)
    best = min((least_squares(lambda p: fit_part(p, z) - s, base + rng.normal(0, 0.5, 5), max_nfev=60) for _ in range(n)),
               key=lambda r: r.cost).x
    if passes(best, th):
        return best, 0
    p = best
    for lam in (1.0, 100.0, 1e4, 1e6, 1e8):
        p = penalised(p, z, s, th, lam)
        if passes(p, th):
            return p, 1
    q = gj_point(best, th)
    if q is not None and passes(q, th):
        for lam in (1.0, 100.0, 1e4):
            x = penalised(q, z, s, th, lam)
            if passes(x, th) and np.sum((fit_part(x, z) - s) ** 2) < np.sum((fit_part(q, z) - s) ** 2):
                q = x
        return q, 2
    q = ssvi_fallback(z, y, th)
    return q, 3 if passes(q, th) else 4


def job(a):
    return svi_repaired(*a)


def main():
    warnings.filterwarnings("ignore"); np.seterr(all="ignore")
    res = {}
    for sym in SYMS:
        d = P.load(sym, "test"); masks = R.strike_holdout(d)
        idx = np.random.default_rng(0).choice(len(d["theta"]), min(200, len(d["theta"])), replace=False)
        out = {}
        for n in (1, 3):
            t = time.perf_counter()
            for i in idx:
                m = masks["fit"][i]; svi_repaired(d["z"][i][m], d["y"][i][m], d["theta"][i], n)
            sec = (time.perf_counter() - t) / len(idx)
            jobs = [(d["z"][i][masks["fit"][i]], d["y"][i][masks["fit"][i]], d["theta"][i], n) for i in range(len(d["theta"]))]
            with fork_context().Pool(8) as pool:
                fits = pool.map(job, jobs, chunksize=8)
            U = np.array([f[0] for f in fits])
            pred = np.sqrt(np.maximum(L.SVI.fn(d["z"], U), 1e-10))
            r = dict(ms=round(1000 * sec, 1), refit_pct=round(float(100 * np.mean([f[1] > 0 for f in fits])), 1),
                     **{f"stage{k}_pct": round(float(100 * np.mean([f[1] == k for f in fits])), 2) for k in (1, 2, 3)},
                     failed_pct=round(float(100 * np.mean([f[1] == 4 for f in fits])), 2))
            for side in ("interp", "wing"):
                e = M.rmse(pred, d, masks[side]); r[side] = round(float(100 * np.median(e[np.isfinite(e)])), 3)
            out[f"svi{n}_repaired"] = r
        for name, v in (("lite", "vega3"), ("blend", "vega8")):
            t = time.perf_counter()
            for i in idx:
                m = masks["fit"][i]; F.fit(v, d["z"][i][m], d["y"][i][m], d["theta"][i], int(i))
            out[name] = dict(ms=round(1000 * (time.perf_counter() - t) / len(idx), 1))
        res[sym] = out
        print(sym, json.dumps(out), flush=True)
    (ROOT / "results/blend_full/svi_repair_speed.json").write_text(json.dumps(res, indent=1))
    runlog.log("svi_repair_speed", {}, res)


if __name__ == "__main__":
    main()
