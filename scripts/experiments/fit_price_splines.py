"""Fixed-basis curve fits and a convex call-price spline (arbitrage-free in strike by construction),
against SVI and hyp+hyp, on identical smiles and strikes.

Usage: run_edges.py NIFTY --period val|test|wf [--workers 4] [--methods svi ...]
  val  = 1 Jul - 31 Dec 2025 (never used to choose anything), test = 2026, wf = 2023-2025 (the span scored by
  walk-forward evaluation in run_d3tail.py; these smiles are fitted per smile, nothing is trained on them).
All settings are fixed in advance (no tuning): 8 coefficients per smile for every edge method.

Methods (per smile; z, y, theta as in CONTRACT.md):
  svi, found:hyp+hyp  the fitter of run_final_eval.py (multistart LM, varpro for hyp+hyp), then the
                      arbitrage-constrained refit (fit.constrain).
  bspline_y           y(z) = cubic B-spline, 8 coefficients, clamped knots uniform on z in [-4, 3], straight-line
                      tails. Ridge 1e-3 on second differences of the coefficients (the 8 coefficients are not
                      all identified by a smile's quotes otherwise). Then fit.constrain.
  rbf_y               y(z) = c0 + sum_{k=1..7} a_k exp(-((z - mu_k)/h)^2), mu_k uniform on [-4, 3], h = their
                      spacing. Ridge 1e-3 on a. Then fit.constrain.
                      For both, butterfly violations remain after fit.constrain in a large share of smiles; they sit
                      at |z| ~ 4 (the edge of the basis range, beyond the quotes), where only the ridge sets the shape.
  convex_price        normalised call price c(x), x = K/F, as a cubic B-spline with 8 coefficients on clamped knots
                      uniform over the smile's fit-strike range. Linear constraints on the coefficients make the
                      second derivative >= 0 (convex: no butterfly arbitrage), the slope in [-1, 0] (call spreads),
                      c >= intrinsic and c(0) <= 1. Outside the fit range: exponential tails matching value and slope at
                      the last quote (put = P e^{mu(x - xlo)} on the left, call = C e^{-lam(x - xhi)} on the right),
                      which are convex and monotone, so the guarantees hold everywhere. (First version used
                      straight-line tails; on a 1-in-20 sample of validation smiles they gave 56% wing error because
                      the price hits zero or intrinsic, i.e. zero vol, just beyond the quotes. Changed before any
                      full run.) The fit is projected exactly onto the constraint set afterwards (removes SLSQP
                      round-off of ~1e-13), and the tail decay rates are kept >= 0; both added after the first
                      BANKNIFTY validation run showed 3.8% infeasible and 0.6% grid failures from these two causes.
                      Fitted by SLSQP to vega-weighted prices (residuals approximately in relative vol). Scored after
                      inverting prices to implied vol (a price at intrinsic counts as zero vol).
Scores: held-out interior and wing strikes of data.strike_holdout, median relative vol RMSE.
Writes results/edges/<SYM>_<period>.md, caches results/edges/<SYM>_<period>/<method>.npz, one registry row.
"""
import os, sys
if sys.platform == "darwin" and "DYLD_FALLBACK_LIBRARY_PATH" not in os.environ:
    os.environ["DYLD_FALLBACK_LIBRARY_PATH"] = "/opt/homebrew/lib:/usr/lib"
    os.execv(sys.executable, [sys.executable, *sys.argv])
os.environ.setdefault("OMP_NUM_THREADS", "2")
import argparse, multiprocessing as mp, time, warnings
from pathlib import Path
import numpy as np
from scipy.interpolate import BSpline
from scipy.optimize import minimize
from scipy.stats import norm
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "src"))
from smilekan import data as R, discover as D, extract as X, fit as L, baselines as B, evalstats as E, runlog
from smilekan.finance import black_price
from smilekan.experiments.run_config import RESULTS_ROOT, knot_tag, sample_tag
from smilekan.experiments import constrained_price as CP

K = 8
RIDGE = 1e-3
ZLO, ZHI = -4.0, 3.0
CTX = {}


def _init_worker(context):
    global SPLINE_KNOTS, SPLINE_KS, T_Y
    SPLINE_KNOTS = context.pop("spline_knots")
    SPLINE_KS = context.pop("spline_ks")
    T_Y = _clamped(ZLO, ZHI, K)
    CTX.update(context)


# ---------------------------------------------------------------- y-space edges (fit.Family objects)
SPLINE_KNOTS = "x"      # x: uniform in strike; asinh: dense near the money
SPLINE_KS = 0.2         # asinh scale (fraction of log-strike range); fixed before final-test evaluation


def _clamped(lo, hi, n_coef, deg=3):
    """Clamped knot vector on [lo, hi]. With SPLINE_KNOTS=asinh and a strike range containing the money (x = 1),
    interior knots are uniform in v = asinh(log(x) / s), s = SPLINE_KS * (log hi - log lo): dense near x = 1,
    where short-dated call prices bend, sparse in the wings. Constraints use the knots, so they hold either way."""
    if SPLINE_KNOTS == "asinh" and 0 < lo < 1 < hi:          # price spline in x = K/F only
        ul, uh = np.log(lo), np.log(hi); sc = SPLINE_KS * (uh - ul)
        v = np.linspace(np.arcsinh(ul / sc), np.arcsinh(uh / sc), n_coef - deg + 1)
        inner = np.exp(sc * np.sinh(v)); inner[0], inner[-1] = lo, hi
    else:
        inner = np.linspace(lo, hi, n_coef - deg + 1)
    return np.r_[[lo] * deg, inner, [hi] * deg]

T_Y = _clamped(ZLO, ZHI, K)


def _bs_basis(z):
    """(len(z), K) cubic B-spline basis on T_Y, straight-line tails beyond [ZLO, ZHI]."""
    zc = np.clip(z, ZLO, ZHI)
    Bm = BSpline.design_matrix(zc, T_Y, 3).toarray()
    d = np.stack([BSpline(T_Y, np.eye(K)[j], 3).derivative()(np.array([ZLO, ZHI])) for j in range(K)], 1)  # (2, K)
    lo, hi = z < ZLO, z > ZHI
    Bm[lo] += (z[lo] - ZLO)[:, None] * d[0]
    Bm[hi] += (z[hi] - ZHI)[:, None] * d[1]
    return Bm

MU = np.linspace(ZLO, ZHI, K - 1)
H = MU[1] - MU[0]


def _rbf_basis(z):
    return np.c_[np.ones_like(z), np.exp(-((z[:, None] - MU[None]) / H) ** 2)]


def _family(name, basis, init, pen=None):
    def fn(z, p):
        z = np.asarray(z, float)
        if z.ndim == 2 and (z.shape[0] == 1 or np.array_equal(z, np.broadcast_to(z[0], z.shape))):
            return p @ basis(z[0]).T                          # shared grid: (S, K) @ (K, N)
        Bz = basis(z.reshape(-1)).reshape(*z.shape, K)
        return np.einsum("snk,sk->sn", Bz, p)
    return L.Family(name, K, fn, init)


def _ridge_fit(basis, pen, d, ridge=RIDGE):
    """Weighted least squares in y (weights 1/(2 sqrt y), i.e. relative vol) with a ridge penalty matrix pen."""
    z, m = d["z"], d["mask"]
    y = np.where(m, d["y"], 1.0)
    w = m / (2 * np.sqrt(y))
    out = np.zeros((len(y), K))
    for i in range(len(y)):
        A = basis(z[i][m[i]]) * w[i][m[i]][:, None]
        b = y[i][m[i]] * w[i][m[i]]
        out[i] = np.linalg.solve(A.T @ A + ridge * pen + 1e-10 * np.eye(K), A.T @ b)
    return out

D2 = np.diff(np.eye(K), 2, axis=0)
PEN_BS = D2.T @ D2
PEN_RBF = np.diag(np.r_[0.0, np.ones(K - 1)])
BSPLINE_Y = _family("bspline_y", _bs_basis, np.ones((1, K)), PEN_BS)            # all ones = flat y = 1
RBF_Y = _family("rbf_y", _rbf_basis, np.r_[1.0, np.zeros(K - 1)][None], PEN_RBF)


# ---------------------------------------------------------------- convex call-price spline
def _price_spline(xlo, xhi):
    t = _clamped(xlo, xhi, K)
    one = lambda j, nu=0, at=None: BSpline(t, np.eye(K)[j], 3).derivative(nu) if nu else BSpline(t, np.eye(K)[j], 3)
    # linear maps from coefficients to derivative-spline coefficients (sufficient sign conditions)
    D1 = np.stack([one(j, 1).c[: K - 1] for j in range(K)], 1)          # (K-1, K): s' coefficients
    D2m = np.stack([one(j, 2).c[: K - 2] for j in range(K)], 1)         # (K-2, K): s'' coefficients
    ends = np.array([xlo, xhi])
    V = np.stack([one(j)(ends) for j in range(K)], 1)                    # values at ends (2, K)
    S = np.stack([one(j, 1)(ends) for j in range(K)], 1)                 # slopes at ends (2, K)
    return t, D1, D2m, V, S


def convex_fit(x, c, wgt, theta0):
    """One smile: coefficients beta minimising ||wgt (A beta - c)||^2 under the shape constraints."""
    xlo, xhi = x.min(), x.max()
    t, D1, D2m, V, S = _price_spline(xlo, xhi)
    A = BSpline.design_matrix(x, t, 3).toarray()
    Aw, cw = A * wgt[:, None], c * wgt
    # constraints G beta >= h
    G = np.vstack([D2m,                       # s'' coefficients >= 0       (convex)
                   D1,                        # s' coefficients >= -1       (call-spread lower bound)
                   -D1,                       # s' coefficients <= 0        (decreasing in strike)
                   V[0],                      # s(xlo) >= max(1 - xlo, 0)   (above intrinsic; with the slopes, everywhere)
                   V[1],                      # s(xhi) >= 0
                   -(V[0] - xlo * S[0])])     # left straight line at x = 0 is <= 1 (price <= forward)
    h = np.r_[np.zeros(len(D2m)), -np.ones(len(D1)), np.zeros(len(D1)), max(1 - xlo, 0.0), 0.0, -1.0]
    # feasible start: a flat-vol Black price (convex, slope in (-1, 0), above intrinsic) sampled at the Greville
    # abscissae; such coefficients satisfy every constraint above.
    grev = np.array([t[j + 1:j + 4].mean() for j in range(K)])
    beta_f = black_price(1.0, grev, np.full(K, theta0), True)
    cons = {"type": "ineq", "fun": lambda b: G @ b - h, "jac": lambda b: G}
    sc = 1.0 / max(np.abs(cw).max(), 1e-12)                  # scale the objective to order 1
    obj = lambda b: sc * (r := Aw @ b - cw) @ r
    jac = lambda b: 2 * sc * Aw.T @ (Aw @ b - cw)
    res = minimize(obj, beta_f, jac=jac, constraints=[cons], method="SLSQP", options=dict(maxiter=500, ftol=1e-15))
    beta = _project(res.x, t, xlo)                            # exact: removes round-off outside the constraints
    if beta is None or obj(beta) > obj(beta_f):
        beta = beta_f
    return beta, (xlo, xhi), bool(np.all(G @ beta - h >= -1e-12)), True


def _project(beta, t, xlo):
    """Map coefficients onto the constraint set exactly, via slope coefficients delta_j = (b_{j+1} - b_j) / dt_j:
    clip delta to [-1, 0], make it nondecreasing (convex), then clip the level b_0 to its bounds.
    A point already inside the set is unchanged."""
    dt = (t[4:K + 3] - t[1:K]) / 3
    delta = np.maximum.accumulate(np.clip(np.diff(beta) / dt, -1.0, 0.0))
    demand = -np.sum(delta * dt) - xlo * delta[0]
    delta *= min(1.0, 1.0 / max(demand, 1.0))
    steps = np.r_[0.0, np.cumsum(delta * dt)]
    lo = max(1 - xlo, 0.0, -steps[-1])                       # above intrinsic at xlo, nonnegative at xhi
    hi = 1 + xlo * delta[0]                                  # left line at x = 0 at most 1
    if lo > hi:
        return None
    return np.clip(beta[0], lo, hi) + steps


def convex_eval(beta, rng, x):
    xlo, xhi = rng
    t = _clamped(xlo, xhi, K)
    s = BSpline(t, beta, 3)
    ds = s.derivative()
    out = s(np.clip(x, xlo, xhi))
    lo, hi = x < xlo, x > xhi
    # A power put tail reaches P(0)=0; the exponential call tail tends to zero. Both match endpoint value/slope.
    P, dP = s(xlo) - (1 - xlo), ds(xlo) + 1
    gamma = max(dP * xlo / P, 1.0) if P > 1e-14 else 1.0
    out[lo] = 1 - x[lo] + max(P, 0.0) * np.clip(x[lo] / xlo, 0, 1) ** gamma
    C, dC = s(xhi), ds(xhi)
    lam = max(-dC / C, 0.0) if C > 1e-14 else 0.0
    out[hi] = max(C, 0.0) * np.exp(-lam * (x[hi] - xhi))
    return out


def convex_method(d, masks):
    """Fit every smile on fit strikes; return per-smile errors, constraint status and a grid check."""
    S = len(d["theta"])
    res = {s: np.full(S, np.nan) for s in ("interp", "wing")}
    iv_fail = {s: np.zeros(S, int) for s in ("interp", "wing")}
    iv_total = {s: np.zeros(S, int) for s in ("interp", "wing")}
    feasible, start_ok, grid_bad = np.zeros(S, bool), np.zeros(S, bool), np.zeros(S, int)
    for i in range(S):
        th = d["theta"][i]
        m = masks["fit"][i]
        z, y = d["z"][i][m], d["y"][i][m]
        o = np.argsort(z); z, y = z[o], y[o]
        x = np.exp(z * np.sqrt(th)); w = y * th
        c = black_price(1.0, x, w, True)
        d1 = -np.log(x) / np.sqrt(w) + np.sqrt(w) / 2
        wgt = 1 / (np.maximum(norm.pdf(d1), 1e-3) * np.sqrt(th))         # price error -> relative vol error
        beta, rng, feasible[i], start_ok[i] = convex_fit(x, c, wgt, th)
        g = np.linspace(0.0, 2.0 * x.max(), 2001)                        # includes the K=0 call upper bound
        cg = convex_eval(beta, rng, g)
        grid_bad[i] = CP.static_grid_violation_count(g, cg)
        for s in ("interp", "wing"):
            hm = masks[s][i]
            if not hm.any():
                continue
            zh, yh = d["z"][i][hm], d["y"][i][hm]
            xh = np.exp(zh * np.sqrt(th))
            ch = convex_eval(beta, rng, xh)
            res[s][i], iv_fail[s][i], iv_total[s][i] = E.price_relative_vol_rmse(ch, xh, th, yh)
    return res, iv_fail, iv_total, feasible & start_ok, grid_bad


# ---------------------------------------------------------------- driver
def one(name):
    warnings.filterwarnings("ignore"); np.seterr(all="ignore")
    t0 = time.time()
    d, masks = CTX["data"], CTX["masks"]
    fit_d = dict(d, mask=masks["fit"])
    out = {}
    if name == "convex_price":
        res, iv_fail, iv_total, feas, bad = convex_method(d, masks)
        out.update(interp=res["interp"], wing=res["wing"], feasible=feas, grid_violations=bad,
                   interp_iv_failures=iv_fail["interp"], wing_iv_failures=iv_fail["wing"],
                   interp_iv_total=iv_total["interp"], wing_iv_total=iv_total["wing"],
                   viol=bad > 0, n_params=K)
    else:
        if name == "svi":
            fam = L.SVI
            p, _ = B.multistart_fit(fam, fit_d, n_extra=16, rounds=4, max_blocks=8)
        elif name == "found:hyp+hyp":
            fam = X.family(["hyp", "hyp"])
            y = np.where(fit_d["mask"], fit_d["y"], 1.0)
            p, cost = B.multistart_fit(fam, fit_d, n_extra=16, rounds=4, max_blocks=8)
            q = X.varpro_fit(["hyp", "hyp"], fit_d)
            q, qc = L.lm(fam, q, fit_d["z"], y, fit_d["mask"], fit_d["theta"], 0.0, iters=60)
            p = np.where((np.nan_to_num(qc, nan=np.inf) < np.nan_to_num(cost, nan=np.inf))[:, None], q, p)
        elif name == "bspline_y":
            fam = BSPLINE_Y; p = _ridge_fit(_bs_basis, PEN_BS, fit_d)
        elif name == "rbf_y":
            fam = RBF_Y; p = _ridge_fit(_rbf_basis, PEN_RBF, fit_d)
        p_con, left = L.constrain(fam, p, fit_d, D.violations)
        for s in ("interp", "wing"):
            out[s] = D.slice_rmse(fam, p_con, dict(d, mask=masks[s]))
            out["raw_" + s] = D.slice_rmse(fam, p, dict(d, mask=masks[s]))
        out.update(viol=left, raw_viol=D.violations(fam, p, d["theta"]), n_params=fam.n_params)
    out["seconds"] = time.time() - t0
    np.savez_compressed(CTX["dir"] / f"{name.replace(':', '_')}.npz", date=d["date"], expiry=d["expiry"],
                        holdout_every=4, holdout_offset=-1, wing_fraction=0.15,
                        holdout_protocol=R.HOLDOUT_PROTOCOL, **out)
    print(f"done {name} in {out['seconds']:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("symbol"); ap.add_argument("--period", choices=["val", "test", "wf"], required=True)
    ap.add_argument("--methods", nargs="+", default=None, help="subset of methods (default: all)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--spline-knots", choices=["x", "asinh"], default="x")
    ap.add_argument("--spline-ks", type=float, default=0.2)
    ap.add_argument("--max-smiles", type=int, default=None, help="deterministic prefix for smoke tests only")
    a = ap.parse_args()
    if a.spline_ks <= 0:
        ap.error("--spline-ks must be positive")
    global SPLINE_KNOTS, SPLINE_KS, T_Y
    SPLINE_KNOTS, SPLINE_KS = a.spline_knots, a.spline_ks
    T_Y = _clamped(ZLO, ZHI, K)
    data = R.load_slices(a.symbol)
    if a.period == "wf":     # walk-forward evaluation span: 2023-01-01 to 2025-12-31
        dt = data["date"].astype("datetime64[D]")
        d = R.subset(data, (dt >= np.datetime64("2023-01-01")) & (dt < np.datetime64("2026-01-01")))
    else:
        d = R.subset(data, R.day_split(data)[a.period])
    if a.max_smiles is not None:
        d = R.subset(d, np.arange(min(a.max_smiles, len(d["theta"]))))
    masks = R.strike_holdout(d)
    config_tag = sample_tag(knot_tag(SPLINE_KNOTS, SPLINE_KS), n=a.max_smiles)
    out = RESULTS_ROOT / "price_spline_tails" / "edges" / config_tag / f"{a.symbol}_{a.period}"
    out.mkdir(parents=True, exist_ok=True)
    names = a.methods or ["svi", "found:hyp+hyp", "bspline_y", "rbf_y", "convex_price"]
    CTX.update(data=d, masks=masks, dir=out)
    todo = [n for n in names if not E.artifact_matches_protocol(out / f"{n.replace(':', '_')}.npz",
                                                                 d["date"], d["expiry"])]
    print(f"{len(d['theta'])} smiles; to fit: {todo}", flush=True)
    if todo:
        # spawn is safe with Torch/macOS and avoids relying on inherited mutable module globals.
        worker_context = dict(CTX, spline_knots=SPLINE_KNOTS, spline_ks=SPLINE_KS)
        with mp.get_context("spawn").Pool(min(a.workers, len(todo)), initializer=_init_worker,
                                           initargs=(worker_context,)) as pool:
            pool.map(one, todo, chunksize=1)
    res = {n: np.load(out / f"{n.replace(':', '_')}.npz") for n in names}
    label = {"val": "validation period (Jul-Dec 2025)", "test": "2026 test period",
             "wf": "walk-forward span (2023-2025)"}[a.period]
    md = [f"# {a.symbol}: curve-fit experiments and a convex price spline, {label}, {len(d['theta'])} smiles",
          "Generated by scripts/run_edges.py (settings fixed in advance; see its docstring). Errors: median relative "
          "vol RMSE in % on held-out strikes. ratio = median over smiles of error / SVI error. violating_pct: share of "
          "smiles still violating after fitting (y-space methods: butterfly, Lee or y <= 0 on |z| <= 12 after the "
          "constrained refit; convex_price: any convexity, slope or bound failure on a dense strike grid). "
          "Protocol: reconstruction of stored whole-smile-repaired targets; the repair and forward estimation occur "
          "before strike holdout, so this is not prediction of quotes unseen by preprocessing."]
    rows = []
    svi = res.get("svi")
    for n, r in res.items():
        rows.append(dict(method=n, params=int(r["n_params"]),
                         interp=100 * np.nanmedian(r["interp"]), wing=100 * np.nanmedian(r["wing"]),
                         interp_ratio=float(np.nanmedian(r["interp"] / svi["interp"])) if svi is not None else float("nan"),
                         wing_ratio=float(np.nanmedian(r["wing"] / svi["wing"])) if svi is not None else float("nan"),
                         interp_iv_failure_pct=E.inversion_failure_pct(r, "interp"),
                         wing_iv_failure_pct=E.inversion_failure_pct(r, "wing"),
                         violating_pct=100 * np.mean(r["viol"]),
                         raw_violating_pct=100 * np.mean(r["raw_viol"]) if "raw_viol" in r.files else 0.0))
    md.append(E.markdown_table(rows))
    if "convex_price" in res and "feasible" in res["convex_price"].files:
        md.append(f"convex_price: constraint-feasible solutions {100 * res['convex_price']['feasible'].mean():.1f}% of smiles; "
                  f"smiles with any grid violation {100 * (res['convex_price']['grid_violations'] > 0).mean():.2f}%.")
    for ref in E.available_references(res):
        for s in ("interp", "wing"):
            md += [f"## Paired against {ref}, held-out {s}",
                   E.markdown_table(E.compare({n: r[s] for n, r in res.items()}, ref, day=d["date"]))]
    summary_path = out.parent / f"{a.symbol}_{a.period}.md"
    summary_path.write_text("\n\n".join(md) + "\n")
    runlog.log("curve_fit_experiments", dict(symbol=a.symbol, period=a.period, methods=names, K=K, ridge=RIDGE,
                                               holdout_protocol=R.HOLDOUT_PROTOCOL,
                                                spline_knots=SPLINE_KNOTS, spline_ks=SPLINE_KS,
                                                max_smiles=a.max_smiles, output_dir=str(out.relative_to(ROOT))),
                {r["method"]: r for r in rows},
                record_path=out.parent / f"{a.symbol}_{a.period}.run.json",
                artifact_paths=[summary_path, *[out / f"{n.replace(':', '_')}.npz" for n in names]])
    print("\n\n".join(md))


if __name__ == "__main__":
    main()
