"""Real-data pipeline: NSE bhavcopy rows -> arbitrage-repaired smile slices (see data/README.md).

Price used: `close`, only when volume >= MIN_VOLUME and close == settle. NSE replaces the settle price
of a traded strike by a theoretical price when the last trade is stale, so disagreement flags stale closes.
Volume is in contracts in both file formats; open interest is in units of the index.
"""
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from .finance import implied_total_var

ROOT = Path(__file__).resolve().parents[3]
SLICES = ROOT / "data/processed/slices"
N_MAX = 64
MIN_QUOTES, MIN_PER_SIDE = 8, 2
MIN_VOLUME, MIN_PRICE = 10, 1.0
TICK = 0.05
MAX_RATE = 0.12                       # bounds on the parity discount factor: exp(-MAX_RATE*T) <= D <= 1
PRIOR_RATE, PRIOR_RATE_SD = 0.065, 0.015   # weak prior on the parity discount rate (Indian money-market level)
VAL_FROM = np.datetime64("2025-07-01")
TEST_FROM = np.datetime64("2026-01-01")
HOLDOUT_PROTOCOL = "post_repair_reconstruction"

# ---------------------------------------------------------------- forward and discount
def parity_fit(K, diff, weight, T, iters=20):
    """Robust (Huber IRLS) fit of C - P = D (F - K). Returns F, D, D_raw, residuals.

    The slope D is poorly identified on a narrow strike range, so the regression estimate D_raw is
    shrunk towards exp(-PRIOR_RATE*T) in proportion to its standard error.
    """
    K, diff, weight = (np.asarray(a, float) for a in (K, diff, weight))
    D0, tau = np.exp(-PRIOR_RATE * T), PRIOR_RATE_SD * T + 1e-5
    w = weight / weight.mean()
    for _ in range(iters):
        kb, db = np.average(K, weights=w), np.average(diff, weights=w)
        sxx = np.sum(w * (K - kb) ** 2)
        D_raw = -np.sum(w * (K - kb) * (diff - db)) / sxx
        scale = max(1.4826 * np.median(np.abs(diff - db + D_raw * (K - kb))), 0.5)
        se2 = scale ** 2 / sxx
        D = (D_raw / se2 + D0 / tau ** 2) / (1 / se2 + 1 / tau ** 2)
        D = float(np.clip(D, np.exp(-MAX_RATE * T), 1.0))
        F = kb + db / D
        res = diff - D * (F - K)
        w = weight / weight.mean() * np.minimum(1, 1.345 * scale / np.maximum(np.abs(res), 1e-12))
    return F, D, D_raw, res

# ---------------------------------------------------------------- static-arbitrage repair
def repair_calls(x, c):
    """Smallest L1 change making normalised calls c(x), x = K/F, free of static arbitrage.

    Constraints: c >= max(1-x, 0), slopes within [-1, 0] and non-decreasing (convexity),
    including the anchor c(0) = 1. x must be strictly increasing.
    """
    x, c = np.asarray(x, float), np.asarray(c, float)
    n = len(x)
    xa = np.concatenate([[0.0], x])
    h = np.diff(xa)
    S = np.zeros((n, n))               # slopes s = S c + s0
    S[np.arange(n), np.arange(n)] = 1 / h
    S[np.arange(1, n), np.arange(n - 1)] = -1 / h[1:]
    s0 = np.zeros(n); s0[0] = -1 / h[0]
    A = np.vstack([S[:-1] - S[1:], -S[:1], S[-1:]])
    b = np.concatenate([s0[1:] - s0[:-1], [1 + s0[0]], [-s0[-1]]])
    eps = 0.2e-6
    lb = np.maximum(1 - x, 0) + eps
    # variables: up, down >= 0 with c_new = c + up - down
    Aub = np.vstack([np.hstack([A, -A]), np.hstack([-np.eye(n), np.eye(n)])])
    bub = np.concatenate([b - A @ c, c - lb])
    sol = linprog(np.ones(2 * n), A_ub=Aub, b_ub=bub, bounds=(0, None), method="highs")
    if not sol.success:
        return None
    return c + sol.x[:n] - sol.x[n:]

def arbitrage_violations(x, c, tol=1e-9):
    """Number of violated static-arbitrage conditions (used for reporting and tests)."""
    xa, ca = np.concatenate([[0.0], x]), np.concatenate([[1.0], c])
    s = np.diff(ca) / np.diff(xa)
    return int((np.diff(s) < -tol / np.diff(xa)[1:]).sum() + (s < -1 - 1e-6).sum()
               + (s > 1e-6).sum() + (c < np.maximum(1 - x, 0) - tol).sum())

def atm_total_var(k, w, n=5):
    """w at k = 0 from a quadratic through the n quotes nearest the money."""
    idx = np.argsort(np.abs(k))[:n]
    coef = np.polyfit(k[idx], w[idx], 2 if len(idx) > 3 else 1)
    return float(coef[-1])

# ---------------------------------------------------------------- one slice
def build_slice(K, is_call, price, volume, oi, T, fut=None, stats=None):
    """Quotes of one (date, symbol, expiry), all strikes and both types -> slice dict or reason string."""
    stats = {} if stats is None else stats
    def count(key, n): stats[key] = stats.get(key, 0) + int(n)

    # parity pairs: strikes where both sides pass the liquidity filter
    calls = {k: (p, v) for k, c, p, v in zip(K, is_call, price, volume) if c}
    puts = {k: (p, v) for k, c, p, v in zip(K, is_call, price, volume) if not c}
    ks = np.array(sorted(calls.keys() & puts.keys()), float)
    F = None
    if len(ks) >= 3:
        diff = np.array([calls[k][0] - puts[k][0] for k in ks])
        wt = np.sqrt([min(calls[k][1], puts[k][1]) for k in ks])
        i0 = np.argmin(np.abs(diff))
        F0 = ks[i0] + diff[i0]
        for width in (0.03, 0.08, 0.2):
            near = np.abs(ks / F0 - 1) <= width
            if near.sum() >= 5 or (width == 0.2 and near.sum() >= 3):
                F, D, D_raw, res = parity_fit(ks[near], diff[near], wt[near], T)
                npairs, source, resid = int(near.sum()), 1, float(np.median(np.abs(res)) / F)
                break
    if F is None:
        if fut is None:
            return "no_forward"
        F, D, D_raw, npairs, source, resid = fut, np.exp(-PRIOR_RATE * T), np.nan, 0, 2, np.nan

    otm = is_call == (K >= F)
    otm &= price >= MIN_PRICE
    count("q_otm_price", otm.sum())
    K, is_call, price, volume, oi = (a[otm] for a in (K, is_call, price, volume, oi))
    order = np.argsort(K)
    K, is_call, price, volume, oi = (a[order] for a in (K, is_call, price, volume, oi))
    if len(K) < MIN_QUOTES:
        return "few_quotes"
    if min((K < F).sum(), (K >= F).sum()) < MIN_PER_SIDE:
        return "one_sided"

    x = K / F
    c = price / D / F + np.where(is_call, 0.0, 1 - x)     # normalised undiscounted call
    viol = arbitrage_violations(x, c)
    fixed = repair_calls(x, c)
    if fixed is None:
        return "repair_failed"
    adj = np.abs(fixed - c) * F * D                       # price change in index points
    otm_new = np.where(is_call, fixed, fixed - (1 - x))
    w = implied_total_var(otm_new, 1.0, x, is_call)
    w_raw = implied_total_var(price / D / F, 1.0, x, is_call)
    # quotes repaired down to (numerically) zero value carry no volatility information
    good = np.isfinite(w) & (w > 0) & (otm_new * F * D >= TICK)
    count("q_iv_fail", (~good).sum())
    k = np.log(x)
    k, w, w_raw, K, adj, volume = (a[good] for a in (k, w, w_raw, K, adj, volume))
    if len(k) < MIN_QUOTES or min((k < 0).sum(), (k >= 0).sum()) < MIN_PER_SIDE:
        return "few_quotes_after_iv"
    theta = atm_total_var(k, w)
    if not (theta > 0) or np.min(np.abs(k)) > np.sqrt(theta):
        return "no_atm"
    n_all = len(k)
    if n_all > N_MAX:
        keep = np.unique(np.round(np.linspace(0, n_all - 1, N_MAX)).astype(int))
        k, w, w_raw, K, adj, volume = (a[keep] for a in (k, w, w_raw, K, adj, volume))
    count("q_over_nmax", n_all - len(k))
    return dict(z=k / np.sqrt(theta), y=w / theta, y_raw=np.where(np.isfinite(w_raw), w_raw / theta, np.nan),
                theta=theta, F=F, D=D, D_raw=D_raw, T=T, K=K, volume=volume, adj=adj, violations=viol,
                n_pairs=npairs, F_source=source, parity_resid=resid,
                fut_basis=np.nan if fut is None else F / fut - 1)

# ---------------------------------------------------------------- all slices of one symbol
def build_symbol(bhav, symbol, progress=False):
    """bhav: DataFrame in the download_nse.py schema. Returns (slice dict, stats, rejects)."""
    df = bhav[bhav.symbol == symbol]
    futs = df[(df.kind == "FUT") & (df.volume >= MIN_VOLUME) & (df.close > 0)]
    futs = {(d, e): c for d, e, c in zip(futs.date, futs.expiry, futs.close)}
    opt = df[df.kind == "OPT"]
    stats, rejects, rows = {}, [], []

    def step(name, o):
        for yr, n in o.groupby(o.date.dt.year).size().items():
            stats[(name, yr)] = int(n)
        return o

    step("q_listed", opt)
    opt = step("q_before_expiry_day", opt[opt.expiry > opt.date])
    opt = step("q_traded", opt[opt.volume > 0])
    opt = step("q_min_volume_oi", opt[(opt.volume >= MIN_VOLUME) & (opt.oi > 0)])
    opt = step("q_not_stale", opt[(opt.close - opt.settle).abs() < TICK / 2])
    groups = opt.groupby(["date", "expiry"], sort=True)
    for i, ((date, expiry), g) in enumerate(groups):
        T = (expiry - date).days / 365.0
        g = g.drop_duplicates(["strike", "cp"])
        s = build_slice(g.strike.to_numpy(float), (g.cp == "CE").to_numpy(), g.close.to_numpy(float),
                        g.volume.to_numpy(float), g.oi.to_numpy(float), T,
                        fut=futs.get((date, expiry)), stats=stats.setdefault(("counts", date.year), {}))
        if isinstance(s, str):
            rejects.append((date.year, s))
        else:
            s["date"], s["expiry"] = np.datetime64(date, "D"), np.datetime64(expiry, "D")
            rows.append(s)
        if progress and i % 1000 == 0:
            print(f"{symbol} {i}/{groups.ngroups}", flush=True)
    return pack(rows), stats, rejects

def pack(rows):
    S = len(rows)
    N = max(len(r["z"]) for r in rows)
    out = dict(z=np.zeros((S, N)), y=np.ones((S, N)), mask=np.zeros((S, N), bool),
               y_raw=np.ones((S, N)), K=np.zeros((S, N)), volume=np.zeros((S, N)), adj=np.zeros((S, N)))
    for i, r in enumerate(rows):
        n = len(r["z"])
        out["mask"][i, :n] = True
        for key in ("z", "y", "y_raw", "K", "volume", "adj"):
            out[key][i, :n] = r[key]
    for key in ("theta", "F", "D", "D_raw", "T", "violations", "n_pairs", "F_source", "parity_resid",
                "fut_basis", "date", "expiry"):
        out[key] = np.array([r[key] for r in rows])
    return out

# ---------------------------------------------------------------- loading and splits
def load_slices(symbol, path=None):
    """Slice dict for 'NIFTY' or 'BANKNIFTY', sorted by (date, expiry)."""
    with np.load(path or SLICES / f"{symbol}.npz") as f:
        return {k: f[k] for k in f.files}

def subset(data, index):
    """Rows of every per-slice array selected by a boolean or integer index."""
    return {k: v[index] for k, v in data.items()}

def day_split(data):
    """Chronological boolean masks over slices: train, val (from 2025-07-01), test (from 2026-01-01)."""
    d = data["date"]
    return dict(train=d < VAL_FROM, val=(d >= VAL_FROM) & (d < TEST_FROM), test=d >= TEST_FROM)

def strike_holdout(data, wing_frac=0.15, every=4, offset=None):
    """Deterministic held-out strikes on stored, whole-smile-repaired slices.

    This measures reconstruction of a cleaned smile, not prediction of raw
    quotes unseen by preprocessing: `build_slice` estimates the forward and
    repairs the complete slice before this split is made.

    Returns dict of (S,N) bools: fit, interp, wing.

    wing: the outermost wing_frac of quotes on each side (extrapolation test).
    interp: every `every`-th remaining quote, never one of the 5 nearest the money (they define theta).
    `offset=None` preserves the date-modulo assignment.  An integer offset uses
    the same rotation for every slice and supports split-sensitivity checks.
    fit: the rest. Slices too small to keep 5 fit quotes hold nothing out.
    """
    mask, z = data["mask"], data["z"]
    wing, interp = np.zeros_like(mask), np.zeros_like(mask)
    days = data["date"].astype("datetime64[D]").astype(int)
    for i in range(len(mask)):
        idx = np.flatnonzero(mask[i])
        idx = idx[np.argsort(z[i, idx], kind="stable")]
        n = len(idx)
        m = max(1, int(wing_frac * n))
        atm = set(idx[np.argsort(np.abs(z[i, idx]), kind="stable")[:5]])
        out = [j for j in np.r_[idx[:m], idx[n - m:]] if j not in atm]
        inner = [j for j in idx[m:n - m] if j not in atm]
        start = days[i] % every if offset is None else int(offset) % every
        held = inner[start::every]
        if n - len(out) - len(held) >= 5:
            wing[i, out] = True
            interp[i, held] = True
    return dict(fit=mask & ~wing & ~interp, interp=interp, wing=wing)
