"""Additive closed-form families built from a fixed primitive dictionary.

A candidate formula is y(z) = c0 + sum_t c_t psi_t((z - m_t)/s_t). Each candidate is refitted
on every slice with variable projection (linear c solved exactly, only m, s iterated) and
scored like any baseline. An optional external ranking can order or restrict the dictionary;
all subsets up to `max_terms` can then be tried, giving a complexity/loss Pareto front.
"""
from itertools import combinations_with_replacement
import numpy as np
from . import formula_calibration as L

_P = {
    "lin": lambda z, m, s: z,
    "hyp": lambda z, m, s: np.sqrt((z - m) ** 2 + s ** 2),
    "tanh": lambda z, m, s: np.tanh((z - m) / s),
    "softplus": lambda z, m, s: s * np.logaddexp(0, (z - m) / s),
    "gauss": lambda z, m, s: np.exp(-((z - m) / s) ** 2),
    "z_tanh": lambda z, m, s: z * np.tanh((z - m) / s),
    "logq": lambda z, m, s: np.log1p(((z - m) / s) ** 2),
    "atan": lambda z, m, s: np.arctan((z - m) / s),
}
S_FLOOR = 0.1
NONLINEAR = [t for t in _P if t != "lin"]
STR = {"lin": "z", "hyp": "sqrt((z-m{i})^2+s{i}^2)", "tanh": "tanh((z-m{i})/s{i})",
       "softplus": "s{i}*log(1+exp((z-m{i})/s{i}))", "gauss": "exp(-((z-m{i})/s{i})^2)",
       "z_tanh": "z*tanh((z-m{i})/s{i})", "logq": "log(1+((z-m{i})/s{i})^2)", "atan": "atan((z-m{i})/s{i})"}


def formula(terms):
    return "y = c0" + "".join(f" + c{i}*" + STR[t].format(i=i) for i, t in enumerate(terms, 1))


def n_params(terms):
    return 1 + len(terms) + 2 * sum(t != "lin" for t in terms)


def complexity(terms):
    """PySR-style node count (operators, constants, variables)."""
    nodes = {"lin": 1, "hyp": 10, "tanh": 6, "softplus": 11, "gauss": 8, "z_tanh": 8, "logq": 10, "atan": 6}
    return 1 + sum(nodes[t] + 3 for t in terms)   # "+ c * term"


def _columns(terms, z, nl):
    """Design matrix (S,N,1+T) given nonlinear params nl (S, 2*M) = [m, raw_s]*."""
    cols, j = [np.ones_like(z)], 0
    for t in terms:
        if t == "lin":
            cols.append(z)
        else:
            m = nl[:, j:j + 1]
            s = np.logaddexp(0, nl[:, j + 1:j + 2]) + S_FLOOR
            cols.append(_P[t](z, m, s))
            j += 2
    return np.stack(cols, -1)


def family(terms):
    """The same candidate as a fit.Family: params = [c0..cT, (m, raw_s) per nonlinear term]."""
    nlin = 1 + len(terms)

    def fn(z, p):
        return (_columns(terms, z, p[:, nlin:]) * p[:, None, :nlin]).sum(-1)

    n = n_params(terms)
    flat = np.zeros((1, n)); flat[0, 0] = 1.0     # y = 1: admissible, the restart point for constraints
    def starts(z, y, mask, n_starts=4, seed=0):
        """Tame nonlinear params with the linear coefficients solved for them."""
        rng = np.random.default_rng(seed)
        M = sum(t != "lin" for t in terms)
        out = []
        for k in range(n_starts):
            q = np.zeros((len(y), n))
            q[:, nlin::2] = rng.uniform(-1, 1, M) if k else 0.0
            q[:, nlin + 1::2] = rng.uniform(-0.5, 1.5, M) if k else 0.5
            q[:, :nlin] = _solve_linear(_columns(terms, z, q[:, nlin:]), y, mask / (2 * np.sqrt(y)))
            out.append(q)
        return out

    return L.Family("+".join(terms), n, fn, flat, starts)


def _solve_linear(A, y, w):
    Aw = A * w[..., None]
    G = np.einsum("snp,snq->spq", Aw, Aw) + 1e-9 * np.eye(A.shape[-1])
    return np.linalg.solve(G, np.einsum("snp,sn->sp", Aw, y * w)[..., None])[..., 0]


def varpro_fit(terms, data, iters=40, n_starts=6, seed=0):
    """Variable-projection LM on every slice. Returns full params (S,P) for `family(terms)`."""
    z, mask = data["z"], data["mask"]
    y = np.where(mask, data["y"], 1.0)
    S = len(y)
    w = mask / (2 * np.sqrt(y))                      # first-order relative-vol weighting
    M = sum(t != "lin" for t in terms)
    rng = np.random.default_rng(seed)

    def resid(nl):
        A = _columns(terms, z, nl)
        c = _solve_linear(A, y, w)
        return ((A * c[:, None, :]).sum(-1) - y) * w, c

    best_nl, best_cost = np.zeros((S, 2 * M)), np.full(S, np.inf)
    for start in range(n_starts if M else 1):
        nl = np.zeros((S, 2 * M))
        if M:
            nl[:, 0::2] = rng.uniform(-1.5, 1.0, M) if start else 0.0
            nl[:, 1::2] = rng.uniform(-1.0, 2.0, M) if start else 0.5
        r, _ = resid(nl)
        cost = np.nan_to_num((r ** 2).sum(1), nan=np.inf)
        mu = np.full(S, 1e-2)
        for _ in range(iters if M else 0):
            J = np.stack([(resid(nl + 1e-6 * np.eye(2 * M)[j])[0] - r) / 1e-6 for j in range(2 * M)], 2)
            J = np.nan_to_num(J, posinf=0, neginf=0)
            A = np.einsum("snp,snq->spq", J, J)
            gv = np.einsum("snp,sn->sp", J, r)
            D = np.einsum("spp->sp", A) + 1e-8
            step = np.linalg.solve(A + (mu[:, None] * D)[:, :, None] * np.eye(2 * M), -gv[..., None])[..., 0]
            cand = np.clip(nl + step, -8, 8)
            rc, _ = resid(cand)
            cc = np.nan_to_num((rc ** 2).sum(1), nan=np.inf)
            ok = cc < cost
            nl, r = np.where(ok[:, None], cand, nl), np.where(ok[:, None], rc, r)
            cost = np.where(ok, cc, cost)
            mu = np.clip(np.where(ok, mu / 3, mu * 4), 1e-9, 1e9)
        better = cost < best_cost
        best_nl = np.where(better[:, None], nl, best_nl)
        best_cost = np.where(better, cost, best_cost)
    _, c = resid(best_nl)
    return np.concatenate([c, best_nl], 1)


def evaluate(terms, data, lam=0.0, polish=True, **kw):
    """Fit a candidate on all slices; returns params and per-slice relative vol RMSE."""
    fam = family(terms)
    p = varpro_fit(terms, data, **kw)
    if polish or lam > 0:
        y = np.where(data["mask"], data["y"], 1.0)
        p, _ = L.lm(fam, p, data["z"], y, data["mask"], data["theta"], lam, iters=30)
    return p, L.vol_rmse(fam, p, data)


def candidates(ranked, max_terms=3):
    for k in range(1, max_terms + 1):
        yield from (c for c in combinations_with_replacement(ranked, k) if c.count("lin") <= 1)


def pareto(ranked, data, max_terms=3, **kw):
    """Score every subset of the ranked edges. Returns rows sorted by (n_params, loss)."""
    rows = []
    for terms in candidates(ranked, max_terms):
        _, rmse = evaluate(terms, data, polish=False, **kw)
        rows.append(dict(terms=list(terms), n_params=n_params(terms), complexity=complexity(terms),
                         median_rmse=float(np.median(rmse)), mean_log_mse=float(np.mean(np.log(rmse ** 2 + 1e-16))),
                         formula=formula(terms)))
    rows.sort(key=lambda r: (r["n_params"], r["median_rmse"]))
    best = np.inf
    for r in rows:
        r["on_front"] = r["median_rmse"] < best * 0.97
        best = min(best, r["median_rmse"])
    return rows
