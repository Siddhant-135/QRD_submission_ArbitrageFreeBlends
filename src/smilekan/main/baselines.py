"""Baselines beyond the slice families in fit.py: SSVI / eSSVI surfaces, a penalised MLP, operon SR.

Every method is a function `method(data) -> (predict, info)` with
`predict(z, idx) -> y` for z of shape (len(idx), n), so all are scored by the same code.
"""
import multiprocessing as mp

import numpy as np
from scipy.optimize import least_squares

from . import formula_calibration as L
from .finance import durrleman_g
from ..parallel import fork_context

expit = lambda x: 1 / (1 + np.exp(-np.clip(x, -40, 40)))
logit = lambda p: np.log(p / (1 - p))


def subset(data, idx):
    return {k: (v[idx] if isinstance(v, np.ndarray) and len(v) == len(data["theta"]) else v) for k, v in data.items()}


def family_predictor(fam, p):
    return lambda z, idx: fam.fn(z, p[idx])


def _keep(best, p, c):
    better = c < best[1]
    return np.where(better[:, None], p, best[0]), np.where(better, c, best[1])


def _polish(fam, best, z, y, mask, theta, lam, block=40, max_blocks=10):
    """Continue LM from the incumbent, dropping slices once a block gains less than 0.01%."""
    p, c = best[0].copy(), best[1].copy()
    active = np.arange(len(c))
    for _ in range(max_blocks):
        q, cq = L.lm(fam, p[active], z[active], y[active], mask[active], theta[active], lam, block)
        gain = cq < c[active] * (1 - 1e-4)
        better = cq < c[active]
        p[active[better]], c[active[better]] = q[better], cq[better]
        active = active[gain]
        if not len(active):
            break
    return p, c


def multistart_fit(fam, data, lam=0.0, iters=30, n_extra=32, rounds=8, max_blocks=20, seed=0):
    """A stronger search on top of fit.lm, applied to every family alike (audit 1, M2 and M4).

    Unconstrained: short LM runs from the family's starts plus n_extra wider ones, `rounds` of
    perturbed restarts, then LM on the incumbent until it stops improving.
    lam > 0: weight continuation from the unconstrained optimum (lam/100, then lam) plus the
    family's own starts at lam. Returns params and the fit.py cost at the requested lam.
    """
    rng = np.random.default_rng(seed)
    z, mask, theta = data["z"], data["mask"], data["theta"]
    y = np.where(mask, data["y"], 1.0)
    S = len(theta)
    run = lambda p0, lm_lam: L.lm(fam, p0, z, y, mask, theta, lm_lam, iters)
    extra = fam.init[0] + 1.5 * rng.standard_normal((n_extra, fam.n_params))
    best = (np.tile(fam.init[0], (S, 1)), np.full(S, np.inf))
    for s0 in np.concatenate([fam.init, extra]):
        best = _keep(best, *run(np.tile(s0, (S, 1)), 0.0))
    for r in range(rounds):
        best = _keep(best, *run(best[0] + (0.3, 1.0, 0.1)[r % 3] * rng.standard_normal(best[0].shape), 0.0))
    best = _polish(fam, best, z, y, mask, theta, 0.0, max_blocks=max_blocks)
    if lam <= 0:
        return best
    warm, _ = run(best[0], lam / 100)
    best = run(warm, lam)
    for s0 in fam.init:
        best = _keep(best, *run(np.tile(s0, (S, 1)), lam))
    return _polish(fam, best, z, y, mask, theta, lam, max_blocks=max_blocks)


def _fit_chunk(args):
    fam, data, lam, kw = args
    with np.errstate(all="ignore"):
        return multistart_fit(fam, data, lam=lam, **kw)[0]


def fit_family(fam, data, lam=0.0, chunk=500, workers=1, **kw):
    """multistart_fit in chunks, optionally in forked worker processes. Returns predict, info."""
    S = len(data["theta"])
    jobs = [(fam, subset(data, np.arange(i, min(i + chunk, S))), lam, kw) for i in range(0, S, chunk)]
    if workers > 1 and len(jobs) > 1:
        # fork keeps non-picklable families (lambdified expressions) usable in the children
        global _JOBS
        _JOBS = jobs
        with fork_context().Pool(workers) as pool:
            out = pool.map(_fit_job, range(len(jobs)))
    else:
        out = [_fit_chunk(j) for j in jobs]
    p = np.concatenate(out)
    return family_predictor(fam, p), dict(params=p)


_JOBS = []


def _fit_job(i):
    return _fit_chunk(_JOBS[i])


def polish_w_loss(fam, p, data):
    """Refit each slice to squared error in total variance (Keller-Ressel & Nikulski's local loss)."""
    out = p.copy()
    for i in range(len(p)):
        m = data["mask"][i]
        z, y = data["z"][i, m][None], data["y"][i, m]

        def res(q):
            r = (fam.fn(z, q[None])[0] - y) / np.sqrt(len(y))
            return np.nan_to_num(r, nan=1e3, posinf=1e3, neginf=-1e3)

        sol = least_squares(res, p[i], method="trf", max_nfev=100)
        if 2 * sol.cost < np.sum(res(p[i]) ** 2):
            out[i] = sol.x
    return out


# ---------------------------------------------------------------- surfaces
def _ssvi_w(k, th, rho, phi):
    return th / 2 * (1 + rho * phi * k + np.sqrt((phi * k + rho) ** 2 + 1 - rho ** 2))


def _date_groups(data):
    """Index arrays per date, each sorted by maturity."""
    out = []
    for d in np.unique(data["date"]):
        i = np.flatnonzero(data["date"] == d)
        out.append(i[np.argsort(data["T"][i], kind="stable")])
    return out


def _surface_points(data, idx):
    m = data["mask"][idx]
    th = data["theta"][idx]
    s, _ = np.nonzero(m)
    k = (data["z"][idx] * np.sqrt(th)[:, None])[m]
    y = data["y"][idx][m]
    weight = 1 / np.sqrt(m.sum(1))[s]
    return s, k, y, th, weight


def _theta_init(th):
    mono = np.maximum.accumulate(th)
    return np.log(np.maximum(np.diff(mono, prepend=0.0), mono * 1e-3))


def ssvi_surface_unpack(x, n):
    """x = (rho, gamma, eta, d_1..d_n) -> theta_i, rho_i, phi_i; arbitrage-free by construction.

    theta nondecreasing; phi = eta / (theta^gamma (1+theta)^(1-gamma)) with gamma in (0, 1), which
    meets the calendar condition of Gatheral & Jacquier Theorem 4.1; eta is capped so that both
    butterfly conditions of Theorem 4.2 hold at every theta_i of the date. (The simpler sufficient
    bound eta (1+|rho|) <= 2 of eq. 4.5 was binding on NIFTY and doubled the fit error.)
    """
    rho = 0.999 * np.tanh(x[0])
    gamma = expit(x[1])
    th = np.cumsum(np.exp(x[3:3 + n]))
    phi0 = 1 / (th ** gamma * (1 + th) ** (1 - gamma))
    a = 1 + abs(rho)
    cap = min(np.min(4 / (th * phi0 * a)), np.min(2 / (np.sqrt(th * a) * phi0)))
    return th, np.full(n, rho), 0.999999 * cap * expit(x[2]) * phi0


def essvi_unpack(x, n):
    """x = (a_i, b_i, d_i) -> theta_i, rho_i, phi_i.

    With psi = theta*phi, alpha = psi(1+rho)/2 and beta = psi(1-rho)/2:
    alpha, beta, theta nondecreasing (necessary calendar conditions, Hendriks & Martini 2019),
    max(alpha, beta) < 2 and theta >= max(alpha, beta) psi / 2 (Gatheral-Jacquier Theorem 4.2).
    All hold by construction; sufficiency for calendar is enforced by a grid penalty in the fit.
    """
    al = np.minimum(np.cumsum(np.exp(x[:n])), 1.999999)
    be = np.minimum(np.cumsum(np.exp(x[n:2 * n])), 1.999999)
    psi = al + be
    rho = (al - be) / psi
    th = np.empty(n)
    prev = 0.0
    for i in range(n):
        prev = th[i] = max(prev, max(al[i], be[i]) * psi[i] / 2) + np.exp(x[2 * n + i])
    return th, rho, psi / th


def _fit_surface_date(data, idx, kind, max_nfev):
    s, k, y, th_d, weight = _surface_points(data, idx)
    n = len(idx)
    sq = np.sqrt(y)
    zg = np.concatenate([np.linspace(-30, -10, 11)[:-1], np.linspace(-10, 10, 81), np.linspace(10, 30, 11)[1:]])
    kg = zg[None] * np.sqrt(np.maximum.accumulate(th_d))[1:, None]     # calendar grid per adjacent pair
    unpack = essvi_unpack if kind == "essvi" else ssvi_surface_unpack

    def res(x):
        th, rho, phi = unpack(x, n)
        w = _ssvi_w(k, th[s], rho[s], phi[s])
        r = (np.sqrt(np.maximum(w / th_d[s], 1e-10)) - sq) * weight
        if kind == "essvi" and n > 1:
            lo = _ssvi_w(kg, th[:-1, None], rho[:-1, None], phi[:-1, None])
            hi = _ssvi_w(kg, th[1:, None], rho[1:, None], phi[1:, None])
            cal = np.maximum(lo - hi + 1e-6 * hi, 0) / hi
            r = np.concatenate([r, 300.0 * cal.ravel()])
        return r

    d0 = _theta_init(th_d)
    starts = []
    if kind == "ssvi":
        for r0, e0 in ((-0.4, 0.5), (-0.8, 0.0), (0.0, 1.5)):
            starts.append(np.concatenate([[r0, 0.0, e0 - 3.0], d0]))
    else:
        for r0, psin in ((-0.3, 0.8), (-0.6, 0.5)):
            psi = np.maximum.accumulate(psin * np.sqrt(th_d))
            al, be = psi * (1 + r0) / 2, psi * (1 - r0) / 2
            inc = lambda v: np.log(np.maximum(np.diff(np.maximum.accumulate(v), prepend=0.0), v * 1e-2))
            starts.append(np.concatenate([inc(al), inc(be), d0]))
    best = None
    for x0 in starts:
        sol = least_squares(res, x0, method="trf", bounds=(-30, 8), max_nfev=max_nfev, x_scale=1.0)
        if best is None or sol.cost < best.cost:
            best = sol
    return unpack(best.x, n)


def _normalised_ssvi(z, p):
    ratio, rho, psi = (p[:, i:i + 1] for i in range(3))
    return ratio / 2 * (1 + rho * psi * z + np.sqrt((psi * z + rho) ** 2 + 1 - rho ** 2))


def surface_fit(data, kind="ssvi", max_nfev=200):
    """Calibrate SSVI (power-law phi) or eSSVI per date. Slice params: (theta_fit/theta, rho, phi sqrt(theta))."""
    p = np.full((len(data["theta"]), 3), np.nan)
    for idx in _date_groups(data):
        th, rho, phi = _fit_surface_date(data, idx, kind, max_nfev)
        p[idx] = np.stack([th / data["theta"][idx], rho, phi * np.sqrt(data["theta"][idx])], axis=1)
    return (lambda z, idx: _normalised_ssvi(z, p[idx])), dict(params=p)


def calendar_violations(predict, data, wide=1.0, n=81, tol=1e-6):
    """Per slice: True if w drops below the previous expiry's w at some k; NaN if no previous expiry.

    k spans the overlap of the two quoted ranges (wide=1) or that range stretched by `wide`.
    """
    out = np.full(len(data["theta"]), np.nan)
    z = np.where(data["mask"], data["z"], np.nan)
    zlo, zhi = np.nanmin(z, 1), np.nanmax(z, 1)
    sq = np.sqrt(data["theta"])
    prev, cur = [], []
    for idx in _date_groups(data):
        prev += list(idx[:-1]); cur += list(idx[1:])
    if not cur:
        return out
    prev, cur = np.array(prev), np.array(cur)
    lo = np.maximum(zlo[prev] * sq[prev], zlo[cur] * sq[cur]) * wide
    hi = np.minimum(zhi[prev] * sq[prev], zhi[cur] * sq[cur]) * wide
    k = lo[:, None] + (hi - lo)[:, None] * np.linspace(0, 1, n)
    w0 = predict(k / sq[prev, None], prev) * data["theta"][prev, None]
    w1 = predict(k / sq[cur, None], cur) * data["theta"][cur, None]
    out[cur] = (w1 < w0 * (1 - tol)).any(1)
    return out


# ---------------------------------------------------------------- penalised MLP
def mlp_fit(data, lam=100.0, hidden=16, iters=1500, lr=2e-2, chunk=256, seed=0):
    """Ackerer-style fit (deep smoothing): w = SSVI prior * (1 + tanh(NN)), soft no-arbitrage penalties.

    One small network per slice, trained as a batch. Penalties: Durrleman g >= 0 and Lee slope <= 2
    on |z| <= 12, and vanishing curvature in the far wings (their large-moneyness condition).
    """
    import torch
    torch.manual_seed(seed)
    S = len(data["theta"])
    _, prior = fit_family(L.SSVI, data, n_extra=0, rounds=0, max_blocks=3)
    pp = prior["params"]
    weights = [None] * S

    def forward(W, z, p):
        W1, b1, W2, b2, W3, b3 = W
        t, r, f = torch.nn.functional.softplus(p[:, 0:1]) + 1e-4, torch.tanh(p[:, 1:2]), torch.nn.functional.softplus(p[:, 2:3])
        base = t / 2 * (1 + r * f * z + torch.sqrt((f * z + r) ** 2 + 1 - r ** 2))
        x = torch.stack([z / 4, torch.asinh(z)], dim=2)
        h = torch.tanh(torch.bmm(x, W1) + b1)
        h = torch.tanh(torch.bmm(h, W2) + b2)
        return base * (1 + torch.tanh((torch.bmm(h, W3) + b3)[..., 0]))

    zc_np = np.linspace(-12, 12, 73)
    for c0 in range(0, S, chunk):
        idx = np.arange(c0, min(c0 + chunk, S))
        n = len(idx)
        z = torch.tensor(data["z"][idx])
        sy = torch.tensor(np.sqrt(np.where(data["mask"][idx], data["y"][idx], 1.0)))
        m = torch.tensor(data["mask"][idx].astype(float))
        th = torch.tensor(data["theta"][idx])[:, None]
        p = torch.tensor(pp[idx])
        zc = torch.tensor(zc_np).expand(n, -1)
        g = torch.Generator().manual_seed(seed)
        init = lambda a, b, s: (torch.randn(1, a, b, generator=g, dtype=torch.float64) * s).repeat(n, 1, 1)
        W = [init(2, hidden, 1.0), init(1, hidden, 1.0), init(hidden, hidden, hidden ** -0.5), init(1, hidden, 0.5),
             init(hidden, 1, 0.0), init(1, 1, 0.0)]
        W = [w.requires_grad_(True) for w in W]
        opt = torch.optim.Adam(W, lr=lr)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters, eta_min=lr / 50)
        h = 1e-3
        for it in range(iters):
            y = forward(W, z, p)
            fit_loss = ((torch.sqrt(y.clamp_min(1e-8)) - sy) ** 2 * m).sum(1) / m.sum(1)
            loss = fit_loss.sum()
            if lam > 0:
                ym, y0, yp = (forward(W, zc + d, p).clamp_min(1e-6) for d in (-h, 0.0, h))
                dy, d2y = (yp - ym) / (2 * h), (yp - 2 * y0 + ym) / h ** 2
                gd = durrleman_g(zc, y0, dy, d2y, th)
                pen = (torch.relu(1e-3 - gd) ** 2).mean(1) + (torch.relu(dy.abs() * th.sqrt() - 2) ** 2).mean(1) \
                    + 1e-2 * (d2y ** 2 * (zc.abs() > 8)).mean(1)
                loss = loss + lam * min(1.0, 3 * it / iters) * pen.sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sch.step()
        for j, i in enumerate(idx):
            weights[i] = [w[j].detach() for w in W]

    def predict(z, idx, batch=256):
        out = []
        with torch.no_grad():
            for c in range(0, len(idx), batch):
                ii = idx[c:c + batch]
                W = [torch.stack([weights[i][q] for i in ii]) for q in range(6)]
                out.append(forward(W, torch.tensor(np.ascontiguousarray(z[c:c + batch])), torch.tensor(pp[ii])).numpy())
        return np.concatenate(out)

    return predict, dict(prior=pp)


# ---------------------------------------------------------------- symbolic regression (pyoperon)
def prototypes(data, k=10, grid=np.linspace(-3, 1.5, 24), seed=0):
    """k-means smile prototypes (as Keller-Ressel & Nikulski do to make SR feasible)."""
    from sklearn.cluster import KMeans
    Y = []
    for i in range(len(data["theta"])):
        m = data["mask"][i]
        o = np.argsort(data["z"][i, m])
        Y.append(np.interp(grid, data["z"][i, m][o], data["y"][i, m][o]))
    Y = np.array(Y)
    km = KMeans(min(k, len(Y)), n_init=4, random_state=seed).fit(Y)
    return grid, km.cluster_centers_


def operon_candidates(z, y, generations=200, population=500, max_length=25, max_time=60, seed=0):
    """Run pyoperon on one (z, y) set and return the expression strings on its Pareto front."""
    from pyoperon.sklearn import SymbolicRegressor
    reg = SymbolicRegressor(allowed_symbols="add,sub,mul,div,constant,variable,sqrt,square,exp,log,tanh",
                            generations=generations, population_size=population, pool_size=population,
                            max_length=max_length, max_evaluations=10 ** 7, max_time=max_time,
                            optimizer_iterations=5, objectives=["mse", "length"], n_threads=2,
                            random_state=seed, add_model_scale_term=True, add_model_intercept_term=True)
    reg.fit(np.asarray(z, float).reshape(-1, 1), np.asarray(y, float))
    return [reg.get_model_string(m["tree"], precision=8) for m in reg.pareto_front_]


def expression_family(expr, name="operon", max_params=8, seed=0):
    """Turn a fixed SR expression into a per-slice family by freeing all its non-integer constants.

    Returns None if it does not depend on z or has no / too many constants.
    """
    import sympy as sm
    x = sm.Symbol("X1")
    e = sm.sympify(expr, locals={"X1": x, "square": lambda a: a ** 2, "sqrt": sm.sqrt, "tanh": sm.tanh,
                                 "exp": sm.exp, "log": sm.log}, evaluate=False).doit()
    consts, syms = [], []

    def walk(node):
        if isinstance(node, sm.Float) or (node.is_Rational and not node.is_Integer):
            consts.append(float(node))
            syms.append(sm.Symbol(f"c{len(syms)}"))
            return syms[-1]
        if not node.args:
            return node
        return node.func(*[walk(a) for a in node.args])

    e = walk(e)
    if not (1 <= len(consts) <= max_params) or x not in e.free_symbols:
        return None
    f = sm.lambdify([x, *syms], e, "numpy")

    def fn(z, p):
        with np.errstate(all="ignore"):
            return np.broadcast_to(f(z, *[p[:, i:i + 1] for i in range(len(syms))]), z.shape).astype(float)

    fam = L.Family(name, len(consts), fn, L._starts(consts, n=6, scale=0.3, seed=seed))
    fam.expr = str(e)
    fam.constants = consts
    return fam


def operon_search(train, select, k=10, seed=0, max_time=60, n_select=200, max_params=(5, 8)):
    """SR on k prototypes of `train`, then pick the family that fits `select` slices best after per-slice refits.

    This is not a parametric SR search: operon sees one smile at a time; only the selection step
    looks at many slices. Keep the test set out of both arguments. Returns {max_params: (family, median w-MSE)} and the number of candidates.
    """
    grid, C = prototypes(train, k=k, seed=seed)
    fams, seen = [], set()
    for c, proto in enumerate(C):
        for s in operon_candidates(grid, proto, max_time=max_time, seed=seed + c):
            try:
                fam = expression_family(s, max_params=max(max_params))
            except Exception:       # sympy cannot represent / lambdify the expression
                continue
            if fam is not None and fam.expr not in seen:
                seen.add(fam.expr)
                fams.append(fam)
    rng = np.random.default_rng(seed)
    S = len(select["theta"])
    val = subset(select, rng.choice(S, min(n_select, S), replace=False))
    scored = []
    for fam in fams:
        try:
            with np.errstate(all="ignore"):
                p, _ = L.fit(fam, val, iters=25)
                r = (fam.fn(val["z"], p) - np.where(val["mask"], val["y"], 1)) * val["mask"] * val["theta"][:, None]
            mse = np.nan_to_num((r ** 2).sum(1) / val["mask"].sum(1), nan=np.inf)
        except Exception:
            continue
        scored.append((float(np.median(mse)), fam.n_params, fam))
    best = {}
    for mp in max_params:
        ok = [t for t in scored if t[1] <= mp and np.isfinite(t[0])]
        if ok:
            score, _, fam = min(ok, key=lambda t: (t[0], t[1]))
            best[mp] = (fam, score)
    return best, len(scored)
