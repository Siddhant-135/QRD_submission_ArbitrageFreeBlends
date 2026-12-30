"""Batched Levenberg-Marquardt: fit one parametric smile family to many slices at once.

Every family (baselines and discovered formulas) goes through this same routine.
Residuals are relative implied-vol errors sqrt(y_model) - sqrt(y_obs), with optional
Durrleman and Lee penalties so constrained and unconstrained fits are comparable.
"""
from dataclasses import dataclass
from typing import Callable
import numpy as np
from .finance import durrleman_g

sp = lambda x: np.logaddexp(0, x)

@dataclass
class Family:
    name: str
    n_params: int
    fn: Callable          # fn(z (S,N), raw params (S,P)) -> y (S,N)
    init: np.ndarray      # (n_starts, P) raw starting points
    starts: Callable = None   # optional starts(z, y, mask) -> list of (S,P), used under constraints

def _svi(z, p):
    a, b, r, m, s = (p[:, i:i + 1] for i in range(5))
    b, r, s = sp(b), np.tanh(r), sp(s) + 1e-3
    return a + b * (r * (z - m) + np.sqrt((z - m) ** 2 + s ** 2))

def _ssvi(z, p):
    t, r, f = (p[:, i:i + 1] for i in range(3))
    t, r, f = sp(t) + 1e-4, np.tanh(r), sp(f)
    return t / 2 * (1 + r * f * z + np.sqrt((f * z + r) ** 2 + 1 - r ** 2))

def _kr_f4(z, p):
    """Keller-Ressel & Nikulski (2026) f4 = p4 (tanh(p1 x) + p2)(p3 + x) + p5."""
    p1, p2, p3, p4, p5 = (p[:, i:i + 1] for i in range(5))
    return p4 * (np.tanh(p1 * z) + p2) * (p3 + z) + p5

def _sabr(z, p):
    """SABR, beta = 1, Hagan et al. (2002) lognormal expansion, one slice.

    sigma(K) = alpha * (zeta / x(zeta)) * C, zeta = (nu/alpha) log(F/K),
    x = log((sqrt(1 - 2 rho zeta + zeta^2) + zeta - rho) / (1 - rho)); for beta = 1 the
    time-correction factor C = 1 + (rho nu alpha / 4 + (2 - 3 rho^2) nu^2 / 24) T does not depend
    on K, so on one slice it is absorbed into the level: y = A (zeta/x)^2, zeta = -q z,
    with A > 0, q = (nu/alpha) sqrt(theta) > 0, |rho| < 1. Three shape parameters, like SSVI.
    """
    A, q, r = (p[:, i:i + 1] for i in range(3))
    A, q, r = sp(A) + 1e-4, sp(q) + 1e-6, 0.999 * np.tanh(r)
    zeta = -q * z
    root = np.sqrt(np.maximum(1 - 2 * r * zeta + zeta ** 2, 1e-300))
    x = np.log(np.maximum((root + zeta - r) / (1 - r), 1e-300))
    small = np.abs(zeta) < 1e-5
    ratio = np.where(small, 1 + r * zeta / 2, zeta / np.where(small, 1.0, x))
    return A * ratio ** 2

def _poly(deg):
    """Practitioner polynomial smile (Dumas, Fleming and Whaley 1998 style): implied vol, relative to
    ATM, polynomial in normalised log-moneyness: sqrt(y) = c0 + c1 z + ... + c_deg z^deg."""
    def fn(z, p):
        v = sum(p[:, i:i + 1] * z ** i for i in range(deg + 1))
        return np.sign(v) * v ** 2      # negative vol maps to negative y, so it is flagged nonpositive
    return fn

def _starts(base, n=8, scale=0.6, seed=0):
    base = np.asarray(base, float)
    s = base + scale * np.random.default_rng(seed).standard_normal((n, base.size))
    s[0] = base
    return s

SVI = Family("svi", 5, _svi, _starts([0.5, -0.5, -0.5, 0.2, 0.0]))
SSVI = Family("ssvi", 3, _ssvi, _starts([0.5, -0.5, -0.5]))
KR_F4 = Family("kr_f4", 5, _kr_f4, _starts([0.5, 0.0, 0.0, 0.2, 1.0]))
SABR = Family("sabr", 3, _sabr, np.concatenate([_starts([0.54, q, r], n=4, scale=0.4, seed=i)
                                                 for i, (q, r) in enumerate([(0.5, -0.5), (1.5, -0.8), (0.0, 0.0), (1.0, -1.5)])]))
POLY2 = Family("poly2", 3, _poly(2), _starts([1.0, -0.1, 0.02], scale=0.1))
POLY3 = Family("poly3", 4, _poly(3), _starts([1.0, -0.1, 0.02, 0.0], scale=0.1))

def _residuals(fam, p, z, y, mask, theta, lam, zc):
    r = (np.sqrt(np.maximum(fam.fn(z, p), 1e-8)) - np.sqrt(y)) * mask
    r = r / np.sqrt(mask.sum(1, keepdims=True))
    if lam > 0:
        h = 1e-3
        ym, y0, yp = (np.maximum(fam.fn(zc + d, p), 1e-8) for d in (-h, 0, h))
        dy, d2y = (yp - ym) / (2 * h), (yp - 2 * y0 + ym) / h ** 2
        g = durrleman_g(zc, y0, dy, d2y, theta[:, None])
        lee = np.abs(dy) * np.sqrt(theta[:, None])
        c = np.sqrt(lam / zc.shape[1])
        r = np.concatenate([r, c * np.maximum(1e-3 - g, 0), c * np.maximum(lee - 2, 0),
                            c * np.maximum(1e-4 - fam.fn(zc, p), 0) * 100], axis=1)
    return r

def lm(fam, p0, z, y, mask, theta, lam=0.0, iters=60):
    """One LM run per slice from p0 (S,P). Returns params and cost (S,)."""
    S, P = p0.shape
    # collocation covers the full range arbitrage_report checks (|z| <= 12), denser near the money
    zc = np.broadcast_to(np.sinh(np.linspace(-3, 3, 161)) / np.sinh(3) * 12.0, (S, 161))
    res = lambda p: _residuals(fam, p, z, y, mask, theta, lam, zc)
    p, r = p0.copy(), res(p0)
    cost = np.nan_to_num((r ** 2).sum(1), nan=np.inf)
    mu = np.full(S, 1e-2)
    for _ in range(iters):
        J = np.stack([(res(p + 1e-6 * np.eye(P)[j]) - r) / 1e-6 for j in range(P)], axis=2)
        J = np.clip(np.nan_to_num(J, posinf=0, neginf=0), -1e8, 1e8)   # exp() families can blow up
        A = np.einsum("snp,snq->spq", J, J)
        gv = np.einsum("snp,sn->sp", J, np.clip(np.nan_to_num(r), -1e8, 1e8))
        D = np.einsum("spp->sp", A) + 1e-8
        M = A + (mu[:, None] * D + 1e-10)[:, :, None] * np.eye(P)
        try:
            step = np.linalg.solve(M, -gv[..., None])[..., 0]
        except np.linalg.LinAlgError:
            step = np.einsum("spq,sq->sp", np.linalg.pinv(M), -gv)
        step = np.nan_to_num(step)
        cand = np.clip(p + step, -30, 30)
        rc = res(cand)
        cc = np.nan_to_num((rc ** 2).sum(1), nan=np.inf)
        ok = cc < cost
        p = np.where(ok[:, None], cand, p)
        r = np.where(ok[:, None], rc, r)
        cost = np.where(ok, cc, cost)
        mu = np.clip(np.where(ok, mu / 3, mu * 4), 1e-9, 1e9)
    return p, cost

def constrain(fam, p, data, bad_fn, iters=25):
    """Refit violating slices under an increasing arbitrage penalty, from several starting points,
    keeping the best admissible result. Every family (baselines included) goes through this.

    bad_fn(fam, p, theta) -> bool (S,). Returns (params, still_violating).
    """
    p = p.copy()
    bad = bad_fn(fam, p, data["theta"])
    if not bad.any():
        return p, bad
    i = np.where(bad)[0]
    z, mask, theta = data["z"][i], data["mask"][i], data["theta"][i]
    y = np.where(mask, data["y"][i], 1.0)
    if fam.starts is not None:
        starts = [p[i]] + fam.starts(z, y, mask)
    else:
        starts = [p[i]] + [np.tile(s, (len(i), 1)) for s in fam.init[:4]]
    best, best_cost, best_bad = None, None, None
    for q in starts:
        for lam in (0.1, 1.0, 10.0, 100.0, 1e4):
            q, _ = lm(fam, q, z, y, mask, theta, lam, iters)
        r = (np.sqrt(np.maximum(fam.fn(z, q), 1e-8)) - np.sqrt(y)) * mask
        v = bad_fn(fam, q, theta)
        cost = np.sqrt((r ** 2).sum(1) / mask.sum(1)) + np.where(v, 1e3, 0.0)
        if best is None:
            best, best_cost, best_bad = q, cost, v
        else:
            w = cost < best_cost
            best, best_cost, best_bad = np.where(w[:, None], q, best), np.where(w, cost, best_cost), np.where(w, v, best_bad)
    p[i] = best
    bad[i] = best_bad
    return p, bad

def fit(fam, data, lam=0.0, iters=60):
    """Multi-start fit of every slice. data: dict with z, y, mask (S,N) and theta (S,)."""
    z, y, mask, theta = data["z"], np.where(data["mask"], data["y"], 1.0), data["mask"], data["theta"]
    best_p, best_c = None, None
    for s in fam.init:
        p, c = lm(fam, np.tile(s, (len(theta), 1)), z, y, mask, theta, lam, iters)
        if best_c is None:
            best_p, best_c = p, c
        else:
            better = c < best_c
            best_p, best_c = np.where(better[:, None], p, best_p), np.where(better, c, best_c)
    return best_p, best_c

def vol_rmse(fam, p, data):
    """Relative implied-vol RMSE per slice (data misfit only)."""
    r = (np.sqrt(np.maximum(fam.fn(data["z"], p), 1e-8)) - np.sqrt(np.where(data["mask"], data["y"], 1))) * data["mask"]
    return np.sqrt((r ** 2).sum(1) / data["mask"].sum(1))
