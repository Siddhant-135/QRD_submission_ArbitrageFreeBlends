"""Synthetic smiles with exact ground truth: SVI, SSVI, eSSVI and Heston (COS)."""
import numpy as np
from .finance import implied_total_var, arbitrage_report

# ---------- parametric families (natural coordinates) ----------
def svi(k, a, b, rho, m, sig):
    return a + b * (rho * (k - m) + np.sqrt((k - m) ** 2 + sig ** 2))

def ssvi(k, theta, rho, phi):
    return theta / 2 * (1 + rho * phi * k + np.sqrt((phi * k + rho) ** 2 + 1 - rho ** 2))

# ---------- random normalised slices: y(z) with y(0)=1 ----------
def sample_svi(n, rng, T_range=(0.02, 1.0)):
    """Admissible SVI slices. Returns params (n,5) in normalised coords and theta (n,).

    Admissibility is checked numerically (g >= 0 on a wide grid, Lee slope <= 2).
    """
    P, TH = [], []
    while len(P) < n:
        theta = rng.uniform(0.1, 0.35) ** 2 * np.exp(rng.uniform(*np.log(T_range)))
        b, rho = rng.uniform(0.1, 0.8), rng.uniform(-0.85, 0.3)
        m, sig = rng.uniform(-0.5, 1.0), rng.uniform(0.15, 1.5)
        a = 1 - b * (-rho * m + np.hypot(m, sig))          # forces y(0)=1
        if a + b * sig * np.sqrt(1 - rho ** 2) <= 0.02:
            continue
        rep = arbitrage_report(lambda z: svi(z, a, b, rho, m, sig), [theta])
        if rep["min_g"][0] >= 0 and rep["lee"][0] <= 2:
            P.append([a, b, rho, m, sig]); TH.append(theta)
    return np.array(P), np.array(TH)

def sample_ssvi(n, rng, T_range=(0.02, 1.0), rho=None):
    """SSVI slices in normalised coords: y = ssvi(z, 1, rho, psi), psi = phi*sqrt(theta)."""
    P, TH = [], []
    while len(P) < n:
        theta = rng.uniform(0.1, 0.35) ** 2 * np.exp(rng.uniform(*np.log(T_range)))
        r = rng.uniform(-0.85, 0.2) if rho is None else rho
        phi = rng.uniform(0.3, 1.5) * theta ** -0.4
        # Gatheral-Jacquier sufficient butterfly conditions
        if theta * phi * (1 + abs(r)) < 4 and theta * phi ** 2 * (1 + abs(r)) <= 4:
            P.append([r, phi * np.sqrt(theta)]); TH.append(theta)
    return np.array(P), np.array(TH)

def sample_essvi(n, rng, T_range=(0.02, 1.0)):
    """eSSVI: rho moves with theta; slices are SSVI-shaped."""
    P, TH = [], []
    while len(P) < n:
        theta = rng.uniform(0.1, 0.35) ** 2 * np.exp(rng.uniform(*np.log(T_range)))
        r = -0.75 + 0.5 * np.exp(-theta / 0.01) + rng.normal(0, 0.02)
        phi = 0.8 * theta ** -0.4
        if theta * phi * (1 + abs(r)) < 4 and theta * phi ** 2 * (1 + abs(r)) <= 4:
            P.append([r, phi * np.sqrt(theta)]); TH.append(theta)
    return np.array(P), np.array(TH)

def make_slices(kind, n, n_strikes=30, noise=0.0, seed=0, wings_missing=False):
    """Batch of synthetic slices. noise is relative vol noise (0.005 = 0.5%)."""
    rng = np.random.default_rng(seed)
    P, theta = {"svi": sample_svi, "ssvi": sample_ssvi, "essvi": sample_essvi}[kind](n, rng)
    lo = rng.uniform(-5, -3, (n, 1)); hi = rng.uniform(2, 4, (n, 1))
    if wings_missing:
        lo, hi = lo / 2, hi / 2
    z = lo + (hi - lo) * np.sort(rng.uniform(0, 1, (n, n_strikes)), axis=1)
    z[:, 0], z[:, -1] = lo[:, 0], hi[:, 0]
    if kind == "svi":
        y = svi(z, *[P[:, i:i + 1] for i in range(5)])
    else:
        y = ssvi(z, 1.0, P[:, :1], P[:, 1:2])
    y_obs = y * (1 + noise * rng.standard_normal(y.shape)) ** 2
    return dict(z=z, y=y_obs, y_true=y, theta=theta, params=P, mask=np.ones_like(z, bool))

# ---------- Heston by the COS method ----------
def heston_cf(u, T, kappa, vbar, eta, rho, v0):
    """Characteristic function of log(S_T/F) ('little trap' branch)."""
    u = np.asarray(u, complex)
    b = kappa - 1j * rho * eta * u
    d = np.sqrt(b ** 2 + eta ** 2 * (u ** 2 + 1j * u))
    g = (b - d) / (b + d)
    e = np.exp(-d * T)
    C = kappa * vbar / eta ** 2 * ((b - d) * T - 2 * np.log((1 - g * e) / (1 - g)))
    D = (b - d) / eta ** 2 * (1 - e) / (1 - g * e)
    return np.exp(C + D * v0)

def heston_price(k, T, p, N=4096, L=20.0):
    """Undiscounted OTM prices per unit forward at log-moneyness k (put k<0, call k>=0)."""
    k = np.atleast_1d(np.asarray(k, float))
    kappa, vbar, eta, rho, v0 = p["kappa"], p["vbar"], p["eta"], p["rho"], p["v0"]
    ekT = np.exp(-kappa * T)
    c1 = (1 - ekT) * (vbar - v0) / (2 * kappa) - 0.5 * vbar * T
    var = vbar * T + (v0 - vbar) * (1 - ekT) / kappa          # expected integrated variance
    half = L * np.sqrt(var * (1 + eta / kappa) ** 2) + np.abs(k).max()
    a, b = c1 - half, c1 + half
    u = np.arange(N) * np.pi / (b - a)
    cf = heston_cf(u, T, **p)
    # put payoff coefficients on [a, k] in x = log(S_T/F); calls follow from parity
    out = np.empty_like(k)
    for i, ki in enumerate(k):
        c, d = a, ki
        uc, ud = u * (c - a), u * (d - a)
        chi = (np.cos(ud) * np.exp(d) - np.cos(uc) * np.exp(c)
               + u * (np.sin(ud) * np.exp(d) - np.sin(uc) * np.exp(c))) / (1 + u ** 2)
        psi = np.empty(N)
        psi[0] = d - c
        psi[1:] = (np.sin(ud[1:]) - np.sin(uc[1:])) / u[1:]
        V = 2 / (b - a) * (np.exp(ki) * psi - chi)
        V[0] *= 0.5
        put = np.sum((cf * np.exp(-1j * u * a)).real * V)
        price = put if ki < 0 else put + 1 - np.exp(ki)
        # parity loses all precision for tiny prices: report them as unavailable, not as a vol
        out[i] = price if price > 1e-9 * max(1.0, np.exp(ki)) else np.nan
    return out

def heston_slice(k, T, p, **kw):
    price = heston_price(k, T, p, **kw)
    return implied_total_var(price, 1.0, np.exp(k), np.asarray(k) >= 0)

def heston_svi_limit(T, p):
    """Gatheral-Jacquier long-maturity limit as SSVI (theta, rho, phi); needs kappa > rho*eta."""
    kappa, vbar, eta, rho = p["kappa"], p["vbar"], p["eta"], p["rho"]
    rb2 = 1 - rho ** 2
    w1 = 4 * kappa * vbar / (eta ** 2 * rb2) * (np.sqrt((2 * kappa - rho * eta) ** 2 + eta ** 2 * rb2) - (2 * kappa - rho * eta))
    w2 = eta / (kappa * vbar)
    return w1 * T, rho, w2 / T
