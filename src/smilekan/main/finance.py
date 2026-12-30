"""Black-76 in total variance, implied vol, and static-arbitrage checks.

Notation: k = log(K/F), w = total implied variance.
Normalised slice coordinates: z = k/sqrt(theta), y = w/theta, theta = ATM total variance.
"""
import numpy as np
from scipy.special import ndtr
from py_lets_be_rational.exceptions import BelowIntrinsicException, AboveMaximumException
from py_lets_be_rational import implied_volatility_from_a_transformed_rational_guess as _lbr

def black_price(F, K, w, is_call):
    """Undiscounted Black price from total variance w."""
    sw = np.sqrt(w)
    d1 = np.log(F / K) / sw + 0.5 * sw
    q = np.where(is_call, 1.0, -1.0)
    return q * (F * ndtr(q * d1) - K * ndtr(q * (d1 - sw)))

def implied_total_var(price, F, K, is_call):
    """Invert undiscounted prices; NaN where no implied vol exists."""
    price, F, K, is_call = np.broadcast_arrays(price, F, K, is_call)
    out = np.full(price.shape, np.nan)
    for i in np.ndindex(price.shape):
        try:
            s = _lbr(float(price[i]), float(F[i]), float(K[i]), 1.0, 1.0 if is_call[i] else -1.0)
        except (BelowIntrinsicException, AboveMaximumException, ZeroDivisionError, ValueError):
            continue
        if 0 < s < 50:
            out[i] = s * s
    return out

def durrleman_g(z, y, dy, d2y, theta):
    """Durrleman g(k) written in normalised coordinates (exact, not an approximation)."""
    return (1 - z * dy / (2 * y)) ** 2 - dy ** 2 / 4 * (1 / y + theta / 4) + d2y / 2

def arbitrage_report(fn, theta, zmax=12.0, n=4801):
    """fn(z) -> y, vectorised over slices: z (S,n) -> (S,n). theta (S,).

    Returns per slice: min g, alpha_K (negative share of the area of g),
    max wing slope |dw/dk| (Lee bound is 2) and whether y stays positive.
    """
    theta = np.asarray(theta, float).reshape(-1, 1)
    z = np.linspace(-zmax, zmax, n)
    h = z[1] - z[0]
    zz = np.broadcast_to(z, (theta.shape[0], n))
    y = fn(zz)
    pos = y.min(1) > 0
    y = np.maximum(y, 1e-10)
    dy = np.gradient(y, h, axis=1)
    d2y = np.zeros_like(y)
    d2y[:, 1:-1] = (y[:, 2:] - 2 * y[:, 1:-1] + y[:, :-2]) / h ** 2
    g = durrleman_g(zz, y, dy, d2y, theta)[:, 2:-2]
    # alpha_K as in Keller-Ressel & Nikulski (2603.21892): int |g| 1{g<0} / int |g|
    alpha = np.maximum(-g, 0).sum(1) / np.maximum(np.abs(g).sum(1), 1e-300)
    lee = np.abs(dy[:, 2:-2]).max(1) * np.sqrt(theta[:, 0])
    return dict(min_g=g.min(1), alpha_K=alpha, lee=lee, positive=pos)
