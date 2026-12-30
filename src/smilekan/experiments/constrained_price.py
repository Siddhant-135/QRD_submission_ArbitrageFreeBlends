"""Exact strike-arbitrage decoder shared by MLP, spline-edge KAN and RBF-edge KAN experiments.

The decoder maps arbitrary neural outputs to cubic B-spline coefficients whose derivative coefficients are
nondecreasing in [-1, 0].  It also enforces both endpoint level bounds needed to extend the curve to K=0 and
K=infinity.  The left put tail is a convex mixture of powers with P(0)=0; the right call tail is a convex mixture of
exponentials tending to zero.  Value and first derivative match at both spline endpoints.
"""
import numpy as np
import torch
import torch.nn.functional as F


TAIL_EPS = 1e-6


def tail_parameter_start(a=0.2, r=0.5, b=0.2, q=0.5):
    """Unconstrained values that map to the requested positive/interior tail parameters."""
    inv_softplus = lambda value: np.log(np.expm1(value - TAIL_EPS))
    return [np.log(a / (1 - a)), inv_softplus(r), np.log(b / (1 - b)), inv_softplus(q)]


def tail_parameters(raw):
    """Map arbitrary finite neural outputs to finite valid tail parameters without exponential overflow."""
    return (torch.sigmoid(raw[:, 0]), F.softplus(raw[:, 1]) + TAIL_EPS,
            torch.sigmoid(raw[:, 2]), F.softplus(raw[:, 3]) + TAIL_EPS)


def _slope_scale(delta, dt, xlo):
    """Scale feasible-shape slopes just enough that lower and upper level bounds overlap."""
    steps = torch.cat([torch.zeros_like(xlo)[:, None], torch.cumsum(delta * dt, -1)], -1)
    demand = -steps[:, -1] - xlo * delta[:, 0]
    alpha = torch.minimum(torch.ones_like(demand), 1.0 / torch.clamp(demand, min=1.0))
    return delta * alpha[:, None]


def coefficients_from_logits(raw, dt, xlo):
    """Smooth map from K slope logits + one level logit to globally extendable coefficients."""
    k = dt.shape[1] + 1
    probability = torch.softmax(raw[:, :k], -1)
    delta = -1 + torch.cumsum(probability, -1)[:, :k - 1]
    delta = _slope_scale(delta, dt, xlo)
    steps = torch.cat([torch.zeros_like(xlo)[:, None], torch.cumsum(delta * dt, -1)], -1)
    lower = torch.maximum(torch.clamp(1 - xlo, min=0), -steps[:, -1])
    upper = 1 + xlo * delta[:, 0]
    width = torch.clamp(upper - lower, min=0)
    level = lower + width * torch.sigmoid(raw[:, k])
    return level[:, None] + steps


def coefficients_from_projected(raw, dt, xlo):
    """Piecewise-linear alternative used only as a historical projection control."""
    k = dt.shape[1] + 1
    delta = torch.cummax(torch.clamp(raw[:, :k - 1], -1.0, 0.0), dim=1).values
    delta = _slope_scale(delta, dt, xlo)
    steps = torch.cat([torch.zeros_like(xlo)[:, None], torch.cumsum(delta * dt, -1)], -1)
    lower = torch.maximum(torch.clamp(1 - xlo, min=0), -steps[:, -1])
    upper = 1 + xlo * delta[:, 0]
    level = torch.minimum(torch.maximum(raw[:, k - 1], lower), upper)
    return level[:, None] + steps


def endpoint_conditions(coefficients, dt, xlo):
    """Return C, C', P and P' at the right/left spline endpoints."""
    left_slope = (coefficients[:, 1] - coefficients[:, 0]) / dt[:, 0]
    right_slope = (coefficients[:, -1] - coefficients[:, -2]) / dt[:, -1]
    call = coefficients[:, -1]
    put = coefficients[:, 0] - (1 - xlo)
    return call, right_slope, put, left_slope + 1


def tail_price(x, xlo, xhi, ends, parameters, lib=np):
    """Globally arbitrage-free call tails for x=K/F >= 0, broadcasting over smiles and strikes.

    Parameters are (right_mix, right_rate_ratio, left_low_fraction, left_high_increment), all positive/interior after
    the controller transform. The left exponents straddle the endpoint elasticity gamma, so their weighted mean is
    exactly gamma and the endpoint slope matches.
    """
    a, r, b, q = parameters
    call, dcall, put, dput = ends
    if lib is np:
        clip_min = lambda value, floor: np.clip(value, floor, None)
        clip_unit = lambda value: np.clip(value, 0, 1)
    else:
        clip_min = lambda value, floor: torch.clamp(value, min=floor)
        clip_unit = lambda value: torch.clamp(value, min=0, max=1)

    lam = clip_min(-dcall / clip_min(call, 1e-300), 0)
    rate1 = lam / ((1 - a) + a * r)
    u = clip_min(x - xhi, 0)
    right = call * ((1 - a) * lib.exp(-rate1 * u) + a * lib.exp(-r * rate1 * u))

    gamma = clip_min(dput * xlo / clip_min(put, 1e-300), 1.0)
    exponent1 = 1 + (gamma - 1) * b
    exponent2 = gamma + q
    mix2 = (gamma - exponent1) / clip_min(exponent2 - exponent1, 1e-12)
    ratio = clip_unit(x / xlo)
    left_put = put * ((1 - mix2) * ratio ** exponent1 + mix2 * ratio ** exponent2)
    left = 1 - x + left_put
    return lib.where(x > xhi, right, left)


def inverse_level_logit(coefficients, dt, xlo):
    """Level logit for already feasible coefficients; used to initialize a reference curve."""
    delta = torch.diff(coefficients, dim=1) / dt
    steps = torch.cat([torch.zeros_like(xlo)[:, None], torch.cumsum(delta * dt, -1)], -1)
    lower = torch.maximum(torch.clamp(1 - xlo, min=0), -steps[:, -1])
    upper = 1 + xlo * delta[:, 0]
    fraction = torch.clamp((coefficients[:, 0] - lower) / torch.clamp(upper - lower, min=1e-12), 1e-8, 1 - 1e-8)
    return torch.logit(fraction)


def static_grid_violation_count(strike, call, tol=1e-9):
    """Count global one-expiry call-price violations on an increasing normalized-strike grid."""
    strike, call = np.asarray(strike, float), np.asarray(call, float)
    finite = np.isfinite(call)
    if not finite.all():
        return int((~finite).sum())
    slope = np.diff(call) / np.diff(strike)
    return int((call > 1 + tol).sum()
               + (call < np.maximum(1 - strike, 0) - tol).sum()
               + (slope < -1 - tol).sum()
               + (slope > tol).sum()
               + (np.diff(slope) < -tol).sum())
