"""Evaluation statistics: per-slice errors, holdout masks, paired tests, day bootstrap, markdown tables."""
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon

from .finance import implied_total_var


# ---------- per-slice errors and holdouts ----------
def slice_errors(y_model, data, mask=None):
    """Per slice: relative-vol RMSE and total-variance MSE on `mask` (default data mask)."""
    m = data["mask"] if mask is None else mask
    n = m.sum(1)
    y = np.where(m, data["y"], 1.0)
    ym = np.where(m, y_model, 1.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        rmse = np.sqrt(((np.sqrt(np.maximum(ym, 1e-8)) - np.sqrt(y)) ** 2).sum(1) / n)
        w_mse = (((ym - y) * data["theta"][:, None]) ** 2).sum(1) / n
    return rmse, w_mse


def price_relative_vol_rmse(price, strike, theta, target_y):
    """Relative-vol RMSE from normalized call prices, plus IV inversion failures.

    The returned RMSE preserves the historical scoring convention: a quote
    whose price has no finite implied volatility is scored at zero predicted
    total variance.  Unlike the old inline implementations, callers also get
    the number of failed inversions and can report it explicitly.  Keeping the
    fallback here makes old and new error arrays comparable while preventing an
    invalid price from being mistaken for a valid zero-volatility prediction.
    """
    price, strike, target_y = np.broadcast_arrays(
        np.asarray(price, float), np.asarray(strike, float), np.asarray(target_y, float)
    )
    total_var = implied_total_var(price, 1.0, strike, True)
    failed = ~np.isfinite(total_var)
    scored_var = np.where(failed, 0.0, total_var)
    error = np.sqrt(scored_var / float(theta)) - np.sqrt(target_y)
    return float(np.sqrt(np.mean(error ** 2))), int(failed.sum()), int(failed.size)


def inversion_failure_pct(result, split):
    """Percentage of held-out quotes with failed IV inversion; NaN for old artifacts."""
    failures, total = f"{split}_iv_failures", f"{split}_iv_total"
    if failures not in result or total not in result:
        return float("nan")
    den = float(np.asarray(result[total]).sum())
    return 100.0 * float(np.asarray(result[failures]).sum()) / den if den else float("nan")


def available_references(results, preferred=("svi", "found:hyp+hyp")):
    """Preferred comparison references that are present in a result mapping."""
    return [name for name in preferred if name in results]


def artifact_matches_protocol(path, dates, expiries, every=4, offset=-1, wing_fraction=0.15):
    """True only for a complete keyed artifact from the requested holdout protocol."""
    path = Path(path)
    if not path.exists():
        return False
    required = {"date", "expiry", "holdout_every", "holdout_offset", "wing_fraction"}
    try:
        with np.load(path, allow_pickle=False) as artifact:
            if not required.issubset(artifact.files):
                return False
            return (np.array_equal(artifact["date"].astype("datetime64[D]"), np.asarray(dates).astype("datetime64[D]"))
                    and np.array_equal(artifact["expiry"].astype("datetime64[D]"),
                                       np.asarray(expiries).astype("datetime64[D]"))
                    and int(artifact["holdout_every"]) == int(every)
                    and int(artifact["holdout_offset"]) == int(offset)
                    and np.isclose(float(artifact["wing_fraction"]), float(wing_fraction)))
    except (OSError, ValueError, KeyError):
        return False


def holdout_interp(data, frac=0.2, seed=0, min_fit=6):
    """Hold out random interior strikes. Returns (fit_mask, test_mask); rows with too few points are all-False in test."""
    rng = np.random.default_rng(seed)
    fit, test = data["mask"].copy(), np.zeros_like(data["mask"])
    for i, row in enumerate(data["mask"]):
        j = np.flatnonzero(row)
        j = j[np.argsort(data["z"][i, j], kind="stable")]
        n = min(max(1, round(frac * len(j))), len(j) - min_fit)
        if n < 1 or len(j) < 3:
            continue
        out = rng.choice(j[1:-1], min(n, len(j) - 2), replace=False)
        fit[i, out], test[i, out] = False, True
    return fit, test


def holdout_wings(data, frac=0.15, min_fit=6):
    """Hold out the outermost `frac` of strikes on each side (extrapolation)."""
    fit, test = data["mask"].copy(), np.zeros_like(data["mask"])
    for i, row in enumerate(data["mask"]):
        j = np.flatnonzero(row)
        j = j[np.argsort(data["z"][i, j], kind="stable")]
        n = min(max(1, round(frac * len(j))), (len(j) - min_fit) // 2)
        if n < 1:
            continue
        out = np.concatenate([j[:n], j[-n:]])
        fit[i, out], test[i, out] = False, True
    return fit, test


# ---------- tests and intervals ----------
def paired_wilcoxon(a, b):
    """Two-sided Wilcoxon signed-rank on per-slice losses a vs b (pairs with NaN dropped).

    Treats slices as independent, which they are not within a day: read it with block_bootstrap.
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    d = a[ok] - b[ok]
    p = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
    return dict(n=int(ok.sum()), median_diff=float(np.median(d)) if len(d) else np.nan,
                win_rate=float((d < 0).mean()) if len(d) else np.nan, p=float(p))


def holm_adjust(pvalues):
    """Holm family-wise adjusted p-values, returned in the original order."""
    pvalues = np.asarray(pvalues, float)
    if pvalues.ndim != 1 or np.any(~np.isfinite(pvalues)) or np.any((pvalues < 0) | (pvalues > 1)):
        raise ValueError("pvalues must be a finite one-dimensional array in [0, 1]")
    order = np.argsort(pvalues, kind="stable")
    adjusted = np.empty(len(pvalues), float)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvalues) - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted


def block_bootstrap(values, day, stat="mean", block=5, B=2000, level=0.95, seed=0):
    """Moving-block bootstrap over days: resample blocks of consecutive days with all their slices.

    stat: "mean" or "median" of `values`. Returns (estimate, lo, hi). NaNs dropped.
    """
    values, day = np.asarray(values, float), np.asarray(day)
    ok = np.isfinite(values)
    values, day = values[ok], day[ok]
    days, inv = np.unique(day, return_inverse=True)
    n = len(days)
    block = max(1, min(block, n))
    f = np.mean if stat == "mean" else np.median
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, (B, nb))
    take = (starts[:, :, None] + np.arange(block)).reshape(B, -1)[:, :n]
    if stat == "mean":
        sums, cnts = np.bincount(inv, values, n), np.bincount(inv, minlength=n)
        boot = sums[take].sum(1) / cnts[take].sum(1)
    else:
        groups = [values[inv == i] for i in range(n)]
        boot = np.array([f(np.concatenate([groups[i] for i in row])) for row in take])
    lo, hi = np.quantile(boot, [(1 - level) / 2, (1 + level) / 2])
    return float(f(values)), float(lo), float(hi)


def compare(losses, ref, day=None, block=5):
    """Rows comparing each method's per-slice loss with `ref`: median ratio, win rate, Wilcoxon p, bootstrap CI."""
    rows = []
    a0 = np.asarray(losses[ref], float)
    for name, a in losses.items():
        if name == ref:
            continue
        a = np.asarray(a, float)
        w = paired_wilcoxon(a, a0)
        ok = np.isfinite(a) & np.isfinite(a0)
        row = dict(method=name, vs=ref, n=w["n"], median_ratio=float(np.median(a[ok]) / np.median(a0[ok])),
                   win_rate=w["win_rate"], wilcoxon_p=w["p"])
        if day is not None:
            d = np.where(ok, a - a0, np.nan)
            est, lo, hi = block_bootstrap(d, day, block=block)
            row.update(mean_diff=est, ci_lo=lo, ci_hi=hi)
        rows.append(row)
    return rows


def markdown_table(rows, columns=None, floatfmt=".3g"):
    """List of dicts -> GitHub markdown table."""
    if not rows:
        return ""
    columns = columns or list(dict.fromkeys(k for r in rows for k in r))

    def cell(v):
        if v is None or (isinstance(v, (float, np.floating)) and not np.isfinite(v)):
            return "-"
        if isinstance(v, (float, np.floating)):
            return format(float(v), floatfmt)
        return str(v)

    lines = ["| " + " | ".join(columns) + " |", "|" + "|".join("---" for _ in columns) + "|"]
    lines += ["| " + " | ".join(cell(r.get(c)) for c in columns) + " |" for r in rows]
    return "\n".join(lines) + "\n"
