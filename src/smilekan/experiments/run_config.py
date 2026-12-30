"""Small shared helpers for versioned experimental artifacts."""
from pathlib import Path

import numpy as np


RESULTS_ROOT = Path(__file__).resolve().parents[3] / "results" / "experiments"


def float_tag(value):
    """Filesystem-safe, stable representation of a numeric setting."""
    return f"{float(value):g}".replace("-", "m").replace(".", "p")


def knot_tag(kind="x", scale=0.2):
    if kind == "x":
        return "knots-x"
    if kind != "asinh":
        raise ValueError(f"unknown spline-knot kind: {kind}")
    return f"knots-asinh-ks{float_tag(scale)}"


def sample_tag(base, **limits):
    """Keep deterministic smoke subsets physically separate from full-run artifacts."""
    active = [f"{name}{int(value)}" for name, value in limits.items() if value is not None]
    return base if not active else base + "__smoke-" + "-".join(active)


def distribution(values, percent=True):
    """Artifact-table statistics without silently discarding invalid values."""
    values = np.asarray(values, float)
    finite = np.isfinite(values)
    clean = values[finite]
    factor = 100.0 if percent else 1.0
    if not len(clean):
        return dict(n=0, invalid=int((~finite).sum()), mean=np.nan, median=np.nan,
                    p90=np.nan, p95=np.nan)
    return dict(n=int(len(clean)), invalid=int((~finite).sum()),
                mean=factor * float(clean.mean()), median=factor * float(np.median(clean)),
                p90=factor * float(np.quantile(clean, 0.90)),
                p95=factor * float(np.quantile(clean, 0.95)))
