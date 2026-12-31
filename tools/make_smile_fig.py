"""One real smile where the unpenalised SVI fit implies a negative density and the blend does not.

Both models are fitted to the same fit quotes (strike holdout). Among NIFTY 2026 smiles with more than 40 quotes whose
3-start SVI density is negative inside the quoted range, the example drawn is, among dips of at
least 5% of the density's peak, the one where the blend has the lowest held-out error.
It is an illustration, not a typical smile. Writes smile.pdf and smile.png into the directory given as argument (default out/figures).

Usage: python tools/make_smile_fig.py [DIR]
"""
import os, sys
os.environ["OMP_NUM_THREADS"] = "1"
if sys.platform == "darwin" and "DYLD_FALLBACK_LIBRARY_PATH" not in os.environ:
    os.environ["DYLD_FALLBACK_LIBRARY_PATH"] = "/opt/homebrew/lib:/usr/lib"
    os.execv(sys.executable, [sys.executable, *sys.argv])
import warnings
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT / "scripts/experiments")]
import two_ssvi_mixture as M
import blend_fast as F
import svi_repair_speed as S
import practical_metrics as P
from smilekan import data as R, fit as L
warnings.filterwarnings("ignore"); np.seterr(all="ignore")


def svi_fit(z, y):
    base = np.asarray(L.SVI.init)[0]; rng = np.random.default_rng(0); s = np.sqrt(y)
    return min((least_squares(lambda p: S.fit_part(p, z) - s, base + rng.normal(0, 0.5, 5), max_nfev=60) for _ in range(3)),
               key=lambda r: r.cost).x


def density(w, k):
    """Risk-neutral density in log-moneyness from total variance on a uniform grid."""
    d1 = np.gradient(w, k); d2 = np.gradient(d1, k)
    g = (1 - k * d1 / (2 * w)) ** 2 - d1 ** 2 / 4 * (1 / w + 0.25) + d2 / 2
    dm = -k / np.sqrt(w) - np.sqrt(w) / 2
    return g / np.sqrt(2 * np.pi * w) * np.exp(-dm ** 2 / 2)


d = P.load("NIFTY", "test"); masks = R.strike_holdout(d)
cand = []
for i in np.flatnonzero(d["mask"].sum(1) > 40):
    m = masks["fit"][i]; z, y, th = d["z"][i], d["y"][i], d["theta"][i]
    p = svi_fit(z[m], y[m])
    k = np.linspace(z[d["mask"][i]].min(), z[d["mask"][i]].max(), 1501) * np.sqrt(th)
    w = th * S.parts(p, k / np.sqrt(th))[0]
    if w.min() <= 0:
        continue
    q = density(w, k)[2:-2]
    if q.min() < 0:
        held = masks["interp"][i] | masks["wing"][i]
        err = np.sqrt(np.mean((S.fit_part(p, z[held]) - np.sqrt(y[held])) ** 2))
        cand.append((q.min() / q.max(), err, i, p))
# keep visible dips (at least 5% of the peak), then take the smile the blend fits best on held-out quotes
def blend_err(c):
    i = c[2]; m = masks["fit"][i]; held = masks["interp"][i] | masks["wing"][i]; z, y, th = d["z"][i], d["y"][i], d["theta"][i]
    u = F.fit("vega8", z[m], y[m], th, int(i))
    return np.sqrt(np.mean((M.model_sqrt_y(u, th, z[held]) - np.sqrt(y[held])) ** 2))


depth, err, i, p = min((c for c in cand if c[0] < -0.05), key=blend_err)
z, y, th = d["z"][i], d["y"][i], d["theta"][i]; m = masks["fit"][i]; full = d["mask"][i]
held = masks["interp"][i] | masks["wing"][i]
u = F.fit("vega8", z[m], y[m], th, int(i))
k = np.linspace(z[full].min(), z[full].max(), 1501) * np.sqrt(th); zz = k / np.sqrt(th)
w_svi = th * S.parts(p, zz)[0]; w_bl = th * M.model_sqrt_y(u, th, zz) ** 2
q_svi, q_bl = density(w_svi, k), density(w_bl, k)
T = d["T"][i] if "T" in d else None
vol = (lambda w: np.sqrt(w / T) * 100) if T is not None else (lambda w: np.sqrt(w / th))
e_bl = np.sqrt(np.mean((M.model_sqrt_y(u, th, z[held]) - np.sqrt(y[held])) ** 2))
print("candidates", len(cand), "of", int((d["mask"].sum(1) > 40).sum()), "date", d["date"][i], "expiry", d["expiry"][i],
      "quotes", int(full.sum()), "depth", depth, "heldout svi", err, "blend", e_bl, "blend min density", q_bl[2:-2].min(),
      "neg k", k[2:-2][q_svi[2:-2] < 0][[0, -1]])

plt.rcParams.update({"font.size": 8})
fig, ax = plt.subplots(1, 2, figsize=(6.75, 2.1))
kq = z * np.sqrt(th)
ax[0].plot(kq[m & full], vol(th * y)[m & full], "k.", ms=4, label="fit quotes")
ax[0].plot(kq[held], vol(th * y)[held], "o", mfc="none", mec="0.4", ms=4, label="held-out quotes")
for a, (v, q, lab, c, ls) in enumerate(((w_svi, q_svi, "SVI", "#d55e00", "--"), (w_bl, q_bl, "Blend", "#0072b2", "-"))):
    ax[0].plot(k, vol(v), color=c, ls=ls, label=lab)
    ax[1].plot(k[2:-2], q[2:-2], color=c, ls=ls, label=lab)
ax[1].axhline(0, color="0.5", lw=0.6)
neg = q_svi < 0; neg[:2] = neg[-2:] = False
ax[1].fill_between(k, q_svi, 0, where=neg, color="#d55e00", alpha=0.4)
ax[0].set_ylabel("Implied volatility (%)" if T is not None else "Implied vol / ATM")
ax[1].set_ylabel("Risk-neutral density")
for a in ax:
    a.set_xlabel("Log-moneyness $k$")
ax[0].legend(frameon=False, fontsize=7); ax[1].legend(frameon=False, fontsize=7)
fig.tight_layout()
out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "out/figures"
out.mkdir(parents=True, exist_ok=True)
fig.savefig(out / "smile.pdf")
fig.savefig(out / "smile.png", dpi=170)
