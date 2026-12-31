"""Table 2 (out/tables/main_ssvi.tex) and Figure 1 (out/figures/relative.pdf) of the paper, from stored results only.

"SVI (arbitrage-free)" is the three-start calibration of scripts/experiments/svi_repair_speed.py.
"""
import json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]; R = ROOT / "results"
OUT = ROOT / "out"; (OUT / "tables").mkdir(parents=True, exist_ok=True); (OUT / "figures").mkdir(exist_ok=True)
S = json.loads((R / "blend_full/summary.json").read_text())["holdout"]
F = json.loads((R / "blend_full/kr_f4.json").read_text())
A = json.loads((R / "blend_full/ablation.json").read_text())
G = json.loads((R / "blend_full/svi_repair_speed.json").read_text())
ALL = ("NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY", "SPY")


def spline(sym, j):
    """Median error of the constrained price spline alone (blend weight 0)."""
    c = np.load(R / f"combine/{sym}_{'spy' if sym == 'SPY' else 'test'}.npz")
    v = c["blend"][:, list(c["weights"]).index(0.0), j]
    return 100 * float(np.median(v[np.isfinite(v)]))


def cells(vals):
    """Bold the lowest among the guaranteed models (the last five columns)."""
    best = min(round(v, 2) for v in vals[-5:])
    free = len(vals) - 5
    return " & ".join((r"\textbf{%.2f}" if j >= free and round(v, 2) == best else "%.2f") % v for j, v in enumerate(vals))


rows, med = [], {}
for j, (side, title) in enumerate((("interp", "Inside the quotes"), ("wing", "Wings"))):
    rows.append(r"\midrule\multicolumn{10}{l}{\emph{%s}}\\" % title)
    for s in ALL:
        h = S[s][side]
        v = dict(svi=h["blend"]["all"]["svi_median"], f4=F[s][side]["f4"], hh=h["hh"]["all"]["median"],
                 svi_free=G[s]["svi3_repaired"][side], ssvi=A[s][side]["ssvi"]["median"], spline=spline(s, j),
                 blend=h["blend"]["all"]["median"], lite=h["lite"]["all"]["median"])
        med[s, side] = v
        label = "SPY (US)" if s == "SPY" else s
        n = f"{h['blend']['all']['n']:,}".replace(",", "{,}")
        rows.append(f"{label} & {n} & {cells(list(v.values()))}" + r"\\")
(OUT / "tables/main_ssvi.tex").write_text("\n".join(rows) + "\n")

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(1, 2, figsize=(6.75, 2.4), sharey=True)
x = np.arange(len(ALL))
labels = ["NIFTY", "BANK\nNIFTY", "FIN\nNIFTY", "MIDCP\nNIFTY", "SPY"]
series = (("svi_free", "SVI (arbitrage-free)", "#222222"), ("hh", "Two hyperbolae", "#AAAAAA"),
          ("blend", "Blend", "#0072B2"), ("lite", "Blend-lite", "#56B4E9"))
for a, side, title in zip(ax, ("interp", "wing"), ("Inside the quotes", "Wings")):
    for j, (key, lab, col) in enumerate(series):
        a.bar(x + (j - 1.5) * 0.2, [100 * med[s, side][key] / med[s, side]["svi_free"] for s in ALL], 0.2,
              label=lab, color=col)
    a.axhline(100, color="k", lw=0.7, ls="--"); a.set_title(title); a.set_xticks(x, labels, fontsize=7)
ax[0].set_ylabel("Median error (SVI-AF = 100)")
fig.legend(*ax[0].get_legend_handles_labels(), frameon=False, fontsize=8, loc="lower center", ncol=4)
fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig(OUT / "figures/relative.pdf")
