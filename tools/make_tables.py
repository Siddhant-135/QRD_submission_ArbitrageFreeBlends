"""Tables and the ratio figure for the QRD paper, from stored results only."""
import json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent; R = HERE.parent / "results"
OUT = HERE.parent / "out"; (OUT / "tables").mkdir(parents=True, exist_ok=True); (OUT / "figures").mkdir(exist_ok=True)
S = json.loads((R / "blend_full/summary.json").read_text())
F = json.loads((R / "blend_full/kr_f4.json").read_text())
P = json.loads((R / "practical/full.json").read_text())
IN = ("NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY"); ALL = IN + ("SPY",)
name = lambda s: "SPY (US)" if s == "SPY" else s
num = lambda n: f"{n:,}".replace(",", "{,}")


def spline(sym, side):
    c = np.load(R / f"combine/{sym}_{'spy' if sym == 'SPY' else 'test'}.npz")
    v = c["blend"][:, list(c["weights"]).index(0.0), side]
    return 100 * float(np.median(v[np.isfinite(v)]))


def row(label, vals, fmt="{:.2f}"):
    best = min(round(v, 2) for v in vals)
    return label + " & " + " & ".join((r"\textbf{%s}" if round(v, 2) == best else "%s") % fmt.format(v) for v in vals)


main = []
for j, (side, title) in enumerate((("interp", "Inside the quotes"), ("wing", "Wings"))):
    main.append(r"\midrule\multicolumn{9}{l}{\emph{%s}}\\" % title)
    for s in ALL:
        h = S["holdout"][s][side]
        vals = [h["blend"]["all"]["svi_median"], F[s][side]["f4"], h["hh"]["all"]["median"], spline(s, j),
                h["blend"]["all"]["median"], h["lite"]["all"]["median"], h["blend_spline"]["all"]["median"]]
        main.append(row(f"{name(s)} & {num(h['blend']['all']['n'])}", vals) + r"\\")
(OUT / "tables/main.tex").write_text("\n".join(main) + "\n")

dense = []
for s in ALL:
    a, b = S["holdout"][s]["interp"], S["holdout"][s]["wing"]
    c = []
    for h in (a, b):
        c += row("", [h["blend"]["dense"]["svi_median"], h["blend"]["dense"]["median"], h["lite"]["dense"]["median"]]).split(" & ")[1:]
    dense.append(f"{name(s)} & {num(a['blend']['dense']['n'])} & " + " & ".join(c) + r"\\")
(OUT / "tables/dense.tex").write_text("\n".join(dense) + "\n")

past = []
for s in ("NIFTY", "BANKNIFTY"):
    h = S["past"][s]; c = []
    for side in ("interp", "wing"):
        c += row("", [h[side]["blend"]["all"]["svi_median"], h[side]["hh"]["all"]["median"], h[side]["blend"]["all"]["median"],
                      h[side]["lite"]["all"]["median"]]).split(" & ")[1:]
    past.append(f"{s} & {num(h['smiles'])} & " + " & ".join(c) + r"\\")
(OUT / "tables/past.tex").write_text("\n".join(past) + "\n")

nxt = [r"\midrule\multicolumn{8}{l}{\emph{Next-day median error (\%)}}\\"]
for s in IN:
    o, n = P[s], S["forward"][s]
    nxt.append(row(f"{s} & {num(n['pairs'])}", [o["svi"]["nextday_median"], o["hh"]["nextday_median"], o["cps"]["nextday_median"],
               n["blend"]["nextday_median"], n["lite"]["nextday_median"], o["comb"]["nextday_median"]]) + r"\\")
nxt.append(r"\midrule\multicolumn{8}{l}{\emph{Day-to-day movement of the curve, relative to SVI}}\\")
for s in IN:
    o, n = P[s], S["forward"][s]
    v = [1, o["hh"]["move_ratio"], o["cps"]["move_ratio"], n["blend"]["move_ratio"], n["lite"]["move_ratio"], o["comb"]["move_ratio"]]
    nxt.append(f"{s} & & " + " & ".join(f"{x:.2f}" for x in v) + r"\\")
(OUT / "tables/next.tex").write_text("\n".join(nxt) + "\n")

plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(2, 1, figsize=(3.25, 3.3), sharex=True)
x = np.arange(len(ALL))
for axi, side, title in zip(ax, ("interp", "wing"), ("Inside the quotes", "Wings")):
    for off, (m, lab, col) in enumerate((("hh", "Two hyperbolae", "#999999"), ("blend", "Blend", "#0072B2"),
                                         ("lite", "Blend-lite", "#56B4E9"), ("blend_spline", "Blend + spline", "#D55E00"))):
        axi.bar(x + (off - 1.5) * 0.2, [S["holdout"][s][side][m]["all"]["ratio"] for s in ALL], 0.2, label=lab, color=col)
    axi.axhline(1, color="k", lw=0.8); axi.set_title(title); axi.set_ylim(0.4, 1.05); axi.set_ylabel("Error ratio to SVI")
ax[1].set_xticks(x, ALL, fontsize=5.8)
fig.legend(*ax[0].get_legend_handles_labels(), frameon=False, fontsize=6.5, loc="lower center", ncol=2)
fig.tight_layout(rect=(0, 0.09, 1, 1)); fig.savefig(OUT / "figures/ratios.pdf")

# ---- added: single stocks, guaranteed baselines with intervals, decomposition figure
U = json.loads((R / "blend_full/us_stocks.json").read_text())
A = json.loads((R / "blend_full/ablation.json").read_text())
EIGHT = ALL + ("AAPL", "NVDA", "TSLA")

rows = []
for j, (side, title) in enumerate((("interp", "Inside the quotes"), ("wing", "Wings"))):
    rows.append(r"\midrule\multicolumn{7}{l}{\emph{%s}}\\" % title)
    for s in ("AAPL", "NVDA", "TSLA"):
        h = U[s][side]
        vals = [h["blend"]["all"]["svi_median"]] + [h[m]["all"]["median"] for m in ("hh", "blend", "lite", "blend_spline")]
        rows.append(row(f"{s} & {num(h['blend']['all']['n'])}", vals) + r"\\")
(OUT / "tables/stocks.tex").write_text("\n".join(rows) + "\n")

rows = []
for side, title in (("interp", "Inside the quotes"), ("wing", "Wings")):
    rows.append(r"\midrule\multicolumn{6}{l}{\emph{%s}}\\" % title)
    for s in EIGHT:
        h = (U if s in U else S["holdout"])[s][side]
        a = A[s][side]; mid, lo, hi = a["ratio_ci"]
        vals = [a["ssvi"]["median"], a["ln2"]["median"], a["ln3"]["median"], h["blend"]["all"]["median"]]
        rows.append(row(s, vals) + f" & {mid:.2f} [{lo:.2f}, {hi:.2f}]" + r"\\")
(OUT / "tables/ablation.tex").write_text("\n".join(rows) + "\n")

if not (HERE.parent / "data/processed/slices/NIFTY.npz").exists() or not (R / "blend_full/NIFTY_test.npz").exists():
    raise SystemExit("tables written; the decomposition figure needs the data and blend_full_eval.py")
import sys
sys.path[:0] = [str(HERE.parent / "src"), str(HERE.parent / "scripts"), str(HERE.parent / "scripts/experiments")]
import two_ssvi_mixture as M
from smilekan import data as D
data = D.load_slices("NIFTY"); d = D.subset(data, D.day_split(data)["test"])
z_ = np.load(R / "blend_full/NIFTY_test.npz")
assert (z_["date"] == d["date"]).all()
# rule, fixed before looking: among smiles with more than 40 quotes, the one with the median interior error of the blend
cand = np.flatnonzero((d["mask"].sum(1) > 40) & np.isfinite(z_["blend_interp"]))
i = cand[np.argsort(z_["blend_interp"][cand])[len(cand) // 2]]
u, th, m = z_["U_blend"][i], d["theta"][i], d["mask"][i]
masks = D.strike_holdout(d)
k = d["z"][i][m] * np.sqrt(th); g = np.linspace(k.min(), k.max(), 300)
(comps, pi) = M.components(u, th)
T = d["T"][i]; vol = lambda w: 100 * np.sqrt(w / T)
fig, ax = plt.subplots(figsize=(3.25, 2.3))
for (a, rho, phi), lab, col, wt in zip(comps, ("Component 1", "Component 2"), ("#999999", "#56B4E9"), (pi, 1 - pi)):
    ax.plot(g, vol(a / 2 * (1 + rho * phi * g + np.sqrt((phi * g + rho) ** 2 + 1 - rho ** 2))), "--", color=col, label=f"{lab} (weight {wt:.2f})")
ax.plot(g, vol(M.model_sqrt_y(u, th, g / np.sqrt(th)) ** 2 * th), color="#0072B2", label="Blend")
for key, mk, lab in (("fit", "o", "Fitted quotes"), ("interp", "x", "Withheld, inside"), ("wing", "^", "Withheld, wings")):
    mm = masks[key][i]
    ax.plot(d["z"][i][mm] * np.sqrt(th), vol(d["y"][i][mm] * th), mk, ms=2.5, color="k" if key == "fit" else "#D55E00", ls="none", label=lab)
ax.set_xlabel("log-moneyness"); ax.set_ylabel("Implied volatility (%)"); ax.legend(frameon=False, fontsize=5.5)
ax.set_title(f"NIFTY, {d['date'][i]}, expiry {d['expiry'][i]}", fontsize=7)
fig.tight_layout(); fig.savefig(OUT / "figures/decomposition.pdf")
