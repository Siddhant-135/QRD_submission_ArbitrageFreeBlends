"""Ablation table of the paper (Table 3): what each piece of the blend contributes, from stored results only.

Blend: results/blend_full/summary.json. One SSVI slice: results/blend_full/ablation.json.
Variance averaged, and SVI slices in place of SSVI: results/blend_full/other_blends.json
(written by scripts/experiments/other_blends.py).
Distillation (Table 4): results/distill/summary_val_*.json and summary_spline_val_*.json
(Indian indices, validation split), summary_spy_SPY.json and summary_spline_spy_SPY.json (SPY 2022).
"""
import json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "out/tables"
R = ROOT / "results/blend_full"
S = json.loads((R / "summary.json").read_text())["holdout"]
A = json.loads((R / "ablation.json").read_text())
B = json.loads((R / "other_blends.json").read_text())
ALL = ("NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY", "SPY")

VARIANTS = (("Blend", "yes", lambda s, d: S[s][d]["blend"]["all"]["median"]),
            ("One SSVI slice", "yes", lambda s, d: A[s][d]["ssvi"]["median"]),
            ("Variance averaged, not price", "no", lambda s, d: B[s]["ssvi_var"][d]),
            ("SVI slices in place of SSVI", "no", lambda s, d: B[s]["svi_svi"][d]))

rows = []
for d, title in (("interp", "Inside the quotes"), ("wing", "Wings")):
    rows.append(r"\midrule\multicolumn{7}{l}{\emph{%s}}\\" % title)
    for name, free, f in VARIANTS:
        rows.append(f"{name} & {free} & " + " & ".join(f"{f(s, d):.2f}" for s in ALL) + r"\\")

worse = all(f(s, d) > VARIANTS[0][2](s, d) for _, _, f in VARIANTS[1:3] for s in ALL for d in ("interp", "wing"))
assert worse, "text claims the first two changes are worse everywhere"
assert all(B[s]["svi_svi"]["interp"] < VARIANTS[0][2](s, "interp") for s in ALL)
assert all(B[s]["ssvi_var"]["arbitrage_pct"] == 0 for s in ALL)
share = [B[s]["svi_svi"]["arbitrage_pct"] for s in ALL]

tex = r"""\begin{table*}[t]
\centering\small\setlength{\tabcolsep}{4pt}
\caption{What each piece of the blend contributes: median held-out error (\%%). ``Free'' means free of butterfly arbitrage for every parameter value.}
\label{tab:ablation}
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}llrrrrr}
\toprule
Variant & Free & NIFTY & BANKNIFTY & FINNIFTY & MIDCPNIFTY & SPY\\
%s
\bottomrule
\end{tabular*}
\end{table*}
""" % ("\n".join(rows))
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "ablation.tex").write_text(tex)
print(tex)
print("SVI slices: share of fitted curves with butterfly arbitrage, by market:",
      ", ".join("%s %.1f%%" % (s, B[s]["svi_svi"]["arbitrage_pct"]) for s in ALL),
      "(range %.1f-%.1f%%)" % (min(share), max(share)))
print("Variance averaged: share with butterfly arbitrage:",
      ", ".join("%s %.1f%%" % (s, B[s]["ssvi_var"]["arbitrage_pct"]) for s in ALL))


# Table 4: distillation. Indian indices on the validation split (July to December 2025), SPY in 2022.
DS, DP = {}, {}
for f in ("summary_val_NIFTY_BANKNIFTY.json", "summary_val_FINNIFTY.json", "summary_val_MIDCPNIFTY.json", "summary_spy_SPY.json"):
    DS.update(json.loads((ROOT / "results/distill" / f).read_text()))
for f in ("summary_spline_val_NIFTY_BANKNIFTY.json", "summary_spline_val_FINNIFTY.json",
          "summary_spline_val_MIDCPNIFTY.json", "summary_spline_spy_SPY.json"):
    DP.update(json.loads((ROOT / "results/distill" / f).read_text()))
FIVE = ("NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY", "SPY")


def distill_row(name, side, key, data):
    return name + " & " + " & ".join("%.2f" % data[s][side][key]["median"] for s in FIVE) + r"\\"


drows = []
for side, title in (("interp", "Inside the quotes"), ("wing", "Wings")):
    drows.append(r"\midrule\multicolumn{6}{l}{\emph{" + title + r"}}\\")
    drows.append(distill_row("Blend", side, "blend", DS))
    for name, data in (("One SSVI slice", DS), ("One convex price spline", DP)):
        drows.append(r"\midrule\multicolumn{6}{l}{\emph{" + name + r"}}\\")
        for rn, key in (("Market quotes", "mkt"), ("Blend prices", "grid"), ("Both, 0.5", "both_0.5"),
                        ("Both, 1", "both_1.0"), ("Both, 2", "both_2.0")):
            drows.append(distill_row(rn, side, key, data))
dtex = r"""\begin{table*}[t]
\centering\small\setlength{\tabcolsep}{4pt}
\caption{Distilling the blend: median held-out error (\%), on the validation split (July to December 2025) for the Indian indices and on SPY in 2022. Blend prices: fitted only to the blend on a strike grid. Both, $L$: fitted to the market quotes and the blend, with the grid weighted $L$ times the quotes.}
\label{tab:distill}
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lrrrrr}
\toprule
Model & NIFTY & BANKNIFTY & FINNIFTY & MIDCPNIFTY & SPY (2022)\\
""" + '\n'.join(drows) + '\n' + r"""\bottomrule
\end{tabular*}
\end{table*}
"""
(OUT / "distill.tex").write_text(dtex)
print(dtex)
for title, data in (("One SSVI slice", DS), ("One convex price spline", DP)):
    print(title, "distillation, share failing the grid check:", {s: data[s]["grid_violating_pct"] for s in FIVE})
