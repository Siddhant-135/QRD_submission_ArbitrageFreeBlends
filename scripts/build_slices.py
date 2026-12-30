"""Build data/processed/slices/<SYMBOL>.npz, results/data_summary.md and results/figures/data_*.png.

Usage: OMP_NUM_THREADS=2 .venv/bin/python scripts/build_slices.py [--raw-glob '202203*']
--raw-glob parses cached raw zips instead of the yearly parquet files (development only).
"""
import argparse, datetime as dt, sys, zipfile
from collections import Counter
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT / "scripts/main")]
from smilekan import data as D
from smilekan.runlog import log
from download_option_data import parse, RAW, UDIFF_FROM

BHAV = ROOT / "data/processed/bhav"
SYMS = ["NIFTY", "BANKNIFTY"]
FIG = ROOT / "results/figures"
STEPS = ["q_listed", "q_before_expiry_day", "q_traded", "q_min_volume_oi", "q_not_stale"]

def volume_unit_check():
    """Median of traded value / (volume * (strike + price)): equals the lot size if volume is in contracts."""
    zips = sorted(RAW.glob("*.zip"))
    by_month = {}
    for p in zips:
        by_month.setdefault(p.stem[:6], p)
    out = []
    for month, p in sorted(by_month.items()):
        d = dt.datetime.strptime(p.stem, "%Y%m%d").date()
        z = zipfile.ZipFile(p)
        r = pd.read_csv(z.open(z.namelist()[0]))
        r.columns = r.columns.str.strip()
        for sym in SYMS:
            if d >= UDIFF_FROM:
                o = r[(r.TckrSymb == sym) & (r.FinInstrmTp == "IDO") & (r.TtlTradgVol > 0)]
                v = o.TtlTrfVal / o.TtlTradgVol / (o.StrkPric + o.ClsPric)
                lot = o.NewBrdLotQty.median()
            else:
                o = r[(r.SYMBOL == sym) & (r.INSTRUMENT == "OPTIDX") & (r.CONTRACTS > 0)]
                v = o.VAL_INLAKH * 1e5 / o.CONTRACTS / (o.STRIKE_PR + o.CLOSE)
                lot = np.nan
            out.append((month, sym, "UDiFF" if d >= UDIFF_FROM else "legacy", v.median(), lot))
    return pd.DataFrame(out, columns=["month", "symbol", "format", "value_per_contract_over_K_plus_P", "file_lot"])

def table(rows, header):
    rows = [[str(c) for c in r] for r in rows]
    return "\n".join(["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
                     + ["| " + " | ".join(r) + " |" for r in rows])

def pct(x, q):
    x = x[np.isfinite(x)]
    return np.percentile(x, q) if len(x) else np.nan

def calendar_violations(s):
    """Share of adjacent-expiry pairs on the same day whose ATM total variance decreases by > 1%."""
    same = s["date"][1:] == s["date"][:-1]
    bad = same & (s["theta"][1:] < 0.99 * s["theta"][:-1])
    return bad.sum() / max(same.sum(), 1), int(same.sum())

def plots(sym, s):
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(3, 3, figsize=(12, 9))
    # example smiles across maturities
    edges = [0, 8, 20, 45, 120, 1e9]                      # days to expiry, one example smile per bucket
    for a, lo, hi in zip(ax[:2].ravel()[:5], edges[:-1], edges[1:]):
        idx = np.flatnonzero((s["T"] * 365 > lo) & (s["T"] * 365 <= hi))
        if not len(idx):
            continue
        i = rng.choice(idx)
        m = s["mask"][i]
        k = s["z"][i, m] * np.sqrt(s["theta"][i])
        a.plot(k, 100 * np.sqrt(s["y_raw"][i, m] * s["theta"][i] / s["T"][i]), "x", ms=5, label="raw close")
        a.plot(k, 100 * np.sqrt(s["y"][i, m] * s["theta"][i] / s["T"][i]), "o", ms=3, mfc="none", label="repaired")
        a.set_title(f"{s['date'][i]} exp {s['expiry'][i]}", fontsize=9)
        a.set_xlabel("log(K/F)"); a.set_ylabel("IV %")
    ax[0, 0].legend(fontsize=8)
    ax[1, 2].plot(s["date"], 100 * np.sqrt(s["theta"] / s["T"]), ".", ms=1)
    ax[1, 2].set_title("ATM IV % (all slices)", fontsize=9)
    ax[2, 0].hist(np.clip(1e4 * s["parity_resid"][np.isfinite(s["parity_resid"])], 0, 5), 60)
    ax[2, 0].set_title("median |parity residual|, bp of F (clipped at 5)", fontsize=9)
    z, y = s["z"][s["mask"]], s["y"][s["mask"]]
    ax[2, 1].hexbin(z, y, gridsize=80, bins="log", extent=(-10, 6, 0, 8))
    ax[2, 1].set_title("all quotes: y = w/theta against z", fontsize=9)
    ax[2, 2].plot(s["date"], 100 * s["fut_basis"] * 100, ".", ms=2)
    ax[2, 2].set_ylim(-50, 50)
    ax[2, 2].set_title("parity F vs same-expiry future, bp", fontsize=9)
    for a in (ax[1, 2], ax[2, 2]):
        a.tick_params(axis="x", labelsize=7, rotation=30)
    fig.suptitle(sym)
    fig.tight_layout()
    fig.savefig(FIG / f"data_{sym}.png", dpi=110)
    plt.close(fig)

def summarise(sym, s, stats, rejects):
    years = sorted({int(str(d)[:4]) for d in s["date"]})
    yr = s["date"].astype("datetime64[Y]").astype(int) + 1970
    out = [f"## {sym}", ""]
    rows = []
    for y in years:
        m = yr == y
        n = s["mask"][m].sum(1)
        rows.append([y, len(np.unique(s["date"][m])), int(m.sum()), int(n.sum()), int(np.median(n)),
                     f"{np.median(s['T'][m]) * 365:.0f}", f"{100 * np.median(np.sqrt(s['theta'][m] / s['T'][m])):.1f}"])
    out += [table(rows, ["year", "days", "slices", "quotes", "median quotes", "median days to expiry", "median ATM IV %"]), ""]

    split = D.day_split(s)
    held = D.strike_holdout(s)
    out += [table([[k, len(np.unique(s["date"][m])), int(m.sum()), int(s["mask"][m].sum())] for k, m in split.items()],
                  ["split", "days", "slices", "quotes"]), "",
            "Strike holdout (all slices): " + ", ".join(f"{k} {int(v.sum())}" for k, v in held.items()), ""]

    out += ["### Quote attrition (option rows)", ""]
    names = STEPS + ["q_otm_price"]
    rows = [[y] + [stats.get((n, y), stats.get(("counts", y), {}).get(n, 0)) for n in names]
            + [int(s["mask"][yr == y].sum())] for y in years]
    out += [table(rows, ["year"] + [n[2:] for n in names] + ["in final slices"]), "",
            f"Quotes dropped for no implied vol after repair: {sum(stats.get(('counts', y), {}).get('q_iv_fail', 0) for y in years)}; "
            f"thinned because slice had more than {D.N_MAX}: {sum(stats.get(('counts', y), {}).get('q_over_nmax', 0) for y in years)}.",
            "(`otm_price` and later counts cover only slices that got a forward.)", ""]

    out += ["### Rejected slices", ""]
    reasons = Counter(r for _, r in rejects)
    total = len(rejects) + len(s["T"])
    out += [table([[r, n, f"{100 * n / total:.1f}%"] for r, n in reasons.most_common()] + [["kept", len(s["T"]), f"{100 * len(s['T']) / total:.1f}%"]],
                  ["reason", "slices", "share"]), ""]

    par = s["F_source"] == 1
    res = 1e4 * s["parity_resid"]
    basis = 1e4 * s["fut_basis"]
    rate = -np.log(s["D"]) / s["T"]
    clipped = par & ((s["D"] >= 1 - 1e-12) | (s["D"] <= np.exp(-D.MAX_RATE * s["T"]) + 1e-12))
    adj = s["adj"][s["mask"]]
    price_rows = [["median |parity residual| per slice, bp of F", pct(res, 50), pct(res, 90), pct(res, 99)],
                  ["|parity F / future - 1| (monthly, parity slices), bp", pct(np.abs(basis[par]), 50), pct(np.abs(basis[par]), 90), pct(np.abs(basis[par]), 99)],
                  ["signed parity F / future - 1, bp (p50, p90, p99)", pct(basis[par], 50), pct(basis[par], 90), pct(basis[par], 99)],
                  ["implied rate -log(D)/T, % (slices with T > 30d)", *(100 * pct(rate[par & (s["T"] > 30 / 365)], q) for q in (50, 90, 99))],
                  ["repair price change per quote, index points", pct(adj, 50), pct(adj, 90), pct(adj, 99)],
                  ["max |z| per slice", *(pct(np.abs(s["z"]).max(1), q) for q in (50, 90, 99))],
                  ["y per quote", *(pct(s["y"][s["mask"]], q) for q in (50, 90, 99))]]
    out += ["### Quality", "",
            table([[r[0]] + [f"{v:.2f}" for v in r[1:]] for r in price_rows], ["quantity", "p50", "p90", "p99"]), ""]
    cal, npairs = calendar_violations(s)
    out += [f"- F from parity: {int(par.sum())} slices; futures fallback: {int((~par).sum())}.",
            f"- D = regression slope shrunk towards rate {D.PRIOR_RATE} +- {D.PRIOR_RATE_SD}; at the bounds [exp(-{D.MAX_RATE}T), 1]: {int(clipped.sum())} slices ({100 * clipped.sum() / max(par.sum(), 1):.0f}% of parity slices).",
            f"- Slices with at least one static-arbitrage violation before repair: {100 * np.mean(s['violations'] > 0):.0f}%; "
            f"quotes changed by more than 1 point: {100 * np.mean(adj > 1):.2f}%.",
            f"- ATM calendar violations (theta falls >1% to the next expiry): {100 * cal:.2f}% of {npairs} adjacent pairs (not repaired).", ""]
    metrics = dict(slices=int(len(s["T"])), quotes=int(s["mask"].sum()), days=int(len(np.unique(s["date"]))),
                   parity_resid_bp_p50=pct(res, 50), abs_basis_bp_p50=pct(np.abs(basis[par]), 50), calendar_viol=cal)
    return "\n".join(out), metrics

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-glob", help="parse data/raw/<glob>.zip instead of parquet (development)")
    ap.add_argument("--out", type=Path, default=ROOT, help="output root (development)")
    a = ap.parse_args()
    if a.raw_glob:
        bhav = pd.concat([parse(dt.datetime.strptime(p.stem, "%Y%m%d").date()) for p in sorted(RAW.glob(a.raw_glob + ".zip"))],
                         ignore_index=True)
    else:
        bhav = pd.concat([pd.read_parquet(p) for p in sorted(BHAV.glob("*.parquet"))], ignore_index=True)
    global FIG
    FIG = a.out / "results/figures"
    slices_dir = a.out / "data/processed/slices"
    FIG.mkdir(parents=True, exist_ok=True); slices_dir.mkdir(parents=True, exist_ok=True)

    head = ["# Data summary (generated by scripts/build_slices.py)", "",
            f"NSE F&O bhavcopy, {bhav.date.min().date()} to {bhav.date.max().date()}, {bhav.date.nunique()} trading days. "
            f"Filters: expiry day excluded, volume >= {D.MIN_VOLUME} contracts, OI > 0, close == settle (not stale), "
            f"OTM with price >= {D.MIN_PRICE}, >= {D.MIN_QUOTES} quotes with >= {D.MIN_PER_SIDE} per side.", ""]
    parts = []
    for sym in SYMS:
        s, stats, rejects = D.build_symbol(bhav, sym, progress=True)
        path = slices_dir / f"{sym}.npz"
        np.savez_compressed(path, **s)
        print(sym, s["z"].shape, f"{path.stat().st_size / 1e6:.1f} MB", flush=True)
        text, metrics = summarise(sym, s, stats, rejects)
        parts.append(text)
        plots(sym, s)
        if not a.raw_glob:
            log("build_slices", dict(symbol=sym, min_volume=D.MIN_VOLUME, min_price=D.MIN_PRICE,
                                     min_quotes=D.MIN_QUOTES, first=str(bhav.date.min().date()),
                                     last=str(bhav.date.max().date())), metrics)

    units = volume_unit_check()
    g = units.groupby(["symbol", "format"]).value_per_contract_over_K_plus_P.agg(["count", "min", "median", "max"])
    ud = units[units.format == "UDiFF"]
    head += ["## Volume units", "",
             "traded value / (volume x (strike + close)), one day per month. This equals the lot size "
             "(tens) if volume counts contracts, and about 1 if it counted units.", "",
             table([[*i, int(r["count"]), f"{r['min']:.2f}", f"{r['median']:.2f}", f"{r['max']:.2f}"] for i, r in g.iterrows()],
                   ["symbol", "format", "months", "min", "median", "max"]), ""]
    if len(ud):
        err = (ud.value_per_contract_over_K_plus_P / ud.file_lot - 1).abs().max()
        head += [f"UDiFF months: largest relative gap between this ratio and the file's lot-size column is {100 * err:.1f}%.", ""]
    (a.out / "results/data_summary.md").write_text("\n".join(head + parts))

if __name__ == "__main__":
    main()
