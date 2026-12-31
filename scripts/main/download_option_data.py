"""Download NSE F&O bhavcopy and keep NIFTY/BANKNIFTY futures and options.

Usage: python scripts/main/download_option_data.py --start 2022-01-01 --end 2026-12-24
Raw zips are cached in data/raw (not in git); output is one parquet per year in data/processed/bhav.
Handles the legacy format and UDiFF (from 8 Jul 2024).
"""
import argparse, datetime as dt, io, time, urllib.request, urllib.error, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW, OUT = ROOT / "data/raw", ROOT / "data/processed/bhav"
SYMS = ["NIFTY", "BANKNIFTY"]
UDIFF_FROM = dt.date(2024, 7, 8)
COLS = ["date", "symbol", "kind", "expiry", "strike", "cp", "open", "high", "low", "close",
        "settle", "volume", "oi", "underlying", "lot"]

def url_for(d):
    if d >= UDIFF_FROM:
        return f"https://nsearchives.nseindia.com/content/fo/BhavCopy_NSE_FO_0_0_0_{d:%Y%m%d}_F_0000.csv.zip"
    m = d.strftime("%b").upper()
    return f"https://nsearchives.nseindia.com/content/historical/DERIVATIVES/{d.year}/{m}/fo{d:%d}{m}{d.year}bhav.csv.zip"

def fetch(d):
    path, miss = RAW / f"{d:%Y%m%d}.zip", RAW / f"{d:%Y%m%d}.404"
    if path.exists(): return d, "ok"
    if miss.exists(): return d, "holiday"
    for attempt in range(4):
        try:
            req = urllib.request.Request(url_for(d), headers={"User-Agent": "Mozilla/5.0"})
            body = urllib.request.urlopen(req, timeout=40).read()
            zipfile.ZipFile(io.BytesIO(body)).testzip()
            path.write_bytes(body)
            return d, "ok"
        except urllib.error.HTTPError as e:
            if e.code == 404:
                miss.touch(); return d, "holiday"
        except Exception:
            pass
        time.sleep(2 ** attempt)
    return d, "failed"

def parse(d):
    z = zipfile.ZipFile(RAW / f"{d:%Y%m%d}.zip")
    df = pd.read_csv(z.open(z.namelist()[0]))
    df.columns = df.columns.str.strip()
    if d >= UDIFF_FROM:
        df = df[df.TckrSymb.isin(SYMS) & df.FinInstrmTp.isin(["IDO", "IDF"])]
        out = pd.DataFrame(dict(
            symbol=df.TckrSymb, kind=df.FinInstrmTp.map({"IDO": "OPT", "IDF": "FUT"}),
            expiry=pd.to_datetime(df.XpryDt), strike=df.StrkPric, cp=df.OptnTp,
            open=df.OpnPric, high=df.HghPric, low=df.LwPric, close=df.ClsPric, settle=df.SttlmPric,
            volume=df.TtlTradgVol, oi=df.OpnIntrst, underlying=df.UndrlygPric, lot=df.NewBrdLotQty))
    else:
        df = df[df.SYMBOL.isin(SYMS) & df.INSTRUMENT.isin(["OPTIDX", "FUTIDX"])]
        out = pd.DataFrame(dict(
            symbol=df.SYMBOL, kind=df.INSTRUMENT.map({"OPTIDX": "OPT", "FUTIDX": "FUT"}),
            expiry=pd.to_datetime(df.EXPIRY_DT, format="%d-%b-%Y"), strike=df.STRIKE_PR, cp=df.OPTION_TYP,
            open=df.OPEN, high=df.HIGH, low=df.LOW, close=df.CLOSE, settle=df.SETTLE_PR,
            volume=df.CONTRACTS, oi=df.OPEN_INT, underlying=float("nan"), lot=float("nan")))
    out["date"] = pd.Timestamp(d)
    out["cp"] = out.cp.where(out.kind == "OPT", "")
    return out[COLS]

def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2022-01-01")
    ap.add_argument("--end", default="2026-12-24")
    a = ap.parse_args(argv)
    RAW.mkdir(parents=True, exist_ok=True); OUT.mkdir(parents=True, exist_ok=True)
    start, end = dt.date.fromisoformat(a.start), dt.date.fromisoformat(a.end)
    # every calendar day: NSE occasionally trades on weekends (budget day, muhurat)
    days = [start + dt.timedelta(i) for i in range((end - start).days + 1)]
    with ThreadPoolExecutor(4) as ex:
        status = {}
        for i, (d, s) in enumerate(ex.map(fetch, days)):
            status[d] = s
            if i % 100 == 0: print(f"{d} {i}/{len(days)}", flush=True)
    failed = [str(d) for d, s in status.items() if s == "failed"]
    ok = [d for d, s in status.items() if s == "ok"]
    print(f"trading days {len(ok)}, failed {len(failed)}: {failed[:20]}")
    for y in sorted({d.year for d in ok}):
        df = pd.concat([parse(d) for d in ok if d.year == y], ignore_index=True)
        df.to_parquet(OUT / f"{y}.parquet", compression="zstd", index=False)
        print(y, len(df), f"{(OUT / f'{y}.parquet').stat().st_size/1e6:.1f} MB", flush=True)

if __name__ == "__main__":
    main()
