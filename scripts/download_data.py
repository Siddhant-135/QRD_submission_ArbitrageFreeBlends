"""Step 1: download every raw dataset the experiments need.

    python scripts/download_data.py                 # NSE bhavcopy + the four Kaggle option datasets
    python scripts/download_data.py --skip-kaggle   # NSE only
    python scripts/download_data.py --skip-nse      # Kaggle only

NSE (India: NIFTY, BANKNIFTY, FINNIFTY, MIDCPNIFTY). End-of-day F&O bhavcopy zips from nsearchives.nseindia.com
go to data/raw/*.zip, and one parquet per year to data/processed/bhav. This takes a while (one request per
calendar day) and is resumable: finished days are cached. Check NSE's terms of use before redistributing.

Kaggle (US, CC0-1.0). Needs the `kaggle` package and credentials (kaggle.com > Settings > API > Create New Token,
saved as ~/.kaggle/kaggle.json, or the environment variables KAGGLE_USERNAME and KAGGLE_KEY):
    SPY   kylegraupe/spy-daily-eod-options-quotes-2020-2022    -> data/raw/spy_2020_2022.csv
    AAPL  kylegraupe/aapl-options-data-2016-2020               -> data/raw/stocks/AAPL/
    TSLA  kylegraupe/tsla-daily-eod-options-quotes-2019-2022   -> data/raw/stocks/TSLA/
    NVDA  kylegraupe/nvda-daily-option-chains-q1-2020-to-q4-2022 -> data/raw/stocks/NVDA/
Without credentials the script prints these links so you can download the files by hand into the same places.

Afterwards build the slices (see README): build_slices.py, build_new_indices.py, build_spy.py.
"""
import argparse, shutil, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/main"))
RAW = ROOT / "data/raw"
SPY = "kylegraupe/spy-daily-eod-options-quotes-2020-2022"
STOCKS = {"AAPL": "kylegraupe/aapl-options-data-2016-2020",
          "TSLA": "kylegraupe/tsla-daily-eod-options-quotes-2019-2022",
          "NVDA": "kylegraupe/nvda-daily-option-chains-q1-2020-to-q4-2022"}


def kaggle_api():
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
        api = KaggleApi()
        api.authenticate()
        return api
    except Exception as e:                      # not installed, or no credentials
        print(f"\nKaggle API unavailable ({type(e).__name__}: {e}).", file=sys.stderr)
        return None


def fetch_kaggle(api, slug, dest):
    dest.mkdir(parents=True, exist_ok=True)
    if any(dest.glob("*.csv")):
        print(f"  {slug}: already in {dest}")
        return
    print(f"  {slug} -> {dest}", flush=True)
    api.dataset_download_files(slug, path=str(dest), unzip=True, quiet=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--skip-nse", action="store_true")
    ap.add_argument("--skip-kaggle", action="store_true")
    ap.add_argument("--start", default="2022-01-01")
    ap.add_argument("--end", default="2026-12-24")
    a = ap.parse_args()

    if not a.skip_nse:
        print("== NSE bhavcopy", flush=True)
        import download_option_data
        download_option_data.main(["--start", a.start, "--end", a.end])

    if not a.skip_kaggle:
        print("\n== Kaggle option datasets", flush=True)
        api = kaggle_api()
        if api is None:
            print("Download these by hand (CC0-1.0), unzip the CSVs, and place them as shown:", file=sys.stderr)
            print(f"  https://www.kaggle.com/datasets/{SPY}  ->  data/raw/spy_2020_2022.csv", file=sys.stderr)
            for t, s in STOCKS.items():
                print(f"  https://www.kaggle.com/datasets/{s}  ->  data/raw/stocks/{t}/", file=sys.stderr)
            sys.exit(1)
        tmp = RAW / "_kaggle_spy"
        if not (RAW / "spy_2020_2022.csv").exists():
            fetch_kaggle(api, SPY, tmp)
            csvs = sorted(tmp.glob("*.csv"), key=lambda p: p.stat().st_size, reverse=True)
            if not csvs:
                sys.exit("no CSV found in the SPY download")
            shutil.move(str(csvs[0]), RAW / "spy_2020_2022.csv")
            shutil.rmtree(tmp, ignore_errors=True)
        else:
            print(f"  {SPY}: already at data/raw/spy_2020_2022.csv")
        for t, s in STOCKS.items():
            fetch_kaggle(api, s, RAW / "stocks" / t)
    print("\nDone. Next: build the slices (README, step 2).")


if __name__ == "__main__":
    main()
