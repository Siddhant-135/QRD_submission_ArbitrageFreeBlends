# Arbitrage-free by construction: blending two SSVI smiles in price

A seven-parameter implied volatility smile that cannot express butterfly arbitrage:
a weighted average of the option prices of two SSVI smiles. The model is in
`scripts/experiments/two_ssvi_mixture.py`; the faster vega-weighted calibration (`blend`, and
`blend-lite` with three starting points) is in `scripts/experiments/blend_fast.py`.

## Setup

```bash
pip install -r requirements.txt
```
On macOS `torch` or `scipy` may need Homebrew libraries on `DYLD_FALLBACK_LIBRARY_PATH`.

## Rebuild the paper's tables from the stored results

```bash
python tools/make_tables.py      # writes out/tables and out/figures
```

## Rerun from raw data

No market data is included.

- India: NSE end-of-day F&O bhavcopy files (check NSE's terms of use). `scripts/main/download_option_data.py`,
  then `scripts/build_slices.py` (NIFTY, BANKNIFTY) and `scripts/experiments/build_new_indices.py`.
- US: Kaggle `kylegraupe/spy-daily-eod-options-quotes-2020-2022` (CC0-1.0), saved as
  `data/raw/spy_2020_2022.csv`, then `scripts/build_spy.py`.

Then, in this order:

```bash
python scripts/experiments/two_ssvi_mixture.py test
python scripts/experiments/two_ssvi_mixture.py test FINNIFTY MIDCPNIFTY
python scripts/experiments/two_ssvi_mixture.py spy
python scripts/experiments/combine_slices.py test
python scripts/experiments/combine_slices.py test FINNIFTY MIDCPNIFTY
python scripts/experiments/combine_slices.py spy SPY
python scripts/experiments/practical_metrics.py full 0.75
python scripts/experiments/blend_full_eval.py
python scripts/experiments/kr_f4_compare.py
python scripts/experiments/raw_violation_rates.py
python scripts/experiments/svi_starts_all.py
python scripts/experiments/blend_fast.py time      # fitting speed
```

Single stocks (Kaggle `kylegraupe` AAPL, TSLA, NVDA; one folder of CSVs per ticker) and the other guaranteed
baselines:

```bash
python scripts/experiments/us_stocks.py STOCKS_DIR
python scripts/experiments/us_stocks.py STOCKS_DIR --dump stocks.pkl
python scripts/experiments/ablation_baselines.py stocks.pkl
```

The keys `mix` and `comb` in the result files mean the blend and blend + spline.
