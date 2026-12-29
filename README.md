# Do statistically superior crypto-volatility forecasts earn the variance risk premium?

Code and data for *Hybrid GARCH-deep-learning models, regime switching and a DVOL-priced variance strategy in Bitcoin and Ether* (QRD 2027 submission; `paper/QRD2027_Submission_Final.pdf`).

## What the code does
1. `src/forecast_full.py`: walk-forward forecasts of 30-day realised variance (HAR-RV, GARCH, GJR, two-regime MS-GJR, GRU, TDNN), refit every 30 days with a 30-day purge. Evaluation sample: 2021-03-24 to 2025-12-01 (1,714 origins).
2. `src/hybrids.py`: Random-Forest hybrids and non-negative least squares linear stacks (GRU/TDNN with GJR or MS-GJR), plus HAR+DVOL.
3. `src/evaluate_full.py`: QLIKE, Diebold-Mariano, model confidence set, DVOL-priced variance-swap ladder (cost 0 and 0.5 vol points), Holm-adjusted bootstrap Sharpe tests, H3 regime regressions, H4 rank correlation. `main` mode is the paper's main sample; `dvolin` mode adds HAR+DVOL (1,558 origins).
4. `src/download_deribit_trades.py`, `src/atm_gap.py`: option trades from Deribit's public history API and the DVOL minus at-the-money gap. **Deribit's free history has no option trades before 2024-11-21**, so the gap covers 2024-11-21 to 2025-12-31 only. The trade files are not stored here (about 45 MB); the script recreates them.

## Data
- `data/panel_{BTC,ETH}.csv`: daily OHLC prices, returns, trailing and forward realised volatility, DVOL close (prices from Yahoo Finance, 2020-01-01 to 2025-12-31).
- `data/dvol_{BTC,ETH}.csv`: Deribit DVOL open/high/low/close from the public API.
- `results/`: forecasts (`fc/`), all paper tables (`tables/`, `tables_dvolin/`) and the daily gap series (`gap/`).

## Run
`pip install -r requirements.txt`, then `bash run_all.sh` (full) or `FAST=1 bash run_all.sh` (re-evaluate stored forecasts, a few minutes). The neural networks use five seeds, so a full rerun can differ slightly in the last digits across hardware and torch versions.

## Notes
- The trading rule is a synthetic variance-swap ladder struck at DVOL with an assumed cost. It is not a backtest of listed instruments.
- Price data come from Yahoo Finance and remain subject to its terms. DVOL data come from Deribit's public API.
