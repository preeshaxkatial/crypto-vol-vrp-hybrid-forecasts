#!/usr/bin/env bash
# Reproduces every table in the paper.  Stage 1 is slow (about 1-2 h per coin on 2 CPU cores).
# Use  FAST=1 bash run_all.sh  to skip stage 1 and 2 and re-evaluate the stored forecasts in results/fc.
set -e
mkdir -p results/fc results/tables results/tables_dvolin results/gap
if [ -z "$FAST" ]; then
  for a in BTC ETH; do
    python3 -I src/forecast_full.py $a data results/fc          # stage 1: HAR-RV, GARCH, GJR, MS-GJR, GRU, TDNN
    python3 -I src/hybrids.py $a data results/fc                # stage 2: RF hybrids, linear stacks, HAR+DVOL
  done
fi
# Optional: option trades (Nov 2024 onwards only) -> DVOL-ATM gap
#   python3 src/download_deribit_trades.py --start 2024-11-21 --end 2026-01-02   (writes deribit_trades/)
#   python3 -I src/atm_gap.py deribit_trades data results/gap
GAP=-; [ -f results/gap/gap_BTC.csv ] && GAP=results/gap
python3 -I src/evaluate_full.py results/fc results/tables $GAP main
python3 -I src/evaluate_full.py results/fc results/tables_dvolin $GAP dvolin
