#!/usr/bin/env bash
set -euo pipefail

python -m src.data.generate_stim_data \
  --distance 3 \
  --p 0.001 \
  --rounds 1 5 9 13 17 21 25 29 33 37 \
  --shots-per-round 10000 \
  --out-dir data/processed/d3_100k

python -m src.data.generate_stim_data \
  --distance 3 \
  --p 0.001 \
  --rounds 1 5 9 13 17 21 25 29 33 37 \
  --shots-per-round 50000 \
  --out-dir data/processed/d3_500k

python -m src.data.generate_stim_data \
  --distance 3 \
  --p 0.001 \
  --rounds 1 5 9 13 17 21 25 29 33 37 \
  --shots-per-round 100000 \
  --out-dir data/processed/d3_1m
