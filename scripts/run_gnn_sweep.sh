#!/usr/bin/env bash
set -euo pipefail

python -m src.train.train_gnn --config configs/gnn_d3_100k.yaml
python -m src.train.train_gnn --config configs/gnn_d3_500k.yaml
python -m src.train.train_gnn --config configs/gnn_d3_1m.yaml
python -m src.train.train_gnn --config configs/gnn_d3_5m.yaml
