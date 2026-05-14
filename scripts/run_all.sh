#!/usr/bin/env bash
# End-to-end pipeline: download -> preprocess -> train baseline -> train transformer -> evaluate.
# Resumable: each step skips if its output already exists.
set -euo pipefail

cd "$(dirname "$0")/.."

echo "[run_all] 1/5 download dataset"
python -m src.data.download

echo "[run_all] 2/5 preprocess + split"
python -m src.data.preprocess

echo "[run_all] 3/5 train baseline"
python -m src.train_baseline

echo "[run_all] 4/5 train transformer (GPU recommended)"
python -m src.train_transformer

echo "[run_all] 5/5 evaluate + plots"
python -m src.evaluate

echo "[run_all] Done. See reports/ and models/."
