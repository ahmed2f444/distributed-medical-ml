#!/usr/bin/env bash
set -euo pipefail

# Phase 04 Baseline: Single-Node CPU training (no DDP overhead)
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export MKL_NUM_THREADS="${OMP_NUM_THREADS}"

python3 train_medical_ddp.py --config configs/train_config.yaml --single-node "$@"
