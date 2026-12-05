#!/usr/bin/env bash
set -euo pipefail

# Phase 03/04: Worker Node Launch (VM Rank 1+)
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-enp0s8}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export MKL_NUM_THREADS="${OMP_NUM_THREADS}"

NNODES="${NNODES:-2}"
NODE_RANK="${NODE_RANK:-1}"
MASTER_ADDR="${MASTER_ADDR:-192.168.56.101}"
MASTER_PORT="${MASTER_PORT:-29500}"

torchrun \
  --nnodes="${NNODES}" \
  --nproc_per_node=1 \
  --node_rank="${NODE_RANK}" \
  --master_addr="${MASTER_ADDR}" \
  --master_port="${MASTER_PORT}" \
  train_medical_ddp.py --config configs/train_config.yaml "$@"
