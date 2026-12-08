#!/usr/bin/env bash
set -euo pipefail

# Phase 03/04: Worker Node Launch (Rank 1+)
NNODES="${NNODES:-2}"
NODE_RANK="${NODE_RANK:-1}"
MASTER_ADDR="${MASTER_ADDR:-192.168.56.101}"
MASTER_PORT="${MASTER_PORT:-29500}"

detect_gloo_ifname() {
  local target_host="$1"
  local target_ip="$target_host"
  local iface=""
  if command -v getent >/dev/null 2>&1; then
    target_ip="$(getent ahostsv4 "$target_host" 2>/dev/null | awk '{print $1; exit}' || echo "$target_host")"
  fi
  if command -v ip >/dev/null 2>&1; then
    if [[ -n "$target_ip" && "$target_ip" != "127.0.0.1" && "$target_ip" != "localhost" ]]; then
      iface="$(ip -o route get "$target_ip" 2>/dev/null | awk '{for(i=1;i<=NF;i++) if($i=="dev"){print $(i+1); exit}}' || true)"
      if [[ "$iface" == "lo" ]]; then
        iface=""
      fi
    fi
    if [[ -z "$iface" ]] && ip -brief -4 addr show dev enp0s8 2>/dev/null | grep -q "UP"; then
      iface="enp0s8"
    fi
    if [[ -z "$iface" ]]; then
      iface="$(ip -o -4 route show to default 2>/dev/null | awk '{for(i=1;i<=NF;i++) if($i=="dev"){print $(i+1); exit}}' || true)"
    fi
  fi
  echo "${iface:-enp0s8}"
}

export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-$(detect_gloo_ifname "${MASTER_ADDR}")}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${OMP_NUM_THREADS}"

echo "[Worker Rank ${NODE_RANK}] MASTER_ADDR=${MASTER_ADDR}:${MASTER_PORT} | NNODES=${NNODES} | IFACE=${GLOO_SOCKET_IFNAME} | OMP_NUM_THREADS=${OMP_NUM_THREADS}"

torchrun \
  --nnodes="${NNODES}" \
  --nproc_per_node=1 \
  --node_rank="${NODE_RANK}" \
  --master_addr="${MASTER_ADDR}" \
  --master_port="${MASTER_PORT}" \
  train_medical_ddp.py --config configs/train_config.yaml "$@"
