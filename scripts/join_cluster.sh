#!/usr/bin/env bash
set -euo pipefail

# Partner Contributor One-Command Node 1 (Worker) Setup & Join Script
# Usage:
#   MASTER_ADDR=192.168.1.101 bash scripts/join_cluster.sh --epochs 15
#   bash scripts/join_cluster.sh --master-addr 192.168.1.101 --epochs 15

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

EXTRA_ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --master-addr)
      MASTER_ADDR="$2"
      shift 2
      ;;
    --master-port)
      MASTER_PORT="$2"
      shift 2
      ;;
    --nnodes)
      NNODES="$2"
      shift 2
      ;;
    --node-rank)
      NODE_RANK="$2"
      shift 2
      ;;
    --ifname)
      GLOO_SOCKET_IFNAME="$2"
      shift 2
      ;;
    --skip-check)
      SKIP_CLUSTER_CHECK=1
      shift
      ;;
    *)
      EXTRA_ARGS+=("$1")
      shift
      ;;
  esac
done

MASTER_ADDR="${MASTER_ADDR:-192.168.56.101}"
MASTER_PORT="${MASTER_PORT:-29500}"
NNODES="${NNODES:-2}"
NODE_RANK="${NODE_RANK:-1}"
OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
VENV_DIR="${VENV_DIR:-${HOME}/ml_env}"

if [[ ! -d "data/lgg-mri-segmentation" ]]; then
  echo "[ERROR] Missing dataset at ${REPO_ROOT}/data/lgg-mri-segmentation"
  echo "Copy the 'data/lgg-mri-segmentation/' folder from the project owner (same 3,929 .tif pairs) before joining."
  exit 1
fi

if [[ ! -x "${VENV_DIR}/bin/python" ]]; then
  echo "[Setup] Creating Python virtual environment at ${VENV_DIR}..."
  python3 -m venv "${VENV_DIR}"
fi

# shellcheck disable=SC1090
source "${VENV_DIR}/bin/activate"

if ! python -c "import torch, cv2, yaml" >/dev/null 2>&1; then
  echo "[Setup] Installing dependencies from requirements.txt..."
  pip install --upgrade pip
  pip install -r requirements.txt
fi

if [[ -z "${GLOO_SOCKET_IFNAME:-}" ]] && command -v ip >/dev/null 2>&1; then
  TARGET_IP="${MASTER_ADDR}"
  if command -v getent >/dev/null 2>&1; then
    TARGET_IP="$(getent ahostsv4 "${MASTER_ADDR}" 2>/dev/null | awk '{print $1; exit}' || echo "${MASTER_ADDR}")"
  fi
  GLOO_SOCKET_IFNAME="$(ip -o route get "${TARGET_IP}" 2>/dev/null | awk '{for(i=1;i<=NF;i++) if($i=="dev"){print $(i+1); exit}}' || true)"
  if [[ -z "${GLOO_SOCKET_IFNAME}" || "${GLOO_SOCKET_IFNAME}" == "lo" ]]; then
    GLOO_SOCKET_IFNAME="$(ip -o -4 route show to default 2>/dev/null | awk '{for(i=1;i<=NF;i++) if($i=="dev"){print $(i+1); exit}}' || true)"
  fi
fi
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-enp0s8}"
export MASTER_ADDR MASTER_PORT NNODES NODE_RANK OMP_NUM_THREADS

echo "=== Node ${NODE_RANK} Joining Distributed Cluster ==="
echo "Master:     ${MASTER_ADDR}:${MASTER_PORT} (NNODES=${NNODES})"
echo "Interface:  ${GLOO_SOCKET_IFNAME}"
echo "Python env: ${VENV_DIR}"

if [[ "${SKIP_CLUSTER_CHECK:-0}" != "1" ]]; then
  echo "[1/2] Waiting for Master (${MASTER_ADDR}:${MASTER_PORT}) via Gloo connectivity check..."
  echo "      (Ensure Master runs: MASTER_ADDR=${MASTER_ADDR} NNODES=${NNODES} torchrun --nnodes=${NNODES} --nproc_per_node=1 --node_rank=0 --master_addr=${MASTER_ADDR} --master_port=${MASTER_PORT} -m scripts.check_cluster)"
  echo "      (Or pass --skip-check if Master is starting training directly.)"
  torchrun \
    --nnodes="${NNODES}" \
    --nproc_per_node=1 \
    --node_rank="${NODE_RANK}" \
    --master_addr="${MASTER_ADDR}" \
    --master_port="${MASTER_PORT}" \
    -m scripts.check_cluster
fi

echo "[2/2] Launching PyTorch DDP Worker (Rank ${NODE_RANK})..."
exec bash "${SCRIPT_DIR}/run_worker.sh" "${EXTRA_ARGS[@]}"
