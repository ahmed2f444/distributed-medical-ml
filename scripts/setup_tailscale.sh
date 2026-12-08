#!/usr/bin/env bash
set -euo pipefail

# Install and authenticate Tailscale on a cluster node for zero-IP cross-network DDP.
# Usage:
#   bash scripts/setup_tailscale.sh --hostname medical-node0   # On Node 0 (Master)
#   bash scripts/setup_tailscale.sh --hostname medical-node1   # On Partner Node 1 (Worker)

HOSTNAME_ARG="medical-node0"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --hostname)
      HOSTNAME_ARG="$2"
      shift 2
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 1
      ;;
  esac
done

if ! command -v tailscale >/dev/null 2>&1; then
  echo "[1/3] Installing Tailscale..."
  curl -fsSL https://tailscale.com/install.sh | sh
else
  echo "[1/3] Tailscale already installed: $(tailscale version | head -n 1)"
fi

echo "[2/3] Bringing Tailscale up with hostname '${HOSTNAME_ARG}'..."
echo "      (If prompted, open the login URL in your browser to authenticate.)"
sudo tailscale up --hostname="${HOSTNAME_ARG}"

echo "[3/3] Tailscale status:"
tailscale status
echo "Tailscale IPv4: $(tailscale ip -4 | head -n 1)"
