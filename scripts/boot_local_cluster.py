"""Boot and sync local VirtualBox nodes (Node 0 and Node 1) before launching the dashboard."""

from __future__ import annotations

import sys

from src.cluster_inference import (
    DEFAULT_NODES,
    start_cluster_vms,
    sync_cluster_inference_assets,
)


def main() -> int:
    try:
        for line in start_cluster_vms(
            DEFAULT_NODES,
            headless=True,
            ssh_timeout_sec=65,
            boot_retries=2,
        ):
            print(f"[Boot] {line}", flush=True)
        for line in sync_cluster_inference_assets(DEFAULT_NODES):
            print(f"[Sync] {line}", flush=True)
        return 0
    except Exception as exc:
        print(
            f"[WARN] Local cluster pre-boot did not finish cleanly: {exc}\n"
            "Opening dashboard anyway so you can inspect node status or switch to Multi-Device.",
            file=sys.stderr,
            flush=True,
        )
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
