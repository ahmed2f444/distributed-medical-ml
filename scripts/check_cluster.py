"""Phase 01 cluster verification script: tests Gloo TCP/IP Ring All-Reduce across Oracle VMs."""

from __future__ import annotations

import os
import socket
import time
import torch
import torch.distributed as dist

from src.distributed import cleanup_distributed, configure_cpu_threads, setup_distributed


def main() -> None:
    threads = configure_cpu_threads()
    ctx = setup_distributed(backend="gloo")
    hostname = socket.gethostname()

    if not ctx.distributed:
        print(
            f"[{hostname}] Not launched with torchrun multi-node env; "
            f"running local single-process check (OMP_NUM_THREADS={threads})."
        )
        return

    probe = torch.tensor([float(ctx.rank + 1)], dtype=torch.float32)
    t0 = time.perf_counter()
    dist.all_reduce(probe, op=dist.ReduceOp.SUM)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    expected_sum = ctx.world_size * (ctx.world_size + 1) / 2.0
    assert abs(probe.item() - expected_sum) < 1e-5, (
        f"Expected {expected_sum}, got {probe.item()}"
    )
    print(
        f"[Rank {ctx.rank}/{ctx.world_size} | {hostname}] "
        f"Gloo Ring All-Reduce OK! sum={probe.item():.1f}, "
        f"ifname={os.environ.get('GLOO_SOCKET_IFNAME', 'auto')}, "
        f"threads={threads}, rtt={elapsed_ms:.2f} ms"
    )
    cleanup_distributed(ctx)


if __name__ == "__main__":
    main()
