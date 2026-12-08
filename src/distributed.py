"""Distributed process group initialization and CPU thread pinning for PyTorch DDP (Gloo)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import timedelta
import torch
import torch.distributed as dist


@dataclass(frozen=True)
class DistributedContext:
    """Resolved distributed runtime parameters for the current VM worker."""

    distributed: bool
    rank: int
    local_rank: int
    world_size: int
    backend: str


def configure_cpu_threads(omp_num_threads: int | None = None) -> int:
    """Pin PyTorch intra-op CPU threads to match VirtualBox vCPU allocations."""
    env_threads = os.environ.get("OMP_NUM_THREADS")
    if env_threads is not None and env_threads.isdigit():
        threads = max(1, int(env_threads))
    elif omp_num_threads is not None and omp_num_threads > 0:
        threads = omp_num_threads
        os.environ["OMP_NUM_THREADS"] = str(threads)
    else:
        threads = max(1, min(4, os.cpu_count() or 2))
        os.environ["OMP_NUM_THREADS"] = str(threads)

    os.environ.setdefault("MKL_NUM_THREADS", str(threads))
    torch.set_num_threads(threads)
    return threads


def setup_distributed(
    backend: str = "gloo",
    master_ip: str = "192.168.56.101",
    port: str = "29500",
    socket_ifname: str | None = None,
    force_single_node: bool = False,
) -> DistributedContext:
    """Initialize the PyTorch DDP process group over TCP/IP using Gloo.

    Supports both `torchrun` (`RANK` / `WORLD_SIZE` / `MASTER_ADDR` injected in env)
    and single-node CPU baseline execution when `torchrun` env vars are absent.
    """
    if force_single_node or ("RANK" not in os.environ and "WORLD_SIZE" not in os.environ):
        return DistributedContext(
            distributed=False,
            rank=0,
            local_rank=0,
            world_size=1,
            backend="none",
        )

    if socket_ifname and "GLOO_SOCKET_IFNAME" not in os.environ:
        os.environ["GLOO_SOCKET_IFNAME"] = socket_ifname

    os.environ.setdefault("MASTER_ADDR", master_ip)
    os.environ.setdefault("MASTER_PORT", str(port))

    rank = int(os.environ["RANK"])
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    world_size = int(os.environ["WORLD_SIZE"])

    if world_size == 1 and os.environ.get("ALLOW_SINGLE_RANK_DDP", "0") != "1":
        return DistributedContext(
            distributed=False,
            rank=0,
            local_rank=0,
            world_size=1,
            backend="none",
        )

    timeout_sec = int(os.environ.get("DDP_WAIT_TIMEOUT_SEC", "1800"))
    dist.init_process_group(
        backend=backend,
        init_method="env://",
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=timeout_sec),
    )
    return DistributedContext(
        distributed=True,
        rank=rank,
        local_rank=local_rank,
        world_size=world_size,
        backend=backend,
    )


def cleanup_distributed(ctx: DistributedContext) -> None:
    """Destroy the distributed process group if initialized."""
    if ctx.distributed and dist.is_initialized():
        dist.destroy_process_group()


def reduce_sum(value: float, ctx: DistributedContext) -> float:
    """Sum a scalar metric across all participating VM ranks via Gloo All-Reduce."""
    if not ctx.distributed or not dist.is_initialized():
        return value
    tensor = torch.tensor(value, dtype=torch.float64)
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return float(tensor.item())


def reduce_mean(value: float, ctx: DistributedContext) -> float:
    """Average a scalar metric across all participating VM ranks via Gloo All-Reduce."""
    if not ctx.distributed or not dist.is_initialized():
        return value
    return reduce_sum(value, ctx) / ctx.world_size
