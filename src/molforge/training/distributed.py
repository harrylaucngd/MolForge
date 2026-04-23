"""DDP helpers: initialization, teardown, rank queries.

Historically MolForge launched workers via ``mp.spawn`` with a ``gloo``
backend (which was a bug since it defeats NCCL throughput). The recommended
path going forward is ``torchrun``::

    torchrun --nproc_per_node 4 -m molforge.cli.main train ...

The Trainer auto-detects the ``RANK`` / ``LOCAL_RANK`` / ``WORLD_SIZE`` env
vars that ``torchrun`` sets. A legacy ``spawn``-based entry point is also
provided for backward compatibility.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import torch
import torch.distributed as dist


@dataclass
class DistEnv:
    rank: int = 0
    local_rank: int = 0
    world_size: int = 1
    is_ddp: bool = False

    @property
    def is_main(self) -> bool:
        return self.rank == 0


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def discover_env() -> DistEnv:
    """Read DDP env vars set by ``torchrun``/``mp.spawn``."""
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        return DistEnv(
            rank=_env_int("RANK", 0),
            local_rank=_env_int("LOCAL_RANK", 0),
            world_size=_env_int("WORLD_SIZE", 1),
            is_ddp=True,
        )
    return DistEnv()


def init_dist(env: DistEnv, backend: str = "nccl") -> DistEnv:
    """Initialize the process group (no-op if already done or single GPU)."""
    if not env.is_ddp:
        return env
    if dist.is_available() and not dist.is_initialized():
        # torchrun sets MASTER_ADDR/PORT; fill defaults for mp.spawn fallbacks.
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", "29500")
        dist.init_process_group(
            backend=backend, init_method="env://", world_size=env.world_size, rank=env.rank
        )
    if torch.cuda.is_available():
        torch.cuda.set_device(env.local_rank)
    return env


def cleanup_dist() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def is_main(env: DistEnv | None = None) -> bool:
    return (env.is_main if env is not None else discover_env().is_main)


def barrier() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.barrier()


def all_reduce_mean(value: float) -> float:
    """All-reduce a Python float by mean; no-op outside DDP."""
    if not (dist.is_available() and dist.is_initialized()):
        return value
    t = torch.tensor([value], dtype=torch.float32, device="cuda" if torch.cuda.is_available() else "cpu")
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return float(t.item() / dist.get_world_size())
