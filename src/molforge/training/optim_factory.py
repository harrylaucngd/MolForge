"""Optimizer construction."""

from __future__ import annotations

from collections.abc import Iterable

import torch
from torch.distributed.optim import ZeroRedundancyOptimizer

from ..config.defaults import learning_rate_default


def build_optimizer(
    params: Iterable[torch.nn.Parameter],
    *,
    lr: float = learning_rate_default,
    betas: tuple[float, float] = (0.9, 0.98),
    zero: bool = True,
) -> torch.optim.Optimizer:
    """Return an Adam optimizer, optionally ZeRO-wrapped.

    ZeRO is only available under DDP; ``build_optimizer`` silently falls back
    to plain ``Adam`` when ``zero=True`` but DDP is not initialized.
    """
    import torch.distributed as dist

    ddp_active = dist.is_available() and dist.is_initialized()
    if zero and ddp_active:
        return ZeroRedundancyOptimizer(
            params, optimizer_class=torch.optim.Adam, lr=lr, betas=betas
        )
    return torch.optim.Adam(params, lr=lr, betas=betas)
