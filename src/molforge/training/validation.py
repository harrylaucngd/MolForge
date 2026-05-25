"""Validation loss computation."""

from __future__ import annotations

import datetime
from collections.abc import Iterable

import numpy as np
import torch
from torch import nn

from ..models.transformer import make_mask
from .distributed import all_reduce_mean


@torch.no_grad()
def run_validation(
    model: nn.Module,
    loader: Iterable,
    criterion: nn.Module,
    device,
    trg_seq_len: int,
    trg_vocab_size: int,
    max_batches: int | None = None,
    reduce_across_ranks: bool = True,
    src_kind: str = "tokens",
    src_memory_len: int | None = None,
) -> tuple[float, float]:
    """Compute the mean NLL loss over ``loader``.

    Returns
    -------
    ``(mean_loss, elapsed_seconds)``
    """
    start = datetime.datetime.now()
    model.eval()
    losses: list[float] = []
    for i, batch in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        src_input, trg_input, trg_output = batch[:3]
        src_input = src_input.to(device, non_blocking=True)
        trg_input = trg_input.to(device, non_blocking=True)
        trg_output = trg_output.to(device, non_blocking=True)
        if src_kind == "embedding":
            memory_len = src_memory_len or getattr(model, "src_memory_len", 1)
            e_mask = torch.ones(src_input.shape[0], 1, memory_len, dtype=torch.bool, device=device)
            _, d_mask = make_mask(torch.ones(src_input.shape[0], 1, dtype=torch.long, device=device), trg_input, trg_seq_len)
        else:
            e_mask, d_mask = make_mask(src_input, trg_input, trg_seq_len)
        logits, _ = model(src_input, trg_input, e_mask, d_mask)
        loss = criterion(logits.view(-1, trg_vocab_size), trg_output.view(-1))
        losses.append(float(loss.item()))
    mean = float(np.mean(losses)) if losses else float("nan")
    if reduce_across_ranks:
        mean = all_reduce_mean(mean)
    elapsed = (datetime.datetime.now() - start).total_seconds()
    return mean, elapsed
