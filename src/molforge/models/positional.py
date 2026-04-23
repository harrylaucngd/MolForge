"""Sinusoidal positional encoding.

Two implementations are provided:

* :class:`PositionalEncoder` -- the default: a vectorized, canonical
  "Attention Is All You Need" sinusoidal PE. Used for new checkpoints.
* :class:`LegacyPositionalEncoder` -- bit-identical to the Python
  double-loop PE in the historical ``transformer.py``. Used when loading
  existing ``.pth`` files, where the PE values were effectively baked into
  training. PE tables are ``requires_grad_(False)`` buffers in both cases,
  so the difference is numerical, not parametric.
"""

from __future__ import annotations

import math

import torch
from torch import nn


class PositionalEncoder(nn.Module):
    """Canonical sinusoidal positional encoding.

    Uses a non-persistent buffer so that checkpoints remain compact.
    """

    def __init__(self, seq_len: int, dim_model: int) -> None:
        super().__init__()
        position = torch.arange(seq_len, dtype=torch.float32).unsqueeze(1)  # (L, 1)
        div_term = torch.exp(
            torch.arange(0, dim_model, 2, dtype=torch.float32) * (-math.log(10000.0) / dim_model)
        )  # (dim_model/2,)
        pe = torch.zeros(seq_len, dim_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, L, dim_model)
        self.register_buffer("positional_encoding", pe, persistent=False)
        self.dim_model = dim_model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x * math.sqrt(self.dim_model)
        return x + self.positional_encoding[:, : x.size(1)]


class LegacyPositionalEncoder(nn.Module):
    """Bit-identical port of the historical MolForge positional encoder.

    Matches ``math.sin(pos / 10000 ** (2 * i / dim_model))`` with the *same*
    exponent used in the even and odd branches. Kept for backward
    compatibility with pre-refactor checkpoints.
    """

    def __init__(self, seq_len: int, dim_model: int) -> None:
        super().__init__()
        pe = torch.zeros(seq_len, dim_model)
        for pos in range(seq_len):
            for i in range(dim_model):
                if i % 2 == 0:
                    pe[pos, i] = math.sin(pos / (10000 ** (2 * i / dim_model)))
                else:
                    pe[pos, i] = math.cos(pos / (10000 ** (2 * i / dim_model)))
        pe = pe.unsqueeze(0)
        self.register_buffer("positional_encoding", pe, persistent=False)
        self.dim_model = dim_model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x * math.sqrt(self.dim_model)
        return x + self.positional_encoding[:, : x.size(1)]
