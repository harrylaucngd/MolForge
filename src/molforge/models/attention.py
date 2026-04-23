"""Multi-head attention block.

Port of the historical MolForge attention with two small corrections from
the original:

* The attention softmax is now computed once (the old implementation
  called the softmax twice, overwriting the dropped-out copy into the
  returned ``attn_weights``).
* -inf masking uses ``torch.finfo(scores.dtype).min`` so it plays nicely
  with AMP / bf16 training.
"""

from __future__ import annotations

import math

import torch
from torch import nn


class MultiheadAttention(nn.Module):
    def __init__(self, dim_model: int, num_heads: int, dropout_rate: float) -> None:
        super().__init__()
        assert dim_model % num_heads == 0
        self.num_heads = num_heads
        self.dim_model = dim_model
        self.dim_k = dim_model // num_heads

        self.w_q = nn.Linear(dim_model, dim_model)
        self.w_k = nn.Linear(dim_model, dim_model)
        self.w_v = nn.Linear(dim_model, dim_model)
        self.w_o = nn.Linear(dim_model, dim_model)

        self.dropout = nn.Dropout(dropout_rate)
        self.attn_softmax = nn.Softmax(dim=-1)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b = q.shape[0]
        q = self.w_q(q).view(b, -1, self.num_heads, self.dim_k).transpose(1, 2)
        k = self.w_k(k).view(b, -1, self.num_heads, self.dim_k).transpose(1, 2)
        v = self.w_v(v).view(b, -1, self.num_heads, self.dim_k).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.dim_k)
        if mask is not None:
            scores = scores.masked_fill(mask.unsqueeze(1) == 0, torch.finfo(scores.dtype).min)

        attn_weights = self.attn_softmax(scores)
        attn_drop = self.dropout(attn_weights)
        out = torch.matmul(attn_drop, v)
        out = out.transpose(1, 2).contiguous().view(b, -1, self.dim_model)
        return self.w_o(out), attn_weights
