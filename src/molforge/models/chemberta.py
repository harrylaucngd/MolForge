"""ChemBERTa embedding conditioned MolForge decoder."""

from __future__ import annotations

import torch
from torch import nn

from ..config.defaults import dim_model, dropout_rate
from .positional import LegacyPositionalEncoder, PositionalEncoder
from .transformer import Decoder, Encoder


class ChemBERTaEmbeddingTransformer(nn.Module):
    """Encoder-decoder Transformer conditioned on pooled ChemBERTa vectors.

    ``src_input`` is expected to be a dense tensor of shape ``(B, embedding_dim)``.
    The vector is projected into a short sequence of learned source memory slots,
    then processed by the standard MolForge encoder and decoder.
    """

    def __init__(
        self,
        trg_vocab_size: int,
        trg_seq_len: int,
        *,
        embedding_dim: int = 1536,
        src_memory_len: int = 16,
        legacy_pe: bool = False,
    ) -> None:
        super().__init__()
        self.src_vocab_size = 0
        self.trg_vocab_size = trg_vocab_size
        self.src_seq_len = src_memory_len
        self.trg_seq_len = trg_seq_len
        self.embedding_dim = embedding_dim
        self.src_memory_len = src_memory_len
        self.legacy_pe = legacy_pe

        self.src_projection = nn.Sequential(
            nn.LayerNorm(embedding_dim),
            nn.Linear(embedding_dim, src_memory_len * dim_model),
            nn.GELU(),
            nn.Dropout(dropout_rate),
        )
        self.src_slot_embedding = nn.Parameter(torch.empty(src_memory_len, dim_model))
        nn.init.normal_(self.src_slot_embedding, mean=0.0, std=0.02)

        self.trg_embedding = nn.Embedding(trg_vocab_size, dim_model)
        pe_cls = LegacyPositionalEncoder if legacy_pe else PositionalEncoder
        self.trg_positional_encoder = pe_cls(trg_seq_len, dim_model)

        self.encoder = Encoder()
        self.decoder = Decoder()
        self.output_linear = nn.Linear(dim_model, trg_vocab_size)
        self.softmax = nn.LogSoftmax(dim=-1)

    def encode_source(
        self,
        src_input: torch.Tensor,
        e_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        src = src_input.to(dtype=self.src_projection[1].weight.dtype)
        projected = self.src_projection(src).view(src.shape[0], self.src_memory_len, dim_model)
        projected = projected + self.src_slot_embedding.unsqueeze(0)
        if e_mask is None:
            e_mask = torch.ones(
                src.shape[0],
                1,
                self.src_memory_len,
                dtype=torch.bool,
                device=src_input.device,
            )
        return self.encoder(projected, e_mask), e_mask

    def forward(
        self,
        src_input: torch.Tensor,
        trg_input: torch.Tensor,
        e_mask: torch.Tensor | None = None,
        d_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        e_output, e_mask = self.encode_source(src_input, e_mask)
        trg = self.trg_positional_encoder(self.trg_embedding(trg_input))
        d_output, attn_weight = self.decoder(trg, e_output, e_mask, d_mask)
        output = self.softmax(self.output_linear(d_output))
        return output, attn_weight
