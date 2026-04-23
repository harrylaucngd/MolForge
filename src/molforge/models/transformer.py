"""MolForge Transformer encoder-decoder.

Thin port of the original architecture:

* 6 encoder + 6 decoder blocks, 8 heads, 512 model dim, 2048 FFN, dropout 0.1.
* Pre-LN residual blocks (layer-norm applied *before* the sublayer and the
  output of each encoder/decoder stack is layer-normed again).
* NLL loss is computed on top of ``log_softmax`` of the output linear, so the
  module returns *log-probabilities*.

The legacy positional encoder (:class:`LegacyPositionalEncoder`) is used by
default so existing checkpoints remain numerically compatible.  Set
``legacy_pe=False`` when training a fresh model to switch to the canonical
vectorized PE.
"""

from __future__ import annotations

import torch
from torch import nn

from ..config.defaults import dim_ff, dim_model, dropout_rate, num_heads, num_layers, pad_id
from .attention import MultiheadAttention
from .positional import LegacyPositionalEncoder, PositionalEncoder


def _pe_cls(legacy_pe: bool) -> type[nn.Module]:
    return LegacyPositionalEncoder if legacy_pe else PositionalEncoder


class FeedForward(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear_1 = nn.Linear(dim_model, dim_ff)
        self.relu = nn.ReLU()
        self.linear_2 = nn.Linear(dim_ff, dim_model)
        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu(self.linear_1(x))
        x = self.dropout(x)
        return self.linear_2(x)


class LayerNormalization(nn.Module):
    def __init__(self, eps: float = 1e-6) -> None:
        super().__init__()
        self.layer = nn.LayerNorm([dim_model], elementwise_affine=True, eps=eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layer(x)


class EncoderLayer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layer_norm_1 = LayerNormalization()
        self.multihead_attention = MultiheadAttention(dim_model, num_heads, dropout_rate)
        self.drop_out_1 = nn.Dropout(dropout_rate)
        self.layer_norm_2 = LayerNormalization()
        self.feed_forward = FeedForward()
        self.drop_out_2 = nn.Dropout(dropout_rate)

    def forward(self, x: torch.Tensor, e_mask: torch.Tensor) -> torch.Tensor:
        x_1 = self.layer_norm_1(x)
        x = x + self.drop_out_1(self.multihead_attention(x_1, x_1, x_1, mask=e_mask)[0])
        x_2 = self.layer_norm_2(x)
        x = x + self.drop_out_2(self.feed_forward(x_2))
        return x


class DecoderLayer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layer_norm_1 = LayerNormalization()
        self.masked_multihead_attention = MultiheadAttention(dim_model, num_heads, dropout_rate)
        self.drop_out_1 = nn.Dropout(dropout_rate)
        self.layer_norm_2 = LayerNormalization()
        self.multihead_attention = MultiheadAttention(dim_model, num_heads, dropout_rate)
        self.drop_out_2 = nn.Dropout(dropout_rate)
        self.layer_norm_3 = LayerNormalization()
        self.feed_forward = FeedForward()
        self.drop_out_3 = nn.Dropout(dropout_rate)

    def forward(
        self,
        x: torch.Tensor,
        e_output: torch.Tensor,
        e_mask: torch.Tensor,
        d_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x_1 = self.layer_norm_1(x)
        x = x + self.drop_out_1(
            self.masked_multihead_attention(x_1, x_1, x_1, mask=d_mask)[0]
        )
        x_2 = self.layer_norm_2(x)
        attn_output, attn_weight = self.multihead_attention(x_2, e_output, e_output, mask=e_mask)
        x = x + self.drop_out_2(attn_output)
        x_3 = self.layer_norm_3(x)
        x = x + self.drop_out_3(self.feed_forward(x_3))
        return x, attn_weight


class Encoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.ModuleList(EncoderLayer() for _ in range(num_layers))
        self.layer_norm = LayerNormalization()

    def forward(self, x: torch.Tensor, e_mask: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x, e_mask)
        return self.layer_norm(x)


class Decoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.ModuleList(DecoderLayer() for _ in range(num_layers))
        self.layer_norm = LayerNormalization()

    def forward(
        self,
        x: torch.Tensor,
        e_output: torch.Tensor,
        e_mask: torch.Tensor,
        d_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        attn_weight = None
        for layer in self.layers:
            x, attn_weight = layer(x, e_output, e_mask, d_mask)
        return self.layer_norm(x), attn_weight


class Transformer(nn.Module):
    """Encoder-decoder Transformer with a log-softmax output head.

    Parameters
    ----------
    src_vocab_size, trg_vocab_size
        SentencePiece vocabulary sizes (must include the reserved ids).
    src_seq_len, trg_seq_len
        Fixed tensor widths (padded with :data:`molforge.config.pad_id`).
    legacy_pe
        If ``True`` (default) uses the historical non-standard sinusoidal
        PE; pre-refactor checkpoints were trained against it. Set to
        ``False`` for new training runs.
    """

    def __init__(
        self,
        src_vocab_size: int,
        trg_vocab_size: int,
        src_seq_len: int,
        trg_seq_len: int,
        legacy_pe: bool = True,
    ) -> None:
        super().__init__()
        self.src_vocab_size = src_vocab_size
        self.trg_vocab_size = trg_vocab_size
        self.src_seq_len = src_seq_len
        self.trg_seq_len = trg_seq_len
        self.legacy_pe = legacy_pe

        self.src_embedding = nn.Embedding(src_vocab_size, dim_model)
        self.trg_embedding = nn.Embedding(trg_vocab_size, dim_model)

        pe_cls = _pe_cls(legacy_pe)
        self.src_positional_encoder = pe_cls(src_seq_len, dim_model)
        self.trg_positional_encoder = pe_cls(trg_seq_len, dim_model)

        self.encoder = Encoder()
        self.decoder = Decoder()
        self.output_linear = nn.Linear(dim_model, trg_vocab_size)
        self.softmax = nn.LogSoftmax(dim=-1)

    def forward(
        self,
        src_input: torch.Tensor,
        trg_input: torch.Tensor,
        e_mask: torch.Tensor | None = None,
        d_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        src = self.src_positional_encoder(self.src_embedding(src_input))
        trg = self.trg_positional_encoder(self.trg_embedding(trg_input))
        e_output = self.encoder(src, e_mask)
        d_output, attn_weight = self.decoder(trg, e_output, e_mask, d_mask)
        output = self.softmax(self.output_linear(d_output))
        return output, attn_weight


def make_mask(
    src_input: torch.Tensor,
    trg_input: torch.Tensor,
    trg_seq_len: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build encoder and decoder attention masks.

    Returns:
        ``e_mask`` of shape ``(B, 1, L_src)`` and ``d_mask`` of shape
        ``(B, L_trg, L_trg)``. Both are ``bool`` tensors on the device of
        the inputs.
    """
    device = src_input.device
    e_mask = (src_input != pad_id).unsqueeze(1)
    d_mask = (trg_input != pad_id).unsqueeze(1)
    nopeak = torch.tril(
        torch.ones(1, trg_seq_len, trg_seq_len, dtype=torch.bool, device=device)
    )
    d_mask = d_mask & nopeak
    return e_mask, d_mask
