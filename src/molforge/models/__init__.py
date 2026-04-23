"""Transformer model factory and checkpoint compatibility helpers."""

from __future__ import annotations

from .transformer import Transformer, make_mask
from .builder import build_model, load_state_dict_compat, load_vocab_sizes

__all__ = [
    "Transformer",
    "build_model",
    "load_state_dict_compat",
    "load_vocab_sizes",
    "make_mask",
]
