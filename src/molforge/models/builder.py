"""Model factory + checkpoint compatibility helpers."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import torch

from .chemberta import ChemBERTaEmbeddingTransformer
from .transformer import Transformer


def load_vocab_sizes(src_sp_prefix: str | Path, trg_sp_prefix: str | Path) -> tuple[int, int]:
    """Read SentencePiece ``.vocab`` files and return ``(src_size, trg_size)``.

    The vocab files are newline-separated ``token<TAB>logprob`` rows; we count
    lines.  This mirrors the historical ``build_model`` behavior.
    """
    return _count_vocab(src_sp_prefix), _count_vocab(trg_sp_prefix)


def _count_vocab(prefix: str | Path) -> int:
    with open(f"{prefix}.vocab", encoding="utf-8") as f:
        return sum(1 for _ in f)


def build_model(
    src_sp_prefix: str | Path,
    trg_sp_prefix: str | Path,
    src_seq_len: int,
    trg_seq_len: int,
    *,
    legacy_pe: bool = True,
    verbose: bool = False,
) -> Transformer:
    src_size, trg_size = load_vocab_sizes(src_sp_prefix, trg_sp_prefix)
    if verbose:
        print(f"The size of src vocab is {src_size} and that of trg vocab is {trg_size}.")
    return Transformer(
        src_vocab_size=src_size,
        trg_vocab_size=trg_size,
        src_seq_len=src_seq_len,
        trg_seq_len=trg_seq_len,
        legacy_pe=legacy_pe,
    )


def build_chemberta_embedding_model(
    trg_sp_prefix: str | Path,
    trg_seq_len: int,
    *,
    embedding_dim: int = 1536,
    src_memory_len: int = 16,
    legacy_pe: bool = False,
    verbose: bool = False,
) -> ChemBERTaEmbeddingTransformer:
    """Build the ChemBERTa-embedding conditioned MolForge model."""
    trg_size = _count_vocab(trg_sp_prefix)
    if verbose:
        print(f"The ChemBERTa embedding dim is {embedding_dim}; target vocab size is {trg_size}.")
    return ChemBERTaEmbeddingTransformer(
        trg_vocab_size=trg_size,
        trg_seq_len=trg_seq_len,
        embedding_dim=embedding_dim,
        src_memory_len=src_memory_len,
        legacy_pe=legacy_pe,
    )


def _strip_module_prefix(sd: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {k.replace("module.", "", 1) if k.startswith("module.") else k: v for k, v in sd.items()}


def load_state_dict_compat(
    model: torch.nn.Module,
    state_dict: Mapping[str, torch.Tensor],
    *,
    strict: bool = True,
) -> tuple[list[str], list[str]]:
    """Load ``state_dict`` into ``model``, stripping DDP's ``module.`` prefix.

    Returns the ``(missing_keys, unexpected_keys)`` pair from
    ``load_state_dict``.  With ``strict=True`` and unexpected/missing keys,
    ``torch.nn.Module.load_state_dict`` raises; with ``strict=False`` it
    returns them.  This helper mirrors the historical MolForge behavior of
    quietly dropping the DDP prefix.
    """
    cleaned = _strip_module_prefix(state_dict)
    result = model.load_state_dict(cleaned, strict=strict)
    return list(getattr(result, "missing_keys", [])), list(getattr(result, "unexpected_keys", []))
