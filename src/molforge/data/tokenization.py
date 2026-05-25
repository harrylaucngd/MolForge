"""SentencePiece helpers for MolForge TSV rows."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import sentencepiece as spm
import torch

from ..config.defaults import eos_id, pad_id, sos_id


def pad_or_truncate(ids: list[int], seq_len: int, pad_value: int = pad_id) -> list[int]:
    """Return ``ids`` padded or truncated to exactly ``seq_len`` items."""
    if len(ids) >= seq_len:
        return ids[:seq_len]
    return ids + [pad_value] * (seq_len - len(ids))


@dataclass(frozen=True)
class SentencePieceBundle:
    """Source/target SentencePiece processors."""

    src: spm.SentencePieceProcessor
    trg: spm.SentencePieceProcessor

    @classmethod
    def load(cls, src_prefix: str | Path, trg_prefix: str | Path) -> SentencePieceBundle:
        src = spm.SentencePieceProcessor()
        trg = spm.SentencePieceProcessor()
        src.Load(f"{src_prefix}.model")
        trg.Load(f"{trg_prefix}.model")
        return cls(src=src, trg=trg)


def encode_tsv_row(
    line: str,
    sp: SentencePieceBundle,
    *,
    src_seq_len: int,
    trg_seq_len: int,
    save_text: bool = False,
):
    """Encode one ``target<TAB>source`` row into MolForge tensors."""
    trg_text, src_text = line.rstrip("\n").split("\t", 1)
    src_ids = sp.src.EncodeAsIds(src_text.strip())
    trg_ids = sp.trg.EncodeAsIds(trg_text.strip())

    src = torch.tensor(pad_or_truncate(src_ids + [eos_id], src_seq_len), dtype=torch.long)
    trg_input = torch.tensor(pad_or_truncate([sos_id] + trg_ids, trg_seq_len), dtype=torch.long)
    trg_output = torch.tensor(pad_or_truncate(trg_ids + [eos_id], trg_seq_len), dtype=torch.long)
    if save_text:
        return src, trg_input, trg_output, trg_text
    return src, trg_input, trg_output
