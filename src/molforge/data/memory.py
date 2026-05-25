"""In-memory MolForge TSV dataset."""

from __future__ import annotations

from pathlib import Path

from torch.utils.data import Dataset

from .tokenization import SentencePieceBundle, encode_tsv_row


class InMemoryMolForgeDataset(Dataset):
    """Load a MolForge TSV file into encoded tensors."""

    def __init__(
        self,
        lines: list[str],
        sp: SentencePieceBundle,
        *,
        src_seq_len: int,
        trg_seq_len: int,
        save_text: bool = False,
    ) -> None:
        self.items = [
            encode_tsv_row(
                line,
                sp,
                src_seq_len=src_seq_len,
                trg_seq_len=trg_seq_len,
                save_text=save_text,
            )
            for line in lines
            if "\t" in line
        ]

    @classmethod
    def from_file(
        cls,
        file_path: str | Path,
        sp: SentencePieceBundle,
        *,
        src_seq_len: int,
        trg_seq_len: int,
        save_text: bool = False,
        num_samples: int | None = None,
        start_from: int = 0,
    ) -> InMemoryMolForgeDataset:
        lines: list[str] = []
        with open(file_path, encoding="utf-8") as fh:
            for i, line in enumerate(fh):
                if i < start_from:
                    continue
                if num_samples is not None and len(lines) >= num_samples:
                    break
                lines.append(line)
        return cls(lines, sp, src_seq_len=src_seq_len, trg_seq_len=trg_seq_len, save_text=save_text)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        return self.items[idx]
