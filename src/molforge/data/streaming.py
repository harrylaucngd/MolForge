"""Streaming MolForge TSV dataset with rank-aware partitioning."""

from __future__ import annotations

import math
import random
from pathlib import Path

from torch.utils.data import IterableDataset, get_worker_info

from .tokenization import SentencePieceBundle, encode_tsv_row


class StreamingMolForgeDataset(IterableDataset):
    """Stream a TSV file, splitting lines by DDP rank and DataLoader worker."""

    def __init__(
        self,
        file_path: str | Path,
        sp_prefixes: tuple[str | Path, str | Path],
        *,
        src_seq_len: int,
        trg_seq_len: int,
        rank: int = 0,
        world_size: int = 1,
        shuffle: bool = False,
        seed: int = 0,
        save_text: bool = False,
        num_samples: int | None = None,
        start_from: int = 0,
    ) -> None:
        self.file_path = Path(file_path)
        self.sp_prefixes = sp_prefixes
        self.src_seq_len = src_seq_len
        self.trg_seq_len = trg_seq_len
        self.rank = rank
        self.world_size = world_size
        self.shuffle = shuffle
        self.seed = seed
        self.save_text = save_text
        self.num_samples = num_samples
        self.start_from = start_from

    @staticmethod
    def _yield_buffered(buffer: list, rng: random.Random):
        while buffer:
            idx = rng.randrange(len(buffer))
            yield buffer.pop(idx)

    def _line_count(self) -> int:
        with open(self.file_path, encoding="utf-8") as fh:
            return sum(1 for _ in fh)

    def __len__(self) -> int:
        total = max(0, self._line_count() - self.start_from)
        if self.num_samples is not None:
            total = min(total, self.num_samples)
        return math.ceil(total / max(1, self.world_size))

    def __iter__(self):
        sp = SentencePieceBundle.load(*self.sp_prefixes)
        worker = get_worker_info()
        worker_id = worker.id if worker else 0
        num_workers = worker.num_workers if worker else 1
        stride = max(1, self.world_size * num_workers)
        offset = self.rank * num_workers + worker_id

        rng = random.Random(self.seed + offset)
        buffer = []
        buffer_size = 8192 if self.shuffle else 0
        with open(self.file_path, encoding="utf-8") as fh:
            for i, line in enumerate(fh):
                if i < self.start_from:
                    continue
                local_i = i - self.start_from
                if self.num_samples is not None and local_i >= self.num_samples:
                    break
                if local_i % stride != offset or "\t" not in line:
                    continue
                item = encode_tsv_row(
                    line,
                    sp,
                    src_seq_len=self.src_seq_len,
                    trg_seq_len=self.trg_seq_len,
                    save_text=self.save_text,
                )
                if not self.shuffle:
                    yield item
                    continue
                buffer.append(item)
                if len(buffer) >= buffer_size:
                    idx = rng.randrange(len(buffer))
                    yield buffer.pop(idx)
        if self.shuffle:
            yield from self._yield_buffered(buffer, rng)
