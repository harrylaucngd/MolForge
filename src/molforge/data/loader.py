"""MolForge DataLoader construction."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from torch.utils.data import DataLoader

from .memory import InMemoryMolForgeDataset
from .streaming import StreamingMolForgeDataset
from .tokenization import SentencePieceBundle


@dataclass
class LoaderSpec:
    file_path: str | Path
    src_sp_prefix: str | Path
    trg_sp_prefix: str | Path
    src_seq_len: int
    trg_seq_len: int
    batch_size: int = 128
    rank: int = 0
    world_size: int = 1
    is_ddp: bool = False
    shuffle: bool = True
    workers: int = 4
    save_text: bool = False
    exclude_inchikeys_path: str | Path | None = None
    streaming: bool | None = None
    seed: int = 0
    num_samples: int | None = None
    start_from: int = 0


def _use_streaming(path: Path, forced: bool | None) -> bool:
    if forced is not None:
        return forced
    return path.stat().st_size > 128 * 1024 * 1024


def build_loader(spec: LoaderSpec) -> DataLoader:
    path = Path(spec.file_path)
    if _use_streaming(path, spec.streaming):
        ds = StreamingMolForgeDataset(
            path,
            (spec.src_sp_prefix, spec.trg_sp_prefix),
            src_seq_len=spec.src_seq_len,
            trg_seq_len=spec.trg_seq_len,
            rank=spec.rank,
            world_size=spec.world_size,
            shuffle=spec.shuffle,
            seed=spec.seed,
            save_text=spec.save_text,
            num_samples=spec.num_samples,
            start_from=spec.start_from,
        )
        per_rank_batch = max(1, spec.batch_size // max(1, spec.world_size))
        return DataLoader(ds, batch_size=per_rank_batch, num_workers=spec.workers, pin_memory=True)

    sp = SentencePieceBundle.load(spec.src_sp_prefix, spec.trg_sp_prefix)
    ds = InMemoryMolForgeDataset.from_file(
        path,
        sp,
        src_seq_len=spec.src_seq_len,
        trg_seq_len=spec.trg_seq_len,
        save_text=spec.save_text,
        num_samples=spec.num_samples,
        start_from=spec.start_from,
    )
    per_rank_batch = max(1, spec.batch_size // max(1, spec.world_size))
    return DataLoader(
        ds,
        batch_size=per_rank_batch,
        shuffle=spec.shuffle,
        num_workers=spec.workers,
        pin_memory=True,
    )
