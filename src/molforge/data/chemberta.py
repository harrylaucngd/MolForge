"""ChemBERTa embedding manifests and datasets."""

from __future__ import annotations

import json
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, DistributedSampler

from ..config.defaults import eos_id, sos_id
from .tokenization import pad_or_truncate


def reconstruct_smiles_from_target(target_text: str) -> str:
    """Convert MolForge space-tokenized SMILES back to raw SMILES."""
    return target_text.replace(" ", "")


def _encode_target(trg_sp, target_text: str, trg_seq_len: int) -> tuple[torch.Tensor, torch.Tensor]:
    ids = trg_sp.EncodeAsIds(target_text.strip())
    trg_input = torch.tensor(pad_or_truncate([sos_id] + ids, trg_seq_len), dtype=torch.long)
    trg_output = torch.tensor(pad_or_truncate(ids + [eos_id], trg_seq_len), dtype=torch.long)
    return trg_input, trg_output


@dataclass(frozen=True)
class EmbeddingShard:
    embeddings: Path
    targets: Path
    line_ids: Path
    num_samples: int


def load_manifest(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as fh:
        manifest = json.load(fh)
    manifest["_manifest_path"] = str(Path(path).resolve())
    return manifest


def _resolve_manifest_path(manifest: dict[str, Any], value: str) -> Path:
    p = Path(value)
    if p.is_absolute():
        return p
    return Path(manifest["_manifest_path"]).parent / p


def shards_from_manifest(manifest_path: str | Path) -> tuple[dict[str, Any], list[EmbeddingShard]]:
    manifest = load_manifest(manifest_path)
    shards = [
        EmbeddingShard(
            embeddings=_resolve_manifest_path(manifest, s["embeddings"]),
            targets=_resolve_manifest_path(manifest, s["targets"]),
            line_ids=_resolve_manifest_path(manifest, s["line_ids"]),
            num_samples=int(s["num_samples"]),
        )
        for s in manifest["shards"]
    ]
    return manifest, shards


class ChemBERTaEmbeddingDataset(Dataset):
    """Map-style dataset backed by sharded ``.npy`` embeddings."""

    def __init__(
        self,
        manifest_path: str | Path,
        trg_sp_prefix: str | Path,
        *,
        trg_seq_len: int,
        save_text: bool = False,
    ) -> None:
        import sentencepiece as spm

        self.manifest, self.shards = shards_from_manifest(manifest_path)
        self.trg_seq_len = trg_seq_len
        self.save_text = save_text
        self.trg_sp = spm.SentencePieceProcessor()
        self.trg_sp.Load(f"{trg_sp_prefix}.model")
        self.embeddings = [np.load(s.embeddings, mmap_mode="r") for s in self.shards]
        self._target_cache: OrderedDict[int, list[str]] = OrderedDict()
        self._target_cache_size = 8
        self.cumulative: list[int] = []
        total = 0
        for shard in self.shards:
            total += shard.num_samples
            self.cumulative.append(total)

    def __len__(self) -> int:
        return self.cumulative[-1] if self.cumulative else 0

    def _locate(self, idx: int) -> tuple[int, int]:
        import bisect

        shard_idx = bisect.bisect_right(self.cumulative, idx)
        prev = 0 if shard_idx == 0 else self.cumulative[shard_idx - 1]
        return shard_idx, idx - prev

    def _targets_for_shard(self, shard_idx: int) -> list[str]:
        if shard_idx in self._target_cache:
            targets = self._target_cache.pop(shard_idx)
            self._target_cache[shard_idx] = targets
            return targets
        targets = self.shards[shard_idx].targets.read_text(encoding="utf-8").splitlines()
        self._target_cache[shard_idx] = targets
        while len(self._target_cache) > self._target_cache_size:
            self._target_cache.popitem(last=False)
        return targets

    def __getitem__(self, idx: int):
        shard_idx, local_idx = self._locate(idx)
        emb = torch.from_numpy(np.array(self.embeddings[shard_idx][local_idx], copy=True)).float()
        target_text = self._targets_for_shard(shard_idx)[local_idx]
        trg_input, trg_output = _encode_target(self.trg_sp, target_text, self.trg_seq_len)
        if self.save_text:
            return emb, trg_input, trg_output, target_text
        return emb, trg_input, trg_output


def build_embedding_loader(
    manifest_path: str | Path,
    trg_sp_prefix: str | Path,
    *,
    trg_seq_len: int,
    batch_size: int,
    rank: int = 0,
    world_size: int = 1,
    is_ddp: bool = False,
    shuffle: bool = True,
    workers: int = 4,
    seed: int = 0,
    save_text: bool = False,
) -> DataLoader:
    dataset = ChemBERTaEmbeddingDataset(
        manifest_path,
        trg_sp_prefix,
        trg_seq_len=trg_seq_len,
        save_text=save_text,
    )
    sampler = None
    if is_ddp:
        sampler = DistributedSampler(
            dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=shuffle,
            seed=seed,
            drop_last=False,
        )
        shuffle = False
    per_rank_batch = max(1, batch_size // max(1, world_size))
    return DataLoader(
        dataset,
        batch_size=per_rank_batch,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=workers,
        pin_memory=True,
    )
