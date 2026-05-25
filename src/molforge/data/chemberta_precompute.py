"""Precompute pooled ChemBERTa embeddings from MolForge TSV files."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .chemberta import reconstruct_smiles_from_target


def pool_cls_mean(
    last_hidden_state: torch.Tensor,
    attention_mask: torch.Tensor,
    *,
    cls_index: int = 0,
) -> torch.Tensor:
    """Concatenate CLS and non-padding mean pooled hidden states."""
    mask = attention_mask.to(last_hidden_state.dtype).unsqueeze(-1)
    summed = (last_hidden_state * mask).sum(dim=1)
    denom = mask.sum(dim=1).clamp_min(1.0)
    mean = summed / denom
    cls = last_hidden_state[:, cls_index, :]
    return torch.cat([cls, mean], dim=-1)


def pool_hidden_states(
    last_hidden_state: torch.Tensor,
    attention_mask: torch.Tensor,
    pooling: str,
) -> torch.Tensor:
    if pooling == "cls_mean":
        return pool_cls_mean(last_hidden_state, attention_mask)
    if pooling == "mean":
        mask = attention_mask.to(last_hidden_state.dtype).unsqueeze(-1)
        return (last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
    if pooling == "cls":
        return last_hidden_state[:, 0, :]
    raise ValueError(f"unsupported pooling: {pooling}")


def read_partitioned_rows(path: str | Path, *, rank: int, world_size: int):
    """Yield ``(line_id, target_text, raw_smiles)`` for this rank."""
    with open(path, encoding="utf-8") as fh:
        for line_id, line in enumerate(fh):
            if line_id % world_size != rank or "\t" not in line:
                continue
            target_text, _src = line.rstrip("\n").split("\t", 1)
            yield line_id, target_text, reconstruct_smiles_from_target(target_text)


def write_shard(
    out_dir: Path,
    *,
    rank: int,
    shard_index: int,
    embeddings: np.ndarray,
    targets: list[str],
    line_ids: list[int],
    metadata: dict[str, Any],
) -> dict[str, Any]:
    shard_name = f"shard_rank{rank:05d}_{shard_index:06d}"
    emb_rel = f"{shard_name}.embeddings.npy"
    target_rel = f"{shard_name}.targets.txt"
    line_rel = f"{shard_name}.line_ids.npy"
    meta_rel = f"{shard_name}.metadata.json"
    np.save(out_dir / emb_rel, embeddings)
    np.save(out_dir / line_rel, np.asarray(line_ids, dtype=np.int64))
    (out_dir / target_rel).write_text("\n".join(targets) + "\n", encoding="utf-8")
    shard_meta = {
        **metadata,
        "rank": rank,
        "shard_index": shard_index,
        "num_samples": len(targets),
        "embeddings": emb_rel,
        "targets": target_rel,
        "line_ids": line_rel,
        "metadata": meta_rel,
    }
    (out_dir / meta_rel).write_text(json.dumps(shard_meta, indent=2, sort_keys=True), encoding="utf-8")
    return shard_meta


def collect_shard_metadata(out_dir: Path) -> list[dict[str, Any]]:
    shards = []
    for path in sorted(out_dir.glob("shard_rank*.metadata.json")):
        with open(path, encoding="utf-8") as fh:
            shards.append(json.load(fh))
    return sorted(shards, key=lambda s: (int(s["rank"]), int(s["shard_index"])))
