"""Precompute pooled ChemBERTa embeddings for MolForge TSV data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ..data.chemberta_precompute import (
    collect_shard_metadata,
    pool_hidden_states,
    read_partitioned_rows,
    write_shard,
)
from ..training.distributed import barrier, cleanup_dist, discover_env, init_dist


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(add_help=True)
    p.add_argument("--input", required=True, type=str)
    p.add_argument("--output_dir", required=True, type=str)
    p.add_argument("--hf_model", type=str, default="DeepChem/ChemBERTa-100M-MLM")
    p.add_argument("--pooling", choices=["cls_mean", "mean", "cls"], default="cls_mean")
    p.add_argument("--dtype", choices=["float16", "float32"], default="float16")
    p.add_argument("--batch_size", type=int, default=1024)
    p.add_argument("--shard_size", type=int, default=100_000)
    p.add_argument("--max_length", type=int, default=512)
    return p


def _flush(
    out_dir: Path,
    *,
    rank: int,
    shard_index: int,
    embeddings: list[np.ndarray],
    targets: list[str],
    line_ids: list[int],
    metadata: dict,
) -> int:
    if not targets:
        return shard_index
    arr = np.concatenate(embeddings, axis=0)
    write_shard(
        out_dir,
        rank=rank,
        shard_index=shard_index,
        embeddings=arr,
        targets=targets,
        line_ids=line_ids,
        metadata=metadata,
    )
    return shard_index + 1


def _safe_roberta_max_length(model, requested: int) -> int:
    """RoBERTa position ids start after ``padding_idx``; keep ids in range."""
    max_positions = int(getattr(model.config, "max_position_embeddings", requested))
    pad_id = int(getattr(model.config, "pad_token_id", 1) or 0)
    if max_positions <= 0:
        return requested
    return min(requested, max(1, max_positions - pad_id - 1))


def _check_batch_indices(encoded: dict[str, torch.Tensor], model) -> None:
    input_embeddings = model.get_input_embeddings()
    vocab_size = int(input_embeddings.num_embeddings)
    max_token_id = int(encoded["input_ids"].max().item())
    if max_token_id >= vocab_size:
        raise ValueError(
            f"tokenizer produced token id {max_token_id}, but model vocab size is {vocab_size}; "
            "check that tokenizer and model come from the same --hf_model"
        )


def main(args: argparse.Namespace) -> int:
    env = init_dist(discover_env(), backend="nccl")
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        from transformers import AutoModel, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "ChemBERTa precompute requires the chemberta extra: pip install -e '.[chemberta]'"
        ) from exc

    device = torch.device(f"cuda:{env.local_rank}") if torch.cuda.is_available() else torch.device("cpu")
    tokenizer = AutoTokenizer.from_pretrained(args.hf_model)
    model = AutoModel.from_pretrained(args.hf_model).to(device).eval()
    effective_max_length = _safe_roberta_max_length(model, args.max_length)
    if env.is_main and effective_max_length != args.max_length:
        print(
            f"[chemberta] clamping max_length from {args.max_length} to {effective_max_length} "
            f"for max_position_embeddings={model.config.max_position_embeddings} "
            f"pad_token_id={model.config.pad_token_id}"
        )

    out_dtype = np.float16 if args.dtype == "float16" else np.float32
    batch_smiles: list[str] = []
    batch_targets: list[str] = []
    batch_line_ids: list[int] = []
    shard_embeddings: list[np.ndarray] = []
    shard_targets: list[str] = []
    shard_line_ids: list[int] = []
    shard_index = 0
    total = 0
    possible_truncated = 0
    embedding_dim = None

    base_metadata = {
        "input": str(Path(args.input).expanduser().resolve()),
        "hf_model": args.hf_model,
        "pooling": args.pooling,
        "dtype": args.dtype,
        "requested_max_length": args.max_length,
        "max_length": effective_max_length,
    }

    def process_batch() -> None:
        nonlocal possible_truncated, embedding_dim
        if not batch_smiles:
            return
        encoded = tokenizer(
            batch_smiles,
            padding=True,
            truncation=True,
            max_length=effective_max_length,
            return_tensors="pt",
        )
        encoded = {k: v.to(device) for k, v in encoded.items()}
        _check_batch_indices(encoded, model)
        with torch.no_grad():
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                outputs = model(**encoded)
            pooled = pool_hidden_states(outputs.last_hidden_state.float(), encoded["attention_mask"], args.pooling)
        if embedding_dim is None:
            embedding_dim = int(pooled.shape[-1])
        lengths = encoded["attention_mask"].sum(dim=1)
        possible_truncated += int((lengths >= effective_max_length).sum().item())
        shard_embeddings.append(pooled.cpu().numpy().astype(out_dtype, copy=False))
        shard_targets.extend(batch_targets)
        shard_line_ids.extend(batch_line_ids)
        batch_smiles.clear()
        batch_targets.clear()
        batch_line_ids.clear()

    for line_id, target_text, smiles in read_partitioned_rows(
        args.input,
        rank=env.rank,
        world_size=env.world_size,
    ):
        batch_smiles.append(smiles)
        batch_targets.append(target_text)
        batch_line_ids.append(line_id)
        total += 1
        if len(batch_smiles) >= args.batch_size:
            process_batch()
        if len(shard_targets) >= args.shard_size:
            shard_index = _flush(
                out_dir,
                rank=env.rank,
                shard_index=shard_index,
                embeddings=shard_embeddings,
                targets=shard_targets,
                line_ids=shard_line_ids,
                metadata={**base_metadata, "embedding_dim": embedding_dim},
            )
            shard_embeddings.clear()
            shard_targets.clear()
            shard_line_ids.clear()

    process_batch()
    _flush(
        out_dir,
        rank=env.rank,
        shard_index=shard_index,
        embeddings=shard_embeddings,
        targets=shard_targets,
        line_ids=shard_line_ids,
        metadata={**base_metadata, "embedding_dim": embedding_dim},
    )
    rank_summary = {
        "rank": env.rank,
        "world_size": env.world_size,
        "num_samples": total,
        "possible_truncated_count": possible_truncated,
    }
    (out_dir / f"rank{env.rank:05d}.summary.json").write_text(
        json.dumps(rank_summary, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    barrier()

    if env.is_main:
        shards = collect_shard_metadata(out_dir)
        summaries = []
        for p in sorted(out_dir.glob("rank*.summary.json")):
            with open(p, encoding="utf-8") as fh:
                summaries.append(json.load(fh))
        manifest = {
            "format": "molforge_chemberta_embeddings_v1",
            **base_metadata,
            "embedding_dim": int(embedding_dim or (shards[0]["embedding_dim"] if shards else 0)),
            "num_samples": int(sum(s["num_samples"] for s in shards)),
            "possible_truncated_count": int(sum(s["possible_truncated_count"] for s in summaries)),
            "shards": shards,
            "rank_summaries": summaries,
        }
        (out_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        print(f"[chemberta] wrote {manifest['num_samples']} embeddings to {out_dir}")
    barrier()
    cleanup_dist()
    return 0


def entrypoint() -> int:
    return main(build_parser().parse_args())


if __name__ == "__main__":
    raise SystemExit(entrypoint())
