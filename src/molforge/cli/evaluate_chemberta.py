"""Evaluate ChemBERTa-embedding MolForge checkpoints."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from ..config.defaults import trg_seq_len
from ..data.chemberta import build_embedding_loader, load_manifest
from ..inference import ChemBERTaEmbeddingEvaluator
from ..models import build_chemberta_embedding_model, load_state_dict_compat
from ..utils.paths import default_ckpt_dir, default_sp_dir


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(add_help=True)
    p.add_argument("--model_type", required=True, choices=["smiles", "selfies"])
    p.add_argument("--embedding_manifest", required=True, type=str)
    p.add_argument("--checkpoint", required=True, type=str)
    p.add_argument("--ckpt_dir", type=str, default=None)
    p.add_argument("--trg_sp_prefix", type=str, default=None)
    p.add_argument("--sp_dir", type=str, default=None)
    p.add_argument("--decode", choices=["greedy", "beam"], default="beam")
    p.add_argument("--beam_size", type=int, default=10)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--num_samples", type=int, default=None)
    p.add_argument("--pred_file", type=str, default=None)
    p.add_argument("--embedding_dim", type=int, default=None)
    p.add_argument("--src_memory_len", type=int, default=16)
    p.add_argument("--legacy_pe", action=argparse.BooleanOptionalAction, default=False)
    return p


def _target_prefix(args: argparse.Namespace) -> Path:
    if args.trg_sp_prefix:
        return Path(args.trg_sp_prefix).expanduser().resolve()
    sp_dir = Path(args.sp_dir).expanduser().resolve() if args.sp_dir else default_sp_dir()
    return sp_dir / f"{args.model_type}_vocab_sp_morgan4096"


def main(args: argparse.Namespace) -> int:
    ckpt_dir = Path(args.ckpt_dir).expanduser().resolve() if args.ckpt_dir else default_ckpt_dir()
    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.is_absolute():
        ckpt_path = ckpt_dir / ckpt_path
    if not ckpt_path.exists():
        raise FileNotFoundError(f"checkpoint {ckpt_path} not found")

    trg_sp_prefix = _target_prefix(args)
    manifest = load_manifest(args.embedding_manifest)
    embedding_dim = args.embedding_dim or int(manifest["embedding_dim"])
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    model = build_chemberta_embedding_model(
        trg_sp_prefix=trg_sp_prefix,
        trg_seq_len=trg_seq_len,
        embedding_dim=embedding_dim,
        src_memory_len=args.src_memory_len,
        legacy_pe=bool(args.legacy_pe),
    )
    raw = torch.load(ckpt_path, map_location=device, weights_only=False)
    sd = raw.get("model_state_dict", raw)
    load_state_dict_compat(model, sd, strict=True)
    model.to(device).eval()

    loader = build_embedding_loader(
        args.embedding_manifest,
        trg_sp_prefix,
        trg_seq_len=trg_seq_len,
        batch_size=args.batch_size,
        rank=0,
        world_size=1,
        is_ddp=False,
        shuffle=False,
        workers=args.workers,
        save_text=True,
    )
    evaluator = ChemBERTaEmbeddingEvaluator(
        model,
        device,
        trg_sp_prefix=trg_sp_prefix,
        model_type=args.model_type,
        decode=args.decode,
        beam_size=args.beam_size,
        pred_file=args.pred_file,
        limit=args.num_samples,
    )
    report = evaluator.evaluate(loader)
    print(report.pretty())
    return 0


def entrypoint() -> int:
    return main(build_parser().parse_args())


if __name__ == "__main__":
    raise SystemExit(entrypoint())
