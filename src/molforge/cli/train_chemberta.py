"""Train MolForge from precomputed ChemBERTa embeddings."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch import nn

from ..config.defaults import (
    noam_cycle_default,
    noam_factor_default,
    noam_warmup_default,
    trg_seq_len,
    trg_vocab_sizes,
)
from ..data.chemberta import build_embedding_loader, load_manifest
from ..models import build_chemberta_embedding_model
from ..training.distributed import cleanup_dist, discover_env, init_dist
from ..training.optim_factory import build_optimizer
from ..training.scheduler import NoamWithRestarts
from ..training.trainer import Trainer, TrainerConfig
from ..utils.paths import default_ckpt_dir, default_sp_dir


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(add_help=True)
    p.add_argument("--model_type", required=True, choices=["smiles", "selfies"])
    p.add_argument("--embedding_manifest", required=True, type=str)
    p.add_argument("--valid_embedding_manifest", type=str, default=None)
    p.add_argument("--trg_sp_prefix", type=str, default=None)
    p.add_argument("--sp_dir", type=str, default=None)
    p.add_argument("--batch_size", type=int, default=768)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--max_steps", type=int, default=500_000)
    p.add_argument("--validate_every_steps", type=int, default=50_000)
    p.add_argument("--save_every_steps", type=int, default=50_000)
    p.add_argument("--save_every_epochs", type=int, default=1)
    p.add_argument("--keep_last_n", type=int, default=3)
    p.add_argument("--noam_factor", type=float, default=noam_factor_default)
    p.add_argument("--noam_warmup", type=int, default=noam_warmup_default)
    p.add_argument("--noam_cycle", type=int, default=noam_cycle_default)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--no_amp", action="store_true")
    p.add_argument("--amp_dtype", choices=["bfloat16", "float16"], default="bfloat16")
    p.add_argument("--compile_model", action="store_true")
    p.add_argument("--resume", type=str, default=None)
    p.add_argument("--ckpt_dir", type=str, default=None)
    p.add_argument("--checkpoint_tag", type=str, default=None)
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
    env = init_dist(discover_env(), backend="nccl")
    ckpt_dir = Path(args.ckpt_dir).expanduser().resolve() if args.ckpt_dir else default_ckpt_dir()
    trg_sp_prefix = _target_prefix(args)
    manifest = load_manifest(args.embedding_manifest)
    embedding_dim = args.embedding_dim or int(manifest["embedding_dim"])

    if env.is_main:
        print(f"[config] chemberta embeddings={args.embedding_manifest}")
        print(f"[config] target_sp_prefix={trg_sp_prefix} embedding_dim={embedding_dim}")

    device = torch.device(f"cuda:{env.local_rank}") if torch.cuda.is_available() else torch.device("cpu")
    model = build_chemberta_embedding_model(
        trg_sp_prefix=trg_sp_prefix,
        trg_seq_len=trg_seq_len,
        embedding_dim=embedding_dim,
        src_memory_len=args.src_memory_len,
        legacy_pe=bool(args.legacy_pe),
        verbose=env.is_main,
    )
    if not args.resume:
        for p in model.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
    model.to(device)
    if env.is_ddp:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[env.local_rank])

    optimizer = build_optimizer(model.parameters(), zero=env.is_ddp)
    cycle = args.noam_cycle if args.noam_cycle and args.noam_cycle > 0 else None
    scheduler = NoamWithRestarts(optimizer, factor=args.noam_factor, warmup=args.noam_warmup, cycle_len=cycle)
    criterion = nn.NLLLoss()

    def make_train_loader(epoch: int):
        return build_embedding_loader(
            args.embedding_manifest,
            trg_sp_prefix,
            trg_seq_len=trg_seq_len,
            batch_size=args.batch_size,
            rank=env.rank,
            world_size=env.world_size,
            is_ddp=env.is_ddp,
            shuffle=True,
            workers=args.workers,
            seed=epoch,
        )

    valid_loader = None
    if args.valid_embedding_manifest:
        valid_loader = build_embedding_loader(
            args.valid_embedding_manifest,
            trg_sp_prefix,
            trg_seq_len=trg_seq_len,
            batch_size=args.batch_size,
            rank=env.rank,
            world_size=env.world_size,
            is_ddp=env.is_ddp,
            shuffle=False,
            workers=0,
        )

    resume_path = None
    if args.resume:
        resume_path = Path(args.resume)
        if not resume_path.is_absolute():
            resume_path = ckpt_dir / resume_path

    cfg = TrainerConfig(
        fp="chemberta",
        model_type=args.model_type,
        ckpt_dir=ckpt_dir,
        checkpoint_tag=args.checkpoint_tag,
        max_steps=args.max_steps,
        validate_every_steps=args.validate_every_steps,
        save_every_steps=args.save_every_steps,
        save_every_epochs=args.save_every_epochs,
        keep_last_n=args.keep_last_n,
        grad_clip=args.grad_clip,
        amp=not args.no_amp,
        amp_dtype=args.amp_dtype,
        compile_model=args.compile_model,
        trg_vocab_size=trg_vocab_sizes[args.model_type],
        trg_seq_len=trg_seq_len,
        src_kind="embedding",
        src_memory_len=args.src_memory_len,
        resume_from=resume_path,
        extra_args={**vars(args), "embedding_dim": embedding_dim},
    )
    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        criterion=criterion,
        train_loader_factory=make_train_loader,
        valid_loader=valid_loader,
        cfg=cfg,
        env=env,
        device=device,
    )
    try:
        trainer.fit()
    finally:
        cleanup_dist()
    return 0


def entrypoint() -> int:
    return main(build_parser().parse_args())


if __name__ == "__main__":
    raise SystemExit(entrypoint())
