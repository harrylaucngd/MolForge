"""CLI entry point for training (``molforge train``).

This is the modern entry point: step-based trainer, NCCL DDP,
``NoamWithRestarts`` scheduler, step-scheduled validation + save.

Typical launch::

    # Single GPU:
    python -m molforge.cli.main train \
        --fp morgan4096 --model_type smiles \
        --train_data /path/to/foo.morgan4096.smiles.train \
        --valid_data /path/to/massspecgym_val_unique_smiles.morgan4096.smiles.val \
        --batch_size 128 --checkpoint_tag foo

    # Multi-GPU with torchrun:
    torchrun --nproc_per_node 4 -m molforge.cli.main train \
        --fp morgan4096 --model_type smiles \
        --train_data ... --batch_size 512 ...
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch
from torch import nn

from ..config.defaults import (
    fp_names,
    fp_seq_lens,
    noam_cycle_default,
    noam_factor_default,
    noam_warmup_default,
    trg_seq_len,
    trg_vocab_sizes,
)
from ..data.loader import LoaderSpec, build_loader
from ..models import build_model
from ..training.distributed import cleanup_dist, discover_env, init_dist
from ..training.optim_factory import build_optimizer
from ..training.scheduler import NoamWithRestarts
from ..training.trainer import Trainer, TrainerConfig
from ..utils.paths import default_ckpt_dir, default_sp_dir


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(add_help=True)
    p.add_argument("--fp", required=True, choices=fp_names)
    p.add_argument("--model_type", required=True, choices=["smiles", "selfies"])
    p.add_argument("--train_data", required=True, type=str)
    p.add_argument("--valid_data", type=str, default=None)
    p.add_argument("--no_validation", action="store_true")
    p.add_argument("--exclude_inchikeys", type=str, default=None)

    p.add_argument("--batch_size", type=int, default=128, help="Global batch size; divided evenly across DDP ranks")
    p.add_argument("--workers", type=int, default=4)

    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--max_steps", type=int, default=500_000)
    p.add_argument("--start_step", type=int, default=0)

    p.add_argument("--validate_every_steps", type=int, default=50_000)
    p.add_argument("--validate_every_epochs", type=int, default=None)
    p.add_argument("--save_every_steps", type=int, default=50_000)
    p.add_argument("--save_every_epochs", type=int, default=1)
    p.add_argument("--keep_last_n", type=int, default=3)

    p.add_argument("--lr", type=float, default=None, help="Ignored when using NoamWithRestarts (set factor/warmup instead).")
    p.add_argument("--noam_factor", type=float, default=noam_factor_default)
    p.add_argument("--noam_warmup", type=int, default=noam_warmup_default)
    p.add_argument("--noam_cycle", type=int, default=noam_cycle_default, help="0 or negative disables LR restarts")
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--no_amp", action="store_true")
    p.add_argument("--amp_dtype", choices=["bfloat16", "float16"], default="bfloat16")
    p.add_argument("--compile_model", action="store_true")

    p.add_argument("--resume", type=str, default=None, help="Checkpoint filename (under --ckpt_dir) to resume from")
    p.add_argument("--ckpt_dir", type=str, default=None)
    p.add_argument("--checkpoint_tag", type=str, default=None)
    p.add_argument("--sp_dir", type=str, default=None)

    p.add_argument("--legacy_pe", action=argparse.BooleanOptionalAction, default=True,
                   help="Use the historical (non-standard) sinusoidal PE; required for pre-refactor checkpoints.")
    p.add_argument("--streaming", action=argparse.BooleanOptionalAction, default=None,
                   help="Force streaming / in-memory loader (default: auto by file size)")
    return p


def _sp_prefixes(sp_dir: Path, fp: str, model_type: str) -> tuple[Path, Path]:
    return sp_dir / f"{fp}_vocab_sp", sp_dir / f"{model_type}_vocab_sp_{fp}"


def main(args: argparse.Namespace) -> int:
    env = discover_env()
    env = init_dist(env, backend="nccl")

    ckpt_dir = Path(args.ckpt_dir).expanduser().resolve() if args.ckpt_dir else default_ckpt_dir()
    sp_dir = Path(args.sp_dir).expanduser().resolve() if args.sp_dir else default_sp_dir()
    src_sp_prefix, trg_sp_prefix = _sp_prefixes(sp_dir, args.fp, args.model_type)

    if env.is_main:
        print(f"[config] fp={args.fp} type={args.model_type} sp_dir={sp_dir} ckpt_dir={ckpt_dir}")
        print(f"[config] src_sp_prefix={src_sp_prefix} trg_sp_prefix={trg_sp_prefix}")

    # Build the model (rank-local device).
    device = torch.device(f"cuda:{env.local_rank}") if torch.cuda.is_available() else torch.device("cpu")
    model = build_model(
        src_sp_prefix=src_sp_prefix,
        trg_sp_prefix=trg_sp_prefix,
        src_seq_len=fp_seq_lens[args.fp],
        trg_seq_len=trg_seq_len,
        legacy_pe=bool(args.legacy_pe),
        verbose=env.is_main,
    )

    # Xavier init when not resuming.
    if not args.resume:
        for p in model.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    model.to(device)
    if env.is_ddp:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[env.local_rank])

    # Optimizer + scheduler.
    optimizer = build_optimizer(model.parameters(), zero=env.is_ddp)
    cycle = args.noam_cycle if args.noam_cycle and args.noam_cycle > 0 else None
    scheduler = NoamWithRestarts(
        optimizer, factor=args.noam_factor, warmup=args.noam_warmup, cycle_len=cycle, base_step=args.start_step
    )
    criterion = nn.NLLLoss()

    # Loader factories.
    def make_train_loader(epoch: int):
        spec = LoaderSpec(
            file_path=args.train_data,
            src_sp_prefix=src_sp_prefix,
            trg_sp_prefix=trg_sp_prefix,
            src_seq_len=fp_seq_lens[args.fp],
            trg_seq_len=trg_seq_len,
            batch_size=args.batch_size,
            rank=env.rank,
            world_size=env.world_size,
            is_ddp=env.is_ddp,
            shuffle=True,
            workers=args.workers,
            save_text=False,
            exclude_inchikeys_path=args.exclude_inchikeys,
            streaming=args.streaming,
            seed=epoch,  # per-epoch reshuffle
        )
        return build_loader(spec)

    valid_loader = None
    if not args.no_validation:
        valid_path = args.valid_data
        if not valid_path:
            guess = "/nfs/ccoleylab001/liuhx25/MolForge/data/massspecgym_val_unique_smiles.morgan4096.smiles.val"
            if os.path.exists(guess):
                valid_path = guess
                if env.is_main:
                    print(f"[config] using default valid_data: {valid_path}")
        if valid_path:
            if not os.path.exists(valid_path):
                raise FileNotFoundError(f"--valid_data {valid_path} not found")
            valid_spec = LoaderSpec(
                file_path=valid_path,
                src_sp_prefix=src_sp_prefix,
                trg_sp_prefix=trg_sp_prefix,
                src_seq_len=fp_seq_lens[args.fp],
                trg_seq_len=trg_seq_len,
                batch_size=max(1, args.batch_size),
                rank=env.rank,
                world_size=env.world_size,
                is_ddp=env.is_ddp,
                shuffle=False,
                # The canonical validation set is tiny; persistent worker
                # processes just keep large forked state resident after val.
                workers=0,
                save_text=False,
            )
            valid_loader = build_loader(valid_spec)

    # Resume bookkeeping.
    resume_path = None
    if args.resume:
        resume_path = (ckpt_dir / args.resume) if not os.path.isabs(args.resume) else Path(args.resume)
        if not resume_path.exists():
            raise FileNotFoundError(f"--resume {resume_path} not found")

    # Trainer config.
    max_steps = args.max_steps
    if args.epochs is not None:
        # Try to count lines of the training file to convert epochs into a step budget.
        try:
            sample_loader = make_train_loader(0)
            per_epoch = len(sample_loader)  # type: ignore[arg-type]
            max_steps = int(args.epochs * per_epoch)
        except Exception:
            pass

    cfg = TrainerConfig(
        fp=args.fp,
        model_type=args.model_type,
        ckpt_dir=ckpt_dir,
        checkpoint_tag=args.checkpoint_tag,
        max_steps=max_steps,
        epochs=args.epochs,
        validate_every_steps=args.validate_every_steps,
        validate_every_epochs=args.validate_every_epochs,
        save_every_steps=args.save_every_steps,
        save_every_epochs=args.save_every_epochs,
        keep_last_n=args.keep_last_n,
        grad_clip=args.grad_clip,
        amp=not args.no_amp,
        amp_dtype=args.amp_dtype,
        compile_model=args.compile_model,
        start_step=args.start_step,
        trg_vocab_size=trg_vocab_sizes[args.model_type],
        trg_seq_len=trg_seq_len,
        resume_from=resume_path,
        extra_args=vars(args),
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
