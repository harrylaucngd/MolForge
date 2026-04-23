"""``molforge evaluate``: run a checkpoint on a validation/test loader."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch

from ..config.defaults import fp_names, fp_seq_lens, trg_seq_len
from ..data.loader import LoaderSpec, build_loader
from ..inference import Evaluator
from ..models import build_model, load_state_dict_compat
from ..utils.paths import default_ckpt_dir, default_sp_dir


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(add_help=True)
    p.add_argument("--fp", required=True, choices=fp_names)
    p.add_argument("--model_type", required=True, choices=["smiles", "selfies"])
    p.add_argument("--testset", required=True, type=str)
    p.add_argument("--checkpoint", required=True, type=str)
    p.add_argument("--ckpt_dir", type=str, default=None)
    p.add_argument("--sp_dir", type=str, default=None)
    p.add_argument("--decode", choices=["greedy", "beam"], default="beam")
    p.add_argument("--beam_size", type=int, default=10)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--num_samples", type=int, default=None)
    p.add_argument("--start_from", type=int, default=0)
    p.add_argument("--pred_file", type=str, default=None)
    p.add_argument("--legacy_pe", action=argparse.BooleanOptionalAction, default=True)
    return p


def _sp_prefixes(sp_dir: Path, fp: str, model_type: str) -> tuple[Path, Path]:
    return sp_dir / f"{fp}_vocab_sp", sp_dir / f"{model_type}_vocab_sp_{fp}"


def main(args: argparse.Namespace) -> int:
    ckpt_dir = Path(args.ckpt_dir).expanduser().resolve() if args.ckpt_dir else default_ckpt_dir()
    sp_dir = Path(args.sp_dir).expanduser().resolve() if args.sp_dir else default_sp_dir()
    src_sp_prefix, trg_sp_prefix = _sp_prefixes(sp_dir, args.fp, args.model_type)

    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.is_absolute():
        ckpt_path = ckpt_dir / ckpt_path
    assert ckpt_path.exists(), f"checkpoint {ckpt_path} not found"

    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    model = build_model(
        src_sp_prefix=src_sp_prefix,
        trg_sp_prefix=trg_sp_prefix,
        src_seq_len=fp_seq_lens[args.fp],
        trg_seq_len=trg_seq_len,
        legacy_pe=bool(args.legacy_pe),
    )
    raw = torch.load(ckpt_path, map_location=device, weights_only=False)
    sd = raw.get("model_state_dict", raw)
    load_state_dict_compat(model, sd, strict=True)
    model.to(device).eval()

    spec = LoaderSpec(
        file_path=args.testset,
        src_sp_prefix=src_sp_prefix,
        trg_sp_prefix=trg_sp_prefix,
        src_seq_len=fp_seq_lens[args.fp],
        trg_seq_len=trg_seq_len,
        batch_size=args.batch_size,
        rank=0,
        world_size=1,
        is_ddp=False,
        shuffle=False,
        workers=args.workers,
        save_text=True,
        num_samples=args.num_samples,
        start_from=args.start_from,
    )
    loader = build_loader(spec)

    evaluator = Evaluator(
        model,
        device,
        src_sp_prefix=src_sp_prefix,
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
