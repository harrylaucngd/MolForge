"""``molforge predict``: single-input inference."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from ..config.defaults import fp_names
from ..inference import Predictor
from ..utils.paths import default_ckpt_dir, default_sp_dir


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(add_help=True)
    p.add_argument("--fp", required=True, choices=fp_names)
    p.add_argument("--model_type", required=True, choices=["smiles", "selfies"])
    p.add_argument("--input", type=str, default=None, help="Input fingerprint string (space-separated bit indices)")
    p.add_argument("--input_file", type=str, default=None, help="Read inputs line-by-line from this file")
    p.add_argument("--checkpoint", required=True, type=str)
    p.add_argument("--ckpt_dir", type=str, default=None)
    p.add_argument("--sp_dir", type=str, default=None)
    p.add_argument("--decode", choices=["greedy", "beam"], default="greedy")
    p.add_argument("--beam_size", type=int, default=10)
    p.add_argument("--legacy_pe", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--output_only", action="store_true")
    return p


def main(args: argparse.Namespace) -> int:
    ckpt_dir = Path(args.ckpt_dir).expanduser().resolve() if args.ckpt_dir else default_ckpt_dir()
    sp_dir = Path(args.sp_dir).expanduser().resolve() if args.sp_dir else default_sp_dir()
    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.is_absolute():
        ckpt_path = ckpt_dir / ckpt_path
    assert ckpt_path.exists(), f"checkpoint {ckpt_path} not found"

    predictor = Predictor.from_checkpoint(
        ckpt_path,
        fp=args.fp,
        model_type=args.model_type,
        sp_dir=sp_dir,
        legacy_pe=bool(args.legacy_pe),
    )

    def one(inp: str) -> None:
        if args.decode == "greedy":
            out = predictor.predict(inp, decode="greedy")
        else:
            out = predictor.predict(inp, decode="beam", beam_size=args.beam_size)
        text = out[0] if isinstance(out, tuple) else out
        if isinstance(text, list):
            text = text[0]
        text = str(text).replace(" ", "")
        if args.output_only:
            print(text)
        else:
            print(f"Input:  {inp}")
            print(f"Result: {text}")

    if args.input_file:
        assert os.path.exists(args.input_file)
        with open(args.input_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    one(line)
    elif args.input:
        one(args.input)
    else:
        raise SystemExit("Provide --input or --input_file")
    return 0


def entrypoint() -> int:
    return main(build_parser().parse_args())


if __name__ == "__main__":
    raise SystemExit(entrypoint())
