"""``molforge train-tokenizer``: train a SentencePiece tokenizer from a .train file."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import sentencepiece as spm

from ..config.defaults import (
    SP_NAME,
    character_coverage,
    eos_id,
    fp_names,
    fp_vocab_sizes,
    pad_id,
    sos_id,
    sp_model_type,
    trg_vocab_sizes,
    unk_id,
)
from ..utils.paths import default_data_dir, default_sp_dir


_TEMPLATE = (
    "--input={inp} "
    "--pad_id={pad} --bos_id={sos} --eos_id={eos} --unk_id={unk} "
    "--model_prefix={prefix} --vocab_size={vocab} "
    "--character_coverage={cov} --model_type={mt}"
)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(add_help=True)
    p.add_argument("--fp", required=True, choices=fp_names)
    p.add_argument("--model_type", required=True, choices=["smiles", "selfies"])
    p.add_argument("--label", required=True, help="Prefix prepended to the output model/vocab filenames.")
    p.add_argument("--dataset", type=str, default=None, help="Raw tab-separated file (target\\tsource)")
    p.add_argument("--sp_dir", type=str, default=None)
    return p


def _split_tsv(src_out: Path, trg_out: Path, files: list[Path]) -> None:
    src_out.parent.mkdir(parents=True, exist_ok=True)
    with open(src_out, "w", encoding="utf-8") as sf_f, open(trg_out, "w", encoding="utf-8") as tf_f:
        for f in files:
            with open(f, "r", encoding="utf-8") as fh:
                for line in fh:
                    try:
                        trg, src = line.strip().split("\t")
                    except ValueError:
                        continue
                    sf_f.write(src + "\n")
                    tf_f.write(trg + "\n")


def main(args: argparse.Namespace) -> int:
    sp_dir = Path(args.sp_dir).expanduser().resolve() if args.sp_dir else default_sp_dir()
    sp_dir.mkdir(parents=True, exist_ok=True)

    if args.dataset:
        files = [Path(args.dataset)]
    else:
        dd = default_data_dir() / "fingerprints"
        files = [dd / f"{args.fp}.{args.model_type}.train", dd / f"{args.fp}.{args.model_type}.test"]
        files = [f for f in files if f.exists()]
        if not files:
            raise FileNotFoundError("No dataset provided and no default files found")

    tmp_src = Path("/tmp/molforge_sp.src")
    tmp_trg = Path("/tmp/molforge_sp.trg")
    _split_tsv(tmp_src, tmp_trg, files)

    src_prefix = sp_dir / f"{args.label}_{args.fp}_{SP_NAME}"
    trg_prefix = sp_dir / f"{args.label}_{args.model_type}_{SP_NAME}_{args.fp}"
    for inp, prefix, vocab in [
        (tmp_src, src_prefix, fp_vocab_sizes[args.fp]),
        (tmp_trg, trg_prefix, trg_vocab_sizes[args.model_type]),
    ]:
        cfg = _TEMPLATE.format(
            inp=inp, pad=pad_id, sos=sos_id, eos=eos_id, unk=unk_id,
            prefix=prefix, vocab=vocab, cov=character_coverage, mt=sp_model_type,
        )
        print(cfg)
        spm.SentencePieceTrainer.Train(cfg)
    return 0


def entrypoint() -> int:
    return main(build_parser().parse_args())


if __name__ == "__main__":
    raise SystemExit(entrypoint())
