"""Top-level ``molforge`` command dispatcher.

Subcommands::

    molforge train ...
    molforge evaluate ...
    molforge predict ...
    molforge serve ...
    molforge prepare-data parquet|safe ...
    molforge train-tokenizer ...
    molforge precompute-chemberta ...
    molforge train-chemberta ...
    molforge evaluate-chemberta ...
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence


def _add_train(sub: argparse._SubParsersAction) -> None:
    from . import train as _train
    p = sub.add_parser("train", help="Train a MolForge model", parents=[_train.build_parser()], add_help=False)
    p.set_defaults(func=_train.main)


def _add_evaluate(sub: argparse._SubParsersAction) -> None:
    from . import evaluate as _eval
    p = sub.add_parser("evaluate", help="Evaluate a checkpoint", parents=[_eval.build_parser()], add_help=False)
    p.set_defaults(func=_eval.main)


def _add_predict(sub: argparse._SubParsersAction) -> None:
    from . import predict as _pred
    p = sub.add_parser("predict", help="Greedy/beam inference", parents=[_pred.build_parser()], add_help=False)
    p.set_defaults(func=_pred.main)


def _add_serve(sub: argparse._SubParsersAction) -> None:
    from . import serve as _serve
    p = sub.add_parser("serve", help="Gradio demo for a checkpoint", parents=[_serve.build_parser()], add_help=False)
    p.set_defaults(func=_serve.main)


def _add_prepare_data(sub: argparse._SubParsersAction) -> None:
    from . import prepare_data as _pd
    p = sub.add_parser("prepare-data", help="Convert parquet/SAFE to .train files", parents=[_pd.build_parser()], add_help=False)
    p.set_defaults(func=_pd.main)


def _add_train_tokenizer(sub: argparse._SubParsersAction) -> None:
    from . import train_tokenizer as _tk
    p = sub.add_parser("train-tokenizer", help="Train a SentencePiece tokenizer", parents=[_tk.build_parser()], add_help=False)
    p.set_defaults(func=_tk.main)


def _add_precompute_chemberta(sub: argparse._SubParsersAction) -> None:
    from . import precompute_chemberta as _pc
    p = sub.add_parser(
        "precompute-chemberta",
        help="Precompute pooled ChemBERTa embeddings",
        parents=[_pc.build_parser()],
        add_help=False,
    )
    p.set_defaults(func=_pc.main)


def _add_train_chemberta(sub: argparse._SubParsersAction) -> None:
    from . import train_chemberta as _tc
    p = sub.add_parser(
        "train-chemberta",
        help="Train MolForge from precomputed ChemBERTa embeddings",
        parents=[_tc.build_parser()],
        add_help=False,
    )
    p.set_defaults(func=_tc.main)


def _add_evaluate_chemberta(sub: argparse._SubParsersAction) -> None:
    from . import evaluate_chemberta as _ec
    p = sub.add_parser(
        "evaluate-chemberta",
        help="Evaluate a ChemBERTa-embedding checkpoint",
        parents=[_ec.build_parser()],
        add_help=False,
    )
    p.set_defaults(func=_ec.main)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="molforge", description="MolForge unified CLI")
    sub = parser.add_subparsers(dest="command", required=True)
    _add_train(sub)
    _add_evaluate(sub)
    _add_predict(sub)
    _add_serve(sub)
    _add_prepare_data(sub)
    _add_train_tokenizer(sub)
    _add_precompute_chemberta(sub)
    _add_train_chemberta(sub)
    _add_evaluate_chemberta(sub)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    func = getattr(args, "func", None)
    if func is None:
        return 2
    rc = func(args)
    return int(rc or 0)


if __name__ == "__main__":
    sys.exit(main())
