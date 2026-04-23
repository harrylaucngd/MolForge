"""``molforge prepare-data``: convert Parquet / SAFE shards into .train files."""

from __future__ import annotations

import argparse
import sys

from ..data.conversion import parquet_to_train, safe_to_train


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(add_help=True)
    sub = p.add_subparsers(dest="kind", required=True)

    pp = sub.add_parser("parquet", help="Canonical SMILES parquet -> .train", parents=[parquet_to_train.build_parser()], add_help=False)
    pp.set_defaults(_runner=parquet_to_train.main)

    ps = sub.add_parser("safe", help="SAFE-shard parquets -> .train", parents=[safe_to_train.build_parser()], add_help=False)
    ps.set_defaults(_runner=safe_to_train.main)
    return p


def main(args: argparse.Namespace) -> int:
    runner = getattr(args, "_runner", None)
    if runner is None:
        print("specify a subcommand: parquet | safe", file=sys.stderr)
        return 2
    return int(runner(argparse.Namespace(**{k: v for k, v in vars(args).items() if k not in ("kind", "_runner", "command", "func")})) or 0)


def entrypoint() -> int:
    return main(build_parser().parse_args())


if __name__ == "__main__":
    raise SystemExit(entrypoint())
