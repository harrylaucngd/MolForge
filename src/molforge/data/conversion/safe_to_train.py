"""SAFE-shard conversion placeholder.

The original SAFE conversion depends on site-specific parquet schemas. This
module keeps the public CLI importable and delegates simple SMILES-column
parquets through the standard conversion path.
"""

from __future__ import annotations

import argparse

from . import parquet_to_train


def build_parser() -> argparse.ArgumentParser:
    return parquet_to_train.build_parser()


def main(args: argparse.Namespace) -> int:
    return parquet_to_train.main(args)
