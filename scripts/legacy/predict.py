"""Legacy shim: dispatches to ``molforge predict``."""

from __future__ import annotations

import sys
import warnings

from molforge.cli import predict as _pred


def main() -> int:
    warnings.warn(
        "scripts/legacy/predict.py is a compatibility shim; prefer `molforge predict ...`",
        DeprecationWarning,
        stacklevel=2,
    )
    return _pred.entrypoint()


if __name__ == "__main__":
    sys.exit(main())
