"""Legacy shim: dispatches to ``molforge evaluate``."""

from __future__ import annotations

import sys
import warnings

from molforge.cli import evaluate as _eval


def main() -> int:
    warnings.warn(
        "scripts/legacy/evaluate.py is a compatibility shim; prefer `molforge evaluate ...`",
        DeprecationWarning,
        stacklevel=2,
    )
    return _eval.entrypoint()


if __name__ == "__main__":
    sys.exit(main())
