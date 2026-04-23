"""Legacy shim: dispatches to ``molforge train``.

The old top-level ``train.py`` lived at the repo root. It is now a thin
wrapper that re-invokes the refactored CLI so existing launchers keep
working.
"""

from __future__ import annotations

import sys
import warnings

from molforge.cli import train as _train


def main() -> int:
    warnings.warn(
        "scripts/legacy/train.py is a compatibility shim; prefer "
        "`python -m molforge.cli.main train ...` or `torchrun ... -m molforge.cli.main train ...`",
        DeprecationWarning,
        stacklevel=2,
    )
    return _train.entrypoint()


if __name__ == "__main__":
    sys.exit(main())
