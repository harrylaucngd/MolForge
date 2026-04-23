"""Legacy shim: the concurrent_evaluate.py surface is now ``molforge evaluate``.

The historical ``concurrent_evaluate.py`` differed from ``evaluate.py``
only in the prediction-file writing; the unified ``Evaluator`` produces
the same format when ``--pred_file`` is set.
"""

from __future__ import annotations

import sys
import warnings

from molforge.cli import evaluate as _eval


def main() -> int:
    warnings.warn(
        "scripts/legacy/concurrent_evaluate.py has been unified with evaluate.py. "
        "Use `molforge evaluate --pred_file ...` instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return _eval.entrypoint()


if __name__ == "__main__":
    sys.exit(main())
