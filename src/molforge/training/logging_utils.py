"""Lightweight logging helpers.

* :func:`setup_logger` returns a rank-aware ``logging.Logger`` that only
  emits on rank 0 by default.
* :class:`JsonlLogger` writes one JSON object per line -- handy for
  post-hoc plotting / Trackio.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any


_RANK_ENV_VARS = ("RANK", "SLURM_PROCID", "LOCAL_RANK")


def _current_rank() -> int:
    for var in _RANK_ENV_VARS:
        if var in os.environ:
            try:
                return int(os.environ[var])
            except (TypeError, ValueError):
                continue
    return 0


def setup_logger(name: str = "molforge", *, level: int = logging.INFO) -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    rank = _current_rank()
    handler = logging.StreamHandler()
    fmt = f"[%(asctime)s] [rank={rank}] [%(name)s] %(levelname)s: %(message)s"
    handler.setFormatter(logging.Formatter(fmt, "%H:%M:%S"))
    logger.addHandler(handler)
    logger.setLevel(level if rank == 0 else logging.WARNING)
    logger.propagate = False
    return logger


class JsonlLogger:
    """One-JSON-object-per-line structured log file.

    Safe for rank-0-only calls; does nothing on other ranks.
    """

    def __init__(self, path: str | Path, enabled: bool = True) -> None:
        self.path = Path(path)
        self.enabled = enabled and _current_rank() == 0
        self._fh = None
        if self.enabled:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._fh = open(self.path, "a", encoding="utf-8")

    def log(self, record: dict[str, Any]) -> None:
        if not self.enabled or self._fh is None:
            return
        self._fh.write(json.dumps(record, default=str) + "\n")
        self._fh.flush()

    def close(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None

    def __enter__(self) -> "JsonlLogger":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()
