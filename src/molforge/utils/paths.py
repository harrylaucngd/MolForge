"""Path helpers.

Historically ``parameters.py`` resolved ``root_dir`` / ``data_dir`` /
``ckpt_dir`` at *import* time using the current working directory. That is
brittle (checkpoints end up in whatever CWD the launcher happened to use),
so we resolve these lazily here and let the caller override.
"""

from __future__ import annotations

import os
from pathlib import Path


def default_root_dir() -> Path:
    """Resolve the repo root by walking up from this file.

    The package is installed at ``<repo>/src/molforge/utils/paths.py``; the
    repo root is three levels up. If the package is ``pip install``ed from
    wheel, we fall back to ``Path.cwd()`` which matches the pre-refactor
    behavior.
    """
    here = Path(__file__).resolve()
    candidate = here.parents[3]
    if (candidate / "pyproject.toml").exists() or (candidate / "saved_models").exists():
        return candidate
    return Path.cwd().resolve()


def default_data_dir() -> Path:
    """Default location of the local ``data/`` directory (may be absent)."""
    return default_root_dir() / "data"


def default_sp_dir() -> Path:
    """Default location of SentencePiece model / vocab files."""
    return default_data_dir() / "sp"


def default_ckpt_dir() -> Path:
    """Default checkpoint directory. Created lazily by callers that save."""
    override = os.environ.get("MOLFORGE_CKPT_DIR")
    if override:
        return Path(override).expanduser().resolve()
    return default_root_dir() / "saved_models"
