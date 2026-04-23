"""Atomic checkpoint save/load with full trainer state.

Schema (v1)::

    {
      "schema_version": 1,
      "model_state_dict": ...,
      "optim_state_dict": ...,
      "scheduler_state_dict": ...,
      "global_step": int,
      "epoch": int,
      "loss": float,                    # last known training or valid loss
      "valid_loss": float | None,
      "cpu_rng_state": torch.ByteTensor,
      "cuda_rng_state": list[torch.ByteTensor],
      "args": dict,                     # CLI / config snapshot for provenance
      "created_at": str,
    }

Older checkpoints (the pre-refactor ``{model, optim, loss}`` dict) are
loaded by :func:`load_checkpoint` too: it detects the missing keys and only
restores what is present.
"""

from __future__ import annotations

import datetime
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from ..models.builder import _strip_module_prefix

SCHEMA_VERSION = 1


# -------------------------------------------------------------------- #
# Save
# -------------------------------------------------------------------- #
def save_checkpoint(
    path: str | Path,
    *,
    model: torch.nn.Module,
    optimizer,
    scheduler=None,
    global_step: int = 0,
    epoch: int = 0,
    loss: float = float("nan"),
    valid_loss: float | None = None,
    args: dict | None = None,
) -> None:
    """Save a checkpoint atomically via a ``.tmp`` rename."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    state: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "model_state_dict": model.state_dict(),
        "optim_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "global_step": int(global_step),
        "epoch": int(epoch),
        "loss": float(loss),
        "valid_loss": None if valid_loss is None else float(valid_loss),
        "cpu_rng_state": torch.get_rng_state(),
        "cuda_rng_state": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        "args": args or {},
        "created_at": datetime.datetime.utcnow().isoformat() + "Z",
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


# -------------------------------------------------------------------- #
# Load
# -------------------------------------------------------------------- #
@dataclass
class LoadedCheckpoint:
    model_loaded: bool = False
    optimizer_loaded: bool = False
    scheduler_loaded: bool = False
    global_step: int = 0
    epoch: int = 0
    valid_loss: float | None = None
    loss: float = float("nan")
    args: dict = field(default_factory=dict)
    raw: dict = field(default_factory=dict)


def load_checkpoint(
    path: str | Path,
    *,
    model: torch.nn.Module | None = None,
    optimizer=None,
    scheduler=None,
    map_location: Any = None,
    strict: bool = True,
) -> LoadedCheckpoint:
    """Load a checkpoint into the provided objects.

    Safe with both the new schema and the pre-refactor ``{model, optim,
    loss}`` format. Returns a :class:`LoadedCheckpoint` describing what was
    actually restored.
    """
    raw = torch.load(path, map_location=map_location, weights_only=False)
    report = LoadedCheckpoint(raw=raw)
    if not isinstance(raw, dict):
        raise TypeError(f"Checkpoint at {path} is not a dict: {type(raw)}")

    sd = raw.get("model_state_dict")
    if sd is not None and model is not None:
        model.load_state_dict(_strip_module_prefix(sd), strict=strict)
        report.model_loaded = True

    if optimizer is not None and raw.get("optim_state_dict") is not None:
        try:
            optimizer.load_state_dict(raw["optim_state_dict"])
            report.optimizer_loaded = True
        except Exception as e:
            print(f"[checkpoint] could not restore optimizer state: {e}")

    sched_sd = raw.get("scheduler_state_dict")
    if scheduler is not None and sched_sd is not None:
        try:
            scheduler.load_state_dict(sched_sd)
            report.scheduler_loaded = True
        except Exception as e:
            print(f"[checkpoint] could not restore scheduler state: {e}")

    rng_cpu = raw.get("cpu_rng_state")
    if rng_cpu is not None:
        try:
            torch.set_rng_state(rng_cpu)
        except Exception:
            pass
    rng_cuda = raw.get("cuda_rng_state")
    if rng_cuda and torch.cuda.is_available():
        try:
            torch.cuda.set_rng_state_all(rng_cuda)
        except Exception:
            pass

    report.global_step = int(raw.get("global_step", 0))
    report.epoch = int(raw.get("epoch", 0))
    report.valid_loss = raw.get("valid_loss")
    report.loss = float(raw.get("loss", float("nan")))
    report.args = dict(raw.get("args", {}))
    return report


# -------------------------------------------------------------------- #
# Manager -- naming, rotation, "best"
# -------------------------------------------------------------------- #
_CKPT_RE = re.compile(r".*_checkpoint_ddp_(?P<step>\d+)\.pth$")


@dataclass
class CheckpointManager:
    """Emits checkpoint files with a stable naming convention and rotates them.

    Naming: ``<fp>_<model_type>[_<tag>]_checkpoint_ddp_<global_step>.pth``.
    This matches the pre-refactor convention, so existing checkpoints stay
    loadable by filename-convention consumers.
    """

    ckpt_dir: Path
    fp: str
    model_type: str
    tag: str | None = None
    keep_last_n: int = 3

    def __post_init__(self) -> None:
        self.ckpt_dir = Path(self.ckpt_dir)
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    def filename_for(self, step: int, suffix: str = "") -> Path:
        parts = [self.fp, self.model_type]
        if self.tag:
            parts.append(self.tag)
        name = "_".join(parts) + f"_checkpoint_ddp_{step}{suffix}.pth"
        return self.ckpt_dir / name

    def best_filename(self) -> Path:
        parts = [self.fp, self.model_type]
        if self.tag:
            parts.append(self.tag)
        return self.ckpt_dir / ("_".join(parts) + "_best.pth")

    # ------------------------------------------------------------------
    def _match_files(self) -> list[Path]:
        prefix_parts = [self.fp, self.model_type]
        if self.tag:
            prefix_parts.append(self.tag)
        prefix = "_".join(prefix_parts) + "_checkpoint_ddp_"
        return sorted(
            (p for p in self.ckpt_dir.glob(f"{prefix}*.pth")),
            key=lambda p: int(_CKPT_RE.match(p.name).group("step")) if _CKPT_RE.match(p.name) else -1,
        )

    def rotate(self) -> list[Path]:
        """Delete oldest step checkpoints beyond ``keep_last_n``; return removed paths."""
        if self.keep_last_n is None or self.keep_last_n <= 0:
            return []
        files = self._match_files()
        if len(files) <= self.keep_last_n:
            return []
        to_delete = files[: len(files) - self.keep_last_n]
        for p in to_delete:
            try:
                p.unlink()
            except OSError:
                pass
        return to_delete

    # ------------------------------------------------------------------
    def save_step(
        self,
        step: int,
        *,
        model,
        optimizer,
        scheduler=None,
        epoch: int = 0,
        loss: float = float("nan"),
        valid_loss: float | None = None,
        args: dict | None = None,
    ) -> Path:
        path = self.filename_for(step)
        save_checkpoint(
            path,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            global_step=step,
            epoch=epoch,
            loss=loss,
            valid_loss=valid_loss,
            args=args,
        )
        self.rotate()
        return path

    def save_best(
        self,
        *,
        model,
        optimizer,
        scheduler=None,
        step: int = 0,
        epoch: int = 0,
        valid_loss: float,
        args: dict | None = None,
    ) -> Path:
        path = self.best_filename()
        save_checkpoint(
            path,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            global_step=step,
            epoch=epoch,
            loss=float("nan"),
            valid_loss=valid_loss,
            args=args,
        )
        return path
