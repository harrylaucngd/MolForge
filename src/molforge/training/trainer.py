"""Step-based Trainer.

Design goals:

* Single ``while global_step < max_steps`` loop with epoch iteration over
  the training dataloader on the inside. Validation, checkpointing, and
  logging are driven off ``global_step``.
* Checkpoints carry full state (model, optimizer, scheduler, RNG, step,
  epoch, args).  Older ``.pth`` files (model + optim + loss only) still
  load via :func:`load_checkpoint` -- only what is present is restored.
* DDP by default when ``WORLD_SIZE > 1``; NCCL backend (not the historical
  buggy ``gloo``).
* AMP ``bfloat16`` auto-enabled on Ampere+/Hopper GPUs; opt-out flag.
* Gradient clipping (default 1.0) and ``torch.compile`` (opt-in).
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Iterable
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path

import torch
from torch import nn
from tqdm import tqdm

from ..models.transformer import make_mask
from .checkpointing import CheckpointManager, load_checkpoint
from .distributed import DistEnv, all_reduce_mean, barrier, cleanup_dist, discover_env
from .logging_utils import JsonlLogger, setup_logger
from .scheduler import NoamWithRestarts
from .validation import run_validation


# -------------------------------------------------------------------- #
# Config
# -------------------------------------------------------------------- #
@dataclass
class TrainerConfig:
    fp: str
    model_type: str
    ckpt_dir: Path
    run_name: str | None = None
    checkpoint_tag: str | None = None

    max_steps: int = 500_000
    epochs: int | None = None  # if set, overrides max_steps after first loader build

    validate_every_steps: int | None = 50_000
    validate_every_epochs: int | None = None
    save_every_steps: int | None = 50_000
    save_every_epochs: int | None = 1
    keep_last_n: int = 3

    grad_clip: float = 1.0
    amp: bool = True                         # bf16 autocast on GPUs that support it
    amp_dtype: str = "bfloat16"
    compile_model: bool = False

    start_step: int = 0
    start_epoch: int = 0

    trg_vocab_size: int = 101
    trg_seq_len: int = 130
    src_kind: str = "tokens"
    src_memory_len: int | None = None

    resume_from: str | Path | None = None
    extra_args: dict = field(default_factory=dict)

    def normalized_run_name(self) -> str:
        if self.run_name:
            return self.run_name
        parts = [self.fp, self.model_type]
        if self.checkpoint_tag:
            parts.append(self.checkpoint_tag)
        return "_".join(parts)


# -------------------------------------------------------------------- #
# Trainer
# -------------------------------------------------------------------- #
class Trainer:
    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: NoamWithRestarts,
        criterion: nn.Module,
        train_loader_factory: Callable[[int], Iterable],  # (epoch) -> dataloader
        valid_loader: Iterable | None,
        cfg: TrainerConfig,
        *,
        env: DistEnv | None = None,
        device: torch.device | None = None,
    ) -> None:
        self.cfg = cfg
        self.env = env or discover_env()
        self.logger = setup_logger("molforge.trainer")
        self.device = device or (
            torch.device(f"cuda:{self.env.local_rank}") if torch.cuda.is_available() else torch.device("cpu")
        )

        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.criterion = criterion
        self.train_loader_factory = train_loader_factory
        self.valid_loader = valid_loader

        self.global_step = cfg.start_step
        self.epoch = cfg.start_epoch
        self.best_valid = math.inf
        self.last_train_loss = math.nan

        self.ckpt_mgr = CheckpointManager(
            ckpt_dir=cfg.ckpt_dir,
            fp=cfg.fp,
            model_type=cfg.model_type,
            tag=cfg.checkpoint_tag,
            keep_last_n=cfg.keep_last_n,
        )
        self._metrics_path = Path(cfg.ckpt_dir) / "runs" / cfg.normalized_run_name() / "metrics.jsonl"
        self._jsonl: JsonlLogger | None = None

        # AMP: bf16 auto-detected on A100/H100/H200.
        self._amp_enabled = cfg.amp and torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        self._amp_dtype = torch.bfloat16 if cfg.amp_dtype == "bfloat16" else torch.float16

        # Optionally compile the model.
        if cfg.compile_model and hasattr(torch, "compile"):
            self.model = torch.compile(self.model)

        # Resume if requested.
        if cfg.resume_from:
            self._restore(cfg.resume_from)

        if self.env.is_main:
            self._jsonl = JsonlLogger(self._metrics_path, enabled=True)
            self.logger.info(
                f"Trainer ready: run_name={cfg.normalized_run_name()} "
                f"world_size={self.env.world_size} device={self.device} "
                f"amp={self._amp_enabled} compile={cfg.compile_model}"
            )

    # ------------------------------------------------------------------
    def _restore(self, ckpt_path: str | Path) -> None:
        self.logger.info(f"Resuming from {ckpt_path}")
        # Pass the underlying module if wrapped in DDP.
        target_model = self.model.module if hasattr(self.model, "module") else self.model
        rep = load_checkpoint(
            ckpt_path,
            model=target_model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            map_location={"cuda:0": f"cuda:{self.env.local_rank}"} if torch.cuda.is_available() else "cpu",
        )
        if rep.global_step:
            self.global_step = rep.global_step
        if rep.epoch:
            self.epoch = rep.epoch
        if rep.valid_loss is not None and not math.isnan(rep.valid_loss):
            self.best_valid = rep.valid_loss
        self.logger.info(
            f"  restored: model={rep.model_loaded} optim={rep.optimizer_loaded} "
            f"sched={rep.scheduler_loaded} step={self.global_step} epoch={self.epoch}"
        )

    # ------------------------------------------------------------------
    def _autocast(self):
        if not self._amp_enabled:
            return nullcontext()
        return torch.autocast(device_type="cuda", dtype=self._amp_dtype)

    def _train_step(self, batch) -> float:
        src_input, trg_input, trg_output = batch[:3]
        src_input = src_input.to(self.device, non_blocking=True)
        trg_input = trg_input.to(self.device, non_blocking=True)
        trg_output = trg_output.to(self.device, non_blocking=True)
        if self.cfg.src_kind == "embedding":
            src_len = self.cfg.src_memory_len or getattr(self.model, "src_memory_len", 1)
            e_mask = torch.ones(src_input.shape[0], 1, src_len, dtype=torch.bool, device=self.device)
            _, d_mask = make_mask(torch.ones(src_input.shape[0], 1, dtype=torch.long, device=self.device), trg_input, self.cfg.trg_seq_len)
        else:
            e_mask, d_mask = make_mask(src_input, trg_input, self.cfg.trg_seq_len)

        self.optimizer.zero_grad(set_to_none=True)
        with self._autocast():
            logits, _ = self.model(src_input, trg_input, e_mask, d_mask)
            loss = self.criterion(logits.view(-1, self.cfg.trg_vocab_size), trg_output.view(-1))
        loss.backward()
        if self.cfg.grad_clip and self.cfg.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
        self.optimizer.step()
        self.scheduler.step()
        return float(loss.item())

    # ------------------------------------------------------------------
    def _should_validate(self) -> bool:
        cfg = self.cfg
        if cfg.validate_every_steps and self.global_step > 0 and (self.global_step % cfg.validate_every_steps) == 0:
            return True
        return False

    def _should_save(self) -> bool:
        cfg = self.cfg
        if cfg.save_every_steps and self.global_step > 0 and (self.global_step % cfg.save_every_steps) == 0:
            return True
        return False

    # ------------------------------------------------------------------
    def _validate(self) -> float | None:
        if self.valid_loader is None:
            return None
        target_model = self.model.module if hasattr(self.model, "module") else self.model
        mean_loss, elapsed = run_validation(
            target_model,
            self.valid_loader,
            self.criterion,
            self.device,
            trg_seq_len=self.cfg.trg_seq_len,
            trg_vocab_size=self.cfg.trg_vocab_size,
            src_kind=self.cfg.src_kind,
            src_memory_len=self.cfg.src_memory_len,
        )
        if self.env.is_main:
            self.logger.info(
                f"[val] step={self.global_step} epoch={self.epoch} loss={mean_loss:.6f} elapsed={elapsed:.1f}s"
            )
            if self._jsonl:
                self._jsonl.log({
                    "phase": "val",
                    "step": self.global_step,
                    "epoch": self.epoch,
                    "loss": mean_loss,
                    "elapsed_s": elapsed,
                })
        return mean_loss

    # ------------------------------------------------------------------
    def _save(self, tag: str = "step", valid_loss: float | None = None) -> None:
        if hasattr(self.optimizer, "consolidate_state_dict"):
            try:
                self.optimizer.consolidate_state_dict()
            except Exception:
                pass
        barrier()
        if not self.env.is_main:
            barrier()
            return
        target_model = self.model.module if hasattr(self.model, "module") else self.model
        path = self.ckpt_mgr.save_step(
            step=self.global_step,
            model=target_model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            epoch=self.epoch,
            loss=self.last_train_loss,
            valid_loss=valid_loss,
            args={"run_name": self.cfg.normalized_run_name(), **self.cfg.extra_args},
        )
        self.logger.info(f"[ckpt] saved {path.name} ({tag})")
        if valid_loss is not None and valid_loss < self.best_valid:
            self.best_valid = valid_loss
            best = self.ckpt_mgr.save_best(
                model=target_model,
                optimizer=self.optimizer,
                scheduler=self.scheduler,
                step=self.global_step,
                epoch=self.epoch,
                valid_loss=valid_loss,
                args={"run_name": self.cfg.normalized_run_name(), **self.cfg.extra_args},
            )
            self.logger.info(f"[ckpt] new best: {best.name} valid_loss={valid_loss:.6f}")
        barrier()

    # ------------------------------------------------------------------
    def fit(self) -> None:
        self.model.train()
        cfg = self.cfg
        while self.global_step < cfg.max_steps:
            train_loader = self.train_loader_factory(self.epoch)
            epoch_start = time.time()
            epoch_losses: list[float] = []

            iterator: Iterable = train_loader
            if self.env.is_main:
                total = None
                try:
                    total = len(train_loader)  # type: ignore[arg-type]
                except TypeError:
                    total = None
                iterator = tqdm(
                    train_loader,
                    total=total,
                    desc=f"train[e{self.epoch}]",
                    leave=False,
                )

            for batch in iterator:
                loss_v = self._train_step(batch)
                self.global_step += 1
                self.last_train_loss = loss_v
                epoch_losses.append(loss_v)

                if self.env.is_main and isinstance(iterator, tqdm):
                    iterator.set_postfix(
                        loss=f"{loss_v:.4f}",
                        lr=f"{self.scheduler.current_lr():.2e}",
                        step=self.global_step,
                    )

                if self.env.is_main and self._jsonl and (self.global_step % 50 == 0):
                    self._jsonl.log({
                        "phase": "train",
                        "step": self.global_step,
                        "epoch": self.epoch,
                        "loss": loss_v,
                        "lr": self.scheduler.current_lr(),
                    })

                valid_loss: float | None = None
                if self._should_validate():
                    valid_loss = self._validate()

                if self._should_save():
                    self._save(tag="step", valid_loss=valid_loss)

                if self.global_step >= cfg.max_steps:
                    break

            epoch_elapsed = time.time() - epoch_start
            mean_epoch_loss = float(sum(epoch_losses) / max(1, len(epoch_losses)))
            mean_epoch_loss = all_reduce_mean(mean_epoch_loss)
            if self.env.is_main:
                self.logger.info(
                    f"[epoch] {self.epoch} done step={self.global_step} "
                    f"train_loss={mean_epoch_loss:.6f} elapsed={epoch_elapsed:.1f}s"
                )
                if self._jsonl:
                    self._jsonl.log({
                        "phase": "epoch",
                        "epoch": self.epoch,
                        "step": self.global_step,
                        "train_loss": mean_epoch_loss,
                        "elapsed_s": epoch_elapsed,
                    })

            self.epoch += 1

            valid_loss: float | None = None
            if cfg.validate_every_epochs and (self.epoch % cfg.validate_every_epochs) == 0:
                valid_loss = self._validate()
            if cfg.save_every_epochs and (self.epoch % cfg.save_every_epochs) == 0:
                self._save(tag="epoch", valid_loss=valid_loss)

        # Final save if not already done on the last step.
        self._save(tag="final", valid_loss=None)
        if self._jsonl:
            self._jsonl.close()
        cleanup_dist()
