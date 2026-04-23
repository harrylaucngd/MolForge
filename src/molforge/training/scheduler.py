"""Learning-rate schedulers for MolForge.

The one historically used is an unusual Noam-style schedule with a hard
restart every 50k optimizer steps. This module ports it as a
``torch.optim.lr_scheduler._LRScheduler`` so all state is
checkpoint-restorable (the old ``CustomOptim`` dropped its internal step
counter on resume).

``NoamWithRestarts.get_lr()`` reproduces the original formula exactly::

    rate(step) = factor * min(1, step/warmup) / max(step, warmup)
    # step is reset to (warmup - 1) every `cycle_len` optimizer steps.
"""

from __future__ import annotations

from typing import Any

from torch.optim import Optimizer
from torch.optim.lr_scheduler import _LRScheduler

from ..config.defaults import noam_cycle_default, noam_factor_default, noam_warmup_default


class NoamWithRestarts(_LRScheduler):
    """Scaled-Noam schedule with periodic hard restarts.

    Parameters
    ----------
    optimizer:
        The optimizer to drive.
    factor:
        Peak LR multiplier (historically 5).
    warmup:
        Linear warmup length in optimizer steps (historically 5000).
    cycle_len:
        Number of optimizer steps between restarts. Set to 0 or None to
        disable restarts (pure Noam). Historical value is 50000.
    base_step:
        Starting value of the internal counter; useful when resuming from
        an older checkpoint that doesn't record the scheduler state.

    Notes
    -----
    The internal counter advances by 1 per call to :meth:`step` (i.e. per
    optimizer step). Calling ``step(epoch)`` with an explicit epoch is
    *not* supported here -- use :meth:`load_state_dict` to reset state.
    """

    def __init__(
        self,
        optimizer: Optimizer,
        factor: float = noam_factor_default,
        warmup: int = noam_warmup_default,
        cycle_len: int | None = noam_cycle_default,
        base_step: int = 0,
    ) -> None:
        self.factor = float(factor)
        self.warmup = int(warmup)
        self.cycle_len = int(cycle_len) if cycle_len else 0
        self._internal_step = int(base_step)
        super().__init__(optimizer, last_epoch=-1)

    # ------------------------------------------------------------------
    def _rate(self, step: int) -> float:
        return self.factor * min(1.0, step / max(1, self.warmup)) / max(step, self.warmup)

    def get_lr(self) -> list[float]:  # type: ignore[override]
        rate = self._rate(self._internal_step)
        return [rate for _ in self.base_lrs]

    # ------------------------------------------------------------------
    def step(self, _unused: Any = None) -> None:  # type: ignore[override]
        """Advance one optimizer step.

        Matches the historical ``CustomOptim.rate(i)`` semantics:
        ``_internal_step`` is incremented first, then a hard restart resets
        it to ``warmup - 1`` every ``cycle_len`` optimizer steps.
        """
        self._internal_step += 1
        if self.cycle_len and self._internal_step > 0 and (self._internal_step % self.cycle_len) == 0:
            self._internal_step = max(0, self.warmup - 1)
        rate = self._rate(self._internal_step)
        for pg in self.optimizer.param_groups:
            pg["lr"] = rate

    # ------------------------------------------------------------------
    def state_dict(self) -> dict[str, Any]:
        return {
            "factor": self.factor,
            "warmup": self.warmup,
            "cycle_len": self.cycle_len,
            "internal_step": self._internal_step,
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:  # type: ignore[override]
        self.factor = float(state_dict["factor"])
        self.warmup = int(state_dict["warmup"])
        self.cycle_len = int(state_dict["cycle_len"])
        self._internal_step = int(state_dict["internal_step"])

    # Convenience
    @property
    def internal_step(self) -> int:
        return self._internal_step

    def current_lr(self) -> float:
        return self._rate(self._internal_step)
