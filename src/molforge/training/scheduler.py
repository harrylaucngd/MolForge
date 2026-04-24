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

from ..config.defaults import noam_cycle_default, noam_factor_default, noam_warmup_default


class NoamWithRestarts:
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
    Intentionally does NOT subclass ``torch.optim.lr_scheduler._LRScheduler``
    because that base class advances its own counter inside ``__init__``,
    which would diverge from the historical ``CustomOptim`` semantics that
    callers (and our resume tests) depend on. The interface
    (``step``/``state_dict``/``load_state_dict``) is identical to what
    :class:`Trainer` and :func:`load_checkpoint` need.

    The internal counter advances by 1 per call to :meth:`step` (i.e. per
    optimizer step). The first ``step()`` increments the counter from
    ``base_step`` to ``base_step + 1`` and then sets each parameter
    group's ``lr`` to ``rate(base_step + 1)``.
    """

    def __init__(
        self,
        optimizer: Optimizer,
        factor: float = noam_factor_default,
        warmup: int = noam_warmup_default,
        cycle_len: int | None = noam_cycle_default,
        base_step: int = 0,
    ) -> None:
        self.optimizer = optimizer
        self.factor = float(factor)
        self.warmup = int(warmup)
        self.cycle_len = int(cycle_len) if cycle_len else 0
        # Two counters:
        #   `_step_count`  -- 1-indexed external "this is my Nth step()" counter,
        #                     used as the reset gate.
        #   `_internal_step` -- the value driving the LR; tracks _step_count
        #                       except that it drops to (warmup-1) on a cycle
        #                       boundary.
        self._step_count = int(base_step)
        self._internal_step = int(base_step)
        # Set each param group's LR to the rate at base_step so callers that
        # read `optimizer.param_groups[0]['lr']` before the first `step()` see
        # a sane value rather than whatever Adam was constructed with.
        rate0 = self._rate(self._internal_step)
        for pg in self.optimizer.param_groups:
            pg["lr"] = rate0

    # ------------------------------------------------------------------
    def _rate(self, step: int) -> float:
        if step <= 0:
            return 0.0
        return self.factor * min(1.0, step / max(1, self.warmup)) / max(step, self.warmup)

    def get_lr(self) -> list[float]:
        rate = self._rate(self._internal_step)
        return [rate for _ in self.optimizer.param_groups]

    # ------------------------------------------------------------------
    def step(self, _unused: Any = None) -> None:
        """Advance one optimizer step.

        Reproduces the historical ``CustomOptim`` cycle semantics
        bit-for-bit: increment the internal counter, then -- if the
        EXTERNAL call-count immediately *before* this call is a positive
        multiple of ``cycle_len`` -- reset the internal counter to
        ``warmup - 1``.

        In MolForge's historical ``train.py`` loop::

            for batch in loader:
                optim.step(_step)   # passes the count-so-far, lagged by 1
                _step += 1

        the gate ``i % 50000 == 0 and i > 0`` therefore fires on the
        50001st, 100001st, ... call. We replicate that exactly so a model
        resumed from a pre-refactor checkpoint sees identical LR values.
        """
        external_i = self._step_count  # value the old gate would have seen
        self._internal_step += 1
        if (
            self.cycle_len > 0
            and external_i > 0
            and external_i % self.cycle_len == 0
        ):
            self._internal_step = max(0, self.warmup - 1)
        self._step_count += 1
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
            "step_count": self._step_count,
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        self.factor = float(state_dict["factor"])
        self.warmup = int(state_dict["warmup"])
        self.cycle_len = int(state_dict["cycle_len"])
        self._internal_step = int(state_dict["internal_step"])
        # Older snapshots may not have step_count; default to internal so the
        # next reset fires `cycle_len` steps from now.
        self._step_count = int(state_dict.get("step_count", self._internal_step))

    # Convenience
    @property
    def internal_step(self) -> int:
        return self._internal_step

    def current_lr(self) -> float:
        return self._rate(self._internal_step)
