"""NoamWithRestarts must reproduce the historical CustomOptim.rate formula
bit-for-bit, and survive a state_dict round-trip."""

from __future__ import annotations

import torch

from molforge.training.scheduler import NoamWithRestarts


def _historical_rate(step: int, factor: float, warmup: int, cycle: int) -> tuple[int, float]:
    """Reference: exact transcription of the pre-refactor CustomOptim.rate
    semantics, including the lagged external-counter gate that fires the
    cycle restart on the 50001st / 100001st / ... call.

    Returns ``(internal_step, rate)`` after ``step`` calls, starting from 0.
    """
    internal = 0
    rate = 0.0
    external_i = 0
    for _ in range(step):
        # The historical loop was:  optim.step(_step); _step += 1, with
        # _step starting at 0, so the i-th call passed the (i-1)-th
        # value of the counter.
        internal += 1
        if external_i > 0 and (external_i % cycle) == 0:
            internal = warmup - 1
        external_i += 1
        rate = factor * min(1.0, internal / warmup) / max(internal, warmup)
    return internal, rate


def test_noam_restarts_matches_historical_formula() -> None:
    opt = torch.optim.Adam([torch.zeros(1, requires_grad=True)], lr=1.0)
    sched = NoamWithRestarts(opt, factor=5.0, warmup=5000, cycle_len=50_000)
    # Sweep to the first restart boundary and a bit past.
    for step in [1, 10, 100, 5000, 10_000, 49_999, 50_000, 50_001, 55_000, 100_000]:
        opt2 = torch.optim.Adam([torch.zeros(1, requires_grad=True)], lr=1.0)
        s2 = NoamWithRestarts(opt2, factor=5.0, warmup=5000, cycle_len=50_000)
        for _ in range(step):
            s2.step()
        ref_internal, ref_rate = _historical_rate(step, 5.0, 5000, 50_000)
        assert s2.internal_step == ref_internal, (step, s2.internal_step, ref_internal)
        assert abs(s2.current_lr() - ref_rate) < 1e-12, (step, s2.current_lr(), ref_rate)


def test_noam_restarts_state_dict_round_trip() -> None:
    opt = torch.optim.Adam([torch.zeros(1, requires_grad=True)], lr=1.0)
    s = NoamWithRestarts(opt, factor=5.0, warmup=5000, cycle_len=50_000)
    for _ in range(12_345):
        s.step()
    snap = s.state_dict()
    lr_before = s.current_lr()
    internal_before = s.internal_step

    opt2 = torch.optim.Adam([torch.zeros(1, requires_grad=True)], lr=1.0)
    s2 = NoamWithRestarts(opt2, factor=1.0, warmup=1, cycle_len=1)
    s2.load_state_dict(snap)
    assert s2.internal_step == internal_before
    assert s2.factor == 5.0
    assert s2.warmup == 5000
    assert s2.cycle_len == 50_000
    # Next-step parity: both schedulers must advance the same way.
    for _ in range(100):
        s.step()
        s2.step()
    assert s.internal_step == s2.internal_step
    assert abs(s.current_lr() - s2.current_lr()) < 1e-12


def test_noam_no_restart_when_cycle_disabled() -> None:
    opt = torch.optim.Adam([torch.zeros(1, requires_grad=True)], lr=1.0)
    s = NoamWithRestarts(opt, factor=2.0, warmup=100, cycle_len=0)
    for _ in range(10_000):
        s.step()
    assert s.internal_step == 10_000
