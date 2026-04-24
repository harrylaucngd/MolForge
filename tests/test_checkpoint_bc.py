"""Pre-refactor ``.pth`` files carried only {model_state_dict, optim_state_dict,
loss}. load_checkpoint must continue to accept that schema."""

from __future__ import annotations

from pathlib import Path

import torch

from molforge.models.transformer import Transformer
from molforge.training.checkpointing import load_checkpoint, save_checkpoint


def _small_model() -> Transformer:
    torch.manual_seed(1)
    return Transformer(src_vocab_size=16, trg_vocab_size=16, src_seq_len=8, trg_seq_len=8, legacy_pe=False)


def test_new_schema_round_trip(tmp_path: Path) -> None:
    m = _small_model()
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    ckpt = tmp_path / "out.pth"
    save_checkpoint(ckpt, model=m, optimizer=opt, global_step=42, epoch=3, loss=0.5)

    m2 = _small_model()
    opt2 = torch.optim.Adam(m2.parameters(), lr=1e-3)
    rep = load_checkpoint(ckpt, model=m2, optimizer=opt2, map_location="cpu")
    assert rep.model_loaded
    assert rep.optimizer_loaded
    assert rep.global_step == 42
    assert rep.epoch == 3


def test_legacy_schema_loads_model_only(tmp_path: Path) -> None:
    m = _small_model()
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)

    # Simulate the pre-refactor format with a stray ``module.`` prefix
    # (as DDP-wrapped saves used to produce).
    legacy = {
        "model_state_dict": {f"module.{k}": v for k, v in m.state_dict().items()},
        "optim_state_dict": opt.state_dict(),
        "loss": 1.234,
    }
    p = tmp_path / "legacy.pth"
    torch.save(legacy, p)

    m2 = _small_model()
    rep = load_checkpoint(p, model=m2, map_location="cpu")
    assert rep.model_loaded
    assert not rep.optimizer_loaded  # we didn't pass an optimizer
    assert rep.global_step == 0  # missing field, defaulted
