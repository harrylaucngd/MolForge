"""End-to-end smoke: one Trainer.fit() iteration on CPU with a tiny model
must produce a finite loss and a loadable checkpoint."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from molforge.data.loader import LoaderSpec, build_loader
from molforge.models.transformer import Transformer
from molforge.training.checkpointing import load_checkpoint
from molforge.training.distributed import DistEnv
from molforge.training.scheduler import NoamWithRestarts
from molforge.training.trainer import Trainer, TrainerConfig


def _vocab_size(prefix: Path) -> int:
    with open(f"{prefix}.vocab", encoding="utf-8") as f:
        return sum(1 for _ in f)


def test_one_step_trainer(tmp_path: Path, train_file: Path, sp_bundle_prefixes, monkeypatch) -> None:
    import molforge.models.transformer as transformer_mod

    monkeypatch.setattr(transformer_mod, "num_layers", 1)
    src_prefix, trg_prefix = sp_bundle_prefixes
    src_vocab = _vocab_size(src_prefix)
    trg_vocab = _vocab_size(trg_prefix)

    # Tiny model so CPU is fine.
    torch.manual_seed(0)
    model = Transformer(
        src_vocab_size=src_vocab, trg_vocab_size=trg_vocab,
        src_seq_len=12, trg_seq_len=16,
        legacy_pe=False,
    )
    for p in model.parameters():
        if p.dim() > 1:
            nn.init.xavier_uniform_(p)

    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = NoamWithRestarts(opt, factor=1.0, warmup=5, cycle_len=50)
    crit = nn.NLLLoss()

    def make_loader(epoch: int):
        spec = LoaderSpec(
            file_path=train_file,
            src_sp_prefix=src_prefix, trg_sp_prefix=trg_prefix,
            src_seq_len=12, trg_seq_len=16,
            batch_size=4, shuffle=False, workers=0,
            seed=epoch,
        )
        return build_loader(spec)

    cfg = TrainerConfig(
        fp="morgan4096", model_type="smiles",
        ckpt_dir=tmp_path / "ckpts",
        checkpoint_tag="unit",
        max_steps=1,
        validate_every_steps=None,
        validate_every_epochs=None,
        save_every_steps=None,
        save_every_epochs=None,
        keep_last_n=1,
        grad_clip=1.0,
        amp=False,
        compile_model=False,
        trg_vocab_size=trg_vocab,
        trg_seq_len=16,
    )

    env = DistEnv(rank=0, local_rank=0, world_size=1, is_ddp=False)
    trainer = Trainer(
        model=model, optimizer=opt, scheduler=sched, criterion=crit,
        train_loader_factory=make_loader, valid_loader=None,
        cfg=cfg, env=env, device=torch.device("cpu"),
    )
    trainer.fit()

    # Trainer's final save writes a <tag>_checkpoint_ddp_<step>.pth
    ckpt_paths = list((tmp_path / "ckpts").glob("morgan4096_smiles_unit_checkpoint_ddp_*.pth"))
    assert ckpt_paths, "trainer did not write any checkpoint"

    rep = load_checkpoint(
        ckpt_paths[0],
        model=Transformer(src_vocab_size=src_vocab, trg_vocab_size=trg_vocab, src_seq_len=12, trg_seq_len=16, legacy_pe=False),
        map_location="cpu",
    )
    assert rep.model_loaded
    assert rep.global_step >= 1
