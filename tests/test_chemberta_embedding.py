from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from molforge.data.chemberta import build_embedding_loader
from molforge.data.chemberta_precompute import pool_cls_mean, write_shard
from molforge.models.chemberta import ChemBERTaEmbeddingTransformer
from molforge.training.checkpointing import load_checkpoint
from molforge.training.distributed import DistEnv
from molforge.training.scheduler import NoamWithRestarts
from molforge.training.trainer import Trainer, TrainerConfig


class _TinyEmbeddingModel(nn.Module):
    def __init__(self, embedding_dim: int, trg_vocab: int) -> None:
        super().__init__()
        self.src_memory_len = 1
        self.trg_vocab_size = trg_vocab
        self.linear = nn.Linear(embedding_dim, trg_vocab)

    def forward(self, src_input, trg_input, e_mask=None, d_mask=None):
        logits = self.linear(src_input).unsqueeze(1).expand(-1, trg_input.shape[1], -1)
        return torch.log_softmax(logits, dim=-1), None


def _vocab_size(prefix: Path) -> int:
    with open(f"{prefix}.vocab", encoding="utf-8") as f:
        return sum(1 for _ in f)


def _write_manifest(tmp_path: Path, embeddings: np.ndarray, targets: list[str]) -> Path:
    tmp_path.mkdir(parents=True, exist_ok=True)
    meta = write_shard(
        tmp_path,
        rank=0,
        shard_index=0,
        embeddings=embeddings,
        targets=targets,
        line_ids=list(range(len(targets))),
        metadata={
            "input": "tiny.tsv",
            "hf_model": "fake",
            "pooling": "cls_mean",
            "dtype": "float16",
            "max_length": 512,
            "embedding_dim": int(embeddings.shape[1]),
        },
    )
    manifest = {
        "format": "molforge_chemberta_embeddings_v1",
        "embedding_dim": int(embeddings.shape[1]),
        "num_samples": len(targets),
        "pooling": "cls_mean",
        "dtype": "float16",
        "shards": [meta],
    }
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return path


def test_cls_mean_pooling_masks_padding() -> None:
    hidden = torch.tensor(
        [
            [[1.0, 10.0], [3.0, 30.0], [9.0, 90.0]],
            [[2.0, 20.0], [4.0, 40.0], [6.0, 60.0]],
        ]
    )
    mask = torch.tensor([[1, 1, 0], [1, 1, 1]])
    pooled = pool_cls_mean(hidden, mask)
    expected = torch.tensor(
        [
            [1.0, 10.0, 2.0, 20.0],
            [2.0, 20.0, 4.0, 40.0],
        ]
    )
    assert torch.allclose(pooled, expected)


def test_embedding_manifest_loader_and_ddp_partition(
    tmp_path: Path,
    sp_bundle_prefixes: tuple[Path, Path],
) -> None:
    _src_prefix, trg_prefix = sp_bundle_prefixes
    embeddings = np.arange(8 * 6, dtype=np.float16).reshape(8, 6)
    targets = ["C C O", "C C", "O = C = O", "N # C", "C C O", "C C", "O = C = O", "N # C"]
    manifest = _write_manifest(tmp_path, embeddings, targets)

    seen = []
    for rank in range(2):
        loader = build_embedding_loader(
            manifest,
            trg_prefix,
            trg_seq_len=12,
            batch_size=4,
            rank=rank,
            world_size=2,
            is_ddp=True,
            shuffle=False,
            workers=0,
        )
        for batch in loader:
            seen.extend(batch[0][:, 0].tolist())
    assert sorted(seen) == sorted(float(i * 6) for i in range(8))


def test_one_step_chemberta_embedding_trainer(
    tmp_path: Path,
    sp_bundle_prefixes: tuple[Path, Path],
) -> None:
    _src_prefix, trg_prefix = sp_bundle_prefixes
    trg_vocab = _vocab_size(trg_prefix)
    embeddings = np.random.default_rng(0).normal(size=(2, 12)).astype(np.float16)
    targets = ["C C O", "C C"]
    manifest = _write_manifest(tmp_path / "emb", embeddings, targets)

    model = _TinyEmbeddingModel(embedding_dim=12, trg_vocab=trg_vocab)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = NoamWithRestarts(opt, factor=1.0, warmup=5, cycle_len=50)

    def make_loader(epoch: int):
        return build_embedding_loader(
            manifest,
            trg_prefix,
            trg_seq_len=16,
            batch_size=1,
            rank=0,
            world_size=1,
            is_ddp=False,
            shuffle=False,
            workers=0,
            seed=epoch,
        )

    cfg = TrainerConfig(
        fp="chemberta",
        model_type="smiles",
        ckpt_dir=tmp_path / "ckpts",
        checkpoint_tag="unit",
        max_steps=1,
        validate_every_steps=None,
        validate_every_epochs=None,
        save_every_steps=None,
        save_every_epochs=None,
        keep_last_n=1,
        amp=False,
        trg_vocab_size=trg_vocab,
        trg_seq_len=16,
        src_kind="embedding",
        src_memory_len=1,
    )
    trainer = Trainer(
        model=model,
        optimizer=opt,
        scheduler=sched,
        criterion=nn.NLLLoss(),
        train_loader_factory=make_loader,
        valid_loader=None,
        cfg=cfg,
        env=DistEnv(),
        device=torch.device("cpu"),
    )
    trainer.fit()
    ckpts = list((tmp_path / "ckpts").glob("chemberta_smiles_unit_checkpoint_ddp_*.pth"))
    assert ckpts
    rep = load_checkpoint(
        ckpts[0],
        model=_TinyEmbeddingModel(embedding_dim=12, trg_vocab=trg_vocab),
        map_location="cpu",
    )
    assert rep.model_loaded


def test_chemberta_embedding_model_forward_shape(
    sp_bundle_prefixes: tuple[Path, Path],
    monkeypatch,
) -> None:
    import molforge.models.transformer as transformer_mod

    monkeypatch.setattr(transformer_mod, "num_layers", 1)
    _src_prefix, trg_prefix = sp_bundle_prefixes
    model = ChemBERTaEmbeddingTransformer(
        trg_vocab_size=_vocab_size(trg_prefix),
        trg_seq_len=8,
        embedding_dim=12,
        src_memory_len=1,
        legacy_pe=False,
    )
    src = torch.zeros(2, 12)
    trg = torch.ones(2, 8, dtype=torch.long)
    out, attn = model(src, trg)
    assert out.shape == (2, 8, _vocab_size(trg_prefix))
    assert attn is not None
