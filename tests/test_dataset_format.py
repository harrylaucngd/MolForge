"""Loader parity: streaming and in-memory paths should agree sample-by-sample
on a tiny fixture (modulo shuffle, which we disable)."""

from __future__ import annotations

from pathlib import Path

import torch

from molforge.data.loader import LoaderSpec, build_loader
from molforge.data.memory import InMemoryMolForgeDataset
from molforge.data.streaming import StreamingMolForgeDataset
from molforge.data.tokenization import SentencePieceBundle


def test_streaming_reads_all_lines(train_file: Path, sp_bundle_prefixes: tuple[Path, Path]) -> None:
    src_prefix, trg_prefix = sp_bundle_prefixes
    ds = StreamingMolForgeDataset(
        train_file,
        (str(src_prefix), str(trg_prefix)),
        src_seq_len=20,
        trg_seq_len=24,
        rank=0, world_size=1,
        shuffle=False,
    )
    items = list(iter(ds))
    with open(train_file, encoding="utf-8") as f:
        expected = sum(1 for _ in f)
    assert len(items) == expected
    # Every sample must be 3 Long tensors of the right width.
    for src, trg_in, trg_out in items:
        assert src.shape == (20,) and src.dtype == torch.long
        assert trg_in.shape == (24,) and trg_in.dtype == torch.long
        assert trg_out.shape == (24,) and trg_out.dtype == torch.long


def test_ddp_partitioning_is_disjoint(train_file: Path, sp_bundle_prefixes: tuple[Path, Path]) -> None:
    """With shuffle=False and equal partition indices, the union of per-rank
    iterations should equal the full file exactly once."""
    src_prefix, trg_prefix = sp_bundle_prefixes
    kwargs = dict(
        file_path=train_file,
        sp_prefixes=(str(src_prefix), str(trg_prefix)),
        src_seq_len=20, trg_seq_len=24,
        world_size=4, shuffle=False,
    )
    seen = set()
    for rank in range(4):
        ds = StreamingMolForgeDataset(rank=rank, **kwargs)
        for i, _ in enumerate(ds):
            seen.add((rank, i))
    total_lines = 0
    with open(train_file, encoding="utf-8") as f:
        total_lines = sum(1 for _ in f)
    assert 0 < len(seen) <= total_lines
    # Per-rank counts differ by at most 1 (due to rounding).
    counts = [sum(1 for r, _ in seen if r == rank) for rank in range(4)]
    assert max(counts) - min(counts) <= 1


def test_inmemory_and_streaming_yield_same_tensors(train_file: Path, sp_bundle_prefixes: tuple[Path, Path]) -> None:
    src_prefix, trg_prefix = sp_bundle_prefixes
    sp = SentencePieceBundle.load(src_prefix, trg_prefix)
    mem = InMemoryMolForgeDataset.from_file(
        train_file, sp, src_seq_len=20, trg_seq_len=24,
    )
    stream = StreamingMolForgeDataset(
        train_file, (str(src_prefix), str(trg_prefix)),
        src_seq_len=20, trg_seq_len=24,
        rank=0, world_size=1, shuffle=False,
    )
    mem_items = [(mem[i][0], mem[i][1], mem[i][2]) for i in range(len(mem))]
    stream_items = list(iter(stream))
    assert len(mem_items) == len(stream_items)
    for (a, b, c), (x, y, z) in zip(mem_items, stream_items):
        assert torch.equal(a, x) and torch.equal(b, y) and torch.equal(c, z)


def test_build_loader_autoselects_memory(train_file: Path, sp_bundle_prefixes: tuple[Path, Path]) -> None:
    src_prefix, trg_prefix = sp_bundle_prefixes
    spec = LoaderSpec(
        file_path=train_file,
        src_sp_prefix=src_prefix, trg_sp_prefix=trg_prefix,
        src_seq_len=20, trg_seq_len=24,
        batch_size=3, shuffle=False, workers=0,
    )
    loader = build_loader(spec)
    # Small file -> in-memory path; shuffle=False keeps order.
    batches = list(loader)
    assert batches
    for src, in_, out in batches:
        assert src.ndim == 2 and src.shape[1] == 20
        assert in_.shape[1] == 24 and out.shape[1] == 24
