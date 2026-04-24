"""Shared test fixtures: tiny SentencePiece models + .train fixture file."""

from __future__ import annotations

from pathlib import Path

import pytest

FIXTURE_LINES = [
    "C C O\t0 42 170 300 1024 2048",
    "C N 1 C = C N = C 1\t17 42 100 233 588 1024 2040",
    "C ( = O ) O\t5 17 100 233 1000 3999",
    "C C\t17 42",
    "O = C = O\t0 33 77 99 1024",
    "N # C\t1 58 99 400",
    "C 1 C C C C C 1\t42 123 233 500 700 900",
    "C C ( = O ) O\t1 17 42 77 99 123 233",
]


def _train_tiny_sp(text_file: Path, prefix: Path, vocab_size: int) -> None:
    import sentencepiece as spm

    spm.SentencePieceTrainer.Train(
        input=str(text_file),
        model_prefix=str(prefix),
        vocab_size=vocab_size,
        character_coverage=1.0,
        model_type="word",
        pad_id=0, bos_id=1, eos_id=2, unk_id=3,
    )


@pytest.fixture(scope="session")
def tmp_fixture_dir(tmp_path_factory) -> Path:
    d = tmp_path_factory.mktemp("molforge_fixtures")
    return d


@pytest.fixture(scope="session")
def train_file(tmp_fixture_dir) -> Path:
    path = tmp_fixture_dir / "tiny.morgan4096.smiles.train"
    path.write_text("\n".join(FIXTURE_LINES) + "\n", encoding="utf-8")
    # Repeat the fixture to have enough lines for DDP-like shard tests.
    repeated = (path.read_text() * 8)
    path.write_text(repeated, encoding="utf-8")
    return path


@pytest.fixture(scope="session")
def sp_bundle_prefixes(tmp_fixture_dir, train_file) -> tuple[Path, Path]:
    """Train tiny SentencePiece models on the fixture. Returns (src_prefix, trg_prefix)."""
    sp_dir = tmp_fixture_dir / "sp"
    sp_dir.mkdir(exist_ok=True)

    src_txt = sp_dir / "src.txt"
    trg_txt = sp_dir / "trg.txt"
    with open(train_file, encoding="utf-8") as f:
        with open(src_txt, "w", encoding="utf-8") as sfh, open(trg_txt, "w", encoding="utf-8") as tfh:
            for line in f:
                trg, src = line.rstrip("\n").split("\t")
                sfh.write(src + "\n")
                tfh.write(trg + "\n")

    src_prefix = sp_dir / "src_vocab_sp"
    trg_prefix = sp_dir / "trg_vocab_sp"

    def _unique_token_count(path: Path) -> int:
        toks: set[str] = set()
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                toks.update(line.split())
        return len(toks)

    # SentencePiece refuses vocab_size > unique_pieces + reserved_ids; size to
    # the fixture so the test stays robust to fixture edits.
    src_vocab = _unique_token_count(src_txt) + 4
    trg_vocab = _unique_token_count(trg_txt) + 4
    _train_tiny_sp(src_txt, src_prefix, vocab_size=src_vocab)
    _train_tiny_sp(trg_txt, trg_prefix, vocab_size=trg_vocab)
    return src_prefix, trg_prefix
