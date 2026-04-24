"""Smoke-test the Parquet -> train-line conversion on a few molecules.

Requires RDKit; the test skips cleanly if RDKit isn't installed."""

from __future__ import annotations

import pytest

rdkit = pytest.importorskip("rdkit")


def test_smiles_to_train_line_roundtrip() -> None:
    from molforge.data.conversion.parquet_to_train import smiles_to_train_line
    from molforge.utils.misc import smiles_tokenizer

    for smi in ["CCO", "c1ccncc1", "CC(=O)Oc1ccccc1C(=O)O"]:
        line = smiles_to_train_line(smi)
        assert line is not None
        trg, src = line.rstrip("\n").split("\t")
        # Target tokens must round-trip.
        joined = trg.replace(" ", "")
        assert smiles_tokenizer(joined) == trg.split(" ")
        # Source must be a sorted ascending list of non-negative integers.
        ids = list(map(int, src.split()))
        assert ids == sorted(ids)
        assert all(0 <= i < 4096 for i in ids)


def test_smiles_to_train_line_rejects_invalid() -> None:
    from molforge.data.conversion.parquet_to_train import smiles_to_train_line
    assert smiles_to_train_line("not a smiles string") is None
    assert smiles_to_train_line("") is None
