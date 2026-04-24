"""The MolForge SMILES regex must be a lossless tokenizer on the historical
molecule corpus. It is also used (verbatim) inside the conversion scripts,
so drift here would silently corrupt data preprocessing."""

from __future__ import annotations

import pytest

from molforge.utils.misc import smiles_tokenizer

SAMPLES = [
    "CCO",
    "Brc1ccc(Cl)cc1",
    "CC(C)C[C@H]1C(=O)O[C@@H](C(=O)N([C@H](C(=O)O[C@@H](C(=O)N([C@H](C(=O)O[C@@H](C(=O)N1C)C(C)C)CC(C)C)C)C(C)C)CC(C)C)C)C(C)C",
    "CC(=O)Oc1ccccc1C(=O)O",
    "N#CCCN1CCN(S(=O)(=O)c2c(Cl)cccc2Cl)CC1",
    "CC1=CC=C(C=C1)S(=O)(=O)N",
    "O=C1N=c2cc[nH]c2=Nc1N",
    "c1ccccc1",
    "C1CCCCC1",
    "CC[C@@H](C)[C@@H]([C@H](C[C@@H](C)C[C@@H](CCCCCC[C@@H]([C@@H](C)N)O)O)OC(=O)CC(CC(=O)O)C(=O)O)OC(=O)CC(CC(=O)O)C(=O)O",
]


@pytest.mark.parametrize("smi", SAMPLES)
def test_smiles_tokenizer_is_lossless(smi: str) -> None:
    tokens = smiles_tokenizer(smi)
    assert "".join(tokens) == smi
    assert all(tokens)  # no empty tokens


def test_smiles_tokenizer_matches_data_conversion_regex() -> None:
    """Conversion scripts keep their own copy of the regex -- make sure
    both copies agree on a handful of samples."""
    from molforge.data.conversion.parquet_to_train import spaced_smiles_from_canonical

    for smi in SAMPLES:
        spaced = spaced_smiles_from_canonical(smi)
        assert spaced is not None, smi
        assert spaced.replace(" ", "") == smi
        assert spaced.split(" ") == smiles_tokenizer(smi)
