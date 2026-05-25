"""Canonical SMILES / parquet conversion helpers."""

from __future__ import annotations

import argparse
from pathlib import Path

from ...utils.misc import smiles_tokenizer


def spaced_smiles_from_canonical(smi: str) -> str | None:
    try:
        return " ".join(smiles_tokenizer(smi))
    except Exception:
        return None


def smiles_to_train_line(smi: str, *, n_bits: int = 4096) -> str | None:
    if not smi:
        return None
    try:
        from rdkit import Chem, RDLogger
        from rdkit.Chem import AllChem

        RDLogger.DisableLog("rdApp.*")
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            return None
        canonical = Chem.MolToSmiles(mol)
        spaced = spaced_smiles_from_canonical(canonical)
        if spaced is None:
            return None
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=n_bits)
        bits = " ".join(str(i) for i in sorted(fp.GetOnBits()))
        return f"{spaced}\t{bits}\n"
    except Exception:
        return None


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(add_help=True)
    p.add_argument("--data-dir", type=str, default=".")
    p.add_argument("--input", required=True)
    p.add_argument("--output", type=str, default=None)
    p.add_argument("--smiles-column", type=str, default="smiles")
    p.add_argument("--workers", type=int, default=1)
    return p


def main(args: argparse.Namespace) -> int:
    import pyarrow.parquet as pq

    input_path = Path(args.input)
    if not input_path.is_absolute():
        input_path = Path(args.data_dir) / input_path
    output = Path(args.output) if args.output else input_path.with_suffix(".morgan4096.smiles.train")
    table = pq.read_table(input_path, columns=[args.smiles_column])
    smiles = table[args.smiles_column].to_pylist()
    with open(output, "w", encoding="utf-8") as out:
        for smi in smiles:
            line = smiles_to_train_line(str(smi))
            if line is not None:
                out.write(line)
    return 0
