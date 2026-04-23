#!/usr/bin/env python3
"""
Convert Parquet (column: smiles) to MolForge training TSV:
  <space-separated SMILES tokens>\\t<space-separated Morgan on-bit indices>

Matches data/combined.morgan4096.smiles.train convention:
  - RDKit Morgan fingerprint: radius=2, nBits=4096
  - Target tokens: same regex as utils.smiles_tokenizer (canonical MolToSmiles)
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

# Same pattern as utils.smiles_tokenizer
_SMILES_RE = re.compile(
    r"(\[[^\]]+]|Br?|Cl?|N|O|S|P|F|I|b|c|n|o|s|p|\(|\)|\.|=|#|-|\+|\\\\|\/|:|~|@|\?|>|\*|\$|\%[0-9]{2}|[0-9])"
)


def spaced_smiles_from_canonical(can_smi: str) -> str | None:
    tokens = _SMILES_RE.findall(can_smi)
    if "".join(tokens) != can_smi:
        return None
    return " ".join(tokens)


def smiles_to_train_line(smi: str) -> str | None:
    mol = Chem.MolFromSmiles(smi, sanitize=True)
    if mol is None:
        return None
    can = Chem.MolToSmiles(mol)
    trg = spaced_smiles_from_canonical(can)
    if trg is None:
        return None
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=4096)
    on = sorted(fp.GetOnBits())
    src = " ".join(str(i) for i in on)
    return f"{trg}\t{src}\n"


def process_chunk(rows: list[str]) -> tuple[list[str], int]:
    """Return lines and invalid count."""
    RDLogger.DisableLog("rdApp.*")
    out: list[str] = []
    bad = 0
    for smi in rows:
        if smi is None:
            bad += 1
            continue
        line = smiles_to_train_line(str(smi).strip())
        if line is None:
            bad += 1
            continue
        out.append(line)
    return out, bad


DEFAULT_PARQUETS = [
    "3M_exclude_exact.parquet",
    "3M_exclude_tani030.parquet",
    "3M_exclude_tani040.parquet",
    "3M_exclude_tani050.parquet",
    "3M_exclude_tani060.parquet",
    "3M_exclude_tani070.parquet",
    "3M_exclude_tani080.parquet",
    "3M_include_all.parquet",
    "3M_include_half.parquet",
    "3M_include_reinforce.parquet",
]


def default_out_name(parquet_name: str) -> str:
    stem = Path(parquet_name).stem
    return f"{stem}.morgan4096.smiles.train"


def run_one(
    data_dir: Path,
    parquet_name: str,
    out_path: Path | None,
    workers: int,
) -> None:
    import pyarrow.parquet as pq

    inp = data_dir / parquet_name
    if not inp.is_file():
        raise FileNotFoundError(inp)
    if out_path is None:
        out_path = data_dir / default_out_name(parquet_name)

    print(f"[{parquet_name}] -> {out_path}", flush=True)
    col = pq.read_table(inp, columns=["smiles"])["smiles"].to_pylist()
    n = len(col)
    print(f"  rows: {n}, workers: {workers}", flush=True)

    if workers <= 1:
        lines, bad = process_chunk(col)
    else:
        chunk_size = max(1, (n + workers - 1) // workers)
        chunks: list[list[str]] = [col[i : i + chunk_size] for i in range(0, n, chunk_size)]
        lines = []
        bad = 0
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for part, b in ex.map(process_chunk, chunks, chunksize=1):
                lines.extend(part)
                bad += b

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.writelines(lines)
    os.replace(tmp, out_path)
    print(f"  wrote {len(lines)} lines, skipped {bad} invalid", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--data-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "data",
    )
    p.add_argument(
        "--input",
        type=str,
        default=None,
        help="Single parquet filename under data-dir (default: all 10 3M_*.parquet)",
    )
    p.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output .train path (default: data-dir/<stem>.morgan4096.smiles.train)",
    )
    p.add_argument(
        "--workers",
        type=int,
        default=max(1, (os.cpu_count() or 8) // 2),
        help="Process workers for RDKit (default: half of CPUs)",
    )
    args = p.parse_args()

    data_dir = args.data_dir.resolve()
    if args.input:
        names = [args.input]
    else:
        names = DEFAULT_PARQUETS

    if args.output is not None and len(names) > 1:
        print("Ignoring --output when converting multiple files.", file=sys.stderr)
    for name in names:
        out = args.output if len(names) == 1 else None
        run_one(data_dir, name, out, args.workers)


if __name__ == "__main__":
    main()
