#!/usr/bin/env python3
"""
Stream-convert FRIGID SAFE shard parquets to MolForge training TSV files.

Input layout:
  <root>/ds_10M_exclude_exact/
      train-00000-of-00005.parquet   (column: 'input', SAFE strings)
      train-00001-of-00005.parquet
      ...
  <root>/ds_50M_include_all/
      train-00000-of-00025.parquet
      ...

Output per dataset:
  <out_dir>/ds_10M_exclude_exact.morgan4096.smiles.train

Output line format (matches MolForge loader in utils.py):
  <space-separated SMILES tokens>TAB<space-separated Morgan on-bit indices>

Conversion semantics:
  1. SAFE decode via safe.decode(fix=True, canonical=True, ignore_errors=True).
  2. If decoded SMILES contains '.', keep the largest fragment (by character length).
     This matches FRIGID's Sampler.generate post-processing.
  3. Canonicalize the resulting SMILES again via RDKit.
  4. Tokenize with the same regex as utils.smiles_tokenizer; skip if tokens do not
     reconstruct the canonical string.
  5. Compute Morgan fingerprint (radius=2, nBits=4096); emit sorted on-bit indices.

Shards are processed sequentially (to limit NFS I/O and RAM); worker parallelism
is used inside each shard's chunk via ProcessPoolExecutor.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import time
import json
import logging
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq
import safe as sf
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

RDLogger.DisableLog("rdApp.*")

# --------------------------------------------------------------------------- #
# SMILES tokenizer - same regex as MolForge utils.smiles_tokenizer
# --------------------------------------------------------------------------- #
_SMILES_RE = re.compile(
    r"(\[[^\]]+]|Br?|Cl?|N|O|S|P|F|I|b|c|n|o|s|p|\(|\)|\.|=|#|-|\+|\\|\/|:|~|@|\?|>|\*|\$|\%[0-9]{2}|[0-9])"
)


def _spaced_smiles(can_smi: str) -> str | None:
    tokens = _SMILES_RE.findall(can_smi)
    if "".join(tokens) != can_smi:
        return None
    return " ".join(tokens)


# --------------------------------------------------------------------------- #
# SAFE → MolForge line
# --------------------------------------------------------------------------- #
def safe_to_train_line(safe_str: str) -> str | None:
    """Convert one SAFE string to a MolForge train line, or return None."""
    # Step 1: SAFE decode, with fragment filtering (fix=True equivalent).
    safe_clean = ".".join(
        frag for frag in safe_str.split(".")
        if sf.decode(frag, ignore_errors=True) is not None
    )
    if not safe_clean:
        return None
    smiles_decoded = sf.decode(safe_clean, canonical=True, ignore_errors=True)
    if not smiles_decoded:
        return None

    # Step 2: keep largest fragment.
    if "." in smiles_decoded:
        smiles_decoded = max(smiles_decoded.split("."), key=len)

    # Step 3: RDKit re-canonicalize.
    mol = Chem.MolFromSmiles(smiles_decoded, sanitize=True)
    if mol is None:
        return None
    can = Chem.MolToSmiles(mol)
    if not can:
        return None

    # Step 4: tokenize.
    spaced = _spaced_smiles(can)
    if spaced is None:
        return None

    # Step 5: Morgan fingerprint.
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=4096)
    src = " ".join(str(b) for b in sorted(fp.GetOnBits()))
    return f"{spaced}\t{src}\n"


# --------------------------------------------------------------------------- #
# Worker function (runs in a child process)
# --------------------------------------------------------------------------- #
def _process_chunk(rows: list[str]) -> tuple[list[str], int, int]:
    """Return (lines, n_written, n_skipped)."""
    RDLogger.DisableLog("rdApp.*")
    lines: list[str] = []
    skipped = 0
    for safe_str in rows:
        if safe_str is None:
            skipped += 1
            continue
        line = safe_to_train_line(str(safe_str).strip())
        if line is None:
            skipped += 1
        else:
            lines.append(line)
    return lines, len(lines), skipped


# --------------------------------------------------------------------------- #
# Per-shard streaming writer
# --------------------------------------------------------------------------- #
def process_shard(
    shard_path: Path,
    out_fh,
    workers: int,
    batch_size: int,
    executor: ProcessPoolExecutor | None = None,
) -> tuple[int, int]:
    """
    Stream-process one parquet shard, writing lines to `out_fh`.
    Returns (n_written, n_skipped).
    """
    pf = pq.ParquetFile(shard_path)
    n_written = 0
    n_skipped = 0

    for batch in pf.iter_batches(batch_size=batch_size, columns=["input"]):
        rows = batch.column("input").to_pylist()
        if workers <= 1:
            lines, w, s = _process_chunk(rows)
            out_fh.writelines(lines)
            n_written += w
            n_skipped += s
        else:
            if executor is None:
                raise ValueError("executor must be provided when workers > 1")
            chunk = max(1, (len(rows) + workers - 1) // workers)
            chunks = [rows[i: i + chunk] for i in range(0, len(rows), chunk)]
            for lines, w, s in executor.map(_process_chunk, chunks, chunksize=1):
                out_fh.writelines(lines)
                n_written += w
                n_skipped += s

    return n_written, n_skipped


# --------------------------------------------------------------------------- #
# Per-dataset conversion
# --------------------------------------------------------------------------- #
def convert_dataset(
    ds_dir: Path,
    out_dir: Path,
    workers: int,
    batch_size: int,
    log: logging.Logger,
) -> dict:
    ds_name = ds_dir.name
    out_name = f"{ds_name}.morgan4096.smiles.train"
    out_path = out_dir / out_name
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")

    shards = sorted(ds_dir.glob("*.parquet"))
    if not shards:
        log.error(f"[{ds_name}] no parquet files found")
        return {"dataset": ds_name, "status": "error", "reason": "no_parquets"}

    total_rows = sum(pq.ParquetFile(s).metadata.num_rows for s in shards)
    log.info(f"[{ds_name}] shards={len(shards)} total_rows={total_rows} -> {out_path}")

    t0 = time.time()
    n_written_total = 0
    n_skipped_total = 0

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(tmp_path, "w", encoding="utf-8", buffering=1 << 20) as fh:
        if workers <= 1:
            for i, shard in enumerate(shards):
                t_shard = time.time()
                log.info(f"  [{ds_name}] shard {i+1}/{len(shards)}: {shard.name}")
                w, s = process_shard(shard, fh, workers, batch_size)
                n_written_total += w
                n_skipped_total += s
                elapsed = time.time() - t_shard
                log.info(f"    written={w} skipped={s} shard_time={elapsed:.1f}s")
        else:
            with ProcessPoolExecutor(max_workers=workers) as executor:
                for i, shard in enumerate(shards):
                    t_shard = time.time()
                    log.info(f"  [{ds_name}] shard {i+1}/{len(shards)}: {shard.name}")
                    w, s = process_shard(shard, fh, workers, batch_size, executor=executor)
                    n_written_total += w
                    n_skipped_total += s
                    elapsed = time.time() - t_shard
                    log.info(f"    written={w} skipped={s} shard_time={elapsed:.1f}s")

    os.replace(tmp_path, out_path)
    elapsed_total = time.time() - t0
    log.info(
        f"[{ds_name}] DONE written={n_written_total} skipped={n_skipped_total} "
        f"total_time={elapsed_total:.1f}s -> {out_name}"
    )
    return {
        "dataset": ds_name,
        "status": "ok",
        "shards": len(shards),
        "rows_read": total_rows,
        "rows_written": n_written_total,
        "rows_skipped": n_skipped_total,
        "elapsed_s": round(elapsed_total, 1),
        "output": str(out_path),
    }


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
FRIGID_DATA = Path("/nfs/ccoleylab001/liuhx25/FRIGID-eval/data")
MOLFORGE_OUT = Path("/nfs/ccoleylab001/liuhx25/MolForge/data")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--frigid-data-dir",
        type=Path,
        default=FRIGID_DATA,
        help="Root directory containing ds_10M*/ds_50M* subdirs",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=MOLFORGE_OUT,
        help="Output directory for merged .train files",
    )
    parser.add_argument(
        "--datasets",
        nargs="*",
        default=None,
        help="Specific dataset dir names to convert (default: all ds_10M*/ds_50M*)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=min(64, max(1, os.cpu_count() or 8)),
        help="Process-pool workers per shard batch (default: up to 64 CPUs)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=100_000,
        help="Rows per pyarrow batch (controls memory per worker wave)",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Process only the first 5000 rows of the first shard of each dataset",
    )
    parser.add_argument(
        "--log-file",
        type=Path,
        default=None,
        help="Write logs to this file in addition to stdout",
    )
    args = parser.parse_args()

    # Logging setup.
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if args.log_file:
        args.log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(args.log_file))
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=handlers,
    )
    log = logging.getLogger("safe_convert")

    frigid_data = args.frigid_data_dir.resolve()
    out_dir = args.out_dir.resolve()

    if args.datasets:
        ds_dirs = [frigid_data / n for n in args.datasets]
        for p in ds_dirs:
            if not p.is_dir():
                log.error(f"Dataset dir not found: {p}")
                sys.exit(1)
    else:
        ds_dirs = sorted(
            p for p in frigid_data.iterdir()
            if p.is_dir() and (p.name.startswith("ds_10M") or p.name.startswith("ds_50M"))
        )

    if not ds_dirs:
        log.error("No dataset directories found.")
        sys.exit(1)

    log.info(f"Converting {len(ds_dirs)} datasets from {frigid_data} -> {out_dir}")
    log.info(f"workers={args.workers}  batch_size={args.batch_size}  smoke_test={args.smoke_test}")

    summary = []
    for ds_dir in ds_dirs:
        if args.smoke_test:
            _smoke_test_one(ds_dir, out_dir, args.workers, log)
        else:
            result = convert_dataset(ds_dir, out_dir, args.workers, args.batch_size, log)
            summary.append(result)

    if not args.smoke_test and summary:
        summary_path = out_dir / "safe_conversion_summary.json"
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2)
        log.info(f"Summary written to {summary_path}")

        total_written = sum(r.get("rows_written", 0) for r in summary)
        total_skipped = sum(r.get("rows_skipped", 0) for r in summary)
        total_time = sum(r.get("elapsed_s", 0) for r in summary)
        log.info(f"ALL DONE: {len(summary)} datasets, total_written={total_written}, "
                 f"total_skipped={total_skipped}, total_time={total_time:.1f}s")


def _smoke_test_one(ds_dir: Path, out_dir: Path, workers: int, log: logging.Logger) -> None:
    """Convert only the first 5000 rows of the first shard and print sample output."""
    ds_name = ds_dir.name
    shards = sorted(ds_dir.glob("*.parquet"))
    if not shards:
        log.error(f"[{ds_name}] no parquets")
        return
    shard = shards[0]
    pf = pq.ParquetFile(shard)
    batch = next(pf.iter_batches(batch_size=5000, columns=["input"]))
    rows = batch.column("input").to_pylist()
    lines, w, s = _process_chunk(rows[:min(5000, len(rows))])
    log.info(f"[SMOKE] {ds_name}: rows_sampled={len(rows)} written={w} skipped={s}")
    for i, line in enumerate(lines[:3]):
        trg, src = line.rstrip("\n").split("\t")
        log.info(f"  row {i}: SMILES_tokens={trg[:80]} FP_bits={src[:60]}")


if __name__ == "__main__":
    main()
