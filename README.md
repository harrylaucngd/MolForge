# MolForge

A sequence-to-sequence transformer that maps **molecular fingerprints** (e.g.
Morgan radius-2, 4096-bit) to **canonical molecular strings** (SMILES /
SELFIES). The core modelling idea is deliberately simple: encode the *set*
of on fingerprint bits as a token sequence and decode the corresponding
molecule. It has been validated at dataset scales from 3M to 50M unique
molecules.

```
Morgan-4096 bits  ->  [Encoder (6x Transformer, 512d, 8 heads)]  ->  [Decoder]  ->  canonical SMILES
     (~40 tokens)                                                                     (~60 tokens)
```

## Table of contents

- [Install](#install)
- [Data format](#data-format)
- [Quick start](#quick-start)
  - [Train (single GPU)](#train-single-gpu)
  - [Train (multi-GPU with torchrun)](#train-multi-gpu-with-torchrun)
  - [Evaluate](#evaluate)
  - [Predict](#predict)
  - [Serve a Gradio demo](#serve-a-gradio-demo)
  - [Prepare data](#prepare-data)
- [CLI reference](#cli-reference)
- [Checkpoint semantics](#checkpoint-semantics)
- [Validation cadence and the Noam LR cycle](#validation-cadence-and-the-noam-lr-cycle)
- [Pipeline bottlenecks on multi-job runs](#pipeline-bottlenecks-on-multi-job-runs)
- [Project layout](#project-layout)
- [Development](#development)
- [License](#license)

## Install

MolForge targets Python >= 3.10 and is installable as a normal package.

```bash
conda activate genms        # or any env with torch>=2.1 + rdkit + sentencepiece
cd /path/to/MolForge
pip install -e '.[rdkit,safe,serve,dev]'
```

After install the `molforge` console script is on your PATH:

```bash
molforge --help
molforge train --help
```

Core runtime dependencies: `torch`, `sentencepiece`, `selfies`, `numpy`,
`tqdm`, `pyarrow`. Optional extras:

| extra         | what it pulls in                         | needed for                         |
|---------------|------------------------------------------|------------------------------------|
| `rdkit`       | `rdkit>=2023.9`                          | fingerprint computation, eval      |
| `openbabel`   | `openbabel-wheel`                        | InChIKey-based exclusion           |
| `safe`        | `safe-mol`                               | SAFE-shard conversion              |
| `serve`       | `gradio`                                 | `molforge serve`                   |
| `interp`      | `matplotlib`, `seaborn`                  | `molforge.interp.*` plots          |
| `dev`         | `pytest`, `ruff`                         | tests + linting                    |

## Data format

Every `.train` / `.val` / `.test` file is tab-separated, one molecule per
line:

```
<space-tokenized canonical SMILES>\t<space-separated Morgan on-bit indices>
```

Example line (wrapped for readability):

```
C C ( C ) C [C@H] 1 C ...    17 39 80 98 123 201 375 ...
```

- **Source side**: sorted active Morgan-r=2 4096-bit indices, space
  separated. Produced via `AllChem.GetMorganFingerprintAsBitVect(mol, 2,
  nBits=4096)` -> `sorted(fp.GetOnBits())`.
- **Target side**: `Chem.MolToSmiles(mol)` canonical output, split using
  the MolForge SMILES regex (preserves `Br`, `Cl`, bracketed atoms, ring
  closures, stereo markers). See
  [`utils.misc.smiles_tokenizer`](src/molforge/utils/misc.py).

Canonical validation file (already in this format, 3386 SMILES):

```
/nfs/ccoleylab001/liuhx25/MolForge/data/massspecgym_val_unique_smiles.morgan4096.smiles.val
```

It is the default `--valid_data` when none is supplied.

## Quick start

### Train (single GPU)

```bash
molforge train \
    --fp morgan4096 --model_type smiles \
    --train_data /nfs/ccoleylab001/liuhx25/MolForge/data/ds_10M_exclude_exact.morgan4096.smiles.train \
    --valid_data /nfs/ccoleylab001/liuhx25/MolForge/data/massspecgym_val_unique_smiles.morgan4096.smiles.val \
    --batch_size 128 --max_steps 300000 \
    --checkpoint_tag 10M_exclude_exact --ckpt_dir ./saved_models
```

### Train (multi-GPU with torchrun)

```bash
torchrun --nproc_per_node 4 -m molforge.cli.main train \
    --fp morgan4096 --model_type smiles \
    --train_data /nfs/ccoleylab001/liuhx25/MolForge/data/ds_10M_exclude_exact.morgan4096.smiles.train \
    --valid_data /nfs/ccoleylab001/liuhx25/MolForge/data/massspecgym_val_unique_smiles.morgan4096.smiles.val \
    --batch_size 512 \
    --checkpoint_tag 10M_exclude_exact
```

DDP is auto-detected from the `RANK` / `WORLD_SIZE` / `LOCAL_RANK` env
vars that `torchrun` sets. The backend is **NCCL** (the pre-refactor code
used gloo by typo; that has been fixed).

### Evaluate

```bash
molforge evaluate \
    --fp morgan4096 --model_type smiles \
    --testset /nfs/ccoleylab001/liuhx25/MolForge/data/massspecgym_val_unique_smiles.morgan4096.smiles.val \
    --checkpoint morgan4096_smiles_10M_exclude_exact_best.pth \
    --decode beam --beam_size 10 \
    --pred_file preds.tsv
```

Prints bucketed Tanimoto stats + top-k exact-structure hit rates. If
`--pred_file` is set, each row is
`<truth_inchi>\t<structure_match>\t<first_tanimoto>\t<best_tanimoto>\t<pred_inchis...>`.

### Predict

```bash
# single input:
molforge predict \
    --fp morgan4096 --model_type smiles \
    --checkpoint morgan4096_smiles_3M_include_all_best.pth \
    --decode beam --beam_size 10 \
    --input "17 39 80 98 123 201 375"

# batch from a file:
molforge predict --fp morgan4096 --model_type smiles \
    --checkpoint ... --decode greedy --input_file bits.txt --output_only > preds.smi
```

### Serve a Gradio demo

```bash
molforge serve --fp morgan4096 --model_type smiles \
    --checkpoint morgan4096_smiles_best.pth \
    --host 0.0.0.0 --port 7860
```

### Prepare data

From canonical SMILES Parquet -> MolForge TSV:

```bash
molforge prepare-data parquet \
    --data-dir /path/to/parquet_dir \
    --input file.parquet --workers 16
```

From FRIGID SAFE shards -> MolForge TSV (one file per dataset):

```bash
molforge prepare-data safe \
    --frigid-data-dir /nfs/ccoleylab001/liuhx25/FRIGID-eval/data \
    --out-dir /nfs/ccoleylab001/liuhx25/MolForge/data \
    --workers 32
```

## CLI reference

```
molforge <subcommand> --help
```

Subcommands:

| subcommand       | purpose                                                                   |
|------------------|---------------------------------------------------------------------------|
| `train`          | Train / continue training a MolForge Transformer                          |
| `evaluate`       | Run a checkpoint against a `.val` / `.test` file, report bucketed Tanimoto|
| `predict`        | Single-input greedy / beam inference                                      |
| `serve`          | Gradio web UI (replaces the old `web_api.py`)                             |
| `prepare-data`   | Convert Parquet (`parquet`) / SAFE (`safe`) shards to `.train` files      |
| `train-tokenizer`| Train SentencePiece `.model` / `.vocab` files from a TSV                  |

For programmatic use, the building blocks live under
`molforge.models`, `molforge.data`, `molforge.training`,
`molforge.inference`. The most common entry point for notebooks is
`molforge.inference.Predictor.from_checkpoint(...)`.

## Checkpoint semantics

Filename convention (unchanged from pre-refactor):

```
<fp>_<model_type>[_<tag>]_checkpoint_ddp_<global_step>.pth
<fp>_<model_type>[_<tag>]_best.pth
```

Schema (`schema_version=1`):

```python
{
    "schema_version": 1,
    "model_state_dict": ...,
    "optim_state_dict": ...,
    "scheduler_state_dict": ...,  # NoamWithRestarts: factor/warmup/cycle_len/internal_step
    "global_step": int,
    "epoch": int,
    "loss": float,
    "valid_loss": float | None,
    "cpu_rng_state": torch.ByteTensor,
    "cuda_rng_state": list[torch.ByteTensor],
    "args": dict,                  # CLI / config snapshot for provenance
    "created_at": "...Z",          # UTC ISO-8601
}
```

**Backward compatibility**: older `{model, optim, loss}` checkpoints load
fine -- `load_checkpoint` restores what is present and leaves the rest at
default. The `module.` prefix from DDP-wrapped saves is stripped
automatically by `load_state_dict_compat`.

**Rotation**: `Trainer` keeps the last `keep_last_n` step checkpoints plus
one `*_best.pth` tracked by validation loss. Saves are atomic (`.tmp` +
rename) and happen on rank 0 only with a barrier before the return.

## Validation cadence and the Noam LR cycle

The historical learning-rate schedule is Noam-style with a **hard restart
every 50 000 optimizer steps**:

```
rate(step) = factor * min(1, step/warmup) / max(step, warmup)
# with factor=5, warmup=5000
# and step reset to (warmup-1) every 50 000 steps.
```

Validation defaults to `--validate_every_steps 50000`, aligned with the
cycle. Per-epoch validation still works via `--validate_every_epochs N`,
and both can be combined.

`NoamWithRestarts` is a proper `torch.optim.lr_scheduler._LRScheduler`
with full `state_dict` / `load_state_dict`; resuming from a checkpoint
restores the cycle phase, which the pre-refactor `CustomOptim` did not.

## Pipeline bottlenecks on multi-job runs

When many concurrent training jobs share the same host, NFS I/O plus
per-sample RDKit/SentencePiece tokenization can become the bottleneck
rather than GPU compute. Mitigations:

- Run with `--workers 4..8` so DataLoader workers overlap CPU with GPU.
- Cache the byte-offset index (happens automatically the first time a
  streaming dataset is opened -- stored at
  `<file>.linecount.json` / `<file>.offsets.npy`).
- For repeated runs on the same shard, consider pre-tokenizing offline
  (future `molforge prepare-data tokenize` subcommand) to a compact
  binary format that bypasses SentencePiece at train time.
- Keep one DataLoader per GPU (the default); avoid launching more jobs
  than the NFS client can serve.
- Set `OMP_NUM_THREADS=1` in each job to prevent OpenMP thread storms.

## Project layout

```
MolForge/
├── pyproject.toml
├── README.md
├── AGENTS.md
├── LICENSE
├── .gitignore
├── src/molforge/
│   ├── cli/           # argparse entry points (molforge ...)
│   ├── config/        # constants + YAML presets
│   ├── data/          # loader, streaming, tokenization, conversion
│   ├── inference/     # decoder, Predictor, Evaluator
│   ├── models/        # Transformer, attention, positional encoding
│   ├── training/      # Trainer, scheduler, checkpointing, DDP, logging
│   ├── interp/        # integrated gradients + plots
│   ├── api/           # serve + back-compat web_api.model_call
│   └── utils/         # path / tokenization helpers
├── scripts/legacy/    # shims for old CLIs (deprecated)
├── launchers/         # sbatch/torchrun templates
├── tests/             # unit tests (CPU, <30s)
└── saved_models/      # (git-ignored) historical checkpoints
```

## Development

```bash
pip install -e '.[dev]'
ruff check src tests
pytest -q tests/
```

Tests are designed to run on CPU in under 30 s total so they fit in CI.
See [`.github/workflows/ci.yml`](.github/workflows/ci.yml).

## License

MIT. See [LICENSE](LICENSE).
