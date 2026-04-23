# AGENTS.md

Guidance for automated / AI assistants contributing to MolForge.

## Environment

- Compute node for heavy jobs: `node5001` (8 x H200, 80GB HBM each).
- Conda env: `conda activate genms` (torch, rdkit, sentencepiece, safe-mol,
  pyarrow, selfies, openbabel, tqdm, gradio already installed).
- Login node: never run training or heavy preprocessing here. CPU-only
  unit tests (< 30 s each) are fine.
- NFS data root: `/nfs/ccoleylab001/liuhx25/MolForge/data/`.

## Canonical data assets

| asset                                                                                                 | purpose                                             |
|-------------------------------------------------------------------------------------------------------|-----------------------------------------------------|
| `/nfs/ccoleylab001/liuhx25/MolForge/data/massspecgym_val_unique_smiles.morgan4096.smiles.val`        | canonical validation set (3386 SMILES)              |
| `/nfs/ccoleylab001/liuhx25/MolForge/data/ds_10M_exclude_exact.morgan4096.smiles.train` (and siblings) | large-scale FRIGID training shards                  |
| `/home/liuhx25/MolForge/data/3M_*.morgan4096.smiles.train`                                            | 3M-molecule training shards (parquet-derived)       |
| `/home/liuhx25/MolForge/saved_models/*.pth`                                                           | pre-refactor checkpoints (schema-v0 compatible)     |

The pre-refactor top-level scripts have been removed; use the `molforge`
CLI (installed by `pip install -e .`) or call `python -m molforge.cli.main
<subcommand>`. Compatibility shims under `scripts/legacy/` still work but
print a `DeprecationWarning`.

## Invariants that must not change without discussion

1. **Data format**: `<space-tokenized canonical SMILES>\t<space-separated
   Morgan on-bit indices>`. Do not alter the regex in
   `src/molforge/utils/misc.py::smiles_tokenizer` or the Morgan
   construction in `src/molforge/data/conversion/*.py`.
2. **Model dims**: 6 layers, 8 heads, 512 d_model, 2048 d_ff, dropout 0.1,
   NLLLoss on top of log-softmax. See
   `src/molforge/config/defaults.py`.
3. **Checkpoint filename convention**:
   `<fp>_<model_type>[_<tag>]_checkpoint_ddp_<global_step>.pth` and
   `*_best.pth`.
4. **Backward-compat checkpoint loading**: old `.pth` files only store
   `{model_state_dict, optim_state_dict, loss}`; `load_checkpoint` must
   continue to restore the model cleanly and leave missing fields at
   default.
5. **Legacy positional encoder**: `legacy_pe=True` keeps the non-standard
   historical PE that pre-refactor checkpoints were trained against.
   Only set `legacy_pe=False` for fresh training runs.

## LR schedule note

```
rate(step) = factor * min(1, step/warmup) / max(step, warmup)
# step is reset to (warmup - 1) every cycle_len optimizer steps
# defaults: factor=5, warmup=5000, cycle_len=50000
```

Implementation: `src/molforge/training/scheduler.py::NoamWithRestarts`.
It is a proper `_LRScheduler` with restorable `state_dict`.

Validation cadence defaults to `--validate_every_steps 50000` to line up
with the cycle.

## Running tests

```bash
pip install -e '.[dev]'
pytest -q tests/
ruff check src tests
```

CI (`.github/workflows/ci.yml`) runs the same on Python 3.11 CPU.

## Known pitfalls

- **`torch.cuda.empty_cache()` is expensive.** Never re-introduce it in
  the training or validation hot loops.
- **ZeRO optimizer + DDP**: `optimizer.consolidate_state_dict()` must run
  on all ranks *before* rank 0 saves a checkpoint. `CheckpointManager`
  handles this; bypass at your peril.
- **Streaming dataset + `num_workers > 0`**: each worker further splits
  its rank's partition; the offset index cache (`*.offsets.npy`) makes
  this cheap.
- **OpenBabel / RDKit + `ProcessPoolExecutor`**: the chemistry imports
  have to happen *inside* the worker function, not at module import, or
  the workers will try to pickle them.
