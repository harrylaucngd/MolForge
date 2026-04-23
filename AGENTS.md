# AGENTS.md

Guidance for automated / AI assistants contributing to MolForge.

## Environment

- Compute node for heavy jobs: `node5001` (8 × H200).
- Conda env: `conda activate genms` (has torch, rdkit, sentencepiece, safe-mol, pyarrow, selfies, openbabel, tqdm, gradio).
- Login node: do **not** run training / heavy preprocessing jobs here. Small unit tests (CPU, <1 min) are fine.
- NFS data root: `/nfs/ccoleylab001/liuhx25/MolForge/data/` holds the 10M/50M shards and the shared validation set `massspecgym_val_unique_smiles.morgan4096.smiles.val`.

## Repository status (refactor in progress)

The repo is currently being modernized from a flat script-style layout into an
installable `src/molforge/` package with a unified `molforge` CLI. The plan is
tracked in `.cursor/plans/` and commit-by-commit on the default branch. When
working here:

- Preserve the algorithmic behavior (Morgan-4096 → space-tokenized SMILES
  Transformer, 6 layers × 512 d, sinusoidal PE, NLLLoss on log-softmax, ZeRO
  Adam). Do not change the wire format of `.train` files.
- Existing `.pth` checkpoints in `saved_models/` must remain loadable: the
  model's tensor keys and the `module.*` prefix stripping behavior are part of
  the public contract.
- The validation set at `/nfs/ccoleylab001/liuhx25/MolForge/data/massspecgym_val_unique_smiles.morgan4096.smiles.val` is the canonical default when no `--valid_data` is supplied.

## Data invariants

Each non-empty line in a `.train`/`.val`/`.test` file is:

```
<space-tokenized canonical SMILES>\t<space-separated Morgan-4096 on-bit indices>
```

Invalid / unparseable lines are skipped at load time, not at preprocessing
time.

## LR schedule note

The historical schedule is a Noam-style schedule with a hard restart every
50 000 optimizer steps:

```
rate(step) = factor * min(1, step/warmup) / max(step, warmup)
# with factor=5, warmup=5000, and step reset to (warmup-1) every 50k steps
```

Validation cadence defaults to every 50 000 steps for this reason.

## Checkpoint filename convention

```
<fp>_<model_type>[_<tag>]_checkpoint_ddp_<global_step>.pth
# e.g. morgan4096_smiles_3M_exclude_exact_checkpoint_ddp_58596.pth
```

## Known multi-GPU caveat (pre-refactor)

The current `train.py` initializes the process group with `backend='gloo'`
even though NCCL is requested at the API level. The refactor will switch this
to real NCCL; until then, single-GPU runs are strongly preferred over
multi-GPU.

## Running tests (once added)

```
pytest -q tests/
```

Tests are designed to be CPU-only and < 30 s total so they fit in CI.
