# Launchers

Shell entry points for common MolForge training workflows. All three
assume the `molforge` console script is on PATH (i.e. you've run
`pip install -e .` from the repo root).

| script          | use case                                                |
|-----------------|---------------------------------------------------------|
| `run_single.sh` | one GPU, one dataset. Quickest path to a smoke run.     |
| `run_ddp.sh`    | multi-GPU, single dataset. Uses `torchrun --standalone`.|
| `run_array.sh`  | multiple datasets concurrently on one node. Replaces the old `run_10M.sh` layout. |

## Avoiding input-pipeline bottlenecks

When several jobs share a node + NFS, CPU tokenization + NFS bandwidth
can become the limit. Good hygiene:

- `export OMP_NUM_THREADS=4` inside each job (already set by the scripts).
- Set `--workers 4..8` on the trainer CLI (default `4`).
- The first run on a new shard writes a `.linecount.json` and
  `.offsets.npy` sidecar next to the `.train` file; later runs start fast.
- If shards live on slow NFS, copy them to a node-local SSD once and
  point `--train_data` at the local copy.
- Keep `NGPUS_PER_JOB * N_CONCURRENT_JOBS <= nvidia-smi -L count`.

## Smoke-testing the setup

```bash
# Single GPU, tiny run (aborts after ~500 steps):
CUDA_VISIBLE_DEVICES=0 \
MAX_STEPS=500 \
    ./launchers/run_single.sh smoketest \
        /home/liuhx25/MolForge/data/combined.morgan4096.smiles.train \
        ./saved_models 128 500
```
