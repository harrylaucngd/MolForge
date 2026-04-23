# MolForge

Sequence-to-sequence transformer that maps molecular fingerprints (e.g. Morgan
r=2, 4096-bit) to molecular string representations (SMILES / SELFIES). The core
modelling idea is deliberately simple: encode the set of "on" fingerprint bits
as tokens, decode the canonical, space-tokenized molecule.

> This repository is undergoing a structural refactor. A detailed status and
> the migration plan live in [`AGENTS.md`](AGENTS.md). The top-level
> `train.py` / `evaluate.py` / `predict.py` remain usable; they will move
> under `scripts/legacy/` once the `molforge` CLI lands.

## Data format

Every `.train` / `.val` / `.test` file is tab-separated:

```
<space-tokenized canonical SMILES>\t<space-separated Morgan on-bit indices>
```

Example line:

```
C C ( C ) C ... C C	17 39 80 98 123 ...
```

- Source side: sorted active Morgan-r=2 4096-bit indices, space separated.
- Target side: canonical SMILES tokenized with the regex in
  `utils.smiles_tokenizer`, joined by spaces.

A reusable held-out validation split (MassSpecGym validation SMILES, 3386
molecules, already canonicalized and re-formatted) is available at

```
/nfs/ccoleylab001/liuhx25/MolForge/data/massspecgym_val_unique_smiles.morgan4096.smiles.val
```

and can be passed directly as `--valid_data`.

## Install (conda environment `genms`)

```
conda activate genms
# from repo root:
pip install -e .            # once pyproject.toml lands in the next phase
```

Runtime dependencies: `torch`, `sentencepiece`, `selfies`, `rdkit`, `openbabel`,
`tqdm`, `pyarrow`, `safe-mol` (conversion only), `gradio` (serve demo).

## Basic training

Single GPU:

```
python train.py \
  --fp morgan4096 --model_type smiles \
  --train_data /path/to/<name>.morgan4096.smiles.train \
  --valid_data /nfs/ccoleylab001/liuhx25/MolForge/data/massspecgym_val_unique_smiles.morgan4096.smiles.val \
  --batch_size 128 --checkpoint_tag <run-name> \
  --ckpt_dir ./saved_models
```

Multi-GPU (current entry point uses `mp.spawn`; `torchrun` will replace it in a
subsequent commit):

```
python train.py \
  --fp morgan4096 --model_type smiles \
  --train_data /path/to/<name>.morgan4096.smiles.train \
  --valid_data /path/to/*.val \
  --batch_size 512 --world-size 4 \
  --checkpoint_tag <run-name> --ckpt_dir ./saved_models
```

## Evaluation

```
python evaluate.py --fp morgan4096 --model_type smiles \
  --testset /path/to/*.val \
  --checkpoint <name>.pth \
  --decode beam --pred_file preds.tsv
```

## Data conversion

Convert a Parquet of canonical SMILES to a `.train` file:

```
python scripts/parquet_to_molforge_train.py \
  --data-dir /path/to/parquet_dir \
  --input file.parquet \
  --workers 16
```

Convert SAFE-based FRIGID shards to `.train` files:

```
python scripts/safe_shards_to_molforge_train.py \
  --frigid-data-dir /nfs/ccoleylab001/liuhx25/FRIGID-eval/data \
  --out-dir        /nfs/ccoleylab001/liuhx25/MolForge/data \
  --workers 32
```

## License

MIT. See [LICENSE](LICENSE).
