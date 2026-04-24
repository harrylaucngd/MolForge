# scratch/

Workspace for one-off audit and equivalence scripts. **Not** part of the
installable package; not shipped in wheels.

## `equivalence_check.py`

Side-by-side numerical comparison between the new `src/molforge/` package
and the pre-refactor monolithic sources (extracted from the `e39fdd1`
commit at audit time). Run on a node with GPU:

```bash
ssh node5001
conda activate genms
cd /home/liuhx25/MolForge
mkdir -p scratch/old_mf
for f in train.py utils.py transformer.py decoder.py parameters.py fingerprints.py; do
  git show e39fdd1:$f > scratch/old_mf/$f
done
python scratch/equivalence_check.py
```

The script asserts bit-identical (or float-noise-equal) parity for:
- the SMILES tokenizer regex,
- `LegacyPositionalEncoder` table values,
- `make_mask` outputs,
- `MultiheadAttention.forward` outputs (under shared weights, dropout=0),
- `Transformer.forward` outputs (under shared weights, dropout=0),
- `NoamWithRestarts.step()` LR sequence vs `CustomOptim` for 60_000 calls,
- `greedy_search` output strings on a tiny model.

If any of these regress, the new training pipeline is no longer
mathematically equivalent to the historical implementation.
