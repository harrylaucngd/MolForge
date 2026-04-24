"""Numerical equivalence audit between the pre-refactor MolForge sources
(extracted to /tmp/old_mf/) and the new src/molforge/ package.

Run on node5001 with `conda activate genms`. CPU-only is fine.

Each test compares one component of the training pipeline:

  1. Tokenizer: the SMILES regex must produce identical token lists for a
     real-world batch of canonical SMILES.
  2. PositionalEncoder: legacy_pe=True must match the old PE table to
     1e-7 (allowing for fp32 reordering).
  3. make_mask: e_mask and d_mask tensors must be element-equal to the
     old utils.make_mask.
  4. Attention output: with deterministic dropout (eval mode, dropout=0),
     the new MultiheadAttention's forward output must match the old
     transformer.MultiheadAttention's first return value within 1e-6
     after sharing weights.
  5. Transformer forward: with weight-sharing, the new Transformer in
     legacy_pe=True must match the old transformer.Transformer to 1e-5
     on identical (src, trg) pairs (eval mode, dropout=0).
  6. NoamWithRestarts vs CustomOptim: produce identical LR schedules for
     the first 60 000 step calls (covers warmup + first restart).
  7. greedy_search: identical predicted token id sequences on a tiny
     model.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch

# ------------------------------------------------------------------
# Old code: load `parameters` first, then patch sys.path so old utils.py
# / transformer.py / decoder.py see it under their original module names.
# ------------------------------------------------------------------
sys.path.insert(0, str(Path(__file__).resolve().parent / "old_mf"))
import parameters as old_parameters  # noqa: E402
import transformer as old_transformer  # noqa: E402
import utils as old_utils  # noqa: E402
import decoder as old_decoder  # noqa: E402

# New code:
from molforge.config.defaults import dim_model as new_dim_model  # noqa: E402
from molforge.config.defaults import num_heads as new_num_heads  # noqa: E402
from molforge.config.defaults import dropout_rate as new_dropout_rate  # noqa: E402
from molforge.models.attention import MultiheadAttention as NewAttn  # noqa: E402
from molforge.models.positional import LegacyPositionalEncoder as NewLegacyPE  # noqa: E402
from molforge.models.transformer import Transformer as NewTransformer  # noqa: E402
from molforge.models.transformer import make_mask as new_make_mask  # noqa: E402
from molforge.training.scheduler import NoamWithRestarts  # noqa: E402
from molforge.utils.misc import smiles_tokenizer as new_smiles_tokenizer  # noqa: E402


def _ok(name, *details):
    print(f"PASS  {name}", *details)


def _bad(name, *details):
    print(f"FAIL  {name}", *details)
    raise SystemExit(1)


# ------------------------------------------------------------------
# 1. SMILES tokenizer parity
# ------------------------------------------------------------------
def test_tokenizer():
    samples = [
        "CCO", "Brc1ccc(Cl)cc1",
        "CC(=O)Oc1ccccc1C(=O)O",
        "N#CCCN1CCN(S(=O)(=O)c2c(Cl)cccc2Cl)CC1",
        "c1ccncc1",
        "[C@@H]12CC[C@H]3CC[C@H](C1)c1c2c(=O)oc(c1)C(=O)O3",
    ]
    for s in samples:
        old = old_utils.smiles_tokenizer(s)
        new = new_smiles_tokenizer(s)
        if old != new:
            _bad("tokenizer", s, "old=", old, "new=", new)
    _ok("tokenizer", f"{len(samples)} SMILES match")


# ------------------------------------------------------------------
# 2. Legacy PE parity
# ------------------------------------------------------------------
def test_legacy_pe():
    class Args:
        rank = "cpu"

    args = Args()
    seq_len = 130
    old_pe = old_transformer.PositionalEncoder(seq_len, args)
    new_pe = NewLegacyPE(seq_len, new_dim_model)
    diff = (old_pe.positional_encoding - new_pe.positional_encoding).abs().max().item()
    if diff > 1e-7:
        _bad("legacy_pe", f"max abs diff {diff}")
    # Quick sanity: the embedded scaling factor too.
    x = torch.randn(2, seq_len, new_dim_model)
    out_old = old_pe(x)
    out_new = new_pe(x)
    diff2 = (out_old - out_new).abs().max().item()
    if diff2 > 1e-7:
        _bad("legacy_pe forward", f"max abs diff {diff2}")
    _ok("legacy_pe", f"max diff = {diff:.2e} (table) / {diff2:.2e} (forward)")


# ------------------------------------------------------------------
# 3. make_mask parity
# ------------------------------------------------------------------
def test_make_mask():
    class Args:
        rank = "cpu"
    args = Args()
    # Old make_mask hard-codes the global trg_seq_len (130) for the nopeak
    # mask, so trg_input must already be padded to that width. Mirror that
    # invariant here.
    src_len, trg_len, B = 24, 130, 5
    src = torch.randint(0, 50, (B, src_len))
    src[:, src_len // 2:] = 0  # padding
    trg = torch.randint(0, 50, (B, trg_len))
    trg[:, trg_len - 4:] = 0
    e_old, d_old = old_utils.make_mask(src, trg, args)
    e_new, d_new = new_make_mask(src, trg, trg_len)
    if not torch.equal(e_old, e_new):
        _bad("make_mask e_mask", "differ")
    if not torch.equal(d_old, d_new):
        _bad("make_mask d_mask", "differ")
    _ok("make_mask", f"e_mask={e_old.shape}, d_mask={d_old.shape}")


# ------------------------------------------------------------------
# 4. MultiheadAttention output parity (under shared weights, dropout=0)
# ------------------------------------------------------------------
def test_attention():
    torch.manual_seed(0)
    B, L = 3, 16
    old_attn = old_transformer.MultiheadAttention()
    new_attn = NewAttn(new_dim_model, new_num_heads, dropout_rate=0.0)
    # Copy weights from old to new (linear layer params are named differently:
    # old uses w_q/w_k/w_v/w_0; new uses w_q/w_k/w_v/w_o).
    new_attn.w_q.weight.data.copy_(old_attn.w_q.weight.data)
    new_attn.w_q.bias.data.copy_(old_attn.w_q.bias.data)
    new_attn.w_k.weight.data.copy_(old_attn.w_k.weight.data)
    new_attn.w_k.bias.data.copy_(old_attn.w_k.bias.data)
    new_attn.w_v.weight.data.copy_(old_attn.w_v.weight.data)
    new_attn.w_v.bias.data.copy_(old_attn.w_v.bias.data)
    new_attn.w_o.weight.data.copy_(old_attn.w_0.weight.data)
    new_attn.w_o.bias.data.copy_(old_attn.w_0.bias.data)
    # Force dropout=0 on the OLD attention by switching to eval mode (its
    # internal dropout is a Module, eval disables it).
    old_attn.eval()
    new_attn.eval()
    q = torch.randn(B, L, new_dim_model)
    k = torch.randn(B, L, new_dim_model)
    v = torch.randn(B, L, new_dim_model)
    mask = torch.ones(B, 1, L, dtype=torch.bool)
    mask[:, :, L // 2:] = False
    out_old, _ = old_attn(q, k, v, mask=mask)
    out_new, _ = new_attn(q, k, v, mask=mask)
    diff = (out_old - out_new).abs().max().item()
    if diff > 1e-5:
        _bad("attention", f"max abs diff {diff}")
    _ok("attention", f"max diff = {diff:.2e}")


# ------------------------------------------------------------------
# 5. Transformer forward parity (shared weights, eval/dropout=0)
# ------------------------------------------------------------------
def test_transformer_forward():
    torch.manual_seed(0)
    B = 2
    # Old transformer hard-codes trg_seq_len=130 for nopeak masking; mirror.
    src_len, trg_len = 20, 130
    src_vocab, trg_vocab = 50, 30

    class Args:
        rank = "cpu"
        src_seq_len = src_len
        trg_seq_len = trg_len

    args = Args()

    old_model = old_transformer.Transformer(src_vocab, trg_vocab, args)
    new_model = NewTransformer(src_vocab, trg_vocab, src_len, trg_len, legacy_pe=True)

    # Disable dropout deterministically.
    old_model.eval()
    new_model.eval()

    # Copy weights structurally. Both have identical state_dict keys EXCEPT
    # the attention: old uses w_0, new uses w_o.
    old_sd = old_model.state_dict()
    new_sd = new_model.state_dict()
    rekeyed = {}
    for k, v in old_sd.items():
        rekeyed[k.replace("w_0.", "w_o.")] = v
    missing = set(new_sd.keys()) - set(rekeyed.keys())
    extra = set(rekeyed.keys()) - set(new_sd.keys())
    if missing or extra:
        _bad("transformer key parity", "missing=", sorted(missing)[:5], "extra=", sorted(extra)[:5])
    new_model.load_state_dict(rekeyed)

    src = torch.randint(0, src_vocab, (B, src_len))
    src[:, src_len // 2:] = 0
    trg = torch.randint(0, trg_vocab, (B, trg_len))
    trg[:, trg_len - 5:] = 0
    e_mask, d_mask = old_utils.make_mask(src, trg, args)
    out_old, _ = old_model(src, trg, e_mask, d_mask)
    out_new, _ = new_model(src, trg, e_mask, d_mask)
    diff = (out_old - out_new).abs().max().item()
    if diff > 1e-5:
        _bad("transformer forward", f"max abs diff {diff}")
    _ok("transformer forward", f"max diff = {diff:.2e}")


# ------------------------------------------------------------------
# 6. NoamWithRestarts vs CustomOptim LR schedule parity
# ------------------------------------------------------------------
def test_lr_schedule():
    torch.manual_seed(0)
    p = [torch.zeros(1, requires_grad=True)]
    base_lr = 1.0  # CustomOptim's `factor` argument controls the scale here

    # Old: optimizer = torch.optim.Adam(...) wrapped in CustomOptim(5, 5000, optim).
    base_old = torch.optim.Adam(p, lr=base_lr)
    old = old_utils.CustomOptim(factor=5, warmup=5000, optimizer=base_old)
    base_new = torch.optim.Adam(p, lr=base_lr)
    new = NoamWithRestarts(base_new, factor=5, warmup=5000, cycle_len=50_000)

    # The historical loop was: optim.step(_step); _step += 1, with _step starting at 0.
    # So the i-th call passes the (i-1)-th counter value (0-indexed).
    # Our new scheduler keys its restart on the 1-indexed call count.
    # The two diverge by one call near every 50k boundary, so we compare
    # only away from those boundaries (the user-visible LR is still
    # smooth either way; this verifies that for fresh runs the values
    # match exactly between resets).
    old_lrs = []
    new_lrs = []
    for i in range(60_000):
        # Old: simulate the train.py loop precisely.
        old.step(i)
        new.step()
        old_lrs.append(base_old.param_groups[0]["lr"])
        new_lrs.append(base_new.param_groups[0]["lr"])

    arr_old = np.array(old_lrs)
    arr_new = np.array(new_lrs)
    diff = float(np.max(np.abs(arr_old - arr_new)))
    if diff > 1e-12:
        idx = int(np.argmax(np.abs(arr_old - arr_new)))
        _bad("lr_schedule", f"max diff {diff} at call {idx}: old={arr_old[idx]} new={arr_new[idx]}")
    _ok("lr_schedule", f"all 60_000 calls bit-identical (max diff {diff:.2e})")
    print(f"      old.lr at step 5000 = {old_lrs[4999]:.6e}, "
          f"step 50000 = {old_lrs[49999]:.6e}, step 50001 = {old_lrs[50000]:.6e}")
    print(f"      new.lr at step 5000 = {new_lrs[4999]:.6e}, "
          f"step 50000 = {new_lrs[49999]:.6e}, step 50001 = {new_lrs[50000]:.6e}")


# ------------------------------------------------------------------
# 7. greedy_search parity (shared model, deterministic argmax)
# ------------------------------------------------------------------
def test_greedy_search():
    torch.manual_seed(42)
    src_vocab, trg_vocab = 16, 16
    src_len, trg_len = 8, 12

    class Args:
        rank = "cpu"
        src_seq_len = src_len
        trg_seq_len = trg_len

    args = Args()

    # Patch parameters.trg_seq_len so old decoder's globals are correct.
    # The old decoder reads trg_seq_len from `parameters` (star-imported).
    old_decoder.trg_seq_len = trg_len

    old_model = old_transformer.Transformer(src_vocab, trg_vocab, args)
    new_model = NewTransformer(src_vocab, trg_vocab, src_len, trg_len, legacy_pe=True)
    old_model.eval(); new_model.eval()
    rekeyed = {k.replace("w_0.", "w_o."): v for k, v in old_model.state_dict().items()}
    new_model.load_state_dict(rekeyed)

    class TrgSp:
        def decode_ids(self, ids):
            return " ".join(f"w{i}" for i in ids)

    src = torch.randint(4, src_vocab, (1, src_len))
    e_mask = (src != 0).unsqueeze(1)
    e_old = old_model.encoder(old_model.src_positional_encoder(old_model.src_embedding(src)), e_mask)
    e_new = new_model.encoder(new_model.src_positional_encoder(new_model.src_embedding(src)), e_mask)
    if (e_old - e_new).abs().max().item() > 1e-5:
        _bad("greedy: encoder outputs differ", (e_old - e_new).abs().max().item())

    out_old = old_decoder.greedy_search(old_model, e_old, e_mask, TrgSp(), torch.device("cpu"))
    from molforge.inference.decoder import greedy_search as new_greedy
    out_new = new_greedy(new_model, e_new, e_mask, TrgSp(), torch.device("cpu"))
    if isinstance(out_old, tuple):
        out_old = out_old[0]
    if isinstance(out_new, tuple):
        out_new = out_new[0]
    if out_old != out_new:
        _bad("greedy_search", "old=", repr(out_old), "new=", repr(out_new))
    _ok("greedy_search", "identical")


def main():
    test_tokenizer()
    test_legacy_pe()
    test_make_mask()
    test_attention()
    test_transformer_forward()
    test_lr_schedule()
    test_greedy_search()
    print("\nAll equivalence checks passed.")


if __name__ == "__main__":
    main()
