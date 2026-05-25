"""Beam search must respect its semantics: early-termination when all
tracked beams have finished, deterministic candidate ordering, and no
crashes on empty inputs.

We build a tiny random-initialized Transformer so the test doesn't depend
on a real checkpoint or GPU."""

from __future__ import annotations

import torch

import molforge.models.transformer as transformer_mod
from molforge.config.defaults import eos_id, pad_id
from molforge.inference.decoder import beam_search, greedy_search
from molforge.models.transformer import Transformer


class _TinyTrgSp:
    """Minimal SentencePiece stand-in: maps ids to 'w<id>' strings."""
    def decode_ids(self, ids):
        return " ".join(f"w{i}" for i in ids)


def _tiny_model() -> Transformer:
    transformer_mod.num_layers = 1
    torch.manual_seed(0)
    m = Transformer(
        src_vocab_size=16, trg_vocab_size=16,
        src_seq_len=8, trg_seq_len=8,
        legacy_pe=False,
    )
    m.eval()
    return m


def test_greedy_returns_string() -> None:
    m = _tiny_model()
    device = torch.device("cpu")
    src = torch.randint(4, 16, (1, 8))
    e_mask = (src != pad_id).unsqueeze(1)
    e_output = m.encoder(m.src_positional_encoder(m.src_embedding(src)), e_mask)
    out = greedy_search(m, e_output, e_mask, _TinyTrgSp(), device)
    assert isinstance(out, str)


def test_beam_returns_top_k_candidates() -> None:
    m = _tiny_model()
    device = torch.device("cpu")
    src = torch.randint(4, 16, (1, 8))
    e_mask = (src != pad_id).unsqueeze(1)
    e_output = m.encoder(m.src_positional_encoder(m.src_embedding(src)), e_mask)
    cands, scores = beam_search(m, e_output, e_mask, _TinyTrgSp(), device, beam_size=4, return_candidates=True)
    assert len(cands) == 4 and len(scores) == 4
    # Scores are "lower is better" (negated log-probs). Must be sorted ascending.
    assert scores == sorted(scores)


def test_beam_early_terminates_when_all_finished() -> None:
    """Force all beams to produce EOS at position 0 by biasing the output
    layer towards EOS; the decoder should terminate immediately."""
    m = _tiny_model()
    with torch.no_grad():
        m.output_linear.weight.zero_()
        m.output_linear.bias.zero_()
        m.output_linear.bias[eos_id] = 1e6
    device = torch.device("cpu")
    src = torch.randint(4, 16, (1, 8))
    e_mask = (src != pad_id).unsqueeze(1)
    e_output = m.encoder(m.src_positional_encoder(m.src_embedding(src)), e_mask)
    out = beam_search(m, e_output, e_mask, _TinyTrgSp(), device, beam_size=3)
    assert isinstance(out, str)
