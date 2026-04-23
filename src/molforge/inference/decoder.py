"""Greedy and beam-search decoders.

Key differences from the historical ``decoder.py``:

* Beam search early-terminates once all currently-tracked beams have
  produced EOS, instead of running for the full ``trg_seq_len``.
* No ``copy.deepcopy`` of the priority queue each step; ``heapq.nlargest``
  selects the top-k directly.
* ``cur_len`` in greedy is handled cleanly so the returned string never
  includes trailing pad tokens.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from typing import Optional

import torch

from ..config.defaults import beam_size_default, eos_id, pad_id, sos_id


def _forward_decoder(
    model,
    trg_tokens: torch.Tensor,
    e_output: torch.Tensor,
    e_mask: torch.Tensor,
    trg_seq_len: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run embedding + decoder + log-softmax for a (1, L) input of token ids."""
    device = trg_tokens.device
    d_mask = (trg_tokens != pad_id).unsqueeze(1)
    nopeak = torch.tril(torch.ones(1, trg_seq_len, trg_seq_len, dtype=torch.bool, device=device))
    d_mask = d_mask & nopeak
    trg_embed = model.trg_embedding(trg_tokens)
    trg_pos = model.trg_positional_encoder(trg_embed)
    dec_out, attn = model.decoder(trg_pos, e_output, e_mask, d_mask)
    logp = model.softmax(model.output_linear(dec_out))
    return logp, attn


@torch.no_grad()
def greedy_search(
    model,
    e_output: torch.Tensor,
    e_mask: torch.Tensor,
    trg_sp,
    device,
    return_attn: bool = False,
) -> tuple[str, Optional[torch.Tensor]] | str:
    trg_seq_len = model.trg_seq_len
    last_words = torch.full((trg_seq_len,), pad_id, dtype=torch.long, device=device)
    last_words[0] = sos_id
    cur_len = 1
    attn = None
    model.eval()
    for i in range(trg_seq_len):
        logp, attn = _forward_decoder(model, last_words.unsqueeze(0), e_output, e_mask, trg_seq_len)
        next_id = int(torch.argmax(logp, dim=-1)[0, i].item())
        if i < trg_seq_len - 1:
            last_words[i + 1] = next_id
            cur_len += 1
        if next_id == eos_id:
            break
    # Trim leading SOS and any trailing pad/EOS.
    ids = last_words[1:cur_len].tolist()
    decoded = trg_sp.decode_ids(ids)
    if return_attn:
        return decoded, attn
    return decoded


@dataclass(order=True)
class _BeamNode:
    prob: float
    decoded: tuple[int, ...] = field(compare=False)
    finished: bool = field(default=False, compare=False)


@torch.no_grad()
def beam_search(
    model,
    e_output: torch.Tensor,
    e_mask: torch.Tensor,
    trg_sp,
    device,
    beam_size: int = beam_size_default,
    return_candidates: bool = False,
    return_attn: bool = False,
):
    """Beam search decoding.

    Returns:
        If ``return_candidates`` is True, ``(candidates, scores)`` where
        ``candidates`` is a list of decoded strings of length ``beam_size``
        and ``scores`` is their sum-log-prob (higher is better).
        Otherwise, the single most probable string.
    """
    trg_seq_len = model.trg_seq_len
    model.eval()

    # Per-node prob is the NEGATIVE sum of log-probs so we can use a min-heap
    # where the lowest value is the best beam -- matching the original.
    beams: list[_BeamNode] = [_BeamNode(prob=0.0, decoded=(sos_id,))]
    last_attn = None

    for pos in range(trg_seq_len):
        candidates: list[_BeamNode] = []
        for beam in beams:
            if beam.finished:
                candidates.append(beam)
                continue
            pad_tokens = list(beam.decoded) + [pad_id] * (trg_seq_len - len(beam.decoded))
            trg_input = torch.tensor(pad_tokens, dtype=torch.long, device=device).unsqueeze(0)
            logp, attn = _forward_decoder(model, trg_input, e_output, e_mask, trg_seq_len)
            last_attn = attn
            topk = torch.topk(logp[0, pos], k=beam_size, dim=-1)
            ids = topk.indices.tolist()
            probs = topk.values.tolist()
            for idx, lp in zip(ids, probs):
                new_prob = beam.prob - lp  # keep "lower is better" semantics
                new_dec = beam.decoded + (idx,)
                finished = idx == eos_id
                candidates.append(_BeamNode(prob=new_prob, decoded=new_dec, finished=finished))

        # Keep the beam_size lowest-prob (= best) candidates.
        beams = heapq.nsmallest(beam_size, candidates, key=lambda n: n.prob)
        if all(b.finished for b in beams):
            break

    ordered = sorted(beams, key=lambda n: n.prob)

    def _decode(b: _BeamNode) -> str:
        seq = list(b.decoded)
        if seq and seq[-1] == eos_id:
            seq = seq[1:-1]
        else:
            seq = seq[1:]
        return trg_sp.decode_ids(seq)

    if not return_candidates:
        out = _decode(ordered[0])
        return (out, last_attn) if return_attn else out

    candidates_out = [_decode(b) for b in ordered]
    # The *scores* slot keeps the historical negated convention.
    scores = [b.prob for b in ordered]
    if return_attn:
        return [candidates_out, scores], last_attn
    return candidates_out, scores
