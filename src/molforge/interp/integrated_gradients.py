"""Integrated-gradient attribution for a MolForge Transformer.

Ported from the original ``interpretability.attribution`` with minor
cleanups: trg_seq_len is read from the model, SentencePiece models are
loaded explicitly, and we use ``args.device`` consistently.
"""

from __future__ import annotations

import numpy as np
import sentencepiece as spm
import torch
from torch.autograd import grad

from ..config.defaults import eos_id, pad_id, sos_id
from ..data.tokenization import pad_or_truncate


def attribution(model, src_sp_prefix: str, trg_sp_prefix: str, input_sentence: str, device, n_step: int = 50) -> dict:
    trg_seq_len = model.trg_seq_len
    src_seq_len = model.src_seq_len

    src_sp = spm.SentencePieceProcessor()
    trg_sp = spm.SentencePieceProcessor()
    src_sp.Load(f"{src_sp_prefix}.model")
    trg_sp.Load(f"{trg_sp_prefix}.model")

    tokenized = src_sp.EncodeAsIds(input_sentence)
    src_data = torch.LongTensor(pad_or_truncate(tokenized, src_seq_len)).unsqueeze(0).to(device)
    e_mask = (src_data != pad_id).unsqueeze(1).to(device)

    IG: list[torch.Tensor] = []
    model.eval()
    for n in range(1, n_step + 1):
        alpha = n / n_step
        src_embedding = model.src_positional_encoder(model.src_embedding(src_data))
        baseline = torch.zeros(src_embedding.shape, device=device)
        difference = src_embedding - baseline
        encoder_input = baseline + alpha * difference
        encoder_output = model.encoder(encoder_input, e_mask)

        last_words = torch.full((trg_seq_len,), pad_id, dtype=torch.long, device=device)
        last_words[0] = sos_id
        for i in range(trg_seq_len):
            d_mask = (last_words.unsqueeze(0) != pad_id).unsqueeze(1).to(device)
            nopeak = torch.tril(torch.ones(1, trg_seq_len, trg_seq_len, dtype=torch.bool, device=device))
            d_mask = d_mask & nopeak
            trg_embedded = model.trg_embedding(last_words)
            trg_pe = model.trg_positional_encoder(trg_embedded)
            decoder_output, _ = model.decoder(trg_pe, encoder_output, e_mask, d_mask)
            lin_output = model.output_linear(decoder_output)
            output = model.softmax(lin_output)
            nxt = int(torch.argmax(output, dim=-1)[0, i].item())
            if i < trg_seq_len - 1:
                last_words[i + 1] = nxt
            if nxt == eos_id:
                break

        vals, _ids = torch.max(lin_output, -1)
        for id_, translated_word in enumerate(vals.squeeze()):
            g = grad(translated_word, src_embedding, retain_graph=True, allow_unused=True)[0]
            contrib = torch.sum((1 / n_step) * difference * g, dim=-1)
            if n == 1:
                IG.append(contrib)
            else:
                IG[id_] += contrib

    ig_grid = []
    for token, ig in zip(last_words.tolist(), IG):
        if token == eos_id:
            break
        ig_grid.append(ig.squeeze().detach().cpu().numpy()[: len(input_sentence.split())])
    return {
        "IG": np.asarray(ig_grid)[:-1],
        "src": input_sentence,
        "src_tokens": tokenized,
        "pred_tokens": last_words.tolist(),
        "pred": trg_sp.decode_ids(last_words.tolist()),
    }
