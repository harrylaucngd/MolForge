"""High-level inference helper.

``Predictor`` wraps checkpoint loading, tokenization, and greedy/beam decode
so that callers (CLI, serve, tests) can do:

    >>> p = Predictor.from_checkpoint("checkpoint.pth", fp="morgan4096", model_type="smiles")
    >>> p.predict("12 39 80 ...")
    'CCO'
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import torch

from ..config.defaults import fp_names, fp_seq_lens, fp_vocab_sizes, trg_seq_len, trg_vocab_sizes
from ..data.tokenization import SentencePieceBundle, pad_or_truncate
from ..models import Transformer, build_model, load_state_dict_compat
from ..utils.paths import default_sp_dir
from .decoder import beam_search, greedy_search


@dataclass
class Predictor:
    model: Transformer
    sp: SentencePieceBundle
    fp: str
    model_type: str
    device: torch.device
    src_seq_len: int
    trg_seq_len: int = trg_seq_len
    _sp_src_prefix: str = field(default="", repr=False)
    _sp_trg_prefix: str = field(default="", repr=False)

    # ------------------------------------------------------------------
    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | os.PathLike[str],
        *,
        fp: str,
        model_type: str,
        sp_dir: str | os.PathLike[str] | None = None,
        src_sp_prefix: str | os.PathLike[str] | None = None,
        trg_sp_prefix: str | os.PathLike[str] | None = None,
        legacy_pe: bool = True,
        device: str | torch.device | None = None,
    ) -> "Predictor":
        assert fp in fp_names, f"unknown fingerprint: {fp}"
        assert model_type in ("smiles", "selfies"), model_type

        sp_dir_path = Path(sp_dir) if sp_dir is not None else default_sp_dir()
        if src_sp_prefix is None:
            src_sp_prefix = sp_dir_path / f"{fp}_vocab_sp"
        if trg_sp_prefix is None:
            trg_sp_prefix = sp_dir_path / f"{model_type}_vocab_sp_{fp}"

        src_seq_len = fp_seq_lens[fp]
        model = build_model(
            src_sp_prefix=src_sp_prefix,
            trg_sp_prefix=trg_sp_prefix,
            src_seq_len=src_seq_len,
            trg_seq_len=trg_seq_len,
            legacy_pe=legacy_pe,
        )
        dev = torch.device(device) if device is not None else (
            torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        )
        ckpt = torch.load(checkpoint_path, map_location=dev, weights_only=False)
        sd = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
        load_state_dict_compat(model, sd, strict=True)
        model.to(dev).eval()
        sp = SentencePieceBundle.load(src_sp_prefix, trg_sp_prefix)
        return cls(
            model=model,
            sp=sp,
            fp=fp,
            model_type=model_type,
            device=dev,
            src_seq_len=src_seq_len,
            trg_seq_len=trg_seq_len,
            _sp_src_prefix=str(src_sp_prefix),
            _sp_trg_prefix=str(trg_sp_prefix),
        )

    # ------------------------------------------------------------------
    @torch.no_grad()
    def predict(
        self,
        input_sentence: str,
        decode: str = "greedy",
        beam_size: int | None = None,
        return_attn: bool = False,
        return_candidates: bool = False,
    ):
        if decode not in ("greedy", "beam"):
            raise ValueError(f"decode must be greedy or beam, got {decode!r}")

        tokenized = self.sp.src.EncodeAsIds(input_sentence.strip())
        src_ids = torch.LongTensor(pad_or_truncate(tokenized, self.src_seq_len)).unsqueeze(0).to(self.device)
        e_mask = (src_ids != 0).unsqueeze(1).to(self.device)

        src_embed = self.model.src_embedding(src_ids)
        src_pe = self.model.src_positional_encoder(src_embed)
        e_output = self.model.encoder(src_pe, e_mask)

        if decode == "greedy":
            out = greedy_search(self.model, e_output, e_mask, self.sp.trg, self.device, return_attn=return_attn)
            if return_attn:
                return out
            return out
        # beam
        kw = {"return_attn": return_attn, "return_candidates": return_candidates}
        if beam_size is not None:
            kw["beam_size"] = beam_size
        return beam_search(self.model, e_output, e_mask, self.sp.trg, self.device, **kw)
