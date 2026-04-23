"""Import shim: the actual Gradio launcher lives in ``cli.serve``.

The pre-refactor ``web_api.model_call`` is also re-exported here for
backward compatibility with downstream notebooks / import paths.
"""

from __future__ import annotations

import os
from pathlib import Path

import torch

from ..config.defaults import fp_names
from ..inference import Predictor
from ..utils.paths import default_ckpt_dir, default_sp_dir


# Mirror the old web_api.py mapping of "pretty name" -> fp code.
_FP_ALIASES: dict[str, str] = {
    "Extended-Connectivity Fingerprint(ECFP)": "ECFP4",
    "Atom environments": "AEs",
    "Topological torsion-sparse": "TT",
    "Topological torsion-hashed": "HashTT",
    "Topological torsion-hasehd": "HashTT",  # historical typo, kept for BC
    "Atom pair-hashed": "HashAP",
    "Morgan 4096": "morgan4096",
}


def model_call(
    input: str,
    fp: str = "Extended-Connectivity Fingerprint(ECFP)",
    model_type: str = "smiles",
    checkpoint: str | None = None,
    decode: str = "greedy",
) -> str:
    """Back-compat wrapper for the legacy ``web_api.model_call`` signature."""
    fp_code = _FP_ALIASES.get(fp, fp)
    assert fp_code in fp_names, f"unknown fingerprint: {fp}"
    if checkpoint is None:
        ckpt_path = default_ckpt_dir() / f"{fp_code}_{model_type}_checkpoint.pth"
    else:
        ckpt_path = Path(checkpoint)
        if not ckpt_path.is_absolute():
            ckpt_path = default_ckpt_dir() / ckpt_path
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(ckpt_path)

    p = Predictor.from_checkpoint(
        ckpt_path,
        fp=fp_code,
        model_type=model_type,
        sp_dir=default_sp_dir(),
    )
    out = p.predict(input, decode=decode)
    if isinstance(out, tuple):
        out = out[0]
    if isinstance(out, list):
        out = out[0]
    return str(out).replace(" ", "")
