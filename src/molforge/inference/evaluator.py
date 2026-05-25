"""Evaluate a checkpoint against a validation/test loader.

One implementation replaces the historical ``evaluate.py`` +
``concurrent_evaluate.py`` pair. The CLI surface (``--pred_file``,
``--num_samples``, ``--decode``) is preserved, but the bugs (greedy path
referring to an undefined ``pred_smiles``, double-counted invalid truth
rows, etc.) are fixed.
"""

from __future__ import annotations

import datetime
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

import sentencepiece as spm
import torch
from tqdm import tqdm

from ..config.defaults import pad_id
from .decoder import beam_search, greedy_search


@dataclass
class EvalReport:
    total: int = 0
    invalid_truth: int = 0
    invalid_pred: int = 0
    exact_match: int = 0  # exact structural match via InChI
    tanimoto_100: int = 0
    tanimoto_90: int = 0
    tanimoto_85: int = 0
    tanimoto_80: int = 0
    tanimoto_70: int = 0
    tanimoto_60: int = 0
    tanimoto_50: int = 0
    tanimoto_40: int = 0
    tanimoto_30: int = 0
    tanimoto_20: int = 0
    tanimoto_00: int = 0  # (0, 0.2)
    tanimoto_sum: float = 0.0
    topk: Counter = field(default_factory=Counter)
    elapsed_s: float = 0.0

    def mean_tanimoto(self) -> float:
        assessed = max(1, self.total - self.invalid_truth)
        return self.tanimoto_sum / assessed

    def pretty(self) -> str:
        assessed = max(1, self.total - self.invalid_truth)
        return (
            f"mean_tanimoto = {self.mean_tanimoto():.4f}\n"
            f"total={self.total} invalid_truth={self.invalid_truth} assessed={assessed}\n"
            f"Exact match: Structure={self.exact_match} ({self.exact_match/assessed:.2%})\n"
            f"  Tanimoto=1.0: {self.tanimoto_100} ({self.tanimoto_100/assessed:.2%})\n"
            f"  >=0.9: {self.tanimoto_90}\n"
            f"  >=0.85: {self.tanimoto_85}\n"
            f"  >=0.80: {self.tanimoto_80}\n"
            f"  >=0.70: {self.tanimoto_70}\n"
            f"  >=0.60: {self.tanimoto_60}\n"
            f"  >=0.50: {self.tanimoto_50}\n"
            f"  >=0.40: {self.tanimoto_40}\n"
            f"  >=0.30: {self.tanimoto_30}\n"
            f"  >=0.20: {self.tanimoto_20}\n"
            f"  (0,0.2): {self.tanimoto_00}\n"
            f"  invalid_pred: {self.invalid_pred}\n"
            f"topk: {dict(self.topk)}\n"
            f"elapsed: {self.elapsed_s:.1f}s"
        )


# -------------------------------------------------------------------- #
# Helpers
# -------------------------------------------------------------------- #
def _morgan_bits(mol, nBits: int = 2048):
    from rdkit.Chem import AllChem
    return AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=nBits)


def morgan_fp_tanimoto(truth_smi: str, pred_smi: str, inchi_standardise: bool = True) -> float:
    from rdkit import Chem, DataStructs, RDLogger

    RDLogger.DisableLog("rdApp.*")
    try:
        pred_mol = Chem.MolFromSmiles(pred_smi)
        truth_mol = Chem.MolFromSmiles(truth_smi)
    except Exception:
        return 0.0
    if pred_mol is None or truth_mol is None:
        return 0.0
    if inchi_standardise:
        try:
            pred_mol = Chem.MolFromInchi(Chem.MolToInchi(pred_mol))
            truth_mol = Chem.MolFromInchi(Chem.MolToInchi(truth_mol))
        except Exception:
            return 0.0
        if pred_mol is None or truth_mol is None:
            return 0.0
    return float(DataStructs.TanimotoSimilarity(_morgan_bits(truth_mol), _morgan_bits(pred_mol)))


def bucket_tanimoto(report: EvalReport, tanimoto: float) -> None:
    if tanimoto == 1.0:
        report.tanimoto_100 += 1
    elif tanimoto >= 0.90:
        report.tanimoto_90 += 1
    elif tanimoto >= 0.85:
        report.tanimoto_85 += 1
    elif tanimoto >= 0.80:
        report.tanimoto_80 += 1
    elif tanimoto >= 0.70:
        report.tanimoto_70 += 1
    elif tanimoto >= 0.60:
        report.tanimoto_60 += 1
    elif tanimoto >= 0.50:
        report.tanimoto_50 += 1
    elif tanimoto >= 0.40:
        report.tanimoto_40 += 1
    elif tanimoto >= 0.30:
        report.tanimoto_30 += 1
    elif tanimoto >= 0.20:
        report.tanimoto_20 += 1
    elif tanimoto > 0.0:
        report.tanimoto_00 += 1
    else:
        report.invalid_pred += 1


def _maybe_canonicalize_selfies(seq: str) -> str:
    import selfies as sf
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    try:
        return Chem.CanonSmiles(sf.decoder(seq))
    except Exception:
        try:
            return sf.decoder(seq)
        except Exception:
            return ""


# -------------------------------------------------------------------- #
# Evaluator
# -------------------------------------------------------------------- #
class Evaluator:
    """Run a model over a validation/test loader and compute metrics.

    Parameters
    ----------
    model:
        A :class:`Transformer` already in ``eval()``.
    device:
        Device on which to run decoding.
    src_sp_prefix, trg_sp_prefix:
        SentencePiece prefixes; used to decode ids back to strings.
    model_type:
        ``smiles`` or ``selfies``; controls canonicalization.
    decode:
        ``greedy`` or ``beam``.
    beam_size:
        Beam size when ``decode='beam'``.
    pred_file:
        If set, each assessed sample writes a TSV row (truth_inchi,
        structure_match, first_tanimoto, best_tanimoto, predicted_inchis...).
    """

    def __init__(
        self,
        model,
        device,
        src_sp_prefix: str | Path,
        trg_sp_prefix: str | Path,
        *,
        model_type: str = "smiles",
        decode: str = "beam",
        beam_size: int = 10,
        pred_file: str | Path | None = None,
        limit: int | None = None,
    ) -> None:
        self.model = model
        self.device = device
        self.model_type = model_type
        self.decode = decode
        self.beam_size = beam_size
        self.pred_file = Path(pred_file) if pred_file else None
        self.limit = limit
        self.src_sp = spm.SentencePieceProcessor()
        self.trg_sp = spm.SentencePieceProcessor()
        self.src_sp.Load(f"{src_sp_prefix}.model")
        self.trg_sp.Load(f"{trg_sp_prefix}.model")

    # ------------------------------------------------------------------
    def _run_example(
        self,
        model,
        src_input: torch.Tensor,
        trg_output: torch.Tensor,
        trg_text: str | None,
    ) -> tuple[str, list[str]]:
        """Return ``(truth_smiles, predicted_smiles_candidates)``."""
        from rdkit import RDLogger

        RDLogger.DisableLog("rdApp.*")
        src_j = src_input.unsqueeze(0).to(self.device)
        e_mask = (src_j != pad_id).unsqueeze(1).to(self.device)
        e_input = model.src_positional_encoder(model.src_embedding(src_j))
        e_output = model.encoder(e_input, e_mask)

        if self.decode == "greedy":
            s_pred = greedy_search(model, e_output, e_mask, self.trg_sp, self.device)
            preds = [s_pred.replace(" ", "")]
        else:
            s_preds, _ = beam_search(
                model, e_output, e_mask, self.trg_sp, self.device,
                beam_size=self.beam_size, return_candidates=True,
            )
            preds = [p.replace(" ", "") for p in s_preds]

        if trg_text is not None:
            truth_smi = trg_text.replace(" ", "")
        else:
            s_truth = self.trg_sp.decode_ids(trg_output.tolist())
            truth_smi = s_truth.replace(" ", "")
            if self.model_type == "selfies":
                truth_smi = _maybe_canonicalize_selfies(truth_smi)
        if self.model_type == "selfies":
            preds = [_maybe_canonicalize_selfies(p) for p in preds]
        return truth_smi, preds

    # ------------------------------------------------------------------
    def evaluate(self, loader: Iterable) -> EvalReport:
        from rdkit import Chem, RDLogger

        RDLogger.DisableLog("rdApp.*")
        report = EvalReport()
        start_time = datetime.datetime.now()

        out_fh = None
        bunch: list[str] = []
        bunch_size = 10
        if self.pred_file:
            out_fh = open(self.pred_file, "w", encoding="utf-8")

        self.model.eval()
        processed = 0
        with torch.no_grad():
            for batch in tqdm(loader, desc=f"evaluate-{self.decode}", leave=False):
                if len(batch) == 4:
                    src_input, _trg_input, trg_output, trg_text_list = batch
                else:
                    src_input, _trg_input, trg_output = batch
                    trg_text_list = [None] * len(src_input)
                src_input = src_input.to(self.device)
                trg_output = trg_output.to(self.device)
                for j in range(len(src_input)):
                    truth_smi, preds = self._run_example(
                        self.model,
                        src_input[j],
                        trg_output[j],
                        trg_text_list[j] if trg_text_list is not None else None,
                    )
                    report.total += 1

                    true_mol = Chem.MolFromSmiles(truth_smi)
                    if true_mol is None:
                        report.invalid_truth += 1
                        if out_fh is not None:
                            out_fh.write("None\n")
                        continue
                    true_inchi = Chem.MolToInchi(true_mol)
                    best_tan = 0.0
                    first_tan: float | None = None
                    structure_match = False
                    pred_inchis: list[str] = []
                    for rank, pred_smi in enumerate(preds):
                        pred_mol = Chem.MolFromSmiles(pred_smi)
                        if pred_mol is None:
                            tan = 0.0
                            pred_inchis.append("")
                        else:
                            tan = morgan_fp_tanimoto(truth_smi, pred_smi)
                            pred_inchis.append(Chem.MolToInchi(pred_mol))
                            if not structure_match and pred_inchis[-1] == true_inchi:
                                report.exact_match += 1
                                report.topk[rank] += 1
                                structure_match = True
                        if first_tan is None:
                            first_tan = tan
                        if tan > best_tan:
                            best_tan = tan

                    report.tanimoto_sum += best_tan
                    bucket_tanimoto(report, best_tan)

                    if out_fh is not None:
                        row = [
                            true_inchi,
                            str(structure_match),
                            f"{first_tan:.4f}" if first_tan is not None else "nan",
                            f"{best_tan:.4f}",
                        ] + pred_inchis
                        bunch.append("\t".join(row) + "\n")
                        if len(bunch) >= bunch_size:
                            out_fh.write("".join(bunch))
                            out_fh.flush()
                            bunch.clear()
                    processed += 1
                    if self.limit is not None and processed >= self.limit:
                        break
                if self.limit is not None and processed >= self.limit:
                    break

        if out_fh is not None:
            if bunch:
                out_fh.write("".join(bunch))
                out_fh.flush()
            out_fh.close()

        end_time = datetime.datetime.now()
        report.elapsed_s = (end_time - start_time).total_seconds()
        return report


class ChemBERTaEmbeddingEvaluator(Evaluator):
    """Evaluator for models conditioned on precomputed dense embeddings."""

    def __init__(
        self,
        model,
        device,
        trg_sp_prefix: str | Path,
        *,
        model_type: str = "smiles",
        decode: str = "beam",
        beam_size: int = 10,
        pred_file: str | Path | None = None,
        limit: int | None = None,
    ) -> None:
        self.model = model
        self.device = device
        self.model_type = model_type
        self.decode = decode
        self.beam_size = beam_size
        self.pred_file = Path(pred_file) if pred_file else None
        self.limit = limit
        self.src_sp = None
        self.trg_sp = spm.SentencePieceProcessor()
        self.trg_sp.Load(f"{trg_sp_prefix}.model")

    def _run_example(
        self,
        model,
        src_input: torch.Tensor,
        trg_output: torch.Tensor,
        trg_text: str | None,
    ) -> tuple[str, list[str]]:
        from rdkit import RDLogger

        RDLogger.DisableLog("rdApp.*")
        src_j = src_input.unsqueeze(0).to(self.device)
        e_output, e_mask = model.encode_source(src_j)

        if self.decode == "greedy":
            s_pred = greedy_search(model, e_output, e_mask, self.trg_sp, self.device)
            preds = [s_pred.replace(" ", "")]
        else:
            s_preds, _ = beam_search(
                model,
                e_output,
                e_mask,
                self.trg_sp,
                self.device,
                beam_size=self.beam_size,
                return_candidates=True,
            )
            preds = [p.replace(" ", "") for p in s_preds]

        if trg_text is not None:
            truth_smi = trg_text.replace(" ", "")
        else:
            s_truth = self.trg_sp.decode_ids(trg_output.tolist())
            truth_smi = s_truth.replace(" ", "")
            if self.model_type == "selfies":
                truth_smi = _maybe_canonicalize_selfies(truth_smi)
        if self.model_type == "selfies":
            preds = [_maybe_canonicalize_selfies(p) for p in preds]
        return truth_smi, preds
