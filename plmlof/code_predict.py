"""Score MutCode rows with a trained code student.

Reference embeddings are looked up. The sample DNA is reconstructed only to
fill the same 12 protein features and wreck columns the sequence model
reports. ESM2 is not called.
"""

from __future__ import annotations

from pathlib import Path

import torch

from plmlof.code_data import (
    canonical_codes,
    collate_code_batch,
    iter_code_table,
    load_ref_store,
    row_from_dna_codes,
)
from plmlof.code_model import ensemble_scores, load_code_students
from plmlof.code_tokens import REF_MAX_LEN
from plmlof.mutcode import parse_codes, read_fasta
from plmlof.windows import edits_in_span, reference_windows
from plmlof.wreck import wreck_grade

OUTPUT_FIELDS = (
    "gene",
    "gene_id",
    "sample",
    "n_edits",
    "route",
    "lof_score",
    "lof_sd",
    "lof_p",
    "lof_q",
    "wreck",
    "wreck_kind",
    "wreck_prior",
    "in_family",
    "nearest_train_gene",
    "ref_cosine",
)

_BATCH_KEYS = (
    "edit_num",
    "edit_mask",
    "inserted_ids",
    "deleted_ids",
    "window_ids",
    "n_edits",
    "nucleotide_features",
    "ref_mean",
    "ref_max",
)


def _record_id(sample: str, gene: str) -> str:
    return f"{sample}|{gene}" if sample else gene


def _wreck_fields(ref_dna: str, row: dict) -> tuple[str, str, str]:
    ref_aa = row.get("ref_protein") or ""
    if not ref_aa:
        return "", "", ""
    structural, kind, prior = wreck_grade(
        ref_aa,
        row.get("var_protein") or "",
        ref_dna,
        row.get("variant_dna") or "",
    )
    return (
        "1" if structural else "0",
        kind,
        "" if prior is None else f"{float(prior):.4f}",
    )


def score_codes(
    table: str | Path,
    reference_fasta: str | Path,
    ref_store: str | Path | None,
    model: str | Path,
    *,
    device: torch.device | None = None,
    batch_size: int = 256,
    identity_short_circuit: bool = True,
) -> list[dict]:
    """One result dict per code-table row, in file order.

    A sequence-mode checkpoint reads the translated reference itself and
    ignores ``ref_store``. An embedding-mode checkpoint requires the store.
    """
    device = device or torch.device("cpu")
    nets = load_code_students(model, device)
    hidden = nets[0].hidden_size
    leak = bool(nets[0].mask_leak)
    encode_reference = bool(nets[0].encode_reference)
    sequences = read_fasta(reference_fasta)
    store = None
    if not encode_reference:
        if ref_store is None:
            raise ValueError("this checkpoint reads ESM2 reference vectors; pass ref_store")
        store = load_ref_store(ref_store)
    parsed = list(iter_code_table(table))

    rows: list[dict] = []
    model_slots: list[int] = []
    for raw in parsed:
        gene = raw["gene"]
        if gene not in sequences:
            raise KeyError(f"{gene} is not in {reference_fasta}")
        mean = maximum = None
        if store is not None:
            if gene not in store:
                raise KeyError(f"{gene} is not in the reference embedding store {ref_store}")
            mean, maximum = store[gene]
            if int(mean.shape[-1]) != hidden:
                raise ValueError(
                    f"reference embedding width {mean.shape[-1]} != code student hidden size {hidden}"
                )
        row = row_from_dna_codes(
            sequences[gene],
            raw["codes"],
            gene=gene,
            target=0.0 if raw["target"] is None else raw["target"],
            sample_weight=raw["sample_weight"],
            ref_mean=mean,
            ref_max=maximum,
            mask_leak=leak,
            reference_sha256=raw["reference_sha256"],
            target_sha256=raw["target_sha256"],
            encode_reference=encode_reference,
        )
        row["sample"] = raw["sample"]
        row["ref_dna"] = sequences[gene]
        if encode_reference and len(row["ref_protein"]) > REF_MAX_LEN:
            parsed_edits = parse_codes(raw["codes"])
            pieces = []
            for start, end, _ref_slice, _var_slice in reference_windows(
                row["ref_protein"], row["var_protein"], REF_MAX_LEN, parsed_edits,
            ):
                dna = sequences[gene][start * 3 : end * 3]
                if not dna:
                    continue
                local = edits_in_span(parsed_edits, start * 3, end * 3)
                if not local:
                    continue
                pieces.append(
                    row_from_dna_codes(
                        dna,
                        canonical_codes(local),
                        gene=gene,
                        target=float(row["target"]),
                        sample_weight=raw["sample_weight"],
                        ref_mean=mean,
                        ref_max=maximum,
                        mask_leak=leak,
                        encode_reference=True,
                    )
                )
            row["windows"] = pieces
        rows.append(row)
        if not (identity_short_circuit and int(row["n_edits"]) == 0):
            model_slots.append(len(rows) - 1)

    scores: dict[int, tuple[float, float]] = {}
    flat: list[tuple[int, dict]] = []
    for slot in model_slots:
        pieces = rows[slot]["windows"] if "windows" in rows[slot] else [rows[slot]]
        for piece in pieces:
            flat.append((slot, piece))
    for start in range(0, len(flat), batch_size):
        chunk = flat[start : start + batch_size]
        batch_keys = [key for key in _BATCH_KEYS if key not in {"ref_mean", "ref_max"}]
        if encode_reference:
            batch_keys.append("ref_ids")
        else:
            batch_keys.extend(["ref_mean", "ref_max"])
        batch = collate_code_batch([{key: piece[key] for key in batch_keys} for _slot, piece in chunk])
        mean, sd = ensemble_scores(nets, batch, device)
        for index, (slot, _piece) in enumerate(chunk):
            score = float(mean[index])
            current = scores.get(slot)
            if current is None or score > current[0]:
                scores[slot] = (score, float(sd[index]))

    results: list[dict] = []
    for slot, (raw, row) in enumerate(zip(parsed, rows)):
        if slot in scores:
            score, sd = scores[slot]
            route = "model"
        else:
            score, sd, route = 0.0, 0.0, "identity"
        structural, kind, prior = _wreck_fields(row["ref_dna"], row)
        gene = raw["gene"]
        sample = raw["sample"]
        results.append(
            {
                "gene": _record_id(sample, gene),
                "gene_id": gene,
                "sample": sample,
                "n_edits": str(int(row["n_edits"])),
                "route": route,
                "lof_score": f"{score:.6f}",
                "lof_sd": f"{sd:.6f}",
                "lof_p": "",
                "lof_q": "",
                "wreck": structural,
                "wreck_kind": kind,
                "wreck_prior": prior,
                "in_family": "",
                "nearest_train_gene": "",
                "ref_cosine": "",
            }
        )
    return results
