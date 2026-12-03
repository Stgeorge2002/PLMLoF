"""Training rows for the code student.

A row is one reference plus one edit list. Extra samples of that same pair
raise the weight by ``1 + log(count)``, capped, and do not become extra
sequences. The reference embedding is stored on the row; the sample protein
is not.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import math
from collections import OrderedDict
from pathlib import Path

import torch
from torch.utils.data import Dataset

from plmlof.code_tokens import REF_MAX_LEN, diff_sequences, encode_chain, featurize
from plmlof.data.features import LOF_LEAK_NUC_INDICES, extract_nucleotide_features
from plmlof.mutcode import apply_edits, parse_codes, read_fasta, sha256_seq, validate_edits
from plmlof.utils.sequence_utils import translate_dna

WEIGHT_CAP = 5.0


def canonical_codes(edits: list) -> str:
    """Stable JSON for one edit list, sorted by start."""
    triples = []
    for edit in edits:
        if isinstance(edit, tuple):
            start, delete_length, inserted = edit
        else:
            start, delete_length, inserted = edit.start, edit.delete_length, edit.inserted
        triples.append((int(start), int(delete_length), str(inserted)))
    triples.sort(key=lambda item: item[0])
    return json.dumps(triples, separators=(",", ":"), ensure_ascii=True)


def dedup_weight(count: int, mean_weight: float, cap: float = WEIGHT_CAP) -> float:
    """One copy keeps its weight. Repeats grow with log(count) and then stop."""
    if count < 1:
        raise ValueError("count must be >= 1")
    scaled = float(mean_weight) * (1.0 + math.log(count))
    return float(min(cap, scaled))


def split_name(gene: str, codes: str, mode: str, seed: int = 42) -> str:
    """Assign train/val/test. ``edit`` holds out code lists; ``gene`` holds out genes."""
    if mode == "none":
        return "train"
    if mode not in ("edit", "gene"):
        raise ValueError(f"split mode must be edit, gene, or none, got {mode!r}")
    payload = gene if mode == "gene" else f"{gene}\n{codes}"
    digest = hashlib.sha256(f"{seed}\n{payload}".encode("utf-8")).digest()
    bucket = int.from_bytes(digest[:4], "big") / 2**32
    if bucket < 0.15:
        return "test"
    if bucket < 0.25:
        return "val"
    return "train"


def mask_leak_features(features: torch.Tensor) -> torch.Tensor:
    """Zero the length/stop features the wreck rule already uses."""
    out = features.clone()
    out[..., list(LOF_LEAK_NUC_INDICES)] = 0
    return out


def _features_dict(features: CodeFeatures) -> dict:
    return {
        "edit_num": features.edit_num,
        "edit_mask": features.edit_mask,
        "inserted_ids": features.inserted_ids,
        "deleted_ids": features.deleted_ids,
        "window_ids": features.window_ids,
        "n_edits": features.n_edits,
        "alphabet": features.alphabet,
    }


def row_from_proteins(
    reference: str,
    variant: str,
    *,
    gene: str,
    target: float,
    sample_weight: float = 1.0,
    soft_target: float | None = None,
    is_wreck: bool = False,
    is_missense: bool = False,
    dms_zscore: float = float("nan"),
    protein_id: str = "",
    channel: str = "",
    ref_mean: torch.Tensor | None = None,
    ref_max: torch.Tensor | None = None,
    teacher_var_mean: torch.Tensor | None = None,
    teacher_var_max: torch.Tensor | None = None,
    mask_leak: bool = False,
    encode_reference: bool = False,
) -> dict:
    """One training row from a protein pair. The diff is the edit list."""
    reference = reference.replace("*", "")
    variant = variant.replace("*", "")
    edits = diff_sequences(reference, variant)
    features = featurize(reference, edits, alphabet="aa")
    nucleotide = extract_nucleotide_features(reference, variant)
    if mask_leak:
        nucleotide = mask_leak_features(nucleotide)
    row = _features_dict(features)
    row.update(
        {
            "nucleotide_features": nucleotide,
            "gene": gene,
            "protein_id": protein_id,
            "channel": channel,
            "target": float(target),
            "sample_weight": float(sample_weight),
            "soft_target": None if soft_target is None else float(soft_target),
            "is_wreck": bool(is_wreck),
            "is_missense": bool(is_missense),
            "dms_zscore": float(dms_zscore),
            "codes": canonical_codes(edits),
            "ref_key": sha256_seq(reference),
            "ref_mean": ref_mean,
            "ref_max": ref_max,
            "teacher_var_mean": teacher_var_mean,
            "teacher_var_max": teacher_var_max,
            "ref_ids": encode_chain(reference, alphabet="aa") if encode_reference else None,
        }
    )
    return row


def row_from_dna_codes(
    reference: str,
    codes: str | list | None,
    *,
    gene: str,
    target: float | None = None,
    sample_weight: float = 1.0,
    soft_target: float | None = None,
    is_wreck: bool = False,
    is_missense: bool = False,
    dms_zscore: float = float("nan"),
    protein_id: str = "",
    channel: str = "",
    ref_mean: torch.Tensor | None = None,
    ref_max: torch.Tensor | None = None,
    mask_leak: bool = False,
    reference_sha256: str | None = None,
    target_sha256: str | None = None,
    encode_reference: bool = False,
) -> dict:
    """One row from a MutCode reference and its edit list.

    Translation builds the 12 protein features the sequence head already
    sees. That is string work. The sample is not embedded.
    """
    if reference_sha256 is not None and sha256_seq(reference) != reference_sha256:
        raise ValueError(
            f"{gene}: reference FASTA does not match reference_sha256 "
            f"(expected {reference_sha256})"
        )
    edits = parse_codes(codes)
    validate_edits(edits, len(reference))
    variant = apply_edits(reference, edits)
    if target_sha256 is not None and sha256_seq(variant) != target_sha256:
        raise ValueError(f"{gene}: reconstructed DNA does not match target_sha256")
    features = featurize(reference, edits, alphabet="dna")
    ref_aa = translate_dna(reference).replace("*", "")
    var_aa = translate_dna(variant).replace("*", "")
    if encode_reference and not ref_aa:
        raise ValueError(f"{gene}: translation is empty, so the reference reader has no protein")
    nucleotide = extract_nucleotide_features(ref_aa, var_aa)
    if mask_leak:
        nucleotide = mask_leak_features(nucleotide)
    row = _features_dict(features)
    row.update(
        {
            "nucleotide_features": nucleotide,
            "gene": gene,
            "protein_id": protein_id or sha256_seq(reference),
            "channel": channel,
            "target": None if target is None else float(target),
            "sample_weight": float(sample_weight),
            "soft_target": None if soft_target is None else float(soft_target),
            "is_wreck": bool(is_wreck),
            "is_missense": bool(is_missense),
            "dms_zscore": float(dms_zscore),
            "codes": canonical_codes(edits),
            "ref_key": sha256_seq(reference),
            "ref_mean": ref_mean,
            "ref_max": ref_max,
            "teacher_var_mean": None,
            "teacher_var_max": None,
            "variant_dna": variant,
            "ref_protein": ref_aa,
            "var_protein": var_aa,
            "ref_ids": encode_chain(ref_aa, alphabet="aa") if encode_reference else None,
        }
    )
    return row


def dedup_rows(rows: list[dict], cap: float = WEIGHT_CAP) -> list[dict]:
    """Collapse identical (reference hash, codes) rows."""
    groups: OrderedDict[tuple[str, str], list[dict]] = OrderedDict()
    for row in rows:
        groups.setdefault((row["ref_key"], row["codes"]), []).append(row)
    kept: list[dict] = []
    for members in groups.values():
        base = dict(members[0])
        weights = [float(member["sample_weight"]) for member in members]
        targets = [member["target"] for member in members if member["target"] is not None]
        softs = [member["soft_target"] for member in members if member["soft_target"] is not None]
        base["sample_weight"] = dedup_weight(len(members), sum(weights) / len(weights), cap)
        base["n_samples"] = len(members)
        if targets:
            base["target"] = float(sum(targets) / len(targets))
        if softs:
            base["soft_target"] = float(sum(softs) / len(softs))
        base["is_wreck"] = any(bool(member["is_wreck"]) for member in members)
        base["is_missense"] = any(bool(member["is_missense"]) for member in members)
        kept.append(base)
    return kept


def assign_splits(rows: list[dict], mode: str, seed: int = 42) -> None:
    for row in rows:
        row["split"] = split_name(str(row["gene"]), str(row["codes"]), mode, seed)


def rows_to_cache(
    rows: list[dict],
    *,
    mask_leak: bool,
    hidden_size: int,
    encode_reference: bool | None = None,
) -> dict:
    """Stack rows.

    Sequence mode stores token ids of the reference protein. Embedding mode
    stores ESM2 ``ref_mean`` and ``ref_max``. A cache is one mode, not a mix.
    """
    if not rows:
        raise ValueError("no rows to cache")
    widths = {int(row["edit_num"].shape[0]) for row in rows}
    if len(widths) != 1:
        raise ValueError(f"a cache holds one edit width, got {sorted(widths)}")
    have_ids = [row.get("ref_ids") is not None for row in rows]
    if encode_reference is None:
        encode_reference = all(have_ids)
    if encode_reference and not all(have_ids):
        raise ValueError("sequence-mode cache has rows without ref_ids")
    if not encode_reference:
        missing = [row["gene"] for row in rows if row.get("ref_mean") is None or row.get("ref_max") is None]
        if missing:
            preview = ", ".join(missing[:5])
            raise ValueError(f"{len(missing)} rows have no reference embedding, including: {preview}")
    if any(row["target"] is None and row["soft_target"] is None for row in rows):
        raise ValueError("every row needs target or soft_target")

    def _field(name: str, dtype: torch.dtype | None = None) -> torch.Tensor:
        values = [row[name] for row in rows]
        if torch.is_tensor(values[0]):
            return torch.stack(values).contiguous()
        tensor = torch.tensor(values)
        return tensor.to(dtype) if dtype is not None else tensor

    soft_present = [row["soft_target"] is not None for row in rows]
    if any(soft_present) and not all(soft_present):
        raise ValueError("soft_target is set on some rows and missing on others")
    have_soft = all(soft_present)
    targets = []
    for row in rows:
        if row["target"] is None:
            targets.append(float(row["soft_target"]))
        else:
            targets.append(float(row["target"]))

    cache = {
        "code_student": True,
        "encode_reference": bool(encode_reference),
        "mask_leak": bool(mask_leak),
        "hidden_size": int(hidden_size),
        "max_edits": int(rows[0]["edit_num"].shape[0]),
        "edit_num": _field("edit_num"),
        "edit_mask": _field("edit_mask"),
        "inserted_ids": _field("inserted_ids"),
        "deleted_ids": _field("deleted_ids"),
        "window_ids": _field("window_ids"),
        "n_edits": _field("n_edits"),
        "nucleotide_features": _field("nucleotide_features"),
        "target": torch.tensor(targets, dtype=torch.float32),
        "sample_weight": _field("sample_weight", torch.float32),
        "dms_zscore": _field("dms_zscore", torch.float32),
        "is_wreck": torch.tensor([bool(row["is_wreck"]) for row in rows]),
        "is_missense": torch.tensor([bool(row["is_missense"]) for row in rows]),
        "genes": [str(row["gene"]) for row in rows],
        "protein_ids": [str(row.get("protein_id", "")) for row in rows],
        "channels": [str(row.get("channel", "")) for row in rows],
        "codes": [str(row["codes"]) for row in rows],
        "split": [str(row.get("split", "train")) for row in rows],
        "n_samples": torch.tensor([int(row.get("n_samples", 1)) for row in rows], dtype=torch.long),
    }
    if have_soft:
        cache["soft_target"] = torch.tensor(
            [float(row["soft_target"]) for row in rows], dtype=torch.float32
        )
    if encode_reference:
        stacked = torch.stack([row["ref_ids"].long() for row in rows])
        if stacked.ndim != 2 or stacked.shape[1] != REF_MAX_LEN:
            raise ValueError(f"ref_ids must be [rows, {REF_MAX_LEN}], got {tuple(stacked.shape)}")
        cache["ref_ids"] = stacked.to(torch.uint8).contiguous()
    else:
        cache["ref_mean"] = _field("ref_mean")
        cache["ref_max"] = _field("ref_max")
        width = int(cache["ref_mean"].shape[-1])
        if width != hidden_size:
            raise ValueError(f"reference embedding width {width} != hidden_size {hidden_size}")
    if all(row.get("teacher_var_mean") is not None for row in rows):
        cache["teacher_var_mean"] = _field("teacher_var_mean")
        cache["teacher_var_max"] = _field("teacher_var_max")
    return cache


def save_ref_store(path: str | Path, genes: dict[str, tuple[torch.Tensor, torch.Tensor]]) -> None:
    """Write ``gene → (mean, max)`` as stacked tensors."""
    if not genes:
        raise ValueError("reference store is empty")
    names = list(genes)
    mean = torch.stack([genes[name][0].float().cpu() for name in names])
    maximum = torch.stack([genes[name][1].float().cpu() for name in names])
    if mean.shape != maximum.shape:
        raise ValueError("mean and max stores differ in shape")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"genes": names, "mean": mean, "max": maximum, "hidden_size": int(mean.shape[-1])},
        path,
    )


def load_ref_store(path: str | Path) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    blob = torch.load(path, map_location="cpu", weights_only=False)
    return {
        gene: (blob["mean"][index], blob["max"][index])
        for index, gene in enumerate(blob["genes"])
    }


def read_table_lines(path: str | Path) -> list[str]:
    """TSV lines with leading ``#`` metadata removed. Gzip is accepted."""
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", newline="") as handle:
        lines = handle.readlines()
    while lines and lines[0].startswith("#"):
        lines.pop(0)
    if not lines:
        raise ValueError(f"{path} has no table header")
    return lines


def iter_code_table(path: str | Path):
    """Yield MutCode or LoF-matrix rows with gene, codes, and optional scores."""
    csv.field_size_limit(10_000_000)
    reader = csv.DictReader(read_table_lines(path), delimiter="\t")
    if not reader.fieldnames:
        raise ValueError(f"{path} has no header")
    for raw in reader:
        gene = (raw.get("gene") or raw.get("Gene") or "").strip()
        if not gene:
            raise ValueError("code table row is missing gene/Gene")
        codes = raw.get("codes", None)
        if codes is None:
            codes = raw.get("Mutation_Codes")
        sample = (raw.get("sample") or raw.get("Sample") or "").strip()

        def _float(key: str) -> float | None:
            text = raw.get(key)
            if text is None or text == "":
                return None
            return float(text)

        soft = _float("soft_target")
        if soft is None:
            soft = _float("lof_score")
        yield {
            "gene": gene,
            "sample": sample,
            "codes": codes if codes is not None else "[]",
            "reference_sha256": (raw.get("reference_sha256") or "").strip() or None,
            "target_sha256": (raw.get("target_sha256") or "").strip() or None,
            "target": _float("target"),
            "soft_target": soft,
            "sample_weight": _float("sample_weight") or 1.0,
        }


def attach_store(
    rows: list[dict],
    store: dict[str, tuple[torch.Tensor, torch.Tensor]],
    *,
    key: str = "gene",
) -> None:
    missing: list[str] = []
    for row in rows:
        name = row[key]
        pair = store.get(name)
        if pair is None:
            missing.append(str(name))
            continue
        row["ref_mean"], row["ref_max"] = pair
    if missing:
        preview = ", ".join(missing[:5])
        raise KeyError(f"{len(missing)} genes missing from the reference store, including: {preview}")


def collate_code_batch(rows: list[dict]) -> dict:
    """Stack tensors and leave gene names as a list. Default collate rejects strings."""
    keys = rows[0].keys()
    batch: dict = {}
    for key in keys:
        values = [row[key] for row in rows]
        if isinstance(values[0], str):
            batch[key] = values
        else:
            batch[key] = torch.stack(values)
    return batch


class CodeCacheDataset(Dataset):
    """Rows written by ``scripts/build_code_cache.py``."""

    def __init__(self, path: str | Path, split: str | None = None):
        blob = torch.load(path, map_location="cpu", weights_only=False)
        if not blob.get("code_student"):
            raise ValueError(f"{path} is not a code-student cache")
        self.blob = blob
        self.hidden_size = int(blob["hidden_size"])
        self.mask_leak = bool(blob.get("mask_leak", False))
        self.encode_reference = bool(blob.get("encode_reference", False))
        self.max_edits = int(blob.get("max_edits", blob["edit_num"].shape[1]))
        splits = list(blob.get("split", ["train"] * len(blob["genes"])))
        if split is None:
            self.indices = list(range(len(splits)))
        else:
            self.indices = [i for i, name in enumerate(splits) if name == split]
        self._has_soft = "soft_target" in blob
        self._has_teacher_var = "teacher_var_mean" in blob

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, position: int) -> dict:
        index = self.indices[position]
        row = {
            "edit_num": self.blob["edit_num"][index],
            "edit_mask": self.blob["edit_mask"][index],
            "inserted_ids": self.blob["inserted_ids"][index],
            "deleted_ids": self.blob["deleted_ids"][index],
            "window_ids": self.blob["window_ids"][index],
            "n_edits": self.blob["n_edits"][index],
            "nucleotide_features": self.blob["nucleotide_features"][index],
            "target": self.blob["target"][index],
            "sample_weight": self.blob["sample_weight"][index],
            "dms_zscore": self.blob["dms_zscore"][index],
            "is_wreck": self.blob["is_wreck"][index],
            "is_missense": self.blob["is_missense"][index],
            "gene": self.blob["genes"][index],
            "protein_id": self.blob["protein_ids"][index],
            "channel": self.blob["channels"][index],
        }
        if self.encode_reference:
            row["ref_ids"] = self.blob["ref_ids"][index].long()
        else:
            row["ref_mean"] = self.blob["ref_mean"][index]
            row["ref_max"] = self.blob["ref_max"][index]
        if self._has_soft:
            row["soft_target"] = self.blob["soft_target"][index]
        if self._has_teacher_var:
            row["teacher_var_mean"] = self.blob["teacher_var_mean"][index]
            row["teacher_var_max"] = self.blob["teacher_var_max"][index]
        return row


def load_aligned_soft_targets(path: str | Path, n_rows: int) -> torch.Tensor:
    tensor = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(tensor, dict):
        tensor = tensor["scores"] if "scores" in tensor else tensor["soft_target"]
    tensor = torch.as_tensor(tensor, dtype=torch.float32).view(-1)
    if tensor.numel() != n_rows:
        raise ValueError(f"soft targets length {tensor.numel()} != {n_rows} rows")
    return tensor


def read_fasta_gene(reference_fasta: str | Path, gene: str) -> str:
    sequences = read_fasta(reference_fasta)
    try:
        return sequences[gene]
    except KeyError as exc:
        raise KeyError(f"{gene} is not in {reference_fasta}") from exc
