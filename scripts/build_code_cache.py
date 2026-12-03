#!/usr/bin/env python3
"""Build a code-student cache from proteins or from MutCode.

Protein path (same row order as an ESM2 embedding cache)::

    python scripts/build_code_cache.py \\
      --parquet data/processed/lof/train.parquet \\
      --embeddings $PLMLOF_EMB_DIR_8M/lof/train_embeddings.pt \\
      --soft-targets data/processed/lof/train_soft.pt \\
      --output data/processed/lof/train_codes.pt

Sequence mode tokenizes the reference protein and does not read ESM2 pools::

    python scripts/build_code_cache.py \\
      --parquet data/processed/lof/train.parquet \\
      --soft-targets data/processed/lof/train_soft.pt \\
      --encode-reference \\
      --output data/processed/lof/train_codes_seq.pt

MutCode path (reference vectors already embedded)::

    python scripts/build_code_cache.py \\
      --codes mutation_codes.tsv.gz \\
      --reference genes.fa \\
      --ref-store ref_embeddings.pt \\
      --output data/processed/lof/codes.pt

Rows are deduplicated on (reference sequence hash, edit list). The weight
of a repeated pair is ``min(5, mean_weight * (1 + log(count)))``.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd
import torch

from plmlof.code_tokens import EDIT_WIDTHS
from plmlof.code_data import (
    assign_splits,
    attach_store,
    dedup_rows,
    iter_code_table,
    load_aligned_soft_targets,
    load_ref_store,
    read_fasta,
    row_from_dna_codes,
    row_from_proteins,
    rows_to_cache,
)

logger = logging.getLogger(__name__)


def _rows_from_parquet(args: argparse.Namespace) -> tuple[list[dict], int]:
    frame = pd.read_parquet(args.parquet)
    embeddings = None
    if not args.encode_reference:
        embeddings = torch.load(args.embeddings, map_location="cpu", weights_only=False)
        n = len(frame)
        if int(embeddings["ref_mean"].shape[0]) != n:
            raise SystemExit(
                f"parquet rows {n} != embedding rows {embeddings['ref_mean'].shape[0]}"
            )
        hidden = int(embeddings["ref_mean"].shape[-1])
    else:
        hidden = int(args.hidden_size)
    n = len(frame)
    soft = None
    if args.soft_targets is not None:
        soft = load_aligned_soft_targets(args.soft_targets, n)
    elif "soft_target" in frame.columns:
        soft_column = frame["soft_target"]
    else:
        soft_column = None
    rows: list[dict] = []
    has_var = embeddings is not None and "var_mean" in embeddings and "var_max" in embeddings
    for index in range(n):
        if soft is not None:
            soft_value = float(soft[index])
        elif soft_column is not None and pd.notna(soft_column.iloc[index]):
            soft_value = float(soft_column.iloc[index])
        else:
            soft_value = None
        wreck = bool(frame["is_wreck"].iloc[index]) if "is_wreck" in frame.columns else False
        miss = bool(frame["is_missense"].iloc[index]) if "is_missense" in frame.columns else False
        if "dms_zscore" in frame.columns and pd.notna(frame["dms_zscore"].iloc[index]):
            z = float(frame["dms_zscore"].iloc[index])
        else:
            z = float("nan")
        gene = str(frame["gene"].iloc[index]) if "gene" in frame.columns else str(index)
        target = float(frame["target"].iloc[index])
        weight = float(frame["sample_weight"].iloc[index]) if "sample_weight" in frame.columns else 1.0
        protein = str(frame["protein_id"].iloc[index]) if "protein_id" in frame.columns else ""
        channel = str(frame["channel"].iloc[index]) if "channel" in frame.columns else ""
        # A ladder parquet already stores the DNA triples. A protein diff would
        # collapse that list and send a 2,048-triple row into a much smaller width.
        if "codes" in frame.columns and "ref_dna" in frame.columns:
            rows.append(
                row_from_dna_codes(
                    str(frame["ref_dna"].iloc[index]),
                    frame["codes"].iloc[index],
                    gene=gene,
                    target=target,
                    sample_weight=weight,
                    soft_target=soft_value,
                    is_wreck=wreck,
                    is_missense=miss,
                    dms_zscore=z,
                    protein_id=protein,
                    channel=channel,
                    ref_mean=None if args.encode_reference else embeddings["ref_mean"][index],
                    ref_max=None if args.encode_reference else embeddings["ref_max"][index],
                    mask_leak=args.mask_leak,
                    encode_reference=args.encode_reference,
                )
            )
            continue
        rows.append(
            row_from_proteins(
                str(frame["ref_protein"].iloc[index]),
                str(frame["var_protein"].iloc[index]),
                gene=str(frame["gene"].iloc[index]) if "gene" in frame.columns else str(index),
                target=float(frame["target"].iloc[index]),
                sample_weight=float(frame["sample_weight"].iloc[index]) if "sample_weight" in frame.columns else 1.0,
                soft_target=soft_value,
                is_wreck=wreck,
                is_missense=miss,
                dms_zscore=z,
                protein_id=str(frame["protein_id"].iloc[index]) if "protein_id" in frame.columns else "",
                channel=str(frame["channel"].iloc[index]) if "channel" in frame.columns else "",
                ref_mean=None if args.encode_reference else embeddings["ref_mean"][index],
                ref_max=None if args.encode_reference else embeddings["ref_max"][index],
                teacher_var_mean=embeddings["var_mean"][index] if has_var else None,
                teacher_var_max=embeddings["var_max"][index] if has_var else None,
                mask_leak=args.mask_leak,
                encode_reference=args.encode_reference,
            )
        )
    return rows, hidden


def _rows_from_codes(args: argparse.Namespace) -> tuple[list[dict], int]:
    sequences = read_fasta(args.reference)
    store = None if args.encode_reference else load_ref_store(args.ref_store)
    hidden = int(args.hidden_size) if store is None else int(next(iter(store.values()))[0].shape[-1])
    rows: list[dict] = []
    for raw in iter_code_table(args.codes):
        gene = raw["gene"]
        if gene not in sequences:
            raise SystemExit(f"{gene} is not in {args.reference}")
        target = raw["target"] if raw["target"] is not None else raw["soft_target"]
        rows.append(
            row_from_dna_codes(
                sequences[gene],
                raw["codes"],
                gene=gene,
                target=target,
                soft_target=raw["soft_target"],
                sample_weight=raw["sample_weight"],
                mask_leak=args.mask_leak,
                reference_sha256=raw["reference_sha256"],
                target_sha256=raw["target_sha256"],
                encode_reference=args.encode_reference,
            )
        )
    if store is not None:
        attach_store(rows, store, key="gene")
    return rows, hidden


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--parquet", type=Path, default=None)
    parser.add_argument("--embeddings", type=Path, default=None, help="Aligned ESM2 cache with ref_mean/ref_max")
    parser.add_argument("--hidden-size", type=int, default=320, help="Head width when --encode-reference is set")
    parser.add_argument(
        "--encode-reference",
        action="store_true",
        help="Tokenize the reference protein. Do not read ESM2 pools.",
    )
    parser.add_argument("--soft-targets", type=Path, default=None, help="1-D tensor aligned to the parquet, before dedup")
    parser.add_argument("--codes", type=Path, default=None, help="MutCode TSV or LoF matrix")
    parser.add_argument("--reference", type=Path, default=None, help="Reference FASTA for --codes")
    parser.add_argument("--ref-store", type=Path, default=None, help="gene → ESM2 mean/max, from embed_reference_store.py")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split-mode", choices=("edit", "gene", "none"), default="edit")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dedup", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--mask-leak",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Zero length/stop features. Default keeps them, matching the sequence model.",
    )
    args = parser.parse_args()

    protein = args.parquet is not None
    codes = args.codes is not None
    if protein == codes:
        raise SystemExit("pass either --parquet or --codes")
    if protein and not args.encode_reference and args.embeddings is None:
        raise SystemExit("--parquet requires --embeddings, or pass --encode-reference")
    if codes and args.reference is None:
        raise SystemExit("--codes requires --reference")
    if codes and not args.encode_reference and args.ref_store is None:
        raise SystemExit("--codes requires --ref-store, or pass --encode-reference")

    rows, hidden = _rows_from_parquet(args) if protein else _rows_from_codes(args)
    logger.info("Featurized %s rows", len(rows))
    if args.dedup:
        rows = dedup_rows(rows)
        logger.info("Deduplicated to %s rows", len(rows))
    assign_splits(rows, args.split_mode, args.seed)
    if not any(row.get("soft_target") is not None for row in rows):
        logger.warning(
            "No soft targets. The student will train on hard targets only. "
            "Score the 8M cache with scripts/score_teacher_cache.py and pass --soft-targets to distill."
        )
    groups: dict[int, list[dict]] = {}
    for row in rows:
        groups.setdefault(int(row["edit_num"].shape[0]), []).append(row)
    if args.output.suffix == ".pt":
        if len(groups) != 1:
            raise SystemExit(
                f"rows span edit widths {sorted(groups)}. "
                "Pass a directory as --output so each width is saved on its own."
            )
        _write_cache(args.output, rows, hidden, args.mask_leak, args.encode_reference)
        return
    args.output.mkdir(parents=True, exist_ok=True)
    written = []
    for width in EDIT_WIDTHS:
        bucket = groups.get(width)
        if not bucket:
            logger.info("width %s has no rows", width)
            continue
        dest = args.output / f"w{width}.pt"
        _write_cache(dest, bucket, hidden, args.mask_leak, args.encode_reference)
        written.append(width)
    logger.info("Ladder widths written: %s", written)


def _write_cache(path: Path, rows: list[dict], hidden: int, mask_leak: bool, encode_reference: bool) -> None:
    cache = rows_to_cache(
        rows,
        mask_leak=mask_leak,
        hidden_size=hidden,
        encode_reference=encode_reference,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(cache, path)
    counts = {name: cache["split"].count(name) for name in ("train", "val", "test")}
    logger.info(
        "Wrote %s  rows=%s  width=%s  splits=%s",
        path, len(rows), cache["max_edits"], counts,
    )


if __name__ == "__main__":
    main()
