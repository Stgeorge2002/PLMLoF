#!/usr/bin/env python3
"""Build ladder caches from a scored MutCode matrix and pan-genome FASTAs.

The synthetic parquet is one event per row, so the longest edit list in it
is 1 and only the 16-wide model can be trained from it. Real sample lists
already have an 8M score in the updated LoF matrix. This script pairs each
non-empty list with the pan-genome DNA the codes were built against and
writes one cache per ladder width.

The matrix ``Reference_Length`` is the scored CDS. It is three bases shorter
than the MutCode reference when that reference still contains the stop, so
it is not the sequence the edits apply to. Empty lists are omitted: scoring
already returns 0 for them without a forward pass.

A width is written only when the edit split contains both a train row and a
val row. A single list cannot train a model.

    python scripts/build_matrix_ladder.py \\
      --matrix lof_matrix.updated.tsv \\
      --rustaroo /path/to/rustaroo \\
      --output data/processed/lof/st258_ladder
"""

from __future__ import annotations

import argparse
import csv
import logging
import re
from collections import OrderedDict, Counter
from pathlib import Path

import torch

from plmlof.code_data import (
    assign_splits,
    canonical_codes,
    dedup_weight,
    row_from_dna_codes,
    rows_to_cache,
    split_name,
)
from plmlof.code_tokens import EDIT_WIDTHS, width_for
from plmlof.mutcode import MutCodeError, parse_codes, read_fasta, sha256_seq, validate_edits

logger = logging.getLogger(__name__)


def _family(replicon: str) -> str:
    return replicon.split("__", 1)[0]


def _published(name: str) -> str:
    """Same published gene name the LoF matrix uses."""
    if name.endswith("__singleton"):
        return name
    base = name.split("~~~", 1)[0] if "~~~" in name else name
    base = base.split(";", 1)[0].split("-", 1)[0]
    if base.startswith("group_"):
        return base
    return re.sub(r"_\d{1,2}$", "", base)


def _family_dir(rustaroo: Path, family: str) -> Path:
    if family == "chromosome":
        return rustaroo / "chromosome" / "rustaroo"
    return rustaroo / "plasmids" / family / "rustaroo"


def _fasta_path(rustaroo: Path, family: str) -> Path | None:
    path = _family_dir(rustaroo, family) / "pan_genome_reference.fa"
    return path if path.is_file() else None


def _load_references(rustaroo: Path) -> dict[str, dict[str, str]]:
    families = ["chromosome"]
    plasmid_root = rustaroo / "plasmids"
    if plasmid_root.is_dir():
        families.extend(sorted(path.name for path in plasmid_root.iterdir() if path.is_dir()))
    loaded: dict[str, dict[str, str]] = {}
    for family in families:
        path = _fasta_path(rustaroo, family)
        if path is None:
            continue
        loaded[family] = read_fasta(path)
        logger.info("Loaded %s reference genes from %s", len(loaded[family]), path)
    if "chromosome" not in loaded:
        raise SystemExit(f"no chromosome pan_genome_reference.fa under {rustaroo}")
    return loaded


def _code_index(rustaroo: Path, references: dict[str, dict[str, str]]) -> dict[tuple[str, str, str, str], tuple[str, str]]:
    """Map (family, sample, published gene, codes) to the FASTA name and reference hash.

    The matrix gene column is the published name (``ccmF``). Rustaroo's
    reference for that row can be a fusion such as ``ccmF~~~ccmE``, and the
    short name is a different, shorter gene. The code string identifies the
    reference the edits were built against.
    """
    csv.field_size_limit(10_000_000)
    index: dict[tuple[str, str, str, str], tuple[str, str]] = {}
    ambiguous = 0
    for family in references:
        path = _family_dir(rustaroo, family) / "mutation_codes.tsv"
        if not path.is_file():
            raise SystemExit(f"missing {path}")
        with path.open(newline="") as handle:
            for row in csv.DictReader(handle, delimiter="\t"):
                codes = (row["codes"] or "").strip()
                if codes in ("", "[]"):
                    continue
                name = row["gene"].rsplit("/", 1)[0]
                key = (family, row["sample"], _published(name), codes)
                value = (name, (row["reference_sha256"] or "").strip())
                previous = index.get(key)
                if previous is None:
                    index[key] = value
                elif previous != value:
                    ambiguous += 1
    logger.info("Non-empty code rows indexed: %s", len(index))
    if ambiguous:
        logger.info("Sample/code pairs with two different references: %s", ambiguous)
    return index


def _collect(
    matrix: Path,
    references: dict[str, dict[str, str]],
    code_index: dict[tuple[str, str, str, str], tuple[str, str]],
) -> OrderedDict[tuple[str, str], dict]:
    """Collapse identical (reference, code list) rows and average their 8M scores."""
    csv.field_size_limit(10_000_000)
    groups: OrderedDict[tuple[str, str], dict] = OrderedDict()
    empty = 0
    no_reference = Counter()
    unmatched_n = 0
    unmatched: list[str] = []
    bad: list[str] = []
    with matrix.open(newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        required = {"Replicon", "Gene", "Sample", "LoF_Score", "Mutation_Codes"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise SystemExit(f"{matrix} is missing columns {sorted(required - set(reader.fieldnames or []))}")
        for row in reader:
            codes = (row["Mutation_Codes"] or "").strip()
            if codes in ("", "[]"):
                empty += 1
                continue
            family = _family(row["Replicon"])
            sequences = references.get(family)
            published = row["Gene"]
            if sequences is None:
                no_reference[family] += 1
                continue
            located = code_index.get((family, row["Sample"], published, codes))
            if located is None:
                unmatched_n += 1
                if len(unmatched) < 5:
                    unmatched.append(f"{row['Sample']} {family}/{published}")
                continue
            name, digest = located
            reference = sequences.get(name)
            if reference is None or sha256_seq(reference) != digest:
                bad.append(f"{row['Sample']} {family}/{name}: reference FASTA does not match reference_sha256")
                continue
            try:
                score = float(row["LoF_Score"])
            except ValueError:
                bad.append(f"{row['Sample']} {family}/{published}: LoF_Score {row['LoF_Score']!r}")
                continue
            if score != score:
                bad.append(f"{row['Sample']} {family}/{published}: LoF_Score is NaN")
                continue
            try:
                edits = parse_codes(codes)
                validate_edits(edits, len(reference))
            except MutCodeError as exc:
                bad.append(f"{row['Sample']} {family}/{name}: {exc}")
                continue
            key = (digest, canonical_codes(edits))
            slot = groups.get(key)
            if slot is None:
                groups[key] = {
                    "gene": f"{family}/{name}",
                    "reference": reference,
                    "codes": codes,
                    "n_edits": len(edits),
                    "scores": [score],
                }
            else:
                slot["scores"].append(score)
    logger.info("Empty code lists left out: %s", empty)
    logger.info("Unique reference/code pairs: %s", len(groups))
    if no_reference:
        logger.info("Rows with no pan-genome FASTA: %s", dict(no_reference))
    if unmatched_n:
        logger.info(
            "Rows whose codes are not in mutation_codes.tsv: %s. First: %s",
            unmatched_n, ", ".join(unmatched),
        )
    if bad:
        preview = "\n".join(bad[:8])
        raise SystemExit(f"{len(bad)} rows do not match their reference FASTA:\n{preview}")
    return groups


def _rows(groups: OrderedDict[tuple[str, str], dict]) -> list[dict]:
    rows = []
    for slot in groups.values():
        scores = slot["scores"]
        row = row_from_dna_codes(
            slot["reference"],
            slot["codes"],
            gene=slot["gene"],
            soft_target=sum(scores) / len(scores),
            sample_weight=dedup_weight(len(scores), 1.0),
            encode_reference=True,
        )
        row["n_samples"] = len(scores)
        rows.append(row)
    return rows


def _report(groups: OrderedDict[tuple[str, str], dict], mode: str, seed: int) -> dict[int, Counter]:
    counts: dict[int, Counter] = {width: Counter() for width in EDIT_WIDTHS}
    for slot in groups.values():
        width = width_for(slot["n_edits"])
        name = split_name(slot["gene"], canonical_codes(parse_codes(slot["codes"])), mode, seed)
        counts[width][name] += 1
    for width in EDIT_WIDTHS:
        bucket = counts[width]
        total = sum(bucket.values())
        if total == 0:
            logger.info("width %s has no rows", width)
            continue
        logger.info(
            "width %s unique=%s train=%s val=%s test=%s",
            width, total, bucket["train"], bucket["val"], bucket["test"],
        )
    return counts


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--matrix", type=Path, required=True, help="lof_matrix.updated.tsv, with Mutation_Codes and LoF_Score")
    parser.add_argument("--rustaroo", type=Path, required=True, help="Directory that contains chromosome/ and plasmids/")
    parser.add_argument("--output", type=Path, required=True, help="Directory for w16.pt, w32.pt, ...")
    parser.add_argument("--hidden-size", type=int, default=320)
    parser.add_argument("--split-mode", choices=("edit", "gene", "none"), default="edit")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true", help="Count widths and splits, and write nothing")
    args = parser.parse_args()

    references = _load_references(args.rustaroo)
    groups = _collect(args.matrix, references, _code_index(args.rustaroo, references))
    counts = _report(groups, args.split_mode, args.seed)
    if args.dry_run:
        return

    logger.info("Featurizing %s unique lists", len(groups))
    rows = _rows(groups)
    assign_splits(rows, args.split_mode, args.seed)
    by_width: dict[int, list[dict]] = {}
    for row in rows:
        by_width.setdefault(int(row["edit_num"].shape[0]), []).append(row)

    args.output.mkdir(parents=True, exist_ok=True)
    written = []
    for width in EDIT_WIDTHS:
        bucket = by_width.get(width, [])
        split_counts = counts[width]
        if not bucket or split_counts["train"] == 0 or split_counts["val"] == 0:
            continue
        cache = rows_to_cache(
            bucket,
            mask_leak=False,
            hidden_size=args.hidden_size,
            encode_reference=True,
        )
        dest = args.output / f"w{width}.pt"
        torch.save(cache, dest)
        written.append(width)
        logger.info("Wrote %s rows=%s width=%s", dest, len(bucket), cache["max_edits"])
    if not written:
        raise SystemExit(f"no width had both a train row and a val row under {args.output}")
    logger.info("Ladder widths written: %s", written)


if __name__ == "__main__":
    main()
