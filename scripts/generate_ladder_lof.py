#!/usr/bin/env python3
"""Draw ladder-width MutCode lists from RefSeq CDS records.

The single-event generator stays as it is: one stop, frameshift, or indel
per row. This script is the other table. Each accepted CDS is given to the
ladder width it can hold that still needs rows, then one regime (silent,
missense, tail, domain, frameshift, mixed) writes that many DNA triples.

    python scripts/generate_ladder_lof.py \\
      --gbff-dir data/raw/refseq_gbff \\
      --domains data/processed/pfam_domains.parquet \\
      --per-width 2000 \\
      --output data/processed/lof/ladder_codes.parquet

A gene reaches the 2,048 band only when its CDS is at least 1,025 bases.
Short genes fill 16, 32, and 64. The parquet is the input to
``scripts/embed_parquet.py``; the 8M score is not computed here.
"""

from __future__ import annotations

import argparse
import logging
import random
from collections import Counter
from pathlib import Path

import pandas as pd

from plmlof.code_tokens import EDIT_WIDTHS
from plmlof.domains import load_domain_map, protein_id
from plmlof.gbff import iter_cds
from plmlof.ladder_codes import REGIMES, band, choose_width, coding_protein, generate_example

logger = logging.getLogger(__name__)


def _files(directory: Path) -> list[Path]:
    found = sorted(path for path in directory.glob("*.gbff*") if path.is_file())
    if not found:
        raise SystemExit(f"No GBFFs in {directory}")
    return found


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gbff-dir", type=Path, required=True)
    parser.add_argument("--domains", type=Path, default=None, help="pfam_domains.parquet from annotate_domains.py")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-width", type=int, default=2000, help="Rows to keep for each ladder width")
    parser.add_argument("--max-per-species", type=int, default=25, help="Cap so one genome cannot fill a width")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    files = _files(args.gbff_dir)
    rng.shuffle(files)
    domains: dict[str, list[tuple[int, int]]] = {}
    if args.domains is not None and args.domains.exists():
        domains = load_domain_map(args.domains)
        logger.info("Loaded domains for %s proteins from %s", len(domains), args.domains)
    elif args.domains is not None:
        logger.warning("Domain file %s is missing. Tails use the last 10%% of each protein.", args.domains)

    counts = {width: 0 for width in EDIT_WIDTHS}
    species_counts: dict[int, dict[str, int]] = {width: {} for width in EDIT_WIDTHS}
    regime_counts = {width: Counter() for width in EDIT_WIDTHS}
    seen: set[str] = set()
    rows: list[dict] = []
    quota = len(EDIT_WIDTHS) * args.per_width

    for index, gbff in enumerate(files, 1):
        if len(rows) >= quota:
            break
        cds = iter_cds(gbff)
        logger.info("[%s/%s] %s CDS=%s kept=%s", index, len(files), gbff.name, len(cds), len(rows))
        order = list(range(len(cds)))
        rng.shuffle(order)
        for cds_index in order:
            if len(rows) >= quota:
                break
            gene, species, _annotated, dna = cds[cds_index]
            dna = dna.upper().replace("U", "T")
            protein = coding_protein(dna)
            key = protein_id(protein)
            if key in seen or len(protein) < 80:
                continue
            width = choose_width(
                len(dna),
                counts,
                species,
                species_counts,
                per_width=args.per_width,
                max_per_species=args.max_per_species,
            )
            if width is None:
                continue
            low, high = band(width)
            n_edits = rng.randint(low, min(high, len(dna)))
            spans = domains.get(key, [])
            example = None
            regime_name = ""
            for regime_name in sorted(REGIMES, key=lambda name: (regime_counts[width][name], rng.random())):
                example = generate_example(dna, n_edits, regime_name, rng, spans)
                if example is not None and example.width == width:
                    break
                example = None
            if example is None:
                continue
            seen.add(key)
            counts[width] += 1
            species_counts[width][species] = species_counts[width].get(species, 0) + 1
            regime_counts[width][example.regime] += 1
            rows.append(
                {
                    "gene": f"{species}::{gene}",
                    "species": species,
                    "ref_protein": example.ref_protein,
                    "var_protein": example.var_protein,
                    "ref_dna": dna,
                    "var_dna": example.var_dna,
                    "codes": example.codes,
                    "n_edits": example.n_edits,
                    "width": example.width,
                    "regime": example.regime,
                    "protein_id": example.protein_id,
                    "wreck_type": example.wreck_type,
                    "channel": example.channel,
                    "target": example.target,
                    "lof_score": example.target,
                    "is_wreck": example.is_wreck,
                    "is_missense": example.is_missense,
                    "sample_weight": 1.0,
                    "dms_zscore": float("nan"),
                }
            )

    if not rows:
        raise SystemExit("No ladder rows produced")
    frame = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(args.output, index=False)
    logger.info("Wrote %s rows → %s", len(frame), args.output)
    for width in EDIT_WIDTHS:
        bucket = frame[frame["width"] == width]
        species_n = bucket["species"].nunique() if len(bucket) else 0
        logger.info(
            "width %s rows=%s species=%s target_mean=%.3f regimes=%s",
            width,
            len(bucket),
            species_n,
            float(bucket["target"].mean()) if len(bucket) else 0.0,
            dict(regime_counts[width]),
        )
    short = [width for width in EDIT_WIDTHS if counts[width] < args.per_width]
    if short:
        logger.warning("Widths below --per-width %s: %s", args.per_width, {width: counts[width] for width in short})


if __name__ == "__main__":
    main()
