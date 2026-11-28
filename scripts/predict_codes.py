#!/usr/bin/env python3
"""Score a MutCode table with the code student.

    python scripts/predict_codes.py \\
      --model outputs/lof_code \\
      --reference genes.fa \\
      --ref-store ref_embeddings.pt \\
      --codes mutation_codes.tsv.gz \\
      --output predictions_codes.tsv

A sequence-mode checkpoint omits ``--ref-store``. It reads the reference
FASTA, translates each gene, and scores the MutCode list.

``[]`` is reported as score 0. Every other row is the student. ESM2 is not
loaded. ``lof_p`` / ``lof_q`` stay empty until nulls are rescored with this
student.
"""

from __future__ import annotations

import argparse
import csv
import logging
from pathlib import Path

import torch

from plmlof.code_predict import OUTPUT_FIELDS, score_codes

logger = logging.getLogger(__name__)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, required=True, help="Checkpoint or outputs/lof_code directory")
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--ref-store", type=Path, default=None, help="ESM2 reference store. Omit for a sequence-mode checkpoint.")
    parser.add_argument("--codes", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--identity-short-circuit", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()

    rows = score_codes(
        args.codes,
        args.reference,
        args.ref_store,
        args.model,
        device=torch.device(args.device),
        batch_size=args.batch_size,
        identity_short_circuit=args.identity_short_circuit,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=OUTPUT_FIELDS, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    logger.info("Wrote %s  rows=%s", args.output, len(rows))


if __name__ == "__main__":
    main()
