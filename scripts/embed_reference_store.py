#!/usr/bin/env python3
"""Embed each reference gene once with ESM2. The code student reuses this store.

    python scripts/embed_reference_store.py \\
      --fasta genes.fa \\
      --output ref_embeddings.pt \\
      --model facebook/esm2_t6_8M_UR50D \\
      --device cuda
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer

from plmlof.code_data import save_ref_store
from plmlof.embed import embed_unique_sequences
from plmlof.encoders import ESM2_LOF_FAST

logger = logging.getLogger(__name__)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fasta", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", type=str, default=ESM2_LOF_FAST)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=1024)
    args = parser.parse_args()

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    from plmlof.mutcode import read_fasta

    sequences = read_fasta(args.fasta)
    if not sequences:
        raise SystemExit(f"no sequences in {args.fasta}")
    logger.info("Loading %s on %s for %s genes", args.model, device, len(sequences))
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    encoder = AutoModel.from_pretrained(args.model).to(device)
    encoder.eval()
    for parameter in encoder.parameters():
        parameter.requires_grad = False

    # embed_unique_sequences returns length-sorted order, not FASTA order.
    ordered, mean, maximum = embed_unique_sequences(
        list(sequences.values()),
        encoder,
        tokenizer,
        device,
        batch_size=args.batch_size,
        max_length=args.max_length,
        num_workers=0,
        amp_dtype="auto",
    )
    by_sequence = {sequence: index for index, sequence in enumerate(ordered)}
    store = {
        gene: (mean[by_sequence[sequence]], maximum[by_sequence[sequence]])
        for gene, sequence in sequences.items()
    }
    save_ref_store(args.output, store)
    logger.info("Wrote %s  genes=%s  D=%s", args.output, len(store), int(mean.shape[-1]))


if __name__ == "__main__":
    main()
