#!/usr/bin/env python3
"""Embed one protein-pair parquet with ESM2-8M.

The ladder table is not a ``data/processed/lof`` split, so the task
precompute does not see it. This writes the same pooled cache
``score_teacher_cache.py`` already reads.

    python scripts/embed_parquet.py \\
      --parquet data/processed/lof/ladder_codes.parquet \\
      --output $PLMLOF_EMB_DIR_8M/ladder/embeddings.pt \\
      --model-config configs/model_8m.yaml \\
      --device cuda
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import torch
import yaml
from transformers import AutoModel, AutoTokenizer

from plmlof.dataset import PairDataset
from plmlof.embed import embed_unique_sequences
from plmlof.encoders import esm2_for_task, write_encoder_meta

logger = logging.getLogger(__name__)


def _model_name(path: Path) -> str:
    if not path.exists():
        raise SystemExit(f"model config not found: {path}")
    with path.open() as handle:
        config = (yaml.safe_load(handle) or {}).get("model") or {}
    return esm2_for_task("lof", config)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--parquet", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-config", type=Path, default=Path("configs/model_8m.yaml"))
    parser.add_argument("--device", default=None)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-seq-length", type=int, default=1024)
    parser.add_argument("--num-workers", type=int, default=2)
    args = parser.parse_args()

    dataset = PairDataset(args.parquet, max_seq_length=args.max_seq_length)
    if len(dataset) == 0:
        raise SystemExit(f"{args.parquet} has no rows")
    name = _model_name(args.model_config)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    unique = list(dict.fromkeys([*dataset._ref, *dataset._var]))
    logger.info("Embedding %s unique sequences from %s rows with %s", len(unique), len(dataset), name)
    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModel.from_pretrained(name).to(device)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad = False
    ordered, mean_t, max_t = embed_unique_sequences(
        unique, model, tokenizer, device,
        args.batch_size, args.max_seq_length, num_workers=args.num_workers,
    )
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    index = {sequence: position for position, sequence in enumerate(ordered)}
    ref_idx = torch.tensor([index[sequence] for sequence in dataset._ref], dtype=torch.long)
    var_idx = torch.tensor([index[sequence] for sequence in dataset._var], dtype=torch.long)
    payload = {
        "ref_mean": mean_t[ref_idx].contiguous(),
        "ref_max": max_t[ref_idx].contiguous(),
        "var_mean": mean_t[var_idx].contiguous(),
        "var_max": max_t[var_idx].contiguous(),
        "nucleotide_features": dataset._nuc,
        "targets": torch.tensor(dataset._target, dtype=torch.float32),
        "weights": torch.tensor(dataset._weight, dtype=torch.float32),
        "dms_zscores": torch.tensor(dataset._z, dtype=torch.float32),
        "is_wreck": torch.tensor(dataset._is_wreck, dtype=torch.bool),
        "is_missense": torch.tensor(dataset._is_missense, dtype=torch.bool),
        "genes": dataset._genes,
        "protein_ids": dataset._protein_id,
        "channels": dataset._channel,
        "taxon": dataset._taxon,
        "assay": dataset._assay,
        "hidden_size": int(mean_t.shape[1]),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, args.output)
    write_encoder_meta(args.output.parent, name, int(mean_t.shape[1]), rows=len(dataset))
    logger.info("Wrote %s  rows=%s  hidden=%s", args.output, len(dataset), int(mean_t.shape[1]))


if __name__ == "__main__":
    main()
