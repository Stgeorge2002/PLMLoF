#!/usr/bin/env python3
"""Run a frozen LoF ensemble on a cached embedding file and save its scores.

The code student uses this vector as ``soft_target``. No sequences are
re-embedded: the cache already holds ref/var pools.

    python scripts/score_teacher_cache.py \\
      --embeddings $PLMLOF_EMB_DIR_8M/lof/train_embeddings.pt \\
      --model best-models/lof_8m_prod \\
      --output data/processed/lof/train_soft.pt \\
      --device cpu
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from plmlof.dataset import CachedDataset
from plmlof.predictor import _load_net, discover_ensemble

logger = logging.getLogger(__name__)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--embeddings", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True, help="8M ensemble directory or checkpoint")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--batch-size", type=int, default=1024)
    args = parser.parse_args()

    device = torch.device(args.device)
    members = discover_ensemble(args.model)
    if not members and (args.model / "lof").is_dir():
        members = discover_ensemble(args.model / "lof")
    if not members and args.model.is_file():
        members = [args.model]
    if not members:
        raise SystemExit(f"no LoF checkpoints under {args.model}")

    dataset = CachedDataset(args.embeddings)
    nets = [_load_net(path, device) for path in members]
    hidden = nets[0].hidden_size
    if int(dataset.ref_mean.shape[-1]) != hidden:
        raise SystemExit(
            f"embedding width {dataset.ref_mean.shape[-1]} != teacher hidden size {hidden}. "
            "Score the 8M embedding cache with the 8M ensemble, not the 35M one."
        )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)
    parts: list[torch.Tensor] = []
    with torch.no_grad():
        for batch in loader:
            batch = {
                key: value.to(device) if isinstance(value, torch.Tensor) else value
                for key, value in batch.items()
            }
            seed_scores = []
            for net in nets:
                raw = net.forward_from_cache(
                    batch["ref_mean"],
                    batch["ref_max"],
                    batch["var_mean"],
                    batch["var_max"],
                    batch["nucleotide_features"],
                )
                seed_scores.append(net.probability(raw).float().cpu())
            parts.append(torch.stack(seed_scores, dim=0).mean(dim=0))
    scores = torch.cat(parts)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(scores, args.output)
    logger.info("Wrote %s  n=%s  mean=%.4f", args.output, scores.numel(), float(scores.mean()))


if __name__ == "__main__":
    main()
