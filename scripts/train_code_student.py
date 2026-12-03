#!/usr/bin/env python3
"""Train the MutCode student against cached reference embeddings.

    python scripts/train_code_student.py \\
      --cache data/processed/lof/train_codes.pt \\
      --output-dir outputs/lof_code \\
      --config configs/code_student.yaml

The cache carries its own train/val/test split. Checkpoints land in
``outputs/lof_code/seed*/checkpoints/model_best.pt``. With soft targets,
the kept epoch is the one with the lowest MAE against the teacher.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

from plmlof.code_data import CodeCacheDataset, collate_code_batch
from plmlof.code_model import CodeStudent, CodeTrainer

logger = logging.getLogger(__name__)


def _load_yaml(path: Path | None) -> dict:
    if path is None or not path.exists():
        return {}
    with open(path) as handle:
        return yaml.safe_load(handle) or {}


def _train_one(
    cache: Path,
    output_dir: Path,
    seed: int,
    model_cfg: dict,
    train_cfg: dict,
    device: torch.device,
) -> None:
    torch.manual_seed(seed)
    train_ds = CodeCacheDataset(cache, split="train")
    val_ds = CodeCacheDataset(cache, split="val")
    if len(train_ds) == 0 or len(val_ds) == 0:
        raise SystemExit(
            f"cache {cache} has train={len(train_ds)} val={len(val_ds)}. "
            "Rebuild with --split-mode edit (or gene) so both splits are non-empty."
        )
    if train_ds.hidden_size != val_ds.hidden_size:
        raise SystemExit("train and val hidden sizes differ")
    # Wider edit rows cost more activation memory. 256 is the 16-slot batch.
    base_batch = int(train_cfg.get("batch_size", 256))
    batch = max(1, int(base_batch * 16 / max(train_ds.max_edits, 16)))
    logger.info("width %s batch %s", train_ds.max_edits, batch)
    train_loader = DataLoader(
        train_ds, batch_size=batch, shuffle=True, collate_fn=collate_code_batch,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch, shuffle=False, collate_fn=collate_code_batch,
    )
    use_symbols = bool(model_cfg.get("use_symbols", True))
    encode_reference = bool(model_cfg.get("encode_reference", False))
    if encode_reference != train_ds.encode_reference:
        raise SystemExit(
            f"cache encode_reference={train_ds.encode_reference} but config says {encode_reference}. "
            "Rebuild the cache with --encode-reference, or point --config at the matching yaml."
        )
    net = CodeStudent(
        hidden_size=train_ds.hidden_size,
        head_hidden=int(model_cfg.get("head_hidden", 128)),
        dropout=float(model_cfg.get("dropout", 0.2)),
        use_symbols=use_symbols,
        d_model=int(model_cfg.get("d_model", 128)),
        n_layers=int(model_cfg.get("n_layers", 2)),
        n_heads=int(model_cfg.get("n_heads", 4)),
        encoder_dropout=float(model_cfg.get("encoder_dropout", 0.1)),
        encode_reference=encode_reference,
        ref_layers=int(model_cfg.get("ref_layers", 2)),
        ref_heads=int(model_cfg.get("ref_heads", 4)),
        ref_latents=int(model_cfg.get("ref_latents", 8)),
        ref_dropout=float(model_cfg.get("ref_dropout", model_cfg.get("encoder_dropout", 0.1))),
    )
    trainer = CodeTrainer(
        net,
        train_loader,
        val_loader,
        device=device,
        output_dir=output_dir,
        mixed_precision=str(train_cfg.get("mixed_precision", "no")),
        seed=seed,
        distill_alpha=float(train_cfg.get("distill_alpha", 0.85)),
        embed_loss_weight=float(train_cfg.get("embed_loss_weight", 0.0)),
    )
    trainer.model_config["mask_leak"] = bool(train_ds.mask_leak)
    trainer.model_config["max_edits"] = int(train_ds.max_edits)
    best = trainer.train(
        max_epochs=int(train_cfg.get("max_epochs", 40)),
        learning_rate=float(train_cfg.get("learning_rate", 3e-4)),
        weight_decay=float(train_cfg.get("weight_decay", 0.01)),
        patience=int(train_cfg.get("early_stopping_patience", 8)),
        grad_accum_steps=int(train_cfg.get("gradient_accumulation_steps", 1)),
        warmup_ratio=float(train_cfg.get("warmup_ratio", 0.2)),
    )
    (output_dir / "model_config.json").write_text(json.dumps(trainer.model_config, indent=2))
    logger.info("seed %s best %s", seed, {k: round(v, 4) for k, v in best.items() if isinstance(v, float)})


def _caches(path: Path) -> list[tuple[int, Path]]:
    """One cache file, or a directory of ``w16.pt``, ``w32.pt``, ..."""
    if path.is_file():
        return [(0, path)]
    found = []
    for child in sorted(path.glob("w*.pt")):
        found.append((int(child.stem[1:]), child))
    if not found:
        raise SystemExit(f"no w*.pt caches in {path}")
    return found


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/code_student.yaml"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--numeric-only", action="store_true", help="Baseline: edit numbers only, no inserted/deleted/window symbols")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--max-epochs", type=int, default=None)
    parser.add_argument("--distill-alpha", type=float, default=None)
    args = parser.parse_args()

    loaded = _load_yaml(args.config)
    model_cfg = dict(loaded.get("model") or {})
    train_cfg = dict(loaded.get("training") or {})
    if args.numeric_only:
        model_cfg["use_symbols"] = False
    if args.max_epochs is not None:
        train_cfg["max_epochs"] = args.max_epochs
    if args.distill_alpha is not None:
        train_cfg["distill_alpha"] = args.distill_alpha
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    caches = _caches(args.cache)
    ladder = args.cache.is_dir()
    for width, cache in caches:
        dest_root = args.output_dir / f"w{width}" if ladder else args.output_dir
        for seed in args.seeds:
            _train_one(cache, dest_root / f"seed{seed}", seed, model_cfg, train_cfg, device)


if __name__ == "__main__":
    main()
