"""Code student: MutCode edits plus a stored reference embedding.

The reference vectors are real ESM2 pools, computed once per reference
gene. The sample vectors are a pool over the edit list. Those four
vectors go through the same comparison head as the sequence model, and
the loss is the same SmoothL1 the sequence trainer uses.

Checkpoint selection uses negative teacher MAE when soft labels are
present. Wreck AUROC saturates on stops and frameshifts, which a numeric
edit already describes, so it is logged and not used to pick the weights.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from plmlof.code_tokens import NUMERIC_DIM, VOCAB_SIZE
from plmlof.model import TaskNet
from plmlof.trainer import Trainer

logger = logging.getLogger(__name__)


class EditEncoder(nn.Module):
    """Map a padded edit list to ``(var_mean, var_max)`` of width ``hidden_size``."""

    def __init__(
        self,
        hidden_size: int = 320,
        *,
        use_symbols: bool = True,
        d_model: int = 128,
        n_layers: int = 2,
        n_heads: int = 4,
        dropout: float = 0.1,
        symbol_dim: int = 32,
    ):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model {d_model} must be divisible by n_heads {n_heads}")
        if n_layers < 1:
            raise ValueError("n_layers must be >= 1")
        self.hidden_size = int(hidden_size)
        self.use_symbols = bool(use_symbols)
        self.d_model = int(d_model)
        self.n_layers = int(n_layers)
        self.n_heads = int(n_heads)
        self.symbol_dim = int(symbol_dim) if self.use_symbols else 0
        self.dropout_p = float(dropout)

        self.num_proj = nn.Linear(NUMERIC_DIM, self.d_model)
        self.symbol: nn.Embedding | None
        if self.use_symbols:
            self.symbol = nn.Embedding(VOCAB_SIZE, self.symbol_dim, padding_idx=0)
            edit_in = self.d_model + 3 * self.symbol_dim
        else:
            self.symbol = None
            edit_in = self.d_model
        self.edit_proj = nn.Linear(edit_in, self.d_model)
        # log1p(n_edits), how many edits the cap dropped, whether any edit exists
        self.cls_proj = nn.Linear(3, self.d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=self.n_heads,
            dim_feedforward=self.d_model * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            layer, num_layers=self.n_layers, enable_nested_tensor=False,
        )
        self.to_mean = nn.Linear(self.d_model, self.hidden_size)
        self.to_max = nn.Linear(self.d_model, self.hidden_size)

    def _pool_symbols(self, ids: torch.Tensor) -> torch.Tensor:
        """Mean of non-pad symbols. An empty string pools to zero."""
        if self.symbol is None:
            raise RuntimeError("symbol pool requested on a numeric-only encoder")
        embedded = self.symbol(ids)
        mask = ids.ne(0).unsqueeze(-1).to(embedded.dtype)
        return (embedded * mask).sum(dim=2) / mask.sum(dim=2).clamp(min=1.0)

    def forward(
        self,
        edit_num: torch.Tensor,
        edit_mask: torch.Tensor,
        inserted_ids: torch.Tensor,
        deleted_ids: torch.Tensor,
        window_ids: torch.Tensor,
        n_edits: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        numeric = self.num_proj(edit_num)
        if self.use_symbols:
            pieces = torch.cat(
                [
                    numeric,
                    self._pool_symbols(inserted_ids),
                    self._pool_symbols(deleted_ids),
                    self._pool_symbols(window_ids),
                ],
                dim=-1,
            )
        else:
            pieces = numeric
        tokens = self.edit_proj(pieces)

        present = edit_mask.to(torch.bool)
        n_kept = present.sum(dim=1).to(n_edits.dtype)
        overflow = (n_edits - n_kept).clamp(min=0).to(edit_num.dtype)
        cls_in = torch.stack(
            [
                torch.log1p(n_edits.to(edit_num.dtype)),
                overflow,
                present.any(dim=1).to(edit_num.dtype),
            ],
            dim=-1,
        )
        cls = self.cls_proj(cls_in).unsqueeze(1)
        hidden = torch.cat([cls, tokens], dim=1)
        # True marks positions attention must ignore. The CLS token is never ignored,
        # including the identity row whose edit slots are all padding.
        pad = torch.cat(
            [
                torch.zeros(present.shape[0], 1, dtype=torch.bool, device=present.device),
                ~present,
            ],
            dim=1,
        )
        encoded = self.transformer(hidden, src_key_padding_mask=pad)
        cls_out = encoded[:, 0]
        edit_out = encoded[:, 1:]
        neg = torch.finfo(edit_out.dtype).min
        filled = edit_out.masked_fill(~present.unsqueeze(-1), neg)
        max_out = filled.max(dim=1).values
        no_edit = ~present.any(dim=1)
        max_out = torch.where(no_edit.unsqueeze(-1), cls_out, max_out)
        return self.to_mean(cls_out), self.to_max(max_out)


class CodeStudent(nn.Module):
    """Edit encoder feeding the unchanged comparative LoF head."""

    def __init__(
        self,
        hidden_size: int = 320,
        *,
        head_hidden: int = 128,
        dropout: float = 0.2,
        use_symbols: bool = True,
        d_model: int = 128,
        n_layers: int = 2,
        n_heads: int = 4,
        encoder_dropout: float = 0.1,
    ):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.task = "lof"
        self.alignment_free = False
        self.mask_leak = False
        self.encoder = EditEncoder(
            hidden_size,
            use_symbols=use_symbols,
            d_model=d_model,
            n_layers=n_layers,
            n_heads=n_heads,
            dropout=encoder_dropout,
        )
        self.head_net = TaskNet(
            hidden_size=hidden_size,
            task="lof",
            pool_strategy="mean_max",
            use_cross_attention=False,
            head_hidden=head_hidden,
            dropout=dropout,
        )

    @property
    def head(self):
        # Trainer reads head.mlp for the checkpoint config. A property avoids
        # registering the same module twice, which would double its gradients.
        return self.head_net.head

    @property
    def comparison(self):
        return self.head_net.comparison

    def pools(self, batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
        return self.encoder(
            batch["edit_num"],
            batch["edit_mask"],
            batch["inserted_ids"],
            batch["deleted_ids"],
            batch["window_ids"],
            batch["n_edits"],
        )

    def score(self, batch: dict) -> torch.Tensor:
        """Continuous LoF in (0, 1). Already passed through the head sigmoid."""
        var_mean, var_max = self.pools(batch)
        return self.head_net.forward_from_cache(
            batch["ref_mean"],
            batch["ref_max"],
            var_mean,
            var_max,
            batch["nucleotide_features"],
        )


class CodeTrainer(Trainer):
    """Sequence trainer loop, with the batch's edit tensors supplying the sample."""

    def __init__(self, net: CodeStudent, *args, embed_loss_weight: float = 0.0, **kwargs):
        super().__init__(net, *args, esm2_model_name="code_student", **kwargs)
        if embed_loss_weight < 0.0:
            raise ValueError(f"embed_loss_weight must be >= 0, got {embed_loss_weight}")
        self.embed_loss_weight = float(embed_loss_weight)
        self.model_config.update(
            {
                "code_student": True,
                "use_symbols": net.encoder.use_symbols,
                "code_d_model": net.encoder.d_model,
                "code_layers": net.encoder.n_layers,
                "code_heads": net.encoder.n_heads,
                "code_encoder_dropout": net.encoder.dropout_p,
                "head_hidden": int(net.head.mlp[0].out_features),
                "mask_leak": False,
            }
        )
        self._warned_embed = False

    def _step(self, batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
        var_mean, var_max = self.net.pools(batch)
        raw = self.net.head_net.forward_from_cache(
            batch["ref_mean"],
            batch["ref_max"],
            var_mean,
            var_max,
            batch["nucleotide_features"],
        )
        target = batch["target"].float()
        weight = batch["sample_weight"].float().clamp(min=1e-6)
        hard = self.lof_loss(raw, target)
        if self.distill_alpha > 0.0 and "soft_target" in batch:
            soft = self.lof_loss(raw, batch["soft_target"].float())
            per = (1.0 - self.distill_alpha) * hard + self.distill_alpha * soft
        else:
            per = hard
        loss = (per * weight).sum() / weight.sum()
        if (
            self.embed_loss_weight > 0.0
            and "teacher_var_mean" in batch
            and "teacher_var_max" in batch
        ):
            per_embed = (var_mean - batch["teacher_var_mean"].float()).pow(2).mean(dim=-1)
            per_embed = per_embed + (var_max - batch["teacher_var_max"].float()).pow(2).mean(dim=-1)
            embed = (per_embed * weight).sum() / weight.sum()
            loss = loss + self.embed_loss_weight * embed
        elif self.embed_loss_weight > 0.0 and not self._warned_embed:
            logger.warning("embed loss requested but teacher_var_* is absent from the batch")
            self._warned_embed = True
        return loss, self.net.head_net.probability(raw)

    def _eval_epoch(self) -> dict[str, float]:
        metrics = super()._eval_epoch()
        if "teacher_mae" in metrics:
            # Higher is better inside Trainer. Wreck AUROC stays in the log.
            metrics["selection"] = -float(metrics["teacher_mae"])
            metrics["missense_teacher_mae"] = self._missense_teacher_mae()
        return metrics

    @torch.no_grad()
    def _missense_teacher_mae(self) -> float:
        self.net.eval()
        abs_err: list[torch.Tensor] = []
        for batch in self.val_loader:
            batch = {
                key: value.to(self.device) if isinstance(value, torch.Tensor) else value
                for key, value in batch.items()
            }
            if "soft_target" not in batch:
                return float("nan")
            score = self.net.score(batch)
            miss = batch["is_missense"].to(torch.bool) & ~batch["is_wreck"].to(torch.bool)
            if not bool(miss.any()):
                continue
            abs_err.append((score - batch["soft_target"].float()).abs()[miss].detach().cpu())
        if not abs_err:
            return float("nan")
        return float(torch.cat(abs_err).mean())


def code_student_from_config(config: dict) -> CodeStudent:
    """Build an empty student whose shapes match a saved checkpoint."""
    return CodeStudent(
        hidden_size=int(config["hidden_size"]),
        head_hidden=int(config.get("head_hidden", 128)),
        dropout=float(config.get("dropout", 0.2)),
        use_symbols=bool(config.get("use_symbols", True)),
        d_model=int(config.get("code_d_model", 128)),
        n_layers=int(config.get("code_layers", 2)),
        n_heads=int(config.get("code_heads", 4)),
        encoder_dropout=float(config.get("code_encoder_dropout", 0.1)),
    )


def load_code_students(model: str | Path, device: torch.device) -> list[CodeStudent]:
    """Load one checkpoint file, or every ``seed*/checkpoints/model_best.pt``."""
    path = Path(model)
    if path.is_file():
        checkpoints = [path]
    else:
        checkpoints = sorted(path.glob("seed*/checkpoints/model_best.pt"))
        single = path / "checkpoints" / "model_best.pt"
        if single.is_file():
            checkpoints.append(single)
        if not checkpoints:
            raise FileNotFoundError(f"no code-student checkpoint under {path}")
    nets: list[CodeStudent] = []
    for checkpoint_path in checkpoints:
        blob = torch.load(checkpoint_path, map_location=device, weights_only=False)
        config = blob.get("model_config") or {}
        if not config.get("code_student"):
            raise RuntimeError(
                f"{checkpoint_path} is not a code-student checkpoint. "
                "Point --model at outputs from scripts/train_code_student.py."
            )
        net = code_student_from_config(config)
        net.load_state_dict(blob["state_dict"])
        net.mask_leak = bool(config.get("mask_leak", False))
        net.eval()
        nets.append(net.to(device))
        logger.info("Loaded code student %s (epoch %s)", checkpoint_path, blob.get("epoch"))
    if len({net.mask_leak for net in nets}) > 1:
        raise RuntimeError("code-student ensemble disagrees on mask_leak")
    return nets


def ensemble_scores(
    nets: list[CodeStudent],
    batch: dict,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Mean and population std of the continuous score across seeds."""
    measures: list[torch.Tensor] = []
    moved = {
        key: value.to(device) if isinstance(value, torch.Tensor) else value
        for key, value in batch.items()
    }
    with torch.no_grad():
        for net in nets:
            measures.append(net.score(moved).float().cpu())
    stacked = torch.stack(measures, dim=0)
    mean = stacked.mean(dim=0).numpy()
    if stacked.shape[0] < 2:
        return mean, np.zeros_like(mean)
    return mean, stacked.std(dim=0, correction=0).numpy()
