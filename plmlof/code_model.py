"""Code student: MutCode edits plus a reference representation.

Two reference modes share the comparison head. The stored-embedding mode
reads ESM2 mean/max pools. The sequence mode reads the reference protein
itself, through a handful of latent queries, and never calls ESM2. The
sample side is always a pool over the edit list. The loss is the same
SmoothL1 the sequence trainer uses.

Checkpoint selection uses negative teacher MAE when soft labels are
present. Wreck AUROC saturates on stops and frameshifts, which a numeric
edit already describes, so it is logged and not used to pick the weights.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from plmlof.code_tokens import NUMERIC_DIM, REF_MAX_LEN, VOCAB_SIZE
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


def _sinusoidal(length: int, d_model: int) -> torch.Tensor:
    """Fixed positions. The reader adds these to residue embeddings."""
    if d_model % 2 != 0:
        raise ValueError(f"d_model must be even for sinusoidal positions, got {d_model}")
    position = torch.arange(length, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
    angles = position * div
    encoded = torch.zeros(length, d_model)
    encoded[:, 0::2] = torch.sin(angles)
    encoded[:, 1::2] = torch.cos(angles)
    return encoded


class _LatentLayer(nn.Module):
    """Latent queries cross-attend to the chain, then a small feed-forward."""

    def __init__(self, d_model: int, n_heads: int, dropout: float):
        super().__init__()
        self.norm_q = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm_ff = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, latents: torch.Tensor, memory: torch.Tensor, pad: torch.Tensor) -> torch.Tensor:
        query = self.norm_q(latents)
        context = self.norm_kv(memory)
        attended, _ = self.attn(query, context, context, key_padding_mask=pad, need_weights=False)
        latents = latents + attended
        return latents + self.ff(self.norm_ff(latents))


class ReferenceEncoder(nn.Module):
    """Read a whole reference protein into ``(ref_mean, ref_max)``.

    A few learned queries attend over the chain. Cost follows
    ``latents × length``, so a 1024-residue gene stays cheap on CPU.
    Padding id 0 is ignored. The chain is the protein, never the DNA.
    """

    def __init__(
        self,
        hidden_size: int,
        *,
        d_model: int = 128,
        n_layers: int = 2,
        n_heads: int = 4,
        n_latents: int = 8,
        max_length: int = REF_MAX_LEN,
        dropout: float = 0.1,
    ):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model {d_model} must be divisible by n_heads {n_heads}")
        if n_layers < 1 or n_latents < 1 or max_length < 1:
            raise ValueError("reference encoder needs positive layers, latents, and max_length")
        self.hidden_size = int(hidden_size)
        self.d_model = int(d_model)
        self.n_layers = int(n_layers)
        self.n_heads = int(n_heads)
        self.n_latents = int(n_latents)
        self.max_length = int(max_length)
        self.dropout_p = float(dropout)
        self.token = nn.Embedding(VOCAB_SIZE, self.d_model, padding_idx=0)
        self.latents = nn.Parameter(torch.randn(1, self.n_latents, self.d_model) * 0.02)
        self.register_buffer("pos", _sinusoidal(self.max_length, self.d_model), persistent=False)
        self.layers = nn.ModuleList(
            [_LatentLayer(self.d_model, self.n_heads, self.dropout_p) for _ in range(self.n_layers)]
        )
        self.to_mean = nn.Linear(self.d_model, self.hidden_size)
        self.to_max = nn.Linear(self.d_model, self.hidden_size)

    def forward(self, ref_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if ref_ids.ndim != 2:
            raise ValueError(f"ref_ids must be [batch, length], got {tuple(ref_ids.shape)}")
        if ref_ids.shape[1] > self.max_length:
            raise ValueError(
                f"reference length {ref_ids.shape[1]} exceeds the encoder cap {self.max_length}"
            )
        present = ref_ids.ne(0)
        if bool((~present).all(dim=1).any()):
            raise ValueError("a reference row has no residues")
        length = ref_ids.shape[1]
        memory = self.token(ref_ids.long()) + self.pos[:length].unsqueeze(0).to(dtype=self.token.weight.dtype)
        latents = self.latents.expand(ref_ids.shape[0], -1, -1)
        pad = ~present
        for layer in self.layers:
            latents = layer(latents, memory, pad)
        return self.to_mean(latents.mean(dim=1)), self.to_max(latents.max(dim=1).values)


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
        encode_reference: bool = False,
        ref_layers: int = 2,
        ref_heads: int = 4,
        ref_latents: int = 8,
        ref_max_length: int = REF_MAX_LEN,
        ref_dropout: float = 0.1,
    ):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.task = "lof"
        self.alignment_free = False
        self.mask_leak = False
        self.encode_reference = bool(encode_reference)
        self.encoder = EditEncoder(
            hidden_size,
            use_symbols=use_symbols,
            d_model=d_model,
            n_layers=n_layers,
            n_heads=n_heads,
            dropout=encoder_dropout,
        )
        self.reference = (
            ReferenceEncoder(
                hidden_size,
                d_model=d_model,
                n_layers=ref_layers,
                n_heads=ref_heads,
                n_latents=ref_latents,
                max_length=ref_max_length,
                dropout=ref_dropout,
            )
            if self.encode_reference
            else None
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

    def reference_pools(self, batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
        """Reference mean/max. Sequence mode reads ``ref_ids``; the other mode reads stored ESM2 pools."""
        if self.encode_reference:
            if self.reference is None:
                raise RuntimeError("encode_reference is set but the reference reader is missing")
            if "ref_ids" not in batch:
                raise KeyError("sequence-mode student requires ref_ids")
            return self.reference(batch["ref_ids"])
        if "ref_mean" not in batch or "ref_max" not in batch:
            raise KeyError("embedding-mode student requires ref_mean and ref_max")
        return batch["ref_mean"], batch["ref_max"]

    def score(self, batch: dict) -> torch.Tensor:
        """Continuous LoF in (0, 1). Already passed through the head sigmoid."""
        ref_mean, ref_max = self.reference_pools(batch)
        var_mean, var_max = self.pools(batch)
        return self.head_net.forward_from_cache(
            ref_mean,
            ref_max,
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
                "encode_reference": net.encode_reference,
                "ref_layers": net.reference.n_layers if net.reference is not None else 0,
                "ref_heads": net.reference.n_heads if net.reference is not None else 0,
                "ref_latents": net.reference.n_latents if net.reference is not None else 0,
                "ref_max_length": net.reference.max_length if net.reference is not None else 0,
                "ref_dropout": net.reference.dropout_p if net.reference is not None else 0.0,
            }
        )
        self._warned_embed = False

    def _step(self, batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
        ref_mean, ref_max = self.net.reference_pools(batch)
        var_mean, var_max = self.net.pools(batch)
        raw = self.net.head_net.forward_from_cache(
            ref_mean,
            ref_max,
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
        encode_reference=bool(config.get("encode_reference", False)),
        ref_layers=int(config.get("ref_layers", 2)),
        ref_heads=int(config.get("ref_heads", 4)),
        ref_latents=int(config.get("ref_latents", 8)),
        ref_max_length=int(config.get("ref_max_length", REF_MAX_LEN)),
        ref_dropout=float(config.get("ref_dropout", 0.1)),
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
    if len({net.encode_reference for net in nets}) > 1:
        raise RuntimeError("code-student ensemble disagrees on encode_reference")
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
