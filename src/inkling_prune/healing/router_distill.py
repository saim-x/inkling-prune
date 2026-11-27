"""Tier-1 Router + Cross-Pass Gate Forward-KL Distillation Trainer.

Freezes ALL expert weights, attention weights, embeddings, and vision tower.
Unfreezes ONLY routing gates (`mlp.gate.weight`, `mlp.gate.bias`), cross-pass
residual queries (`middle_cycle_cross_pass_*`), and attention-residual queries
(`attn_res.*`) - ~10-15M parameters total on real Inkling 2 Mini.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as nnf

from inkling_prune.healing.cache_teacher import TeacherLogprobCache, _extract_logits

DEFAULT_TIER1_TRAIN_PATTERNS: tuple[str, ...] = (
    "mlp.gate.weight",
    "mlp.gate.bias",
    "middle_cycle_cross_pass_queries",
    "middle_cycle_cross_pass_kv_queries",
    "attn_res",
)


@dataclass(frozen=True)
class Tier1HealingConfig:
    """Hyperparameters for Tier-1 Router + Cross-Pass KL distillation."""

    steps: int = 300
    batch_size: int = 2
    lr: float = 2e-4
    weight_decay: float = 0.01
    temperature: float = 1.0
    grad_clip_norm: float = 1.0
    train_patterns: tuple[str, ...] = DEFAULT_TIER1_TRAIN_PATTERNS


@dataclass
class Tier1HealingResult:
    """Audit metrics from a Tier-1 healing run."""

    trainable_param_names: list[str]
    trainable_param_count: int
    total_param_count: int
    initial_loss: float
    final_loss: float
    loss_history: list[float] = field(default_factory=list)


def freeze_all_except_tier1(
    model: nn.Module,
    patterns: tuple[str, ...] = DEFAULT_TIER1_TRAIN_PATTERNS,
) -> tuple[list[str], int, int]:
    """Freeze all parameters except those whose name matches any pattern in `patterns`."""
    trainable_names: list[str] = []
    trainable_count = 0
    total_count = 0

    for name, param in model.named_parameters():
        total_count += param.numel()
        if any(pat in name for pat in patterns):
            param.requires_grad_(True)
            trainable_names.append(name)
            trainable_count += param.numel()
        else:
            param.requires_grad_(False)

    return trainable_names, trainable_count, total_count


def topk_forward_kl_loss(
    student_logits: torch.Tensor,
    teacher_topk_indices: torch.Tensor,
    teacher_topk_logprobs: torch.Tensor,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Compute forward KL D_KL(P_teacher || P_student) restricted to teacher top-K support."""
    student_log_probs = nnf.log_softmax(student_logits.float() / temperature, dim=-1)
    gather_idx = teacher_topk_indices.to(torch.long)
    student_topk_lp = torch.gather(student_log_probs, dim=-1, index=gather_idx)

    teacher_lp = teacher_topk_logprobs.float()
    # Renormalize teacher probabilities over top-K support
    teacher_probs = nnf.softmax(teacher_lp, dim=-1)
    teacher_renorm_lp = nnf.log_softmax(teacher_lp, dim=-1)

    kl = (teacher_probs * (teacher_renorm_lp - student_topk_lp)).sum(dim=-1)
    return kl.mean() * (temperature * temperature)


def run_tier1_router_distillation(
    student_model: nn.Module,
    cache: TeacherLogprobCache,
    cfg: Tier1HealingConfig | None = None,
    *,
    device: str | torch.device = "cpu",
) -> Tier1HealingResult:
    """Train only Tier-1 router & cross-pass gate parameters via cached top-K KL distillation."""
    cfg = cfg or Tier1HealingConfig()
    trainable_names, trainable_count, total_count = freeze_all_except_tier1(
        student_model, cfg.train_patterns
    )
    if trainable_count == 0:
        raise RuntimeError(
            f"No parameters matched Tier-1 train_patterns={cfg.train_patterns} on "
            f"{type(student_model).__name__}"
        )

    params = [p for p in student_model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)

    n_samples = cache.input_ids.shape[0]
    student_model.train()
    loss_history: list[float] = []

    for step in range(cfg.steps):
        start = (step * cfg.batch_size) % n_samples
        idx = [(start + offset) % n_samples for offset in range(min(cfg.batch_size, n_samples))]
        ids = cache.input_ids[idx].to(device)
        t_idx = cache.topk_indices[idx].to(device)
        t_lp = cache.topk_logprobs[idx].to(device)

        optimizer.zero_grad(set_to_none=True)
        student_logits = _extract_logits(student_model(ids))
        loss = topk_forward_kl_loss(
            student_logits=student_logits,
            teacher_topk_indices=t_idx,
            teacher_topk_logprobs=t_lp,
            temperature=cfg.temperature,
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip_norm)
        optimizer.step()
        loss_history.append(float(loss.detach().cpu().item()))

    student_model.eval()
    return Tier1HealingResult(
        trainable_param_names=trainable_names,
        trainable_param_count=trainable_count,
        total_param_count=total_count,
        initial_loss=loss_history[0] if loss_history else 0.0,
        final_loss=loss_history[-1] if loss_history else 0.0,
        loss_history=loss_history,
    )
