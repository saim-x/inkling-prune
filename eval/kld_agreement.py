"""Distributional fidelity evaluator: Mean KL-Divergence (KLD), Top-1 Agreement, and Perplexity."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as nnf

from inkling_prune.healing.cache_teacher import _extract_logits


@dataclass(frozen=True)
class DistributionalMetrics:
    """Verified Pillar 1 distributional fidelity metrics against unpruned teacher reference."""

    variant_name: str
    num_tokens: int
    mean_kld: float
    top1_agreement: float
    teacher_perplexity: float
    student_perplexity: float
    perplexity_delta: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "variant_name": self.variant_name,
            "num_tokens": self.num_tokens,
            "mean_kld": round(self.mean_kld, 6),
            "top1_agreement": round(self.top1_agreement, 6),
            "teacher_perplexity": round(self.teacher_perplexity, 4),
            "student_perplexity": round(self.student_perplexity, 4),
            "perplexity_delta": round(self.perplexity_delta, 4),
        }


@torch.no_grad()
def evaluate_kld_and_agreement(
    teacher_model: nn.Module,
    student_model: nn.Module,
    input_batches: list[torch.Tensor],
    *,
    variant_name: str,
    device: str | torch.device = "cpu",
) -> DistributionalMetrics:
    """Compute exact token-level forward KLD, Top-1 agreement, and NLL perplexity."""
    teacher_model.eval()
    student_model.eval()

    total_kld = 0.0
    total_top1 = 0
    total_tokens = 0
    teacher_nll_sum = 0.0
    student_nll_sum = 0.0
    nll_tokens = 0

    for batch in input_batches:
        ids = batch.to(device)
        t_logits = _extract_logits(teacher_model(ids)).float()
        s_logits = _extract_logits(student_model(ids)).float()

        t_lp = nnf.log_softmax(t_logits, dim=-1)
        s_lp = nnf.log_softmax(s_logits, dim=-1)
        t_p = t_lp.exp()

        kld_per_tok = (t_p * (t_lp - s_lp)).sum(dim=-1)
        total_kld += float(kld_per_tok.sum().item())

        t_top1 = t_logits.argmax(dim=-1)
        s_top1 = s_logits.argmax(dim=-1)
        total_top1 += int((t_top1 == s_top1).sum().item())
        total_tokens += int(ids.numel())

        if ids.shape[1] > 1:
            targets = ids[:, 1:].reshape(-1)
            t_nll = nnf.cross_entropy(
                t_logits[:, :-1, :].reshape(-1, t_logits.shape[-1]),
                targets,
                reduction="sum",
            )
            s_nll = nnf.cross_entropy(
                s_logits[:, :-1, :].reshape(-1, s_logits.shape[-1]),
                targets,
                reduction="sum",
            )
            teacher_nll_sum += float(t_nll.item())
            student_nll_sum += float(s_nll.item())
            nll_tokens += int(targets.numel())

    mean_kld = total_kld / max(total_tokens, 1)
    top1_acc = total_top1 / max(total_tokens, 1)
    t_ppl = math.exp(min(teacher_nll_sum / max(nll_tokens, 1), 20.0))
    s_ppl = math.exp(min(student_nll_sum / max(nll_tokens, 1), 20.0))

    return DistributionalMetrics(
        variant_name=variant_name,
        num_tokens=total_tokens,
        mean_kld=mean_kld,
        top1_agreement=top1_acc,
        teacher_perplexity=t_ppl,
        student_perplexity=s_ppl,
        perplexity_delta=s_ppl - t_ppl,
    )


def save_metrics_json(metrics: DistributionalMetrics, output_path: Path | str) -> Path:
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(metrics.to_dict(), indent=2) + "\n", encoding="utf-8")
    return out
