"""Memory-efficient top-K teacher logprob cacher for Tier-1 KL-divergence healing."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as nnf
from safetensors.torch import load_file, save_file


@dataclass
class TeacherLogprobCache:
    """Compact cached teacher top-K log-probabilities + token inputs for offline distillation."""

    input_ids: torch.Tensor  # [N, T], int64
    topk_indices: torch.Tensor  # [N, T, K], int32
    topk_logprobs: torch.Tensor  # [N, T, K], float16

    def save(self, path: Path | str) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        save_file(
            {
                "input_ids": self.input_ids.contiguous().cpu(),
                "topk_indices": self.topk_indices.contiguous().cpu(),
                "topk_logprobs": self.topk_logprobs.contiguous().cpu(),
            },
            str(out),
        )
        return out

    @classmethod
    def load(cls, path: Path | str) -> TeacherLogprobCache:
        tensors = load_file(str(path), device="cpu")
        return cls(
            input_ids=tensors["input_ids"],
            topk_indices=tensors["topk_indices"],
            topk_logprobs=tensors["topk_logprobs"],
        )


def _extract_logits(output: object) -> torch.Tensor:
    if isinstance(output, torch.Tensor):
        return output
    logits = getattr(output, "logits", None)
    if isinstance(logits, torch.Tensor):
        return logits
    raise TypeError(f"Unsupported model output type for logit extraction: {type(output)}")


@torch.no_grad()
def cache_teacher_topk_logits(
    teacher_model: nn.Module,
    batches: Sequence[torch.Tensor],
    *,
    top_k: int = 64,
    temperature: float = 1.0,
    device: str | torch.device = "cpu",
) -> TeacherLogprobCache:
    """Run teacher forward passes and cache compact `(topk_indices, topk_logprobs)`."""
    teacher_model.eval()
    all_inputs: list[torch.Tensor] = []
    all_indices: list[torch.Tensor] = []
    all_logprobs: list[torch.Tensor] = []

    for batch in batches:
        ids = batch.to(device)
        logits = _extract_logits(teacher_model(ids)).float() / temperature
        k = min(top_k, logits.shape[-1])
        log_probs = nnf.log_softmax(logits, dim=-1)
        vals, idxs = torch.topk(log_probs, k=k, dim=-1)

        all_inputs.append(ids.cpu().to(torch.int64))
        all_indices.append(idxs.cpu().to(torch.int32))
        all_logprobs.append(vals.cpu().to(torch.float16))

    return TeacherLogprobCache(
        input_ids=torch.cat(all_inputs, dim=0),
        topk_indices=torch.cat(all_indices, dim=0),
        topk_logprobs=torch.cat(all_logprobs, dim=0),
    )
