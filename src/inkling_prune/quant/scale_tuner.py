"""Differentiable GGUF Block-Scale Forward-KL Distiller (`LA-Quant`).

Holds packed GGML integer payloads frozen as `uint8` buffers while optimizing FP32 shadow
copies of super-block scales `d` (and `dmin` for dual-scale K-quants) via exact forward KL
divergence against the unpruned teacher model. Supports mixed text + code + math + tool +
multimodal vision/UI calibration batches and exact binary write-back to standard `.gguf` files.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as nnf
import torch.utils.checkpoint

from inkling_prune.arch.synthetic import SyntheticInkling2Model, SyntheticInkling2MoE, _softcap
from inkling_prune.healing.cache_teacher import TeacherLogprobCache, _extract_logits
from inkling_prune.healing.router_distill import topk_forward_kl_loss
from inkling_prune.quant.gguf_blocks import (
    GGML_TYPE_INFO,
    SUPPORTED_QUANT_TYPES,
    dequantize_blocks_torch,
    extract_scales,
    index_gguf_file,
    patch_gguf_scales,
    read_tensor_blocks,
)


def quantize_tensor_to_q2_0_blocks(weight: torch.Tensor) -> np.ndarray:
    """Quantize a float tensor (last dim divisible by 64) into valid GGML `Q2_0` (id=42) blocks."""
    w = weight.detach().cpu().float().contiguous()
    if w.numel() % 64 != 0:
        raise ValueError(f"Q2_0 requires numel divisible by 64, got {w.numel()}")
    wb = w.reshape(-1, 64).numpy()
    n_blocks = wb.shape[0]
    # MSE-optimal ternary threshold for zero-mean weights: ~0.7 * mean(|w|)
    thresh = 0.7 * np.mean(np.abs(wb), axis=-1, keepdims=True)
    q_signed = np.where(np.abs(wb) >= np.maximum(thresh, 1e-8), np.sign(wb), 0.0).astype(np.float32)
    denom = np.maximum(np.sum(q_signed * q_signed, axis=-1, keepdims=True), 1.0)
    d = (np.sum(wb * q_signed, axis=-1, keepdims=True) / denom).astype(np.float16)

    q_u2 = (q_signed.astype(np.int32) + 1).reshape(n_blocks, 16, 4).astype(np.uint8)
    packed_qs = (
        q_u2[:, :, 0]
        | (q_u2[:, :, 1] << np.uint8(2))
        | (q_u2[:, :, 2] << np.uint8(4))
        | (q_u2[:, :, 3] << np.uint8(6))
    )
    out = np.empty((n_blocks, 18), dtype=np.uint8)
    out[:, 0:2] = d.view(np.uint8).reshape(n_blocks, 2)
    out[:, 2:18] = packed_qs
    return out


def quantize_tensor_to_q8_0_blocks(weight: torch.Tensor) -> np.ndarray:
    """Quantize a float tensor (numel divisible by 32) into valid GGML `Q8_0` (id=8) blocks."""
    w = weight.detach().cpu().float().contiguous()
    if w.numel() % 32 != 0:
        raise ValueError(f"Q8_0 requires numel divisible by 32, got {w.numel()}")
    wb = w.reshape(-1, 32).numpy()
    n_blocks = wb.shape[0]
    amax = np.max(np.abs(wb), axis=-1, keepdims=True)
    d = np.where(amax > 0.0, amax / 127.0, 0.0).astype(np.float16)
    d_f32 = d.astype(np.float32)
    inv_d = np.where(d_f32 > 0.0, 1.0 / d_f32, 0.0)
    q = np.clip(np.round(wb * inv_d), -127, 127).astype(np.int8)
    out = np.empty((n_blocks, 34), dtype=np.uint8)
    out[:, 0:2] = d.view(np.uint8).reshape(n_blocks, 2)
    out[:, 2:34] = q.view(np.uint8)
    return out


class QuantizedLinearScale(nn.Module):
    """Differentiable GGUF linear layer with frozen integer payload and multiplicative FP32 scales.

    Parameterizes `d_eff = init_d * d_mult` (and `dmin_eff = init_dmin * dmin_mult`) with
    `d_mult` initialized to `1.0`, making AdamW step sizes scale-invariant across all 16 GGML
    formats (from `Q8_0` at ~1e-3 to `NVFP4` at ~10.0).
    """

    raw_blocks: torch.Tensor
    init_d: torch.Tensor
    init_dmin: torch.Tensor | None

    def __init__(
        self,
        gguf_tensor_name: str,
        raw_blocks: np.ndarray,
        type_id: int,
        out_features: int,
        in_features: int,
        bias: torch.Tensor | None = None,
        output_slice: int | None = None,
    ) -> None:
        super().__init__()
        if type_id not in SUPPORTED_QUANT_TYPES:
            raise ValueError(f"Unsupported GGML type_id={type_id} for {gguf_tensor_name}")
        block_size, type_size = GGML_TYPE_INFO[type_id][1], GGML_TYPE_INFO[type_id][2]
        expected_blocks = (out_features * in_features) // block_size
        blocks = np.ascontiguousarray(raw_blocks, dtype=np.uint8).reshape(
            expected_blocks, type_size
        )

        self.gguf_tensor_name = gguf_tensor_name
        self.type_id = type_id
        self.out_features = out_features
        self.in_features = in_features
        self.output_slice = output_slice

        self.register_buffer("raw_blocks", torch.from_numpy(blocks.copy()), persistent=True)
        d_init, dmin_init = extract_scales(blocks, type_id)
        self.register_buffer("init_d", d_init.clone().float(), persistent=False)
        self.d_mult = nn.Parameter(torch.ones_like(d_init, dtype=torch.float32))
        if dmin_init is not None:
            self.register_buffer("init_dmin", dmin_init.clone().float(), persistent=False)
            self.dmin_mult: nn.Parameter | None = nn.Parameter(
                torch.ones_like(dmin_init, dtype=torch.float32)
            )
        else:
            self.register_parameter("dmin_mult", None)
            self.init_dmin = None

        if bias is not None:
            self.bias: nn.Parameter | None = nn.Parameter(
                bias.detach().clone().float(), requires_grad=False
            )
        else:
            self.register_parameter("bias", None)

    @property
    def d(self) -> torch.Tensor:
        """Effective super-block scale `init_d * d_mult`."""
        return self.init_d * self.d_mult

    @property
    def dmin(self) -> torch.Tensor | None:
        """Effective dual super-block min scale `init_dmin * dmin_mult`."""
        if self.dmin_mult is None or self.init_dmin is None:
            return None
        return self.init_dmin * self.dmin_mult

    def dequantized_weight(self) -> torch.Tensor:
        """Dequantize weight matrix `(out_features, in_features)` with exact scale gradients."""
        w = dequantize_blocks_torch(self.raw_blocks, self.type_id, d=self.d, dmin=self.dmin)
        return w.reshape(self.out_features, self.in_features)

    def _linear_impl(self, x: torch.Tensor) -> torch.Tensor:
        w = self.dequantized_weight()
        if self.output_slice is not None:
            w = w[: self.output_slice]
        w_t = w.to(x.dtype)
        b = self.bias.to(x.dtype) if self.bias is not None else None
        return nnf.linear(x, w_t, b)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (
            self.training
            and torch.is_grad_enabled()
            and self.out_features * self.in_features >= 50_000_000
        ):
            out: torch.Tensor = torch.utils.checkpoint.checkpoint(
                self._linear_impl, x, use_reentrant=False
            )
            return out
        return self._linear_impl(x)

    def export_scales(self) -> tuple[np.ndarray, np.ndarray | None]:
        """Return `(d, dmin)` numpy arrays formatted for `patch_gguf_scales`."""
        d_np = self.d.detach().cpu().numpy().astype(np.float32)
        dmin_t = self.dmin
        dmin_np = dmin_t.detach().cpu().numpy().astype(np.float32) if dmin_t is not None else None
        return d_np, dmin_np

    @torch.no_grad()
    def clamp_scales_(self, max_ratio: float) -> None:
        """Clamp scale multipliers to `[-max_ratio, max_ratio]` (non-negative for NVFP4)."""
        if max_ratio <= 0.0:
            return
        lo = 0.0 if self.type_id == 40 else -max_ratio
        self.d_mult.data.clamp_(lo, max_ratio)
        if self.dmin_mult is not None:
            self.dmin_mult.data.clamp_(-max_ratio, max_ratio)


class QuantizedMoEWeightScale(nn.Module):
    """Differentiable 3D stacked MoE expert weight with scale-invariant multiplicative tuning."""

    raw_blocks: torch.Tensor
    init_d: torch.Tensor
    init_dmin: torch.Tensor | None

    def __init__(
        self,
        gguf_tensor_name: str,
        raw_blocks: np.ndarray,
        type_id: int,
        n_experts: int,
        out_features: int,
        in_features: int,
    ) -> None:
        super().__init__()
        if type_id not in SUPPORTED_QUANT_TYPES:
            raise ValueError(f"Unsupported GGML type_id={type_id} for {gguf_tensor_name}")
        block_size, type_size = GGML_TYPE_INFO[type_id][1], GGML_TYPE_INFO[type_id][2]
        if (out_features * in_features) % block_size != 0:
            raise ValueError(
                f"Per-expert numel {out_features * in_features} not divisible by block_size={block_size}"
            )
        blocks_per_expert = (out_features * in_features) // block_size
        blocks = np.ascontiguousarray(raw_blocks, dtype=np.uint8).reshape(
            n_experts, blocks_per_expert, type_size
        )

        self.gguf_tensor_name = gguf_tensor_name
        self.type_id = type_id
        self.n_experts = n_experts
        self.out_features = out_features
        self.in_features = in_features
        self.blocks_per_expert = blocks_per_expert

        self.register_buffer("raw_blocks", torch.from_numpy(blocks.copy()), persistent=True)
        flat_blocks = blocks.reshape(n_experts * blocks_per_expert, type_size)
        d_init, dmin_init = extract_scales(flat_blocks, type_id)
        d_shape = (n_experts, blocks_per_expert, *d_init.shape[1:])
        d_reshaped = d_init.reshape(d_shape).clone().float()
        self.register_buffer("init_d", d_reshaped, persistent=False)
        self.d_mult = nn.Parameter(torch.ones_like(d_reshaped, dtype=torch.float32))
        if dmin_init is not None:
            dmin_reshaped = dmin_init.reshape(n_experts, blocks_per_expert).clone().float()
            self.register_buffer("init_dmin", dmin_reshaped, persistent=False)
            self.dmin_mult: nn.Parameter | None = nn.Parameter(
                torch.ones_like(dmin_reshaped, dtype=torch.float32)
            )
        else:
            self.register_parameter("dmin_mult", None)
            self.init_dmin = None

    @property
    def d(self) -> torch.Tensor:
        """Effective super-block scale `init_d * d_mult`."""
        return self.init_d * self.d_mult

    @property
    def dmin(self) -> torch.Tensor | None:
        """Effective dual super-block min scale `init_dmin * dmin_mult`."""
        if self.dmin_mult is None or self.init_dmin is None:
            return None
        return self.init_dmin * self.dmin_mult

    def dequantize_expert(self, expert_idx: int) -> torch.Tensor:
        """Dequantize a single routed expert `(out_features, in_features)` with exact gradients."""
        d_e = self.init_d[expert_idx] * self.d_mult[expert_idx]
        dmin_e = (
            self.init_dmin[expert_idx] * self.dmin_mult[expert_idx]
            if (self.dmin_mult is not None and self.init_dmin is not None)
            else None
        )
        w = dequantize_blocks_torch(self.raw_blocks[expert_idx], self.type_id, d=d_e, dmin=dmin_e)
        return w.reshape(self.out_features, self.in_features)

    def dequantize_experts(self, expert_ids: torch.Tensor) -> torch.Tensor:
        """Vectorized batch dequantization for `K` routed experts `(K, out_features, in_features)`."""
        k = int(expert_ids.numel())
        flat_b = self.raw_blocks.index_select(0, expert_ids).reshape(-1, self.raw_blocks.shape[-1])
        d_sel = self.init_d.index_select(0, expert_ids) * self.d_mult.index_select(0, expert_ids)
        flat_d = d_sel.reshape(-1, *d_sel.shape[2:])
        if self.dmin_mult is not None and self.init_dmin is not None:
            dm_sel = self.init_dmin.index_select(0, expert_ids) * self.dmin_mult.index_select(
                0, expert_ids
            )
            flat_dm: torch.Tensor | None = dm_sel.reshape(-1)
        else:
            flat_dm = None
        w = dequantize_blocks_torch(flat_b, self.type_id, d=flat_d, dmin=flat_dm)
        return w.reshape(k, self.out_features, self.in_features)

    def dequantize_all(self) -> torch.Tensor:
        """Dequantize all experts `(n_experts, out_features, in_features)`."""
        flat_b = self.raw_blocks.reshape(-1, self.raw_blocks.shape[-1])
        d_eff = self.d
        dmin_eff = self.dmin
        flat_d = d_eff.reshape(-1, *d_eff.shape[2:])
        flat_dm = dmin_eff.reshape(-1) if dmin_eff is not None else None
        w = dequantize_blocks_torch(flat_b, self.type_id, d=flat_d, dmin=flat_dm)
        return w.reshape(self.n_experts, self.out_features, self.in_features)

    def export_scales(self) -> tuple[np.ndarray, np.ndarray | None]:
        """Return flattened `(d, dmin)` numpy arrays matching GGUF block ordering."""
        d_eff = self.d
        dmin_eff = self.dmin
        d_np = d_eff.detach().cpu().numpy().reshape(-1, *d_eff.shape[2:]).astype(np.float32)
        dmin_np = (
            dmin_eff.detach().cpu().numpy().reshape(-1).astype(np.float32)
            if dmin_eff is not None
            else None
        )
        return d_np, dmin_np

    @torch.no_grad()
    def clamp_scales_(self, max_ratio: float) -> None:
        """Clamp scale multipliers to `[-max_ratio, max_ratio]` (non-negative for NVFP4)."""
        if max_ratio <= 0.0:
            return
        lo = 0.0 if self.type_id == 40 else -max_ratio
        self.d_mult.data.clamp_(lo, max_ratio)
        if self.dmin_mult is not None:
            self.dmin_mult.data.clamp_(-max_ratio, max_ratio)


class QuantizedSyntheticMoE(nn.Module):
    """Drop-in replacement for `SyntheticInkling2MoE` backed by GGUF block-scale tensors."""

    def __init__(
        self,
        base_moe: SyntheticInkling2MoE,
        w13_scale: QuantizedMoEWeightScale,
        w2_scale: QuantizedMoEWeightScale,
    ) -> None:
        super().__init__()
        self.n_experts = base_moe.n_experts
        self.top_k = base_moe.top_k
        self.route_scale = base_moe.route_scale
        self.gate_softcap = base_moe.gate_softcap
        self.up_softcap = base_moe.up_softcap
        self.hidden_size = base_moe.hidden_size
        self.intermediate_size = base_moe.intermediate_size
        self.gate = copy.deepcopy(base_moe.gate)
        self.w13_q = w13_scale
        self.w2_q = w2_scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        flat_x = x.reshape(-1, self.hidden_size).float()

        router_logits = self.gate(flat_x)
        probs = nnf.softmax(router_logits, dim=-1)
        topk_vals, topk_idx = torch.topk(probs, k=self.top_k, dim=-1)
        topk_weights = (topk_vals / (topk_vals.sum(dim=-1, keepdim=True) + 1e-8)) * self.route_scale

        out = torch.zeros_like(flat_x)
        for k_pos in range(self.top_k):
            e_ids = topk_idx[:, k_pos]
            w_k = topk_weights[:, k_pos]
            for e in e_ids.unique().tolist():
                mask = e_ids == e
                inp_e = flat_x[mask]
                w13_e = self.w13_q.dequantize_expert(int(e))
                w2_e = self.w2_q.dequantize_expert(int(e))
                h13 = nnf.linear(inp_e, w13_e)
                h_gate, h_up = h13.chunk(2, dim=-1)
                h_gate = _softcap(h_gate, self.gate_softcap)
                h_up = _softcap(h_up, self.up_softcap)
                hidden_e = nnf.silu(h_gate) * h_up
                y_e = nnf.linear(hidden_e, w2_e)
                out[mask] = out[mask] + y_e * w_k[mask].unsqueeze(-1)

        return out.reshape(orig_shape).to(x.dtype)


ScaleModule = QuantizedLinearScale | QuantizedMoEWeightScale


def collect_scale_modules(model: nn.Module) -> dict[str, ScaleModule]:
    """Return `{gguf_tensor_name: module}` for all attached quantized scale modules."""
    found: dict[str, ScaleModule] = {}
    for module in model.modules():
        if isinstance(module, (QuantizedLinearScale, QuantizedMoEWeightScale)):
            name = module.gguf_tensor_name
            if name in found:
                raise ValueError(f"Duplicate GGUF scale module attached for tensor {name!r}")
            found[name] = module
    return found


def attach_synthetic_gguf_scales(
    model: SyntheticInkling2Model,
    gguf_path: Path | str,
    *,
    tune_lm_head: bool = True,
    tune_experts: bool = True,
    tune_routers: bool = False,
    expected_match_count: int | None = None,
) -> tuple[SyntheticInkling2Model, list[str]]:
    """Replace `SyntheticInkling2Model` linear/MoE weights with GGUF block-scale modules.

    Freezes all non-scale weights (and optionally keeps routers trainable) while strictly
    asserting `matched_count == expected_match_count` so tensor naming mismatches fail loudly.
    """
    idx = index_gguf_file(gguf_path)
    student = copy.deepcopy(model)

    # Freeze everything first
    for p in student.parameters():
        p.requires_grad_(False)

    matched_names: list[str] = []

    if tune_lm_head:
        tname = "output.weight"
        assert tname in idx.tensors, f"Missing {tname!r} in {gguf_path}"
        blocks, info = read_tensor_blocks(idx, tname)
        student.lm_head = QuantizedLinearScale(  # type: ignore[assignment]
            gguf_tensor_name=tname,
            raw_blocks=blocks,
            type_id=info.type_id,
            out_features=student.cfg.vocab_size,
            in_features=student.cfg.hidden_size,
        )
        matched_names.append(tname)

    if tune_experts:
        for layer_idx, layer in enumerate(student.layers):
            assert isinstance(layer.mlp, SyntheticInkling2MoE)
            gu_name = f"blk.{layer_idx}.ffn_gate_up_exps.weight"
            dn_name = f"blk.{layer_idx}.ffn_down_exps.weight"
            assert gu_name in idx.tensors, f"Missing {gu_name!r} in {gguf_path}"
            assert dn_name in idx.tensors, f"Missing {dn_name!r} in {gguf_path}"

            gu_blocks, gu_info = read_tensor_blocks(idx, gu_name)
            dn_blocks, dn_info = read_tensor_blocks(idx, dn_name)

            w13_q = QuantizedMoEWeightScale(
                gguf_tensor_name=gu_name,
                raw_blocks=gu_blocks,
                type_id=gu_info.type_id,
                n_experts=student.cfg.n_routed_experts,
                out_features=2 * student.cfg.intermediate_size,
                in_features=student.cfg.hidden_size,
            )
            w2_q = QuantizedMoEWeightScale(
                gguf_tensor_name=dn_name,
                raw_blocks=dn_blocks,
                type_id=dn_info.type_id,
                n_experts=student.cfg.n_routed_experts,
                out_features=student.cfg.hidden_size,
                in_features=student.cfg.intermediate_size,
            )
            q_moe = QuantizedSyntheticMoE(layer.mlp, w13_q, w2_q)
            for p in q_moe.gate.parameters():
                p.requires_grad_(tune_routers)
            layer.mlp = q_moe
            matched_names.extend([gu_name, dn_name])

    if expected_match_count is not None:
        assert len(matched_names) == expected_match_count, (
            f"Attached {len(matched_names)} GGUF scale tensors != expected {expected_match_count}"
        )
    assert len(matched_names) > 0, "Zero GGUF scale tensors were attached"
    return student, matched_names


@dataclass(frozen=True)
class ScaleTuningConfig:
    """Hyperparameters for differentiable block-scale forward-KL distillation."""

    steps: int = 50
    batch_size: int = 2
    grad_accum_steps: int = 1
    lr: float = 5e-3
    min_lr_ratio: float = 0.1
    warmup_steps: int = 5
    weight_decay: float = 0.0
    scale_anchor_wd: float = 1e-2
    temperature: float = 1.0
    grad_clip_norm: float = 1.0
    vision_loss_weight: float = 1.0
    eval_every: int = 10
    patience: int = 5
    max_scale_ratio: float = 4.0


@dataclass
class ScaleTuningResult:
    """Audit metrics and diagnostics from a differentiable block-scale tuning run."""

    matched_tensor_names: list[str]
    trainable_scale_count: int
    tensors_with_nonzero_grad: list[str]
    initial_train_kld: float
    final_train_kld: float
    initial_eval_kld: float
    best_eval_kld: float
    best_step: int
    steps_completed: int
    train_kld_history: list[float] = field(default_factory=list)
    eval_kld_history: list[tuple[int, float]] = field(default_factory=list)
    per_domain_eval_kld: dict[str, list[tuple[int, float]]] = field(default_factory=dict)


@torch.no_grad()
def evaluate_cached_kld(
    student_model: nn.Module,
    cache: TeacherLogprobCache,
    *,
    batch_size: int = 4,
    temperature: float = 1.0,
    device: str | torch.device = "cpu",
) -> float:
    """Evaluate mean forward KL divergence against a `TeacherLogprobCache`."""
    student_model.eval()
    n = cache.input_ids.shape[0]
    total_kl = 0.0
    total_items = 0
    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        ids = cache.input_ids[start:end].to(device)
        t_idx = cache.topk_indices[start:end].to(device)
        t_lp = cache.topk_logprobs[start:end].to(device)
        logits = _extract_logits(student_model(ids))
        kl = topk_forward_kl_loss(logits, t_idx, t_lp, temperature=temperature)
        bsz = end - start
        total_kl += float(kl.item()) * bsz
        total_items += bsz
    return total_kl / max(1, total_items)


def compute_scale_anchor_loss(model: nn.Module) -> torch.Tensor:
    """Compute mean L2 anchor penalty toward identity (`mult == 1.0`) across all trainable scale tensors.

    Regularizes `(d_mult - 1.0)^2`, `(dmin_mult - 1.0)^2`, and any trainable NVFP4 outer scale
    multipliers (`gate_up_outer_mult`, `down_outer_mult`) so tuning ~235M scales on 120K-500K
    tokens cannot overfit the training cache.
    """
    terms: list[torch.Tensor] = []
    for mod in collect_scale_modules(model).values():
        if mod.d_mult.requires_grad:
            terms.append((mod.d_mult - 1.0).pow(2).mean())
        if mod.dmin_mult is not None and mod.dmin_mult.requires_grad:
            terms.append((mod.dmin_mult - 1.0).pow(2).mean())
    for sub in model.modules():
        for attr in ("gate_up_outer_mult", "down_outer_mult"):
            p = getattr(sub, attr, None)
            if isinstance(p, nn.Parameter) and p.requires_grad:
                terms.append((p - 1.0).pow(2).mean())
    if not terms:
        dev = next(model.parameters(), torch.tensor(0.0)).device
        return torch.zeros((), device=dev, dtype=torch.float32)
    return torch.stack(terms).mean()


def _snapshot_scale_state(
    scale_modules: dict[str, ScaleModule],
) -> dict[str, tuple[torch.Tensor, torch.Tensor | None]]:
    snap: dict[str, tuple[torch.Tensor, torch.Tensor | None]] = {}
    for name, mod in scale_modules.items():
        d_copy = mod.d_mult.detach().cpu().clone()
        dm_copy = mod.dmin_mult.detach().cpu().clone() if mod.dmin_mult is not None else None
        snap[name] = (d_copy, dm_copy)
    return snap


@torch.no_grad()
def _restore_scale_state(
    scale_modules: dict[str, ScaleModule],
    snap: dict[str, tuple[torch.Tensor, torch.Tensor | None]],
) -> None:
    for name, (d_val, dm_val) in snap.items():
        mod = scale_modules[name]
        mod.d_mult.data.copy_(d_val.to(mod.d_mult.device, dtype=mod.d_mult.dtype))
        if mod.dmin_mult is not None and dm_val is not None:
            mod.dmin_mult.data.copy_(dm_val.to(mod.dmin_mult.device, dtype=mod.dmin_mult.dtype))


def run_block_scale_distillation(
    student_model: nn.Module,
    train_cache: TeacherLogprobCache,
    eval_cache: TeacherLogprobCache,
    cfg: ScaleTuningConfig | None = None,
    *,
    vision_train_cache: TeacherLogprobCache | None = None,
    vision_eval_cache: TeacherLogprobCache | None = None,
    expected_scale_tensors: int | None = None,
    device: str | torch.device = "cpu",
) -> ScaleTuningResult:
    """Optimize GGUF super-block scales via forward KL distillation with OOD early stopping.

    Guarantees:
    - Strictly checks `expected_scale_tensors` match count
    - Verifies zero NaN/Inf values in loss and scales
    - Tracks which scale tensors received non-zero gradients
    - Restores the best held-out eval KLD checkpoint on completion
    """
    cfg = cfg or ScaleTuningConfig()
    student_model.to(device)
    scale_modules = collect_scale_modules(student_model)
    matched_names = sorted(scale_modules.keys())
    if expected_scale_tensors is not None:
        assert len(matched_names) == expected_scale_tensors, (
            f"Found {len(matched_names)} scale tensors != expected {expected_scale_tensors}"
        )
    assert len(matched_names) > 0, "No Quantized*Scale modules attached to student_model"

    trainable_params = [p for p in student_model.parameters() if p.requires_grad]
    trainable_scale_count = sum(p.numel() for p in trainable_params)
    assert trainable_scale_count > 0, "Zero trainable parameters found for block-scale tuning"

    optimizer = torch.optim.AdamW(trainable_params, lr=cfg.lr, weight_decay=cfg.weight_decay)

    def _lr_lambda(step: int) -> float:
        if cfg.warmup_steps > 0 and step < cfg.warmup_steps:
            return float(step + 1) / float(cfg.warmup_steps)
        progress = float(step - cfg.warmup_steps) / float(max(1, cfg.steps - cfg.warmup_steps))
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return cfg.min_lr_ratio + (1.0 - cfg.min_lr_ratio) * cosine

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)

    def _eval_combined() -> tuple[float, float, float | None]:
        text_kl = evaluate_cached_kld(
            student_model,
            eval_cache,
            batch_size=cfg.batch_size,
            temperature=cfg.temperature,
            device=device,
        )
        if vision_eval_cache is not None:
            vis_kl = evaluate_cached_kld(
                student_model,
                vision_eval_cache,
                batch_size=cfg.batch_size,
                temperature=cfg.temperature,
                device=device,
            )
            comb = (text_kl + cfg.vision_loss_weight * vis_kl) / (1.0 + cfg.vision_loss_weight)
            return comb, text_kl, vis_kl
        return text_kl, text_kl, None

    init_eval, init_text_eval, init_vis_eval = _eval_combined()
    best_eval = init_eval
    best_step = 0
    best_snap = _snapshot_scale_state(scale_modules)
    no_improve_evals = 0

    train_kld_history: list[float] = []
    eval_kld_history: list[tuple[int, float]] = [(0, init_eval)]
    per_domain_eval: dict[str, list[tuple[int, float]]] = {"text": [(0, init_text_eval)]}
    if init_vis_eval is not None:
        per_domain_eval["vision"] = [(0, init_vis_eval)]

    nonzero_grad_tensors: set[str] = set()
    n_vis = vision_train_cache.input_ids.shape[0] if vision_train_cache is not None else 0

    steps_completed = 0
    for step in range(1, cfg.steps + 1):
        student_model.train()
        optimizer.zero_grad(set_to_none=True)
        step_loss_val = 0.0

        for accum_i in range(cfg.grad_accum_steps):
            use_vision = (
                vision_train_cache is not None and n_vis > 0 and ((step + accum_i) % 2 == 1)
            )
            src_cache = (
                vision_train_cache
                if (use_vision and vision_train_cache is not None)
                else train_cache
            )
            n_src = src_cache.input_ids.shape[0]
            base_idx = ((step - 1) * cfg.grad_accum_steps + accum_i) * cfg.batch_size
            idx = [(base_idx + j) % n_src for j in range(min(cfg.batch_size, n_src))]

            ids = src_cache.input_ids[idx].to(device)
            t_idx = src_cache.topk_indices[idx].to(device)
            t_lp = src_cache.topk_logprobs[idx].to(device)

            logits = _extract_logits(student_model(ids))
            loss = topk_forward_kl_loss(logits, t_idx, t_lp, temperature=cfg.temperature)
            if use_vision:
                loss = loss * cfg.vision_loss_weight
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at step {step}: {loss.item()}")
            (loss / cfg.grad_accum_steps).backward()
            step_loss_val += float(loss.detach().item()) / cfg.grad_accum_steps

        for name, mod in scale_modules.items():
            has_d_grad = (
                mod.d_mult.grad is not None and float(mod.d_mult.grad.abs().max().item()) > 0.0
            )
            has_dm_grad = (
                mod.dmin_mult is not None
                and mod.dmin_mult.grad is not None
                and float(mod.dmin_mult.grad.abs().max().item()) > 0.0
            )
            if has_d_grad or has_dm_grad:
                nonzero_grad_tensors.add(name)

        if cfg.scale_anchor_wd > 0.0:
            (cfg.scale_anchor_wd * compute_scale_anchor_loss(student_model)).backward()

        torch.nn.utils.clip_grad_norm_(trainable_params, cfg.grad_clip_norm)
        optimizer.step()
        scheduler.step()

        for mod in scale_modules.values():
            mod.clamp_scales_(cfg.max_scale_ratio)
            if not torch.isfinite(mod.d_mult).all():
                raise FloatingPointError(
                    f"Non-finite scale in {mod.gguf_tensor_name} at step {step}"
                )
            if mod.dmin_mult is not None and not torch.isfinite(mod.dmin_mult).all():
                raise FloatingPointError(
                    f"Non-finite dmin in {mod.gguf_tensor_name} at step {step}"
                )

        train_kld_history.append(step_loss_val)
        steps_completed = step

        if (cfg.eval_every > 0 and step % cfg.eval_every == 0) or step == cfg.steps:
            comb_kl, text_kl, vis_kl = _eval_combined()
            eval_kld_history.append((step, comb_kl))
            per_domain_eval["text"].append((step, text_kl))
            if vis_kl is not None:
                per_domain_eval.setdefault("vision", []).append((step, vis_kl))
            if comb_kl < best_eval - 1e-7:
                best_eval = comb_kl
                best_step = step
                best_snap = _snapshot_scale_state(scale_modules)
                no_improve_evals = 0
            else:
                no_improve_evals += 1
                if cfg.patience > 0 and no_improve_evals >= cfg.patience:
                    break

    # Restore best held-out scale checkpoint
    _restore_scale_state(scale_modules, best_snap)
    student_model.eval()

    return ScaleTuningResult(
        matched_tensor_names=matched_names,
        trainable_scale_count=trainable_scale_count,
        tensors_with_nonzero_grad=sorted(nonzero_grad_tensors),
        initial_train_kld=train_kld_history[0] if train_kld_history else init_eval,
        final_train_kld=train_kld_history[-1] if train_kld_history else init_eval,
        initial_eval_kld=init_eval,
        best_eval_kld=best_eval,
        best_step=best_step,
        steps_completed=steps_completed,
        train_kld_history=train_kld_history,
        eval_kld_history=eval_kld_history,
        per_domain_eval_kld=per_domain_eval,
    )


def export_scales_to_gguf(
    student_model: nn.Module,
    src_gguf: Path | str,
    dst_gguf: Path | str,
    *,
    expected_match_count: int | None = None,
) -> dict[str, Any]:
    """Extract all tuned block scales from `student_model` and patch them into `dst_gguf`."""
    scale_modules = collect_scale_modules(student_model)
    updated_scales: dict[str, tuple[np.ndarray, np.ndarray | None]] = {
        name: mod.export_scales() for name, mod in scale_modules.items()
    }
    return patch_gguf_scales(
        src_gguf,
        dst_gguf,
        updated_scales,
        expected_match_count=expected_match_count,
    )
