"""GGUF <-> HuggingFace `Inkling2LoopForConditionalGeneration` adapter for Phase 2 & Phase 3.

Supports two exact workflows on `thinkingmachines/Inkling-2-Mini`:
1. **Exact GGUF-to-BF16 evaluation loading (`load_gguf_weights_into_hf_inkling2`)**:
   Dequantizes any mainline Inkling-2-Mini GGUF (`UD-IQ2_XXS`, `UD-IQ1_S`, `Ora-2.6bpw`,
   `Ora-2.4bpw`, `LA-Quant-2.6bpw`, `LA-Quant-2.4bpw`) directly into the HF PyTorch model
   for exact apples-to-apples paired OOD KLD & Vision KLD evaluation against the unpruned teacher.
2. **Differentiable block-scale tuning attachment (`attach_gguf_scales_to_hf_inkling2`)**:
   Replaces `lm_head` and all 24 `mlp.experts` modules with frozen-payload `QuantizedLinearScale`
   and `QuantizedInkling2Experts` modules (plus optional NVFP4 per-expert F32 outer scales),
   and patches tuned scales directly back into a mainline `.gguf` file via `patch_gguf_scales`.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as nnf
import torch.utils.checkpoint

from inkling_prune.quant.gguf_blocks import (
    SUPPORTED_QUANT_TYPES,
    GGUFFileIndex,
    dequantize_blocks_torch,
    index_gguf_file,
    patch_gguf_scales,
    read_tensor_blocks,
)
from inkling_prune.quant.scale_tuner import (
    QuantizedLinearScale,
    QuantizedMoEWeightScale,
    collect_scale_modules,
)

# Exact verified mapping from GGUF attention suffixes to HF Inkling2LoopAttention dotted paths
# (verified against transformers 5.26.0.dev0 `Inkling2LoopFullAttention` / `Inkling2LoopSlidingAttention`)
_ATTN_SUFFIX_TO_HF_PATHS: dict[str, tuple[str, ...]] = {
    "attn_q.weight": ("q_proj.linear", "q_proj", "wq_du"),
    "attn_k.weight": ("k_proj.linear", "k_proj", "wk_dv"),
    "attn_v.weight": ("v_proj.linear", "v_proj", "wv_dv"),
    "attn_output.weight": ("o_proj.linear", "o_proj", "wo_ud"),
    "attn_gate.weight": ("o_proj.gate_proj", "gate_proj", "g_proj"),
    "attn_rel.weight": ("relative_position_bias.linear", "rel_proj", "r_proj"),
}


def _resolve_dotted_attr(obj: Any, dotted_path: str) -> Any | None:
    cur = obj
    for part in dotted_path.split("."):
        cur = getattr(cur, part, None)
        if cur is None:
            return None
    return cur


def get_hf_llm_core(model: nn.Module) -> nn.Module:
    """Locate the language model core (`model.language_model` or `model`) on HF Inkling2."""
    inner = getattr(model, "model", None)
    if inner is not None and hasattr(inner, "language_model"):
        lm: nn.Module = inner.language_model
        return lm
    if inner is not None and hasattr(inner, "layers"):
        assert isinstance(inner, nn.Module)
        return inner
    return model


def get_hf_llm_layers(model: nn.Module) -> nn.ModuleList:
    """Locate the 24-layer `ModuleList` on HF `Inkling2LoopForConditionalGeneration`."""
    core = get_hf_llm_core(model)
    layers = getattr(core, "layers", None)
    if not isinstance(layers, nn.ModuleList):
        raise AttributeError(f"Cannot locate ModuleList `.layers` on {type(model).__name__}")
    return layers


def _read_f32_gguf_tensor(idx: GGUFFileIndex, tensor_name: str) -> torch.Tensor:
    info = idx.tensors[tensor_name]
    with idx.path.open("rb") as f:
        f.seek(info.abs_offset)
        raw = f.read(info.n_bytes)
    if len(raw) != info.n_bytes:
        raise OSError(f"Short read on {tensor_name}: {len(raw)} != {info.n_bytes}")
    pt_shape = tuple(reversed(info.dims))
    if info.type_id == 0:  # F32
        arr_f32 = np.frombuffer(raw, dtype=np.float32).copy().reshape(pt_shape)
        return torch.from_numpy(arr_f32)
    if info.type_id == 1:  # F16
        arr_f16 = np.frombuffer(raw, dtype=np.float16).copy().reshape(pt_shape)
        return torch.from_numpy(arr_f16).float()
    if info.type_id == 30:  # BF16
        u16 = np.frombuffer(raw, dtype=np.uint16).copy().reshape(pt_shape)
        t = torch.from_numpy(u16.view(np.int16)).view(torch.bfloat16)
        return t.float()
    raise ValueError(f"Expected float tensor for {tensor_name}, found {info.type_name}")


@torch.no_grad()
def dequantize_gguf_tensor_to_torch(
    idx: GGUFFileIndex,
    tensor_name: str,
    *,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Dequantize a single GGUF tensor into PyTorch row-major layout (applying NVFP4 `.scale` if present)."""
    info = idx.tensors[tensor_name]
    pt_shape = tuple(reversed(info.dims))
    if info.type_id in (0, 1, 30):
        return _read_f32_gguf_tensor(idx, tensor_name).to(device=device, dtype=dtype)
    if info.type_id not in SUPPORTED_QUANT_TYPES:
        raise ValueError(
            f"Unsupported GGML type {info.type_name} ({info.type_id}) for {tensor_name}"
        )

    blocks, _ = read_tensor_blocks(idx, tensor_name)
    raw_t = torch.from_numpy(blocks).to(device=device)
    deq = dequantize_blocks_torch(raw_t, info.type_id).reshape(pt_shape)

    # Apply per-expert F32 outer `.scale` tensor whenever present in the GGUF (matching llama.cpp
    # Inkling-2 runtime semantics for both native NVFP4 and --allow-requantize derived formats).
    if tensor_name.endswith(".weight"):
        scale_name = f"{tensor_name.removesuffix('.weight')}.scale"
        if scale_name in idx.tensors:
            outer = _read_f32_gguf_tensor(idx, scale_name).to(device=device, dtype=torch.float32)
            # Reshape (E,) -> (E, 1, 1) to broadcast over (E, out, in)
            while outer.ndim < deq.ndim:
                outer = outer.unsqueeze(-1)
            deq = deq * outer

    return deq.to(dtype=dtype)


def _find_attn_linear(
    attn_mod: nn.Module, gguf_suffix: str, expected_shape: tuple[int, ...]
) -> tuple[str, nn.Linear] | None:
    """Find the matching `nn.Linear` submodule on `attn_mod` by exact dotted path + shape."""
    for path in _ATTN_SUFFIX_TO_HF_PATHS.get(gguf_suffix, ()):
        sub = _resolve_dotted_attr(attn_mod, path)
        if isinstance(sub, nn.Linear) and tuple(sub.weight.shape) == expected_shape:
            return path, sub
    return None


def _materialize_param(module: nn.Module, attr_name: str) -> torch.Tensor:
    """Return tensor for `module.<attr_name>`, pulling from accelerate `weights_map` if on meta device."""
    t: torch.Tensor = getattr(module, attr_name)
    if t.device.type != "meta":
        return t
    hook = getattr(module, "_hf_hook", None)
    if (
        hook is not None
        and getattr(hook, "weights_map", None) is not None
        and attr_name in hook.weights_map
    ):
        mapped: torch.Tensor = hook.weights_map[attr_name]
        return mapped
    raise RuntimeError(
        f"Parameter {attr_name!r} on {type(module).__name__} is on meta device with no weights_map"
    )


@torch.no_grad()
def load_gguf_weights_into_hf_inkling2(
    model: nn.Module,
    gguf_path: Path | str,
    *,
    verify_against_current: bool = False,
    min_cosine_threshold: float = 0.75,
    expected_mapped_count: int | None = None,
    device: str | torch.device | None = None,
    skip_lm_head: bool = False,
    skip_expert_layers: set[int] | None = None,
) -> dict[str, Any]:
    """Dequantize quantized GGUF weights directly into an HF `Inkling2LoopForConditionalGeneration`.

    If `verify_against_current=True` (when `model` currently holds original unpruned weights),
    computes cosine similarity between each loaded GGUF tensor and the original HF tensor and
    asserts `cos >= min_cosine_threshold` to catch any transposition or row-order mismatch loudly.
    """
    idx = index_gguf_file(gguf_path)
    core = get_hf_llm_core(model)
    layers = get_hf_llm_layers(model)

    mapped: list[str] = []
    cos_scores: dict[str, float] = {}

    def _copy_tensor(gguf_name: str, owner_mod: nn.Module, attr_name: str) -> None:
        target_param = _materialize_param(owner_mod, attr_name)
        tgt_dev = device if device is not None else target_param.device
        deq = dequantize_gguf_tensor_to_torch(
            idx, gguf_name, device=tgt_dev, dtype=target_param.dtype
        )
        # convert_hf_to_gguf pads output.weight from HF output_vocab_size (200058) to vocab_size (201024)
        if (
            gguf_name == "output.weight"
            and deq.ndim == 2
            and target_param.ndim == 2
            and deq.shape[0] > target_param.shape[0]
            and deq.shape[1] == target_param.shape[1]
        ):
            deq = deq[: target_param.shape[0]]
        if tuple(deq.shape) != tuple(target_param.shape):
            raise ValueError(
                f"Shape mismatch for {gguf_name}: gguf={tuple(deq.shape)} != hf={tuple(target_param.shape)}"
            )
        if verify_against_current:
            # Sample up to 65536 elements deterministically on CPU for fast zero-VRAM cosine check
            a_flat = target_param.detach().reshape(-1)
            b_flat = deq.detach().reshape(-1)
            step = max(1, a_flat.numel() // 65536)
            a = a_flat[::step].cpu().float()
            b = b_flat[::step].cpu().float()
            cos = float(nnf.cosine_similarity(a, b, dim=0).item())
            cos_scores[gguf_name] = round(cos, 5)
            assert cos >= min_cosine_threshold, (
                f"Layout/scale mismatch on {gguf_name}: cosine={cos:.4f} < {min_cosine_threshold}"
            )
        raw_param: torch.Tensor = getattr(owner_mod, attr_name)
        if raw_param.device.type != "meta":
            raw_param.data.copy_(deq.to(device=raw_param.device, dtype=raw_param.dtype))
        mapped.append(gguf_name)

    # Global embeddings & lm_head
    embed_mod = getattr(core, "embed_tokens", None) or getattr(core, "embed", None)
    if embed_mod is not None and "token_embd.weight" in idx.tensors:
        _copy_tensor("token_embd.weight", embed_mod, "weight")

    lm_head = getattr(model, "lm_head", None)
    if not skip_lm_head and isinstance(lm_head, nn.Linear) and "output.weight" in idx.tensors:
        _copy_tensor("output.weight", lm_head, "weight")

    # Per-layer MoE experts + quantized attention projections
    for l_idx, layer in enumerate(layers):
        mlp_mod: Any = layer.mlp
        experts: Any = mlp_mod.experts
        if (
            (skip_expert_layers is None or l_idx not in skip_expert_layers)
            and hasattr(experts, "gate_up_proj")
            and hasattr(experts, "down_proj")
        ):
            gu_name = f"blk.{l_idx}.ffn_gate_up_exps.weight"
            dn_name = f"blk.{l_idx}.ffn_down_exps.weight"
            _copy_tensor(gu_name, experts, "gate_up_proj")
            _copy_tensor(dn_name, experts, "down_proj")

        attn_mod = getattr(layer, "self_attn", None) or getattr(layer, "attn", None)
        if attn_mod is not None:
            for suffix in _ATTN_SUFFIX_TO_HF_PATHS:
                gname = f"blk.{l_idx}.{suffix}"
                if gname not in idx.tensors:
                    continue
                gshape = tuple(reversed(idx.tensors[gname].dims))
                hit = _find_attn_linear(attn_mod, suffix, gshape)
                if hit is not None:
                    _, lin = hit
                    _copy_tensor(gname, lin, "weight")

    if expected_mapped_count is not None:
        assert len(mapped) == expected_mapped_count, (
            f"Loaded {len(mapped)} GGUF tensors into HF model != expected {expected_mapped_count}"
        )

    return {
        "gguf": str(gguf_path),
        "matched_count": len(mapped),
        "min_cosine": min(cos_scores.values()) if cos_scores else None,
        "mean_cosine": (
            round(sum(cos_scores.values()) / len(cos_scores), 5) if cos_scores else None
        ),
        "mapped_tensors": mapped,
    }


class QuantizedInkling2Experts(nn.Module):
    """Differentiable GGUF-backed replacement for HF `Inkling2LoopExperts`.

    Stores packed `uint8` GGML blocks for `ffn_gate_up_exps.weight` and `ffn_down_exps.weight`,
    dequantizing ONLY routed active experts on the fly with exact gradients into dimensionless
    multiplicative super-block scales `d_mult` and optional F32 per-expert outer scales `*.scale`.
    """

    init_gate_up_outer_scale: torch.Tensor | None
    init_down_outer_scale: torch.Tensor | None

    def __init__(
        self,
        base_experts: nn.Module,
        gate_up_q: QuantizedMoEWeightScale,
        down_q: QuantizedMoEWeightScale,
        *,
        gate_up_nvfp4_scale: torch.Tensor | None = None,
        gate_up_nvfp4_scale_name: str | None = None,
        down_nvfp4_scale: torch.Tensor | None = None,
        down_nvfp4_scale_name: str | None = None,
        tune_nvfp4_outer_scales: bool = True,
    ) -> None:
        super().__init__()
        self.num_experts = int(getattr(base_experts, "num_experts", gate_up_q.n_experts))
        be_any: Any = base_experts
        apply_gate_fn: Callable[[torch.Tensor], torch.Tensor] = be_any._apply_gate
        self._apply_gate = apply_gate_fn
        self.gate_up_q = gate_up_q
        self.down_q = down_q
        self.gate_up_nvfp4_scale_name = gate_up_nvfp4_scale_name
        self.down_nvfp4_scale_name = down_nvfp4_scale_name

        if gate_up_nvfp4_scale is not None:
            init_gu = gate_up_nvfp4_scale.detach().clone().float()
            self.register_buffer("init_gate_up_outer_scale", init_gu, persistent=False)
            self.gate_up_outer_mult: nn.Parameter | None = nn.Parameter(
                torch.ones_like(init_gu, dtype=torch.float32),
                requires_grad=tune_nvfp4_outer_scales,
            )
        else:
            self.init_gate_up_outer_scale = None
            self.register_parameter("gate_up_outer_mult", None)

        if down_nvfp4_scale is not None:
            init_dn = down_nvfp4_scale.detach().clone().float()
            self.register_buffer("init_down_outer_scale", init_dn, persistent=False)
            self.down_outer_mult: nn.Parameter | None = nn.Parameter(
                torch.ones_like(init_dn, dtype=torch.float32),
                requires_grad=tune_nvfp4_outer_scales,
            )
        else:
            self.init_down_outer_scale = None
            self.register_parameter("down_outer_mult", None)

    @property
    def gate_up_nvfp4_scale(self) -> torch.Tensor | None:
        if self.gate_up_outer_mult is None or self.init_gate_up_outer_scale is None:
            return None
        return self.init_gate_up_outer_scale * self.gate_up_outer_mult

    @property
    def down_nvfp4_scale(self) -> torch.Tensor | None:
        if self.down_outer_mult is None or self.init_down_outer_scale is None:
            return None
        return self.init_down_outer_scale * self.down_outer_mult

    @torch.no_grad()
    def clamp_outer_scales_(self, max_ratio: float = 3.0) -> None:
        if max_ratio <= 0.0:
            return
        if self.gate_up_outer_mult is not None:
            self.gate_up_outer_mult.data.clamp_(0.05, max_ratio)
        if self.down_outer_mult is not None:
            self.down_outer_mult.data.clamp_(0.05, max_ratio)

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        final_hidden_states = torch.zeros_like(hidden_states, dtype=torch.float32)
        with torch.no_grad():
            expert_mask = nnf.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(
                2, 1, 0
            )
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

        hit_ids = expert_hit[:, 0]
        valid_mask = hit_ids < self.num_experts
        hit_ids = hit_ids[valid_mask]
        if hit_ids.numel() == 0:
            return final_hidden_states.to(hidden_states.dtype)

        # Vectorized chunked dequantization:
        # - >=50 GB GPUs (A100 80GB, G4 96GB): 32 experts without chunk checkpointing (max throughput)
        # - 30-50 GB GPUs (A100 40GB): 32 experts with chunk checkpointing (~21.5 GiB peak, 4x fewer launches)
        # - <=24 GB GPUs (L4 24GB): 8 experts with chunk checkpointing (~19.0 GiB peak)
        vram_bytes = (
            torch.cuda.get_device_properties(hidden_states.device).total_memory
            if hidden_states.is_cuda
            else 0
        )
        use_chunk_ckpt = bool(
            self.training
            and torch.is_grad_enabled()
            and hidden_states.is_cuda
            and vram_bytes < 50_000_000_000
        )
        chunk_size = 8 if (use_chunk_ckpt and vram_bytes < 30_000_000_000) else 32
        compute_dtype = hidden_states.dtype
        hit_list = hit_ids.tolist()

        for start in range(0, len(hit_list), chunk_size):
            chunk_ids = hit_ids[start : start + chunk_size]
            sub_eids = hit_list[start : start + chunk_size]
            # Precompute routing index tuples outside checkpoint (non-differentiable index ops)
            routing_slices: list[tuple[int, torch.Tensor, torch.Tensor]] = []
            for local_i, e_id in enumerate(sub_eids):
                top_k_pos, token_idx = torch.where(expert_mask[e_id])
                routing_slices.append((local_i, top_k_pos, token_idx))

            def _run_chunk(
                h_in: torch.Tensor,
                c_ids: torch.Tensor = chunk_ids,
                r_slices: list[tuple[int, torch.Tensor, torch.Tensor]] = routing_slices,
            ) -> torch.Tensor:
                gu_o = self.gate_up_nvfp4_scale
                dn_o = self.down_nvfp4_scale
                w13_c = self.gate_up_q.dequantize_experts(c_ids)
                if gu_o is not None:
                    w13_c = w13_c * gu_o.index_select(0, c_ids).reshape(-1, 1, 1)
                w13_c = w13_c.to(compute_dtype)

                w2_c = self.down_q.dequantize_experts(c_ids)
                if dn_o is not None:
                    w2_c = w2_c * dn_o.index_select(0, c_ids).reshape(-1, 1, 1)
                w2_c = w2_c.to(compute_dtype)

                chunk_out = torch.zeros_like(h_in, dtype=torch.float32)
                for loc_i, tk_pos, tok_idx in r_slices:
                    cur_state = h_in[tok_idx]
                    h_act = self._apply_gate(nnf.linear(cur_state, w13_c[loc_i]))
                    y_e = nnf.linear(h_act.to(compute_dtype), w2_c[loc_i])
                    weighted_y = y_e.float() * top_k_weights[tok_idx, tk_pos, None].float()
                    chunk_out.index_add_(0, tok_idx, weighted_y)
                return chunk_out

            if use_chunk_ckpt:
                chunk_delta = torch.utils.checkpoint.checkpoint(
                    _run_chunk, hidden_states, use_reentrant=False
                )
            else:
                chunk_delta = _run_chunk(hidden_states)
            final_hidden_states = final_hidden_states + chunk_delta

        return final_hidden_states.to(hidden_states.dtype)


def attach_gguf_scales_to_hf_inkling2(
    model: nn.Module,
    gguf_path: Path | str,
    *,
    tune_lm_head: bool = True,
    tune_experts: bool = True,
    expert_layers: set[int] | None = None,
    tune_nvfp4_outer_scales: bool = True,
    load_non_tuned_from_gguf: bool = True,
    expected_match_count: int | None = None,
    device: str | torch.device = "cuda:0",
) -> list[str]:
    """Attach differentiable GGUF block-scale modules to HF `Inkling2LoopForConditionalGeneration`.

    Freezes all base weights, optionally loads non-tuned quantized weights (`token_embd`,
    `attn_*`, and non-selected expert layers) from `gguf_path` so the student matches the
    GGUF file end-to-end, and replaces `lm_head` and target `mlp.experts` with frozen-payload
    `QuantizedLinearScale` / `QuantizedInkling2Experts` modules.
    """
    idx = index_gguf_file(gguf_path)
    if load_non_tuned_from_gguf:
        n_layers = len(get_hf_llm_layers(model))
        skip_exp = (
            (expert_layers if expert_layers is not None else set(range(n_layers)))
            if tune_experts
            else None
        )
        load_gguf_weights_into_hf_inkling2(
            model,
            gguf_path,
            verify_against_current=False,
            skip_lm_head=tune_lm_head,
            skip_expert_layers=skip_exp,
        )

    for p in model.parameters():
        p.requires_grad_(False)

    matched_names: list[str] = []

    if tune_lm_head:
        tname = "output.weight"
        assert tname in idx.tensors, f"Missing {tname!r} in {gguf_path}"
        lm_head = model.lm_head
        assert isinstance(lm_head, (nn.Linear, QuantizedLinearScale))
        blocks, info = read_tensor_blocks(idx, tname)
        gguf_out, gguf_in = tuple(reversed(info.dims))
        if isinstance(lm_head, QuantizedLinearScale):
            out_slice = lm_head.output_slice
        else:
            out_slice = lm_head.out_features if lm_head.out_features < gguf_out else None
        q_head = QuantizedLinearScale(
            gguf_tensor_name=tname,
            raw_blocks=blocks,
            type_id=info.type_id,
            out_features=gguf_out,
            in_features=gguf_in,
            bias=lm_head.bias,
            output_slice=out_slice,
        ).to(device)
        model.lm_head = q_head
        matched_names.append(tname)

    if tune_experts:
        layers = get_hf_llm_layers(model)
        for l_idx, layer in enumerate(layers):
            if expert_layers is not None and l_idx not in expert_layers:
                continue
            mlp_mod: Any = layer.mlp
            experts: nn.Module = mlp_mod.experts
            gu_name = f"blk.{l_idx}.ffn_gate_up_exps.weight"
            dn_name = f"blk.{l_idx}.ffn_down_exps.weight"
            assert gu_name in idx.tensors
            assert dn_name in idx.tensors

            gu_blocks, gu_info = read_tensor_blocks(idx, gu_name)
            dn_blocks, dn_info = read_tensor_blocks(idx, dn_name)

            # GGUF dims are (in_features, out_features, n_experts) -> reversed = (E, out, in)
            gu_e, gu_out, gu_in = tuple(reversed(gu_info.dims))
            dn_e, dn_out, dn_in = tuple(reversed(dn_info.dims))

            gu_q = QuantizedMoEWeightScale(
                gguf_tensor_name=gu_name,
                raw_blocks=gu_blocks,
                type_id=gu_info.type_id,
                n_experts=gu_e,
                out_features=gu_out,
                in_features=gu_in,
            )
            dn_q = QuantizedMoEWeightScale(
                gguf_tensor_name=dn_name,
                raw_blocks=dn_blocks,
                type_id=dn_info.type_id,
                n_experts=dn_e,
                out_features=dn_out,
                in_features=dn_in,
            )

            gu_scale_name = f"blk.{l_idx}.ffn_gate_up_exps.scale"
            dn_scale_name = f"blk.{l_idx}.ffn_down_exps.scale"
            gu_nv = (
                _read_f32_gguf_tensor(idx, gu_scale_name) if gu_scale_name in idx.tensors else None
            )
            dn_nv = (
                _read_f32_gguf_tensor(idx, dn_scale_name) if dn_scale_name in idx.tensors else None
            )

            mlp_mod.experts = QuantizedInkling2Experts(
                experts,
                gu_q,
                dn_q,
                gate_up_nvfp4_scale=gu_nv,
                gate_up_nvfp4_scale_name=gu_scale_name if gu_nv is not None else None,
                down_nvfp4_scale=dn_nv,
                down_nvfp4_scale_name=dn_scale_name if dn_nv is not None else None,
                tune_nvfp4_outer_scales=tune_nvfp4_outer_scales,
            ).to(device)
            matched_names.extend([gu_name, dn_name])

    if expected_match_count is not None:
        assert len(matched_names) == expected_match_count, (
            f"Attached {len(matched_names)} GGUF scale tensors != expected {expected_match_count}"
        )
    assert len(matched_names) > 0, "Zero GGUF scale tensors attached"
    return matched_names


def export_hf_inkling2_scales_to_gguf(
    model: nn.Module,
    src_gguf: Path | str,
    dst_gguf: Path | str,
    *,
    expected_match_count: int | None = None,
) -> dict[str, Any]:
    """Patch tuned block scales AND any tuned NVFP4 F32 outer `.scale` tensors into `dst_gguf`."""
    scale_modules = collect_scale_modules(model)
    updated_scales: dict[str, tuple[np.ndarray, np.ndarray | None]] = {
        name: mod.export_scales() for name, mod in scale_modules.items()
    }
    updated_f32: dict[str, np.ndarray] = {}
    for mod in model.modules():
        if isinstance(mod, QuantizedInkling2Experts):
            if mod.gate_up_nvfp4_scale is not None and mod.gate_up_nvfp4_scale_name:
                updated_f32[mod.gate_up_nvfp4_scale_name] = (
                    mod.gate_up_nvfp4_scale.detach().cpu().numpy().astype(np.float32)
                )
            if mod.down_nvfp4_scale is not None and mod.down_nvfp4_scale_name:
                updated_f32[mod.down_nvfp4_scale_name] = (
                    mod.down_nvfp4_scale.detach().cpu().numpy().astype(np.float32)
                )

    return patch_gguf_scales(
        src_gguf,
        dst_gguf,
        updated_scales,
        updated_f32_tensors=updated_f32 or None,
        expected_match_count=expected_match_count,
    )
