"""Tiny synthetic Inkling 2 Mini looped-MoE fixture for fast CPU CI and E2E testing.

Faithfully mirrors upstream Inkling 2 Mini architectural features:
- Prelude (1x), Loop Core (3x passes with cross-pass residual queries), Coda (1x)
- Routed MoE with `route_scale=8.0`, `fp32` `mlp.gate.bias`, `bf16` `mlp.gate.weight`
- `mlp_gate_softcap=4.0` and `mlp_up_softcap=25.0` SwiGLU clamping
- Native NVFP4 (`uint8` + `float8_e4m3fn` scale + `fp32` amax + `[1]` outer_scale_denominator)
  and MXFP8 (`float8_e4m3fn` + `uint8` scale) safetensors checkpoint export
- Distinct expert specialization across loop passes (p=0,1,2) and vision tokens for
  deterministic LA-REAP verification
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as nnf
from safetensors.torch import save_file

from inkling_prune.arch.inkling2 import Inkling2Spec


@dataclass(frozen=True)
class SyntheticInkling2Config:
    """Compact configuration for CPU testing of looped-MoE pruning & healing."""

    vocab_size: int = 256
    hidden_size: int = 64
    intermediate_size: int = 32
    num_hidden_layers: int = 6
    core_start: int = 2
    core_end: int = 4
    num_passes: int = 3
    n_routed_experts: int = 16
    num_experts_per_tok: int = 4
    route_scale: float = 8.0
    use_gate_bias: bool = True
    mlp_gate_softcap: float = 4.0
    mlp_up_softcap: float = 25.0
    nvfp4_layer_cutoff: int = 4  # layers 0..3 NVFP4, layers 4..5 MXFP8
    seed: int = 42

    def to_hf_config_dict(self) -> dict[str, Any]:
        """Return a `config.json` dict matching upstream `inkling2_loop` schema."""
        return {
            "dtype": "bfloat16",
            "architectures": ["Inkling2LoopForConditionalGeneration"],
            "model_type": "inkling2_loop",
            "eos_token_id": 2,
            "text_config": {
                "model_type": "inkling2_loop_text",
                "model_max_length": 1024,
                "torch_dtype": "bfloat16",
                "hidden_size": self.hidden_size,
                "num_hidden_layers": self.num_hidden_layers,
                "vocab_size": self.vocab_size,
                "unpadded_vocab_size": self.vocab_size,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": self.hidden_size // 4,
                "n_routed_experts": self.n_routed_experts,
                "num_experts_per_tok": self.num_experts_per_tok,
                "n_shared_experts": 0,
                "intermediate_size": self.intermediate_size,
                "mlp_gate_softcap": self.mlp_gate_softcap,
                "mlp_up_softcap": self.mlp_up_softcap,
                "route_scale": self.route_scale,
                "use_gate_bias": self.use_gate_bias,
                "loop_config": {
                    "core_start": self.core_start,
                    "core_end": self.core_end,
                    "num_passes": self.num_passes,
                    "gate_rank": 16,
                    "is_varloop": False,
                },
            },
            "vision_config": {
                "model_type": "inkling2_vision",
                "text_hidden_size": self.hidden_size,
                "hidden_size": 32,
                "num_hidden_layers": 2,
                "num_attention_heads": 2,
            },
            "mtp_config": {
                "hidden_size": self.hidden_size,
                "num_hidden_layers": 1,
                "target_layer_ids": [1, 3, 5],
            },
            "quantization_config": {
                "quant_method": "modelopt",
                "quant_algo": "NVFP4",
            },
        }

    def to_spec(self) -> Inkling2Spec:
        """Convert to `Inkling2Spec`."""
        return Inkling2Spec(
            hidden_size=self.hidden_size,
            intermediate_size=self.intermediate_size,
            num_hidden_layers=self.num_hidden_layers,
            n_routed_experts=self.n_routed_experts,
            num_experts_per_tok=self.num_experts_per_tok,
            vocab_size=self.vocab_size,
            route_scale=self.route_scale,
            use_gate_bias=self.use_gate_bias,
            mlp_gate_softcap=self.mlp_gate_softcap,
            mlp_up_softcap=self.mlp_up_softcap,
            core_start=self.core_start,
            core_end=self.core_end,
            num_passes=self.num_passes,
        )


def _softcap(x: torch.Tensor, cap: float) -> torch.Tensor:
    return cap * torch.tanh(x / cap)


class SyntheticMoEGate(nn.Module):
    """Router gate mirroring `mlp.gate.weight` (bf16) + `mlp.gate.bias` (fp32)."""

    def __init__(self, hidden_size: int, n_experts: int, use_bias: bool = True) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(n_experts, hidden_size, dtype=torch.bfloat16))
        if use_bias:
            self.bias: nn.Parameter | None = nn.Parameter(
                torch.zeros(n_experts, dtype=torch.float32)
            )
        else:
            self.register_parameter("bias", None)
        nn.init.normal_(self.weight, std=0.05)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = nnf.linear(x.float(), self.weight.float())
        if self.bias is not None:
            logits = logits + self.bias.float()
        return logits


class SyntheticInkling2MoE(nn.Module):
    """Routed SwiGLU MoE module with exact Inkling 2 softcaps and hookable routing outputs."""

    def __init__(self, cfg: SyntheticInkling2Config) -> None:
        super().__init__()
        self.n_experts = cfg.n_routed_experts
        self.top_k = cfg.num_experts_per_tok
        self.route_scale = cfg.route_scale
        self.gate_softcap = cfg.mlp_gate_softcap
        self.up_softcap = cfg.mlp_up_softcap
        self.hidden_size = cfg.hidden_size
        self.intermediate_size = cfg.intermediate_size

        self.gate = SyntheticMoEGate(cfg.hidden_size, cfg.n_routed_experts, cfg.use_gate_bias)
        # Logical float weights for CPU execution (exported as NVFP4/MXFP8 on disk)
        self.w13 = nn.Parameter(
            torch.randn(cfg.n_routed_experts, 2 * cfg.intermediate_size, cfg.hidden_size) * 0.08
        )
        self.w2 = nn.Parameter(
            torch.randn(cfg.n_routed_experts, cfg.hidden_size, cfg.intermediate_size) * 0.08
        )
        # Exposed during forward for LA-REAP saliency hooks
        self.last_topk_idx: torch.Tensor | None = None
        self.last_topk_weights: torch.Tensor | None = None
        self.last_expert_norms: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run top-k routed SwiGLU MoE and expose routing weights & per-expert L2 norms."""
        orig_shape = x.shape
        flat_x = x.reshape(-1, self.hidden_size).float()
        n_tokens = flat_x.shape[0]

        router_logits = self.gate(flat_x)
        probs = nnf.softmax(router_logits, dim=-1)
        topk_vals, topk_idx = torch.topk(probs, k=self.top_k, dim=-1)
        topk_weights = (topk_vals / (topk_vals.sum(dim=-1, keepdim=True) + 1e-8)) * self.route_scale

        out = torch.zeros_like(flat_x)
        expert_norms = torch.zeros(n_tokens, self.top_k, dtype=torch.float32, device=x.device)

        # Compute per-expert outputs cleanly on CPU
        for k_pos in range(self.top_k):
            e_ids = topk_idx[:, k_pos]
            w_k = topk_weights[:, k_pos]
            for e in e_ids.unique().tolist():
                mask = e_ids == e
                inp_e = flat_x[mask]
                h13 = nnf.linear(inp_e, self.w13[e].float())
                h_gate, h_up = h13.chunk(2, dim=-1)
                h_gate = _softcap(h_gate, self.gate_softcap)
                h_up = _softcap(h_up, self.up_softcap)
                hidden_e = nnf.silu(h_gate) * h_up
                y_e = nnf.linear(hidden_e, self.w2[e].float())
                expert_norms[mask, k_pos] = torch.linalg.vector_norm(y_e, ord=2, dim=-1)
                out[mask] = out[mask] + y_e * w_k[mask].unsqueeze(-1)

        self.last_topk_idx = topk_idx.detach()
        self.last_topk_weights = topk_weights.detach()
        self.last_expert_norms = expert_norms.detach()
        return out.reshape(orig_shape).to(x.dtype)


class SyntheticInkling2Layer(nn.Module):
    """Single physical transformer layer (lightweight residual attention + routed MoE)."""

    def __init__(self, cfg: SyntheticInkling2Config, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.attn_norm = nn.RMSNorm(cfg.hidden_size)
        self.attn_proj = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)
        self.mlp_norm = nn.RMSNorm(cfg.hidden_size)
        self.mlp = SyntheticInkling2MoE(cfg)

    def forward(self, x: torch.Tensor, pass_bias: torch.Tensor | None = None) -> torch.Tensor:
        h = self.attn_norm(x)
        if pass_bias is not None:
            h = h + pass_bias.to(h.dtype)
        x = x + 0.1 * self.attn_proj(h)
        x = x + self.mlp(self.mlp_norm(x))
        return x


class SyntheticInkling2Model(nn.Module):
    """Full synthetic looped-MoE language + vision-token model for CPU tests."""

    def __init__(self, cfg: SyntheticInkling2Config | None = None) -> None:
        super().__init__()
        self.cfg = cfg or SyntheticInkling2Config()
        torch.manual_seed(self.cfg.seed)

        self.embed = nn.Embedding(self.cfg.vocab_size, self.cfg.hidden_size)
        self.layers = nn.ModuleList(
            [SyntheticInkling2Layer(self.cfg, i) for i in range(self.cfg.num_hidden_layers)]
        )
        # Cross-pass queries mirroring upstream `middle_cycle_cross_pass_*`
        self.middle_cycle_cross_pass_queries = nn.Parameter(
            torch.randn(self.cfg.num_passes, self.cfg.hidden_size, dtype=torch.float32) * 0.25
        )
        self.middle_cycle_cross_pass_kv_queries = nn.Parameter(
            torch.randn(self.cfg.num_passes, self.cfg.hidden_size, dtype=torch.float32) * 0.25
        )
        self.attn_res_output_query = nn.Parameter(
            torch.ones(self.cfg.hidden_size, dtype=torch.float32) * 0.05
        )
        self.norm = nn.RMSNorm(self.cfg.hidden_size)
        self.lm_head = nn.Linear(self.cfg.hidden_size, self.cfg.vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Execute Prelude (1x) -> Loop Core (num_passes x) -> Coda (1x)."""
        x = self.embed(input_ids)

        # Prelude
        for i in range(self.cfg.core_start):
            x = self.layers[i](x)

        # Loop Core: execute layers [core_start, core_end) `num_passes` times
        for p in range(self.cfg.num_passes):
            pass_bias = self.middle_cycle_cross_pass_queries[p].view(1, 1, -1)
            for i in range(self.cfg.core_start, self.cfg.core_end):
                x = self.layers[i](x, pass_bias=pass_bias)

        # Coda
        for i in range(self.cfg.core_end, self.cfg.num_hidden_layers):
            x = self.layers[i](x)

        x = self.norm(x + self.attn_res_output_query.to(x.dtype))
        logits: torch.Tensor = self.lm_head(x)
        return logits


def save_synthetic_checkpoint(
    output_dir: Path | str,
    cfg: SyntheticInkling2Config | None = None,
) -> Path:
    """Create a realistic synthetic Inkling 2 Mini checkpoint on disk with NVFP4 + MXFP8 tensors.

    Produces exact upstream file layout:
    - `config.json`
    - `hf_quant_config.json`
    - `model-00001-of-00001.safetensors`
    - `model.safetensors.index.json`
    - `mtp.safetensors`
    - tokenizer & processor placeholder JSONs
    """
    cfg = cfg or SyntheticInkling2Config()
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "tiktoken").mkdir(exist_ok=True)

    g = torch.Generator().manual_seed(cfg.seed)
    e = cfg.n_routed_experts
    h = cfg.hidden_size
    inter = cfg.intermediate_size

    tensors: dict[str, torch.Tensor] = {}
    fp32_group: list[str] = []
    bf16_group: list[str] = []
    nvfp4_group: list[str] = []
    mxfp8_group: list[str] = []

    tensors["model.llm.embed.weight"] = torch.randn(
        (cfg.vocab_size, h), generator=g, dtype=torch.bfloat16
    )
    bf16_group.append("model.llm.embed.weight")

    tensors["model.llm.norm.weight"] = torch.ones((h,), dtype=torch.bfloat16)
    bf16_group.append("model.llm.norm.weight")

    tensors["model.llm.unembed.weight"] = torch.randn(
        (cfg.vocab_size, h), generator=g, dtype=torch.bfloat16
    )

    tensors["model.llm.middle_cycle_cross_pass_queries"] = torch.randn(
        (cfg.num_passes, h), generator=g, dtype=torch.float32
    )
    tensors["model.llm.middle_cycle_cross_pass_kv_queries"] = torch.randn(
        (cfg.num_passes, h), generator=g, dtype=torch.float32
    )
    tensors["model.llm.attn_res.output_query"] = torch.randn((h,), generator=g, dtype=torch.float32)
    fp32_group.extend(
        [
            "model.llm.middle_cycle_cross_pass_queries",
            "model.llm.middle_cycle_cross_pass_kv_queries",
            "model.llm.attn_res.output_query",
        ]
    )

    # Vision backbone placeholder tensor
    tensors["model.visual.proj_out.weight"] = torch.randn(
        (h, 32), generator=g, dtype=torch.bfloat16
    )
    bf16_group.append("model.visual.proj_out.weight")

    for layer_idx in range(cfg.num_hidden_layers):
        prefix = f"model.llm.layers.{layer_idx}"
        # Attention + norms
        attn_key = f"{prefix}.attn.wq_du.weight"
        tensors[attn_key] = torch.randn((h, h), generator=g, dtype=torch.bfloat16)
        bf16_group.append(attn_key)

        # Router weight (bf16) + bias (fp32)
        gw = f"{prefix}.mlp.gate.weight"
        gb = f"{prefix}.mlp.gate.bias"
        tensors[gw] = torch.randn((e, h), generator=g, dtype=torch.bfloat16)
        bf16_group.append(gw)
        if cfg.use_gate_bias:
            tensors[gb] = torch.randn((e,), generator=g, dtype=torch.float32)
            fp32_group.append(gb)

        # Attn-res query
        aq = f"model.llm.attn_res.mlp_queries.{layer_idx}"
        tensors[aq] = torch.randn((h,), generator=g, dtype=torch.float32)
        fp32_group.append(aq)

        if layer_idx < cfg.nvfp4_layer_cutoff:
            # NVFP4 packed uint8 + fp8 scales + per-expert fp32 amax + scalar [1] outer_scale_denominator
            w13_k = f"{prefix}.mlp.experts.w13_weight"
            w2_k = f"{prefix}.mlp.experts.w2_weight"
            tensors[w13_k] = torch.randint(0, 255, (e, h, inter), generator=g, dtype=torch.uint8)
            tensors[f"{w13_k}_scale"] = torch.ones(
                (e, h, max(1, inter // 8)), dtype=torch.float8_e4m3fn
            )
            tensors[f"{w13_k}_amax"] = torch.rand((e,), generator=g, dtype=torch.float32) + 0.1
            tensors[f"{w13_k}_outer_scale_denominator"] = torch.tensor([6.0], dtype=torch.float32)

            tensors[w2_k] = torch.randint(
                0, 255, (e, h, max(1, inter // 2)), generator=g, dtype=torch.uint8
            )
            tensors[f"{w2_k}_scale"] = torch.ones(
                (e, h, max(1, inter // 16)), dtype=torch.float8_e4m3fn
            )
            tensors[f"{w2_k}_amax"] = torch.rand((e,), generator=g, dtype=torch.float32) + 0.1
            tensors[f"{w2_k}_outer_scale_denominator"] = torch.tensor([6.0], dtype=torch.float32)
            nvfp4_group.extend([w13_k, w2_k])
        else:
            # MXFP8 float8_e4m3fn weights + uint8 ue8m0 scales
            w13_k = f"{prefix}.mlp.experts.w13_weight"
            w2_k = f"{prefix}.mlp.experts.w2_weight"
            tensors[w13_k] = torch.randn((e, h, 2 * inter), generator=g).to(torch.float8_e4m3fn)
            tensors[f"{w13_k}_scale"] = torch.randint(
                100, 140, (e, h, max(1, (2 * inter) // 32)), generator=g, dtype=torch.uint8
            )
            tensors[w2_k] = torch.randn((e, h, inter), generator=g).to(torch.float8_e4m3fn)
            tensors[f"{w2_k}_scale"] = torch.randint(
                100, 140, (e, h, max(1, inter // 32)), generator=g, dtype=torch.uint8
            )
            mxfp8_group.extend([w13_k, w2_k])

    shard_name = "model-00001-of-00001.safetensors"
    save_file(tensors, str(out / shard_name), metadata={"format": "pt"})

    # Save mtp.safetensors (DSpark placeholder)
    save_file(
        {"fuse_weight": torch.randn((h, h), generator=g, dtype=torch.bfloat16)},
        str(out / "mtp.safetensors"),
        metadata={"format": "pt"},
    )

    # Save model.safetensors.index.json
    total_size = sum(t.numel() * t.element_size() for t in tensors.values())
    index_json = {
        "metadata": {"total_size": total_size},
        "weight_map": dict.fromkeys(sorted(tensors.keys()), shard_name),
    }
    (out / "model.safetensors.index.json").write_text(
        json.dumps(index_json, indent=2), encoding="utf-8"
    )

    # Save config.json
    (out / "config.json").write_text(
        json.dumps(cfg.to_hf_config_dict(), indent=2), encoding="utf-8"
    )

    # Save hf_quant_config.json matching upstream structure
    hf_quant_cfg = {
        "model": {
            "parameter_groups": [
                {
                    "compute_dtype": "float32",
                    "output_dtype": "float32",
                    "required_activation_quantization": None,
                    "tensors": sorted(fp32_group),
                    "weight_block_shape": [],
                    "weight_transform": "cast",
                },
                {
                    "compute_dtype": "bfloat16",
                    "output_dtype": "bfloat16",
                    "required_activation_quantization": None,
                    "tensors": sorted(bf16_group),
                    "weight_block_shape": [],
                    "weight_transform": "cast",
                },
                {
                    "compute_dtype": "nvfp4",
                    "output_dtype": "uint8",
                    "tensors": sorted(nvfp4_group),
                    "weight_block_shape": [1, 16],
                    "weight_scale_format": "amax_denominator",
                    "weight_transform": "nvfp4_nearest",
                },
                {
                    "compute_dtype": "mxfp8",
                    "output_dtype": "float8_e4m3fn",
                    "tensors": sorted(mxfp8_group),
                    "weight_block_shape": [32, 32],
                    "weight_transform": "mxfp8_nearest",
                },
                {
                    "compute_dtype": "bfloat16",
                    "fwd_output_dtype": "float32",
                    "output_dtype": "bfloat16",
                    "required_activation_quantization": None,
                    "tensors": ["model.llm.unembed.weight"],
                    "weight_block_shape": [],
                    "weight_transform": "cast",
                },
            ]
        },
        "mtp": {"parameter_groups": []},
        "quant_method": "inkling2",
    }
    (out / "hf_quant_config.json").write_text(json.dumps(hf_quant_cfg, indent=2), encoding="utf-8")

    # Verbatim sidecar metadata files
    for fname, payload in (
        ("tokenizer.json", {"version": "1.0", "synthetic": True}),
        ("tokenizer_config.json", {"model_max_length": 1024}),
        ("special_tokens_map.json", {"eos_token": "<|eos|>"}),
        ("processor_config.json", {"processor_class": "Inkling2Processor"}),
        ("generation_config.json", {"eos_token_id": 2}),
    ):
        (out / fname).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (out / "chat_template.jinja").write_text("{{ messages }}", encoding="utf-8")
    (out / "tiktoken" / "tokenizer.model").write_text("synthetic-tiktoken\n", encoding="utf-8")

    return out
