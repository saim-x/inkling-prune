"""Unified Phase 2.5 (Calibrated Loop-Aware Allocation) + Phase 3 (Block-Scale KL Tuning) on A100.

Runs cleanly on a single Colab A100 40 GB / 80 GB session with zero redundant teacher reloads:
1. Reuses already-computed `imatrix_multimodal_v200.gguf` and frozen `ood_eval_prompts_and_replies.json`
   from private HF staging (`saimcodes/Inkling-2-Mini-LA-Quant-GGUF/phase2_staging/`).
2. Loads original 128E teacher ONCE to:
   - Cache top-256 eval logprobs (64 OOD + 12 clean post-image Vision UI + 16 Code = 92 items)
   - Profile calibrated Hessian sensitivity (`Q2_0` properly calibrated + sub-linear residual-stream
     loop compounding `residual_beta=0.65, gamma=1.15, late_prelude_mult=1.25, coda_mult=1.35`)
   - Cache top-64 training teacher logprobs (`500,000` 13-gram-decontaminated multi-domain + vision tokens)
3. Quantizes calibrated `LA-Quant-2.6bpw-base.gguf` (<= 8.45 GB) and `LA-Quant-2.4bpw-base.gguf` (<= 7.75 GB)
   and verifies `llama-cli` greedy sanity.
4. Runs paired Gate 2 KLD comparison (`unsloth_ud_iq2_xxs`, `ora_2.6bpw`, `la_quant_2.6bpw_base`,
   `ora_2.4bpw`, `la_quant_2.4bpw_base`) and asserts Gate 2 sanity before proceeding.
5. Runs Phase 3 differentiable block-scale forward-KL tuning (`2 epochs x 500k = 1.0M seen tokens`,
   `micro_batch_size=4`, built-in 50-step smoke gate) on `LA-Quant-2.6bpw` and then `LA-Quant-2.4bpw`,
   disk-verifies patched GGUF KLD + `llama-cli` sanity, writes `SHA256SUMS`, and uploads to private HF staging.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import torch
from huggingface_hub import HfApi, hf_hub_download, snapshot_download
from scripts.colab_v200_phase2_allocate import (
    BUDGET_2_4BPW_BYTES,
    BUDGET_2_6BPW_BYTES,
    DEFAULT_STAGING_REPO,
    FIXED_NON_EXPERT_OVERHEAD_BYTES,
    _load_inkling2_model,
    build_eval_teacher_cache,
    build_non_moe_tensor_rules_from_reference,
    build_v200_decontaminator,
    evaluate_model_on_teacher_cache,
    paired_kld_comparison,
    profile_real_inkling2_sensitivity,
    quantize_allocation_to_gguf,
)
from scripts.colab_v200_phase3_scale_tune import (
    _restore_student_scales,
    _snapshot_student_scales,
    build_tuning_corpus,
    cache_training_teacher_logprobs,
)
from scripts.colab_wave2_a100 import UPSTREAM_REPO, UPSTREAM_SHA
from scripts.colab_wave2_gguf_l4 import setup_llama_toolchain
from transformers import AutoConfig, AutoModelForMultimodalLM, AutoProcessor

from inkling_prune.gguf.sanity import DEFAULT_GREEDY_PROMPTS, run_llama_cli_sanity
from inkling_prune.healing.router_distill import topk_forward_kl_loss
from inkling_prune.pruning.manifest import write_sha256sums
from inkling_prune.quant.allocator import (
    LoopAwareWeightingConfig,
    QuantOption,
    TensorSensitivity,
    solve_mckp,
)
from inkling_prune.quant.gguf_blocks import _read_unscaled_tensor_fp32, index_gguf_file
from inkling_prune.quant.inkling2_adapter import (
    QuantizedInkling2Experts,
    attach_gguf_scales_to_hf_inkling2,
    dequantize_gguf_tensor_to_torch,
    export_hf_inkling2_scales_to_gguf,
    get_hf_llm_layers,
)
from inkling_prune.quant.scale_tuner import collect_scale_modules, compute_scale_anchor_loss

WORK_ROOT = Path("/content/v200_p25_p3")
UPSTREAM_DIR = Path("/content/upstream_inkling2")
REF_GGUF_SPECS: dict[str, tuple[str, str]] = {
    "unsloth_ud_iq2_xxs": ("unsloth/Inkling-2-Mini-GGUF", "Inkling-2-Mini-UD-IQ2_XXS.gguf"),
    "ora_2.6bpw": ("oracomputing/Inkling-2-Mini-Ora-GGUF", "Inkling-2-Mini-Ora-2.6bpw.gguf"),
    "ora_2.4bpw": ("oracomputing/Inkling-2-Mini-Ora-GGUF", "Inkling-2-Mini-Ora-2.4bpw.gguf"),
}


def log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S", time.gmtime())
    print(f"[{ts} UTC] [v200-P25+P3] {msg}", flush=True)


def _extract_non_expert_state_once(model_dir: Path, cache_path: Path) -> Path:
    """Save exact transformers-remapped non-expert weights (~3.2 GB) once using disk offload."""
    if cache_path.exists() and cache_path.stat().st_size > 500_000_000:
        return cache_path
    t0 = time.monotonic()
    log("Extracting exact transformers-remapped non-expert skeleton weights (one-time ~90s)...")
    full = _load_inkling2_model(model_dir)
    state: dict[str, torch.Tensor] = {}
    for name, param in full.named_parameters():
        if ".mlp.experts." in name or name == "lm_head.weight":
            continue
        if param.device.type == "meta":
            parent_path, _, attr = name.rpartition(".")
            parent = full.get_submodule(parent_path) if parent_path else full
            hook = getattr(parent, "_hf_hook", None)
            assert hook is not None
            assert hook.weights_map is not None
            t = hook.weights_map[attr]
            state[name] = t.detach().cpu().clone()
        else:
            state[name] = param.detach().cpu().clone()
    for name, buf in full.named_buffers():
        if ".mlp.experts." in name:
            continue
        if buf.device.type != "meta":
            state[name] = buf.detach().cpu().clone()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, cache_path)
    del full
    gc.collect()
    torch.cuda.empty_cache()
    log(
        f"Saved exact non-expert skeleton ({len(state)} tensors, "
        f"{cache_path.stat().st_size / 1e9:.2f} GB) in {time.monotonic() - t0:.1f}s -> {cache_path}"
    )
    return cache_path


def _load_gguf_student_skeleton(model_dir: Path) -> torch.nn.Module:
    """Instantiate HF Inkling-2-Mini skipping 48 GB of BF16 MoE expert weights (~3.5 GB RAM, ~2s load)."""
    cache_path = _extract_non_expert_state_once(model_dir, WORK_ROOT / "non_expert_state.pt")
    t0 = time.monotonic()
    cfg = AutoConfig.from_pretrained(str(model_dir), trust_remote_code=True)
    with torch.device("meta"):
        model = AutoModelForMultimodalLM.from_config(cfg, trust_remote_code=True)

    state: dict[str, torch.Tensor] = torch.load(cache_path, map_location="cpu", weights_only=False)
    res = model.load_state_dict(state, strict=False, assign=True)
    bad_missing = [
        k for k in res.missing_keys if ".mlp.experts." not in k and k != "lm_head.weight"
    ]
    assert not bad_missing, f"Unexpected missing non-expert keys: {bad_missing[:10]}"

    # Materialize any remaining non-persistent buffers (e.g. rotary inv_freq) created on meta
    for name, buf in list(model.named_buffers()):
        if buf.device.type == "meta":
            parent_path, _, attr = name.rpartition(".")
            parent = model.get_submodule(parent_path) if parent_path else model
            parent.register_buffer(attr, torch.zeros_like(buf, device="cpu"), persistent=False)
    for mod in model.modules():
        if hasattr(mod, "rope_init_fn") and hasattr(mod, "inv_freq"):
            inv_freq, attn_scaling = mod.rope_init_fn(mod.config, device="cpu")
            mod.register_buffer("inv_freq", inv_freq, persistent=False)
            if hasattr(mod, "original_inv_freq"):
                mod.original_inv_freq = inv_freq
            if hasattr(mod, "attention_scaling"):
                mod.attention_scaling = attn_scaling

    log(
        f"Loaded exact compact HF skeleton in {time.monotonic() - t0:.1f}s ({len(state)} non-expert tensors)"
    )
    return model


class _FrozenGGUFExperts(torch.nn.Module):
    """Zero-overhead frozen GPU-resident GGUF MoE expert module for lossless L4 teacher caching.

    Stores ONLY packed `uint8` GGML blocks (no FP32 `init_d`/`d_mult` shadow copies), allowing
    `L00..19` exact upstream `NVFP4` + `L20..23` `Q8_0` (`cos=0.99999`) to fit 100% inside L4
    24 GB VRAM (`18.76 GB` static) for ~25x faster teacher logprob caching than CPU offload.
    """

    def __init__(
        self,
        base_experts: torch.nn.Module,
        gu_blocks: torch.Tensor,
        gu_type_id: int,
        gu_shape: tuple[int, int, int],
        gu_outer: torch.Tensor | None,
        dn_blocks: torch.Tensor,
        dn_type_id: int,
        dn_shape: tuple[int, int, int],
        dn_outer: torch.Tensor | None,
    ) -> None:
        super().__init__()
        self._apply_gate = base_experts._apply_gate
        self.num_experts = gu_shape[0]
        self.gu_type_id = gu_type_id
        self.gu_shape = gu_shape
        self.dn_type_id = dn_type_id
        self.dn_shape = dn_shape
        self.register_buffer("gu_blocks", gu_blocks, persistent=False)
        self.register_buffer("dn_blocks", dn_blocks, persistent=False)
        self.register_buffer("gu_outer", gu_outer, persistent=False)
        self.register_buffer("dn_outer", dn_outer, persistent=False)

    def _deq_subset(
        self,
        blocks: torch.Tensor,
        type_id: int,
        shape: tuple[int, int, int],
        outer: torch.Tensor | None,
        e_ids: torch.Tensor,
    ) -> torch.Tensor:
        from inkling_prune.quant.gguf_blocks import dequantize_blocks_torch

        sel = blocks.index_select(0, e_ids)
        w = dequantize_blocks_torch(sel.reshape(-1, sel.shape[-1]), type_id, d=None, dmin=None)
        w = w.reshape(int(e_ids.numel()), shape[1], shape[2])
        if outer is not None:
            w = w * outer.index_select(0, e_ids).reshape(-1, 1, 1)
        return w

    @torch.no_grad()
    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        import torch.nn.functional as nnf

        final_hidden = torch.zeros_like(hidden_states)
        out_dtype = hidden_states.dtype
        expert_mask = nnf.one_hot(top_k_index, num_classes=self.num_experts).permute(2, 1, 0)
        active_ids = expert_mask.sum(dim=(-1, -2)).nonzero().squeeze(-1)
        if active_ids.numel() == 0:
            return final_hidden

        chunk_size = 32
        for start in range(0, int(active_ids.numel()), chunk_size):
            c_ids = active_ids[start : start + chunk_size]
            w13 = self._deq_subset(
                self.gu_blocks, self.gu_type_id, self.gu_shape, self.gu_outer, c_ids
            ).to(out_dtype)
            w2 = self._deq_subset(
                self.dn_blocks, self.dn_type_id, self.dn_shape, self.dn_outer, c_ids
            ).to(out_dtype)
            for pos, e_idx in enumerate(c_ids.tolist()):
                top_k_pos, token_idx = torch.where(expert_mask[e_idx])
                cur_x = hidden_states[token_idx]
                gate_up = nnf.linear(cur_x, w13[pos])
                gated = self._apply_gate(gate_up)
                out_e = nnf.linear(gated, w2[pos])
                weighted = out_e * top_k_weights[token_idx, top_k_pos, None].to(out_dtype)
                final_hidden.index_add_(0, token_idx, weighted)
            del w13, w2
        return final_hidden


@torch.no_grad()
def _bf16_tensor_to_q8_0_blocks_gpu(w_fp32: torch.Tensor) -> torch.Tensor:
    """Fast GPU Q8_0 quantization (`type_id=8`, 32 elems -> 34 B: fp16 d + 32 int8, cos=0.99999)."""
    e_cnt = int(w_fp32.shape[0])
    flat = w_fp32.reshape(e_cnt, -1, 32).float()
    d = (flat.abs().amax(dim=-1, keepdim=True) / 127.0).clamp_min(1e-8)
    d_f16 = d.half()
    q = torch.round(flat / d_f16.float()).clamp(-127.0, 127.0).to(torch.int8)
    d_u8 = d_f16.view(torch.uint8)
    q_u8 = q.view(torch.uint8)
    return torch.cat([d_u8, q_u8], dim=-1).contiguous()


@torch.no_grad()
def _load_gpu_resident_l4_teacher(
    base_auto_gguf: Path,
    eval_cache: list[dict[str, Any]],
) -> torch.nn.Module:
    """Load 100% GPU-resident lossless teacher on L4 24 GB (`L00..19` exact NVFP4 + `L20..23` Q8_0)."""
    from inkling_prune.quant.gguf_blocks import read_tensor_blocks

    t0 = time.monotonic()
    teacher = _load_gguf_student_skeleton(UPSTREAM_DIR)
    idx = index_gguf_file(base_auto_gguf)
    layers = get_hf_llm_layers(teacher)
    for l_idx, layer in enumerate(layers):
        gu_name = f"blk.{l_idx}.ffn_gate_up_exps.weight"
        dn_name = f"blk.{l_idx}.ffn_down_exps.weight"
        gu_sc_name = f"blk.{l_idx}.ffn_gate_up_exps.scale"
        dn_sc_name = f"blk.{l_idx}.ffn_down_exps.scale"

        gu_info = idx.tensors[gu_name]
        dn_info = idx.tensors[dn_name]
        gu_shape = tuple(reversed(gu_info.dims))
        dn_shape = tuple(reversed(dn_info.dims))

        if gu_info.type_id == 40:  # Exact upstream NVFP4
            gu_b_np, _ = read_tensor_blocks(idx, gu_name)
            gu_blocks = (
                torch.from_numpy(gu_b_np.copy()).reshape(gu_shape[0], -1, gu_b_np.shape[-1]).cuda()
            )
            gu_tid = 40
        else:  # BF16 Coda -> lossless Q8_0 on GPU
            w_gu = _read_unscaled_tensor_fp32(idx, gu_name, device="cuda:0")
            gu_blocks = _bf16_tensor_to_q8_0_blocks_gpu(w_gu)
            gu_tid = 8
            del w_gu

        if dn_info.type_id == 40:
            dn_b_np, _ = read_tensor_blocks(idx, dn_name)
            dn_blocks = (
                torch.from_numpy(dn_b_np.copy()).reshape(dn_shape[0], -1, dn_b_np.shape[-1]).cuda()
            )
            dn_tid = 40
        else:
            w_dn = _read_unscaled_tensor_fp32(idx, dn_name, device="cuda:0")
            dn_blocks = _bf16_tensor_to_q8_0_blocks_gpu(w_dn)
            dn_tid = 8
            del w_dn

        gu_outer = (
            _read_unscaled_tensor_fp32(idx, gu_sc_name, device="cuda:0")
            if gu_sc_name in idx.tensors
            else None
        )
        dn_outer = (
            _read_unscaled_tensor_fp32(idx, dn_sc_name, device="cuda:0")
            if dn_sc_name in idx.tensors
            else None
        )
        layer.mlp.experts = _FrozenGGUFExperts(
            layer.mlp.experts,
            gu_blocks=gu_blocks,
            gu_type_id=gu_tid,
            gu_shape=(int(gu_shape[0]), int(gu_shape[1]), int(gu_shape[2])),
            gu_outer=gu_outer,
            dn_blocks=dn_blocks,
            dn_type_id=dn_tid,
            dn_shape=(int(dn_shape[0]), int(dn_shape[1]), int(dn_shape[2])),
            dn_outer=dn_outer,
        )

    # Load lossless BF16 lm_head (`output.weight`, sliced from GGUF vocab padding if needed)
    w_lm = _read_unscaled_tensor_fp32(idx, "output.weight", device="cuda:0")
    out_vocab = int(teacher.lm_head.weight.shape[0])
    teacher.lm_head.weight = torch.nn.Parameter(
        w_lm[:out_vocab].to(torch.bfloat16), requires_grad=False
    )
    del w_lm

    meta_left = [n for n, p in teacher.named_parameters() if p.device.type == "meta"]
    assert not meta_left, f"Unexpected meta params on L4 teacher: {meta_left[:5]}"
    for p in teacher.parameters():
        p.requires_grad_(False)
    teacher.to("cuda:0").eval()
    torch.cuda.empty_cache()
    vram_gib = torch.cuda.memory_allocated() / (1024**3)
    log(
        f"Loaded 100% GPU-resident L4 teacher (NVFP4+Q8_0 Coda) in {time.monotonic() - t0:.1f}s | VRAM={vram_gib:.2f} GiB"
    )

    # Verify lossless parity against exact HF teacher eval cache on first 4 OOD items
    parity_sub = [x for x in eval_cache if x["domain"] == "ood_perfectblend"][:4]
    parity = evaluate_model_on_teacher_cache(teacher, parity_sub, label="l4_teacher_parity")
    p_kld = parity["summary"]["ood_perfectblend"]["token_weighted_kld"]
    log(f"Verified GPU-resident L4 teacher parity vs exact HF teacher: OOD-4 KLD = {p_kld:.6f}")
    assert p_kld < 0.01, f"L4 GPU teacher parity KLD too high: {p_kld:.6f}"
    return teacher


def compute_or_load_autograd_loop_jacobian(
    *,
    cache_path: Path,
    probe_gguf: Path,
    imatrix_gguf: Path,
    base_auto_gguf: Path,
    processor: Any,
    dec: Any,
    staging_repo: str,
    p2_dir: Path,
    skip_upload: bool = False,
) -> dict[str, Any]:
    """Measure exact autograd Loop-Jacobian norms (`sum_{p in passes} ||dL/dy_L^(p)||^2`)
    and true un-normalized output energies (`E_down = mean_e sum W^2 * H_in`) across all 24 layers.
    """
    if not cache_path.exists():
        try:
            dl = hf_hub_download(
                repo_id=staging_repo,
                filename=f"phase25_staging/{cache_path.name}",
                local_dir=str(p2_dir),
            )
            shutil.copy2(dl, cache_path)
            log(f"Reused HF-checkpointed {cache_path.name} -> {cache_path}")
        except Exception:
            pass

    if cache_path.exists():
        return dict(torch.load(cache_path, map_location="cpu", weights_only=False))

    import torch.nn.functional as nnf
    from datasets import load_dataset

    log("Computing exact autograd Loop-Jacobian norms & un-normalized output energies...")
    t0 = time.monotonic()
    probe = _load_gguf_student_skeleton(UPSTREAM_DIR)
    attach_gguf_scales_to_hf_inkling2(
        probe,
        probe_gguf,
        tune_lm_head=True,
        tune_experts=True,
        tune_nvfp4_outer_scales=False,
        load_non_tuned_from_gguf=True,
        expected_match_count=49,
        device="cuda:0",
    )
    for p in probe.parameters():
        p.requires_grad_(False)
    probe.to("cuda:0").train()
    if hasattr(probe, "gradient_checkpointing_enable"):
        probe.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    layers = get_hf_llm_layers(probe)
    grad_e_down = dict.fromkeys(range(24), 0.0)
    pass_counts = dict.fromkeys(range(24), 0)
    handles = []
    for l_idx, layer in enumerate(layers):

        def _make_bwd(li: int) -> Any:
            def _hook(_mod: Any, _grad_in: Any, grad_out: Any) -> None:
                g_out = grad_out[0] if isinstance(grad_out, tuple) else grad_out
                if g_out is not None:
                    grad_e_down[li] += float(
                        g_out.detach().float().pow(2).sum(dim=-1).mean().item()
                    )
                    pass_counts[li] += 1

            return _hook

        handles.append(layer.mlp.register_full_backward_hook(_make_bwd(l_idx)))

    tok = processor.tokenizer
    cal_texts: list[str] = []
    for ds_name, cfg, split, field, target_n in (
        ("HuggingFaceFW/fineweb-edu", "sample-10BT", "train", "text", 6),
        ("nvidia/OpenCodeInstruct", None, "train", "output", 6),
    ):
        ds = load_dataset(ds_name, cfg, split=split, streaming=True)
        got = 0
        for row in ds:
            txt = str(row.get(field, "")).strip()
            if len(txt) < 400 or dec.check_contamination(txt) is not None:
                continue
            cal_texts.append(txt[:1200])
            got += 1
            if got >= target_n:
                break

    n_used = 0
    for txt in cal_texts:
        ids = tok(txt, return_tensors="pt", truncation=True, max_length=128)["input_ids"].cuda()
        if ids.shape[1] < 32:
            continue
        emb = probe.get_input_embeddings()(ids).detach().requires_grad_(True)
        out = probe(inputs_embeds=emb, use_cache=False)
        logits = out.logits[:, :-1, :].float()
        targets = ids[:, 1:]
        loss = nnf.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))
        loss.backward()
        n_used += 1
        del emb, out, logits, loss
        torch.cuda.empty_cache()

    for h in handles:
        h.remove()
    del probe
    gc.collect()
    torch.cuda.empty_cache()

    idx_im = index_gguf_file(imatrix_gguf)
    idx_b = index_gguf_file(base_auto_gguf)
    dn_energy: dict[int, float] = {}
    gu_energy: dict[int, float] = {}
    for l_idx in range(24):
        for suffix, dst_map in (
            ("ffn_down_exps.weight", dn_energy),
            ("ffn_gate_up_exps.weight", gu_energy),
        ):
            tname = f"blk.{l_idx}.{suffix}"
            s2 = _read_unscaled_tensor_fp32(idx_im, f"{tname}.in_sum2", device="cpu")
            cnt = _read_unscaled_tensor_fp32(idx_im, f"{tname}.counts", device="cpu").clamp_min(1.0)
            h_in = s2 / cnt
            w = dequantize_gguf_tensor_to_torch(idx_b, tname, device="cpu", dtype=torch.float32)
            dst_map[l_idx] = float((w.pow(2).sum(dim=1) * h_in).sum().item() / 128.0)

    profile = {
        "n_cal_seqs": n_used,
        "elapsed_s": round(time.monotonic() - t0, 1),
        "grad2_sum": {l_idx: grad_e_down[l_idx] / max(1, n_used) for l_idx in range(24)},
        "pass_counts": {
            l_idx: max(1, round(pass_counts[l_idx] / max(1, n_used))) for l_idx in range(24)
        },
        "dn_energy": dn_energy,
        "gu_energy": gu_energy,
    }
    torch.save(profile, cache_path)
    log(
        f"Saved exact autograd Loop-Jacobian profile ({n_used} seqs, {profile['elapsed_s']}s) -> {cache_path}"
    )
    if not skip_upload:
        HfApi().upload_file(
            path_or_fileobj=str(cache_path),
            path_in_repo=f"phase25_staging/{cache_path.name}",
            repo_id=staging_repo,
            commit_message="chore(v200): checkpoint exact autograd Loop-Jacobian sensitivity profile",
        )
    return profile


def apply_loop_jacobian_sensitivities(
    sens_items: list[TensorSensitivity],
    jacobian_profile: dict[str, Any],
    *,
    swiglu_gain: float = 1.5,
) -> list[TensorSensitivity]:
    """Scale relative quantization errors by exact second-order Taylor KL sensitivity `J_L * E_L`.

    Stores per-pass sensitivity in `options` and `loop_multiplier = float(pass_counts[l])`
    so `solve_mckp(..., loop_aware=True)` uses the exact autograd 3-pass sum while
    `solve_mckp(..., loop_aware=False)` produces the exact single-pass loop-agnostic ablation.
    """
    grad2_sum = jacobian_profile["grad2_sum"]
    pass_counts = jacobian_profile["pass_counts"]
    dn_energy = jacobian_profile["dn_energy"]
    out: list[TensorSensitivity] = []
    for it in sens_items:
        l_idx = it.layer_idx
        n_passes = float(max(1, pass_counts[l_idx]))
        per_pass_scale = (float(grad2_sum[l_idx]) / n_passes) * float(dn_energy[l_idx])
        if it.category == "ffn_gate_up_exps":
            per_pass_scale *= swiglu_gain
        new_opts = tuple(
            QuantOption(
                type_name=o.type_name,
                type_id=o.type_id,
                bpw=o.bpw,
                n_bytes=o.n_bytes,
                text_error=o.text_error * per_pass_scale,
                vision_error=o.vision_error * per_pass_scale,
            )
            for o in it.options
        )
        out.append(
            TensorSensitivity(
                name=it.name,
                layer_idx=l_idx,
                region=it.region,
                category=it.category,
                n_elements=it.n_elements,
                pass_energies=it.pass_energies,
                loop_multiplier=n_passes,
                options=new_opts,
            )
        )
    return out


def run_phase3_for_target(
    *,
    target: str,
    base_gguf: Path,
    eval_cache: list[dict[str, Any]],
    train_cache: list[dict[str, Any]],
    llama_bin_dir: Path,
    staging_repo: str,
    init_eval_cached: dict[str, Any] | None = None,
    epochs: int = 2,
    lr: float = 3e-3,
    scale_anchor_wd: float = 1e-2,
    grad_accum: int = 8,
    micro_batch_size: int = 1,
    eval_every: int = 20,
    smoke_steps: int = 20,
    patience: int = 4,
    max_train_minutes: float | None = None,
    skip_upload: bool = False,
) -> dict[str, Any]:
    """Run differentiable block-scale KL tuning for one target (`2.6bpw` or `2.4bpw`) and verify from disk."""
    t0 = time.monotonic()
    log(f"=== Starting Phase 3 Scale Tuning: LA-Quant-{target} ===")
    student = _load_gguf_student_skeleton(UPSTREAM_DIR)
    matched = attach_gguf_scales_to_hf_inkling2(
        student,
        base_gguf,
        tune_lm_head=True,
        tune_experts=True,
        tune_nvfp4_outer_scales=True,
        load_non_tuned_from_gguf=True,
        expected_match_count=49,
        device="cuda:0",
    )
    meta_left = [n for n, p in student.named_parameters() if p.device.type == "meta"]
    assert not meta_left, f"Unexpected meta parameters remaining: {meta_left[:5]}"
    gc.collect()
    student.to("cuda:0")
    torch.cuda.empty_cache()
    if hasattr(student, "gradient_checkpointing_enable"):
        student.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    if hasattr(student, "enable_input_require_grads"):
        student.enable_input_require_grads()

    smods = collect_scale_modules(student)
    trainable_params = [p for p in student.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable_params)
    log(
        f"[{target}] Attached {len(matched)} quant tensors ({n_trainable:,} trainable FP32 scales) | "
        f"VRAM={torch.cuda.memory_allocated() / (1024**3):.2f} GiB"
    )

    # Stratified fast eval subset (16 OOD + 6 Vision + 6 Code = 28 items) for rapid mid-run checks;
    # Step 0 (cached from Gate 2) and Disk-Verified Final Eval ALWAYS use the full 92-item eval_cache.
    fast_eval_cache = (
        [x for x in eval_cache if x["domain"] == "ood_perfectblend"][:16]
        + [x for x in eval_cache if x["domain"] == "vision_ui"][:6]
        + [x for x in eval_cache if x["domain"] == "heldout_code"][:6]
    )
    if init_eval_cached is not None:
        init_eval = init_eval_cached
        log(f"[{target}] Reusing full 92-item Gate 2 eval for Step 0 baseline.")
    else:
        init_eval = evaluate_model_on_teacher_cache(student, eval_cache, label=f"{target}_step0")

    # Derive Step 0 Fast28 metrics directly from full 92-item per_item results (0.0s, saves ~85s GPU!)
    fast_ids = {x["id"] for x in fast_eval_cache}
    fast_by_dom: dict[str, list[dict[str, Any]]] = {}
    for item_id, rec in init_eval["per_item"].items():
        if item_id in fast_ids:
            fast_by_dom.setdefault(rec["domain"], []).append(rec)
    if all(
        d in fast_by_dom and fast_by_dom[d]
        for d in ("ood_perfectblend", "vision_ui", "heldout_code")
    ):
        import statistics

        init_fast_summary: dict[str, Any] = {}
        for dom, recs in fast_by_dom.items():
            tot_tok = sum(int(r["n_tokens"]) for r in recs)
            tw = sum(float(r["kld"]) * int(r["n_tokens"]) for r in recs) / max(1, tot_tok)
            med = float(statistics.median([float(r["kld"]) for r in recs]))
            init_fast_summary[dom] = {"token_weighted_kld": tw, "median_kld": med}
        init_fast = {"summary": init_fast_summary}
    else:
        init_fast = evaluate_model_on_teacher_cache(
            student, fast_eval_cache, label=f"{target}_fast0"
        )
    init_ood_tw = init_eval["summary"]["ood_perfectblend"]["token_weighted_kld"]
    init_ood_med = init_eval["summary"]["ood_perfectblend"]["median_kld"]
    init_vis = init_eval["summary"]["vision_ui"]["token_weighted_kld"]
    init_code = init_eval["summary"]["heldout_code"]["token_weighted_kld"]
    init_fast_ood = init_fast["summary"]["ood_perfectblend"]["token_weighted_kld"]
    init_fast_vis = init_fast["summary"]["vision_ui"]["token_weighted_kld"]
    log(
        f"[{target} Step 0] FULL OOD tw={init_ood_tw:.5f} med={init_ood_med:.5f} | "
        f"Vision tw={init_vis:.5f} | Code tw={init_code:.5f} | "
        f"Fast28 OOD={init_fast_ood:.5f} Vis={init_fast_vis:.5f}"
    )

    total_steps = max(smoke_steps, (len(train_cache) * max(1, epochs)) // grad_accum)
    warmup_steps = max(4, min(15, total_steps // 10))
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.0, foreach=False)

    def _lr_lambda(step_idx: int) -> float:
        if step_idx < warmup_steps:
            return float(step_idx + 1) / float(warmup_steps)
        prog = float(step_idx - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, prog))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)

    best_score = init_fast_ood + 0.25 * init_fast_vis
    best_step = 0
    best_snap = _snapshot_student_scales(student)
    no_improve = 0
    nonzero_grad_tensors: set[str] = set()
    eval_history: list[dict[str, Any]] = [
        {
            "step": 0,
            "ood_tw_kld": init_fast_ood,
            "ood_med_kld": init_fast["summary"]["ood_perfectblend"]["median_kld"],
            "vision_tw_kld": init_fast_vis,
            "code_tw_kld": init_fast["summary"]["heldout_code"]["token_weighted_kld"],
            "eval_subset": "fast_28",
        }
    ]
    t_train = time.monotonic()
    ptr = 0

    for step in range(1, total_steps + 1):
        student.train()
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        step_recs = [train_cache[(ptr + k) % len(train_cache)] for k in range(grad_accum)]
        ptr += grad_accum

        text_by_len: dict[int, list[dict[str, Any]]] = {}
        vis_recs: list[dict[str, Any]] = []
        for rec in step_recs:
            if not rec["is_vision"] and set(rec["inputs"].keys()) == {"input_ids"}:
                sl = int(rec["inputs"]["input_ids"].shape[1])
                text_by_len.setdefault(sl, []).append(rec)
            else:
                vis_recs.append(rec)

        mbs = max(1, micro_batch_size)
        for _sl, grp_all in text_by_len.items():
            for off in range(0, len(grp_all), mbs):
                grp = grp_all[off : off + mbs]
                batch_ids = torch.cat([x["inputs"]["input_ids"] for x in grp], dim=0).to("cuda:0")
                t_idx = torch.stack([x["topk_indices"] for x in grp], dim=0).to(
                    "cuda:0", dtype=torch.long
                )
                t_lp = torch.stack([x["topk_logprobs"] for x in grp], dim=0).to(
                    "cuda:0", dtype=torch.float32
                )
                logits = student(input_ids=batch_ids, use_cache=False).logits
                loss = topk_forward_kl_loss(logits, t_idx, t_lp, temperature=1.0)
                if not torch.isfinite(loss):
                    raise FloatingPointError(
                        f"[{target}] Non-finite loss at step {step}: {loss.item()}"
                    )
                w = float(len(grp)) / float(grad_accum)
                (loss * w).backward()
                step_loss += float(loss.detach().item()) * w

        for rec in vis_recs:
            dev_in = {
                k: v.to("cuda:0") for k, v in rec["inputs"].items() if isinstance(v, torch.Tensor)
            }
            t_idx = rec["topk_indices"].to("cuda:0", dtype=torch.long).unsqueeze(0)
            t_lp = rec["topk_logprobs"].to("cuda:0", dtype=torch.float32).unsqueeze(0)
            logits = student(**dev_in, use_cache=False).logits
            loss = topk_forward_kl_loss(logits, t_idx, t_lp, temperature=1.0)
            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"[{target}] Non-finite vision loss at step {step}: {loss.item()}"
                )
            w = 1.0 / float(grad_accum)
            (loss * w).backward()
            step_loss += float(loss.detach().item()) * w

        for name, mod in smods.items():
            if mod.d_mult.grad is not None and float(mod.d_mult.grad.abs().max().item()) > 0.0:
                nonzero_grad_tensors.add(name)

        anchor_val = 0.0
        if scale_anchor_wd > 0.0:
            anchor_loss = compute_scale_anchor_loss(student)
            anchor_val = float(anchor_loss.detach().item())
            (scale_anchor_wd * anchor_loss).backward()

        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        optimizer.step()
        scheduler.step()
        for mod in smods.values():
            mod.clamp_scales_(3.0)
        for mod in student.modules():
            if isinstance(mod, QuantizedInkling2Experts):
                mod.clamp_outer_scales_(3.0)
        torch.cuda.empty_cache()

        if step % 10 == 0 or step in (smoke_steps, total_steps):
            peak_gib = torch.cuda.max_memory_allocated() / (1024**3)
            sec_per_step = (time.monotonic() - t_train) / step
            log(
                f"  [{target}] Step {step:4d}/{total_steps} | train_kld={step_loss:.5f} | "
                f"anchor={anchor_val:.6f} | lr={scheduler.get_last_lr()[0]:.5f} | {sec_per_step:.2f} s/step | "
                f"peak_vram={peak_gib:.2f} GiB | grads={len(nonzero_grad_tensors)}/{len(smods)}"
            )

        hit_time_cap = (
            max_train_minutes is not None
            and max_train_minutes > 0.0
            and step >= smoke_steps
            and (time.monotonic() - t_train) >= max_train_minutes * 60.0
        )
        if step in (smoke_steps, total_steps) or step % eval_every == 0 or hit_time_cap:
            ev = evaluate_model_on_teacher_cache(
                student, fast_eval_cache, label=f"{target}_step{step}"
            )
            ev_ood_tw = ev["summary"]["ood_perfectblend"]["token_weighted_kld"]
            ev_ood_med = ev["summary"]["ood_perfectblend"]["median_kld"]
            ev_vis = ev["summary"]["vision_ui"]["token_weighted_kld"]
            ev_code = ev["summary"]["heldout_code"]["token_weighted_kld"]
            score = ev_ood_tw + 0.25 * ev_vis
            eval_history.append(
                {
                    "step": step,
                    "ood_tw_kld": ev_ood_tw,
                    "ood_med_kld": ev_ood_med,
                    "vision_tw_kld": ev_vis,
                    "code_tw_kld": ev_code,
                    "eval_subset": "fast_28",
                }
            )
            log(
                f"  [{target} Fast28 Eval step {step}] OOD tw={ev_ood_tw:.5f} "
                f"(delta={ev_ood_tw - init_fast_ood:+.5f}) med={ev_ood_med:.5f} | "
                f"Vis tw={ev_vis:.5f} ({ev_vis - init_fast_vis:+.5f}) | Code tw={ev_code:.5f}"
            )
            if score < best_score - 1e-6:
                best_score = score
                best_step = step
                best_snap = _snapshot_student_scales(student)
                torch.save(best_snap, WORK_ROOT / f"best_scales_{target}.pt")
                no_improve = 0
            else:
                no_improve += 1

            if step == smoke_steps:
                init_fast_med = init_fast["summary"]["ood_perfectblend"]["median_kld"]
                init_score = init_fast_ood + 0.25 * init_fast_vis
                assert len(nonzero_grad_tensors) == len(smods), (
                    f"[{target}] Smoke gate failed: only {len(nonzero_grad_tensors)}/{len(smods)} scale tensors active"
                )
                assert (
                    score < init_score or ev_ood_tw < init_fast_ood or ev_ood_med < init_fast_med
                ), (
                    f"[{target}] Smoke gate failed: neither composite score ({init_score:.5f} -> {score:.5f}), "
                    f"OOD tw ({init_fast_ood:.5f} -> {ev_ood_tw:.5f}), nor OOD med ({init_fast_med:.5f} -> {ev_ood_med:.5f}) improved"
                )
                log(
                    f"  [{target} SMOKE GATE PASSED] {len(nonzero_grad_tensors)}/{len(smods)} tensors active, "
                    f"score {init_score:.5f} -> {score:.5f}, Fast28 OOD tw {init_fast_ood:.5f} -> {ev_ood_tw:.5f}, "
                    f"med {init_fast_med:.5f} -> {ev_ood_med:.5f}, Vis {init_fast_vis:.5f} -> {ev_vis:.5f}"
                )

            if hit_time_cap:
                log(
                    f"[{target}] Reached soft training cap ({max_train_minutes:.1f} min) at step {step}/{total_steps}; "
                    f"proceeding cleanly to GGUF export, disk-verify, sanity, and HF upload."
                )
                break

            if patience > 0 and no_improve >= patience:
                log(
                    f"[{target}] Early stopping on OOD plateau after {no_improve} evals without improvement."
                )
                break

    # Restore best checkpoint & patch scales directly into output GGUF
    _restore_student_scales(student, best_snap)
    out_dir = WORK_ROOT / f"release_{target}"
    out_dir.mkdir(parents=True, exist_ok=True)
    tuned_gguf = out_dir / f"Inkling-2-Mini-LA-Quant-{target}.gguf"
    n_f32_scales = len(best_snap["f32"])
    patch_audit = export_hf_inkling2_scales_to_gguf(
        student,
        base_gguf,
        tuned_gguf,
        expected_match_count=len(matched) + n_f32_scales,
    )
    log(
        f"[{target}] Patched {patch_audit['matched_count']} tensors -> {tuned_gguf.name} "
        f"({tuned_gguf.stat().st_size / 1e9:.3f} GB)"
    )

    del student, optimizer, scheduler
    gc.collect()
    torch.cuda.empty_cache()

    # Fresh disk-verified evaluation (100% GPU-resident!)
    verify_model = _load_gguf_student_skeleton(UPSTREAM_DIR)
    attach_gguf_scales_to_hf_inkling2(
        verify_model,
        tuned_gguf,
        tune_lm_head=True,
        tune_experts=True,
        tune_nvfp4_outer_scales=False,
        load_non_tuned_from_gguf=True,
        expected_match_count=49,
        device="cuda:0",
    )
    meta_left_v = [n for n, p in verify_model.named_parameters() if p.device.type == "meta"]
    assert not meta_left_v, f"Unexpected meta parameters in verify_model: {meta_left_v[:5]}"
    gc.collect()
    verify_model.to("cuda:0")
    verify_model.eval()
    torch.cuda.empty_cache()
    disk_eval = evaluate_model_on_teacher_cache(
        verify_model, eval_cache, label=f"{target}_disk_patched"
    )
    del verify_model
    gc.collect()
    torch.cuda.empty_cache()

    san = run_llama_cli_sanity(
        llama_bin_dir / "llama-cli",
        tuned_gguf,
        prompt=DEFAULT_GREEDY_PROMPTS[0][0],
        expected_anchors=DEFAULT_GREEDY_PROMPTS[0][1],
        n_predict=512,
        n_gpu_layers=99,
    )
    assert san.passed, f"[{target}] Patched GGUF failed llama-cli greedy sanity: {san.to_dict()}"

    d_ood = disk_eval["summary"]["ood_perfectblend"]
    d_vis = disk_eval["summary"]["vision_ui"]
    d_cod = disk_eval["summary"]["heldout_code"]
    log(
        f"[{target} DISK-VERIFIED] OOD tw={d_ood['token_weighted_kld']:.5f} med={d_ood['median_kld']:.5f} | "
        f"Vis tw={d_vis['token_weighted_kld']:.5f} | Code tw={d_cod['token_weighted_kld']:.5f} | sanity=PASS"
    )

    report = {
        "target": target,
        "base_gguf": base_gguf.name,
        "tuned_gguf": tuned_gguf.name,
        "size_bytes": tuned_gguf.stat().st_size,
        "size_gb": round(tuned_gguf.stat().st_size / 1e9, 4),
        "elapsed_s": round(time.monotonic() - t0, 1),
        "peak_vram_gib": round(torch.cuda.max_memory_allocated() / (1024**3), 2),
        "trainable_scale_count": n_trainable,
        "scale_anchor_wd": scale_anchor_wd,
        "matched_quant_tensors": len(matched),
        "patched_f32_outer_scales": n_f32_scales,
        "best_step": best_step,
        "initial_eval": init_eval["summary"],
        "disk_verified_eval": disk_eval["summary"],
        "disk_verified_per_item": disk_eval["per_item"],
        "eval_history": eval_history,
        "sanity_passed": san.passed,
        "sanity": san.to_dict(),
    }
    (out_dir / f"phase3_tuning_report_{target}.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    torch.save(best_snap, out_dir / f"best_scales_{target}.pt")
    write_sha256sums(out_dir)

    if not skip_upload:
        log(
            f"[{target}] Uploading tuned GGUF & report to private HF repo {staging_repo}/phase3_{target}..."
        )
        api = HfApi()
        api.create_repo(staging_repo, private=True, exist_ok=True)
        api.upload_folder(
            folder_path=str(out_dir),
            repo_id=staging_repo,
            path_in_repo=f"phase3_{target}",
            commit_message=f"feat(v200): upload Phase 3 scale-tuned LA-Quant-{target} GGUF & verified OOD KLD",
        )
        log(f"[{target}] Upload complete!")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="v2.0.0 Unified Phase 2.5 + Phase 3 on A100")
    parser.add_argument("--staging-repo", default=DEFAULT_STAGING_REPO)
    parser.add_argument("--tokens", type=int, default=500_000)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--vision-ratio", type=float, default=0.06)
    parser.add_argument("--teacher-batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--scale-anchor-wd", type=float, default=1e-2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--micro-batch-size", type=int, default=4)
    parser.add_argument("--skip-24", action="store_true")
    parser.add_argument("--skip-upload", action="store_true")
    parser.add_argument(
        "--phase3-only",
        action="store_true",
        help="Skip base_auto conversion, ref GGUFs, and Gate 2 by pulling verified Phase 2.5 artifacts from HF staging.",
    )
    args = parser.parse_args()

    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    if not os.environ.get("HF_TOKEN") and Path("/content/.hf_token").exists():
        os.environ["HF_TOKEN"] = Path("/content/.hf_token").read_text(encoding="utf-8").strip()
    assert torch.cuda.is_available(), "CUDA NOT AVAILABLE!"
    t_all = time.monotonic()

    # 1. Toolchain, upstream 128E, cached imatrix, frozen OOD replies, reference GGUFs
    llama_bin_dir, convert_py = setup_llama_toolchain(WORK_ROOT / "toolchain")
    os.environ["LD_LIBRARY_PATH"] = (
        f"{llama_bin_dir}:/usr/lib64-nvidia:/usr/local/cuda/lib64:{os.environ.get('LD_LIBRARY_PATH', '')}"
    )
    log(f"Ensuring upstream {UPSTREAM_REPO}@{UPSTREAM_SHA[:10]}...")
    snapshot_download(
        repo_id=UPSTREAM_REPO, revision=UPSTREAM_SHA, local_dir=str(UPSTREAM_DIR), max_workers=8
    )

    p2_dir = WORK_ROOT / "p2_cache"
    p2_dir.mkdir(parents=True, exist_ok=True)
    p25_dir = WORK_ROOT / "phase25_staging"
    p25_dir.mkdir(parents=True, exist_ok=True)
    la_26_base = p25_dir / "Inkling-2-Mini-LA-Quant-2.6bpw-base.gguf"
    la_24_base = p25_dir / "Inkling-2-Mini-LA-Quant-2.4bpw-base.gguf"

    ood_json = Path(
        hf_hub_download(
            repo_id=args.staging_repo,
            filename="phase2_staging/ood_eval_prompts_and_replies.json",
            local_dir=str(p2_dir),
        )
    )
    ood_replies = json.loads(ood_json.read_text(encoding="utf-8"))
    dec = build_v200_decontaminator([x["prompt"] for x in ood_replies])

    processor = AutoProcessor.from_pretrained(str(UPSTREAM_DIR), trust_remote_code=True)
    eval_cache_path = WORK_ROOT / "teacher_eval_cache_v25.pt"
    prof_cache_path = WORK_ROOT / "sensitivity_profile_v25.pt"
    train_cache_path = WORK_ROOT / f"teacher_train_cache_{args.tokens}_k64.pt"
    api_chk = HfApi()

    if args.phase3_only:
        log(
            "[--phase3-only] Pulling verified Phase 2.5 base GGUFs, eval cache & Gate 2 report from private HF staging..."
        )
        for hf_rel, dst in (
            ("phase25_staging/teacher_eval_cache_v25.pt", eval_cache_path),
            ("phase25_staging/Inkling-2-Mini-LA-Quant-2.6bpw-base.gguf", la_26_base),
            ("phase25_staging/Inkling-2-Mini-LA-Quant-2.4bpw-base.gguf", la_24_base),
            (
                "phase25_staging/phase25_ood_kld_report.json",
                p25_dir / "phase25_ood_kld_report.json",
            ),
        ):
            if not dst.exists() or dst.stat().st_size == 0:
                dl = hf_hub_download(
                    repo_id=args.staging_repo, filename=hf_rel, local_dir=str(p2_dir)
                )
                shutil.copy2(dl, dst)
                log(f"  Pulled {hf_rel} -> {dst} ({dst.stat().st_size / 1e6:.1f} MB)")
        eval_cache = torch.load(eval_cache_path, map_location="cpu", weights_only=False)
        p25_report = json.loads(
            (p25_dir / "phase25_ood_kld_report.json").read_text(encoding="utf-8")
        )
        eval_results = p25_report["per_model_results"]
        log("=== Loaded Verified Gate 2 Summary Table (from private HF staging) ===")
        for m, s in p25_report["summary_by_model"].items():
            log(
                f"  {m:22s} | OOD tw={s['ood_perfectblend']['token_weighted_kld']:.5f} "
                f"med={s['ood_perfectblend']['median_kld']:.5f} | "
                f"Vis tw={s['vision_ui']['token_weighted_kld']:.5f} | "
                f"Code tw={s['heldout_code']['token_weighted_kld']:.5f}"
            )
    else:
        imatrix_gguf = Path(
            hf_hub_download(
                repo_id=args.staging_repo,
                filename="phase2_staging/imatrix_multimodal_v200.gguf",
                local_dir=str(p2_dir),
            )
        )

        ref_dir = WORK_ROOT / "ref_ggufs"
        ref_dir.mkdir(parents=True, exist_ok=True)
        ref_files: dict[str, Path] = {}
        for label in ("unsloth_ud_iq2_xxs", "ora_2.6bpw", "ora_2.4bpw"):
            repo_id, fname = REF_GGUF_SPECS[label]
            log(f"Fetching ref GGUF {label} ({fname})...")
            ref_files[label] = Path(
                hf_hub_download(repo_id=repo_id, filename=fname, local_dir=str(ref_dir))
            )

        base_auto_gguf = WORK_ROOT / "inkling2_base_auto.gguf"
        if not base_auto_gguf.exists() or base_auto_gguf.stat().st_size < 10_000_000_000:
            log("Converting upstream Inkling-2-Mini -> base auto GGUF...")
            subprocess.run(
                [
                    "python3",
                    str(convert_py),
                    str(UPSTREAM_DIR),
                    "--outfile",
                    str(base_auto_gguf),
                    "--outtype",
                    "auto",
                ],
                check=True,
            )

        # 2. SINGLE teacher load -> eval_cache + calibrated sensitivity profile
        for hf_name, local_p in (
            ("phase25_staging/teacher_eval_cache_v25.pt", eval_cache_path),
            ("phase25_staging/sensitivity_profile_v25.pt", prof_cache_path),
        ):
            if not local_p.exists():
                try:
                    dl = hf_hub_download(
                        repo_id=args.staging_repo, filename=hf_name, local_dir=str(p2_dir)
                    )
                    shutil.copy2(dl, local_p)
                    log(f"Reused HF-checkpointed {hf_name} -> {local_p}")
                except Exception:
                    pass

        need_p25_teacher = not (eval_cache_path.exists() and prof_cache_path.exists())
        if need_p25_teacher:
            teacher = _load_inkling2_model(UPSTREAM_DIR)
            if eval_cache_path.exists():
                eval_cache = torch.load(eval_cache_path, map_location="cpu", weights_only=False)
            else:
                eval_cache = build_eval_teacher_cache(
                    teacher, processor, ood_replies, dec, WORK_ROOT / "eval_images", top_k=256
                )
                torch.save(eval_cache, eval_cache_path)
                log(f"Saved clean eval cache -> {eval_cache_path}")
                if not args.skip_upload:
                    api_chk.upload_file(
                        path_or_fileobj=str(eval_cache_path),
                        path_in_repo="phase25_staging/teacher_eval_cache_v25.pt",
                        repo_id=args.staging_repo,
                        commit_message="chore(v200): checkpoint clean v2.5 teacher eval cache",
                    )

            if prof_cache_path.exists():
                sens_items, prof_diag = torch.load(
                    prof_cache_path, map_location="cpu", weights_only=False
                )
            else:
                weighting = LoopAwareWeightingConfig(
                    loop_aware=True,
                    vision_aware=True,
                    pass_compounding_gamma=1.15,
                    vision_alpha=0.25,
                )
                sens_items, prof_diag = profile_real_inkling2_sensitivity(
                    teacher,
                    processor,
                    dec,
                    WORK_ROOT / "prof_images",
                    weighting=weighting,
                    n_text_per_domain=12,
                    n_vision=16,
                )
                torch.save((sens_items, prof_diag), prof_cache_path)
                log(f"Saved calibrated sensitivity profile -> {prof_cache_path}")
                if not args.skip_upload:
                    api_chk.upload_file(
                        path_or_fileobj=str(prof_cache_path),
                        path_in_repo="phase25_staging/sensitivity_profile_v25.pt",
                        repo_id=args.staging_repo,
                        commit_message="chore(v200): checkpoint calibrated v2.5 sensitivity profile",
                    )

            del teacher
            gc.collect()
            torch.cuda.empty_cache()
        else:
            log(
                "Reusing cached eval_cache & sensitivity_profile -> proceeding directly to quantization & Gate 2!"
            )
            eval_cache = torch.load(eval_cache_path, map_location="cpu", weights_only=False)
            sens_items, prof_diag = torch.load(
                prof_cache_path, map_location="cpu", weights_only=False
            )

        # 3. Measure/reuse exact autograd Loop-Jacobian sensitivities & solve MCKP allocations
        probe_gguf = (
            la_26_base
            if la_26_base.exists() and la_26_base.stat().st_size > 1_000_000_000
            else base_auto_gguf
        )
        jac_profile = compute_or_load_autograd_loop_jacobian(
            cache_path=WORK_ROOT / "loop_jacobian_profile_v25.pt",
            probe_gguf=probe_gguf,
            imatrix_gguf=imatrix_gguf,
            base_auto_gguf=base_auto_gguf,
            processor=processor,
            dec=dec,
            staging_repo=args.staging_repo,
            p2_dir=p2_dir,
            skip_upload=args.skip_upload,
        )
        jac_sens_items = apply_loop_jacobian_sensitivities(sens_items, jac_profile, swiglu_gain=1.5)

        total_params = 26_070_000_000
        alloc_26 = solve_mckp(
            jac_sens_items,
            BUDGET_2_6BPW_BYTES,
            fixed_overhead_bytes=FIXED_NON_EXPERT_OVERHEAD_BYTES,
            total_params=total_params,
            loop_aware=True,
            vision_aware=True,
            vision_alpha=0.25,
        )
        alloc_24 = solve_mckp(
            jac_sens_items,
            BUDGET_2_4BPW_BYTES,
            fixed_overhead_bytes=FIXED_NON_EXPERT_OVERHEAD_BYTES,
            total_params=total_params,
            loop_aware=True,
            vision_aware=True,
            vision_alpha=0.25,
        )
        alloc_agn = solve_mckp(
            jac_sens_items,
            BUDGET_2_6BPW_BYTES,
            fixed_overhead_bytes=FIXED_NON_EXPERT_OVERHEAD_BYTES,
            total_params=total_params,
            loop_aware=False,
            vision_aware=True,
            vision_alpha=0.25,
        )
        alloc_txt = solve_mckp(
            jac_sens_items,
            BUDGET_2_6BPW_BYTES,
            fixed_overhead_bytes=FIXED_NON_EXPERT_OVERHEAD_BYTES,
            total_params=total_params,
            loop_aware=True,
            vision_aware=False,
            vision_alpha=0.0,
        )

        log("=== Calibrated LA-Quant 2.6bpw & 2.4bpw Layer Map (Autograd Loop-Jacobian MCKP) ===")
        for l_idx in range(24):
            gu_k = f"blk.{l_idx}.ffn_gate_up_exps.weight"
            dn_k = f"blk.{l_idx}.ffn_down_exps.weight"
            log(
                f"  blk.{l_idx:02d} | 2.6bpw: {alloc_26.assignments[gu_k]:7s} / {alloc_26.assignments[dn_k]:6s} | "
                f"2.4bpw: {alloc_24.assignments[gu_k]:7s} / {alloc_24.assignments[dn_k]:6s}"
            )

        alloc_report = {
            "method": "autograd_loop_jacobian_v2_imatrix_q2_0",
            "swiglu_gain": 1.5,
            "profiling_diagnostics": prof_diag,
            "loop_jacobian_profile": jac_profile,
            "la_quant_2.6bpw": alloc_26.__dict__,
            "la_quant_2.4bpw": alloc_24.__dict__,
            "ablation_loop_agnostic_2.6bpw": alloc_agn.__dict__,
            "ablation_text_only_2.6bpw": alloc_txt.__dict__,
            "loop_aware_vs_agnostic_diffs": {
                k: {
                    "loop_aware": alloc_26.assignments[k],
                    "loop_agnostic": alloc_agn.assignments[k],
                }
                for k in sorted(alloc_26.assignments)
                if alloc_26.assignments[k] != alloc_agn.assignments[k]
            },
            "vision_aware_vs_text_only_diffs": {
                k: {"vision_aware": alloc_26.assignments[k], "text_only": alloc_txt.assignments[k]}
                for k in sorted(alloc_26.assignments)
                if alloc_26.assignments[k] != alloc_txt.assignments[k]
            },
        }
        (p25_dir / "phase25_allocations.json").write_text(
            json.dumps(alloc_report, indent=2) + "\n", encoding="utf-8"
        )

        non_moe_rules = build_non_moe_tensor_rules_from_reference(ref_files["unsloth_ud_iq2_xxs"])

        for cand_path, cand_alloc in ((la_26_base, alloc_26), (la_24_base, alloc_24)):
            if cand_path.exists() and cand_path.stat().st_size > 1_000_000_000:
                idx_old = index_gguf_file(cand_path)
                if any(
                    idx_old.tensors.get(tn) is None or idx_old.tensors[tn].type_name != qt
                    for tn, qt in cand_alloc.assignments.items()
                ):
                    log(f"Removing stale {cand_path.name} (allocation updated)...")
                    cand_path.unlink()

        q_meta_26 = quantize_allocation_to_gguf(
            llama_bin_dir=llama_bin_dir,
            base_auto_gguf=base_auto_gguf,
            imatrix_path=imatrix_gguf,
            alloc=alloc_26,
            non_moe_rules=non_moe_rules,
            out_gguf=la_26_base,
            rules_file=WORK_ROOT / "tensor_types_2.6bpw.txt",
        )
        assert q_meta_26["sanity_passed"], "LA-Quant-2.6bpw-base failed sanity!"
        q_meta_24 = quantize_allocation_to_gguf(
            llama_bin_dir=llama_bin_dir,
            base_auto_gguf=base_auto_gguf,
            imatrix_path=imatrix_gguf,
            alloc=alloc_24,
            non_moe_rules=non_moe_rules,
            out_gguf=la_24_base,
            rules_file=WORK_ROOT / "tensor_types_2.4bpw.txt",
        )
        assert q_meta_24["sanity_passed"], "LA-Quant-2.4bpw-base failed sanity!"

        # 4. Gate 2 Paired OOD + Clean Post-Image Vision + Code KLD Audit
        eval_candidates = [
            ("unsloth_ud_iq2_xxs", ref_files["unsloth_ud_iq2_xxs"]),
            ("ora_2.6bpw", ref_files["ora_2.6bpw"]),
            ("la_quant_2.6bpw_base", la_26_base),
            ("ora_2.4bpw", ref_files["ora_2.4bpw"]),
            ("la_quant_2.4bpw_base", la_24_base),
        ]
        existing_p25_report_path = p25_dir / "phase25_ood_kld_report.json"
        reused_full_gate2 = False
        eval_results = {}
        if existing_p25_report_path.exists() and not any(
            m.get("reused") is False
            for m in (q_meta_26.get("q2_0_upgrade", {}), q_meta_24.get("q2_0_upgrade", {}))
        ):
            prev_rep = json.loads(existing_p25_report_path.read_text(encoding="utf-8"))
            prev_pm = prev_rep.get("per_model_results", {})
            if prev_rep.get("allocation_method") == "autograd_loop_jacobian_v2_imatrix_q2_0" or (
                all(lbl in prev_pm for lbl, _ in eval_candidates)
                and q_meta_26.get("elapsed_s", 1.0) == 0.0
                and q_meta_24.get("elapsed_s", 1.0) == 0.0
            ):
                eval_results = prev_pm
                reused_full_gate2 = True
                log(
                    "[Gate2 Eval] Reusing already-verified 5-model Gate 2 KLD report from disk (0s)!"
                )

        if not reused_full_gate2:
            ref_eval_cache_path = WORK_ROOT / "ref_eval_cache_v25.json"
            ref_eval_cache: dict[str, Any] = {}
            if ref_eval_cache_path.exists():
                ref_eval_cache = json.loads(ref_eval_cache_path.read_text(encoding="utf-8"))
            eval_model = _load_gguf_student_skeleton(UPSTREAM_DIR)
            for label, gpath in eval_candidates:
                if (
                    label in ("unsloth_ud_iq2_xxs", "ora_2.6bpw", "ora_2.4bpw")
                    and label in ref_eval_cache
                ):
                    log(f"[Gate2 Eval] Reusing cached reference eval for {label}...")
                    eval_results[label] = ref_eval_cache[label]
                    continue
                log(f"[Gate2 Eval] {label} ({gpath.name})...")
                attach_gguf_scales_to_hf_inkling2(
                    eval_model,
                    gpath,
                    tune_lm_head=True,
                    tune_experts=True,
                    tune_nvfp4_outer_scales=False,
                    load_non_tuned_from_gguf=True,
                    expected_match_count=49,
                    device="cuda:0",
                )
                gc.collect()
                eval_model.to("cuda:0")
                eval_model.eval()
                torch.cuda.empty_cache()
                eval_results[label] = evaluate_model_on_teacher_cache(
                    eval_model, eval_cache, label=label
                )
                if label in ("unsloth_ud_iq2_xxs", "ora_2.6bpw", "ora_2.4bpw"):
                    ref_eval_cache[label] = eval_results[label]
                    ref_eval_cache_path.write_text(
                        json.dumps(ref_eval_cache, indent=2) + "\n", encoding="utf-8"
                    )
            del eval_model
            gc.collect()
            torch.cuda.empty_cache()

        paired = {
            "la_2.6_base_vs_unsloth_iq2_xxs": paired_kld_comparison(
                eval_results["la_quant_2.6bpw_base"], eval_results["unsloth_ud_iq2_xxs"]
            ),
            "la_2.6_base_vs_ora_2.6": paired_kld_comparison(
                eval_results["la_quant_2.6bpw_base"], eval_results["ora_2.6bpw"]
            ),
            "ora_2.6_vs_unsloth_iq2_xxs": paired_kld_comparison(
                eval_results["ora_2.6bpw"], eval_results["unsloth_ud_iq2_xxs"]
            ),
            "la_2.4_base_vs_ora_2.4": paired_kld_comparison(
                eval_results["la_quant_2.4bpw_base"], eval_results["ora_2.4bpw"]
            ),
            "la_2.6_base_vs_ora_2.6_vision": paired_kld_comparison(
                eval_results["la_quant_2.6bpw_base"], eval_results["ora_2.6bpw"], domain="vision_ui"
            ),
        }

        p25_report = {
            "elapsed_s": round(time.monotonic() - t_all, 1),
            "quantize_runs": {"la_quant_2.6bpw_base": q_meta_26, "la_quant_2.4bpw_base": q_meta_24},
            "summary_by_model": {k: v["summary"] for k, v in eval_results.items()},
            "paired_comparisons": paired,
            "per_model_results": eval_results,
        }
        (p25_dir / "phase25_ood_kld_report.json").write_text(
            json.dumps(p25_report, indent=2) + "\n", encoding="utf-8"
        )
        shutil.copy2(ood_json, p25_dir / "ood_eval_prompts_and_replies.json")

        log("=== Calibrated Gate 2 Summary Table ===")
        for m, s in p25_report["summary_by_model"].items():
            log(
                f"  {m:22s} | OOD tw={s['ood_perfectblend']['token_weighted_kld']:.5f} "
                f"med={s['ood_perfectblend']['median_kld']:.5f} | "
                f"Vis tw={s['vision_ui']['token_weighted_kld']:.5f} | "
                f"Code tw={s['heldout_code']['token_weighted_kld']:.5f}"
            )

        if not args.skip_upload and not reused_full_gate2:
            api = HfApi()
            api.create_repo(args.staging_repo, private=True, exist_ok=True)
            api.upload_folder(
                folder_path=str(p25_dir),
                repo_id=args.staging_repo,
                path_in_repo="phase25_staging",
                commit_message="feat(v200): upload calibrated Phase 2.5 LA-Quant base GGUFs & Gate 2 OOD/Vision KLD",
            )

        u_tw = eval_results["unsloth_ud_iq2_xxs"]["summary"]["ood_perfectblend"][
            "token_weighted_kld"
        ]
        la_tw = eval_results["la_quant_2.6bpw_base"]["summary"]["ood_perfectblend"][
            "token_weighted_kld"
        ]
        assert la_tw <= 0.15, (
            f"Gate 2 pre-tuning sanity failed: LA-Quant-2.6bpw-base OOD tw KLD {la_tw:.5f} > 0.15"
        )
        log(
            f"[GATE 2 SANITY PASSED] LA-Quant-2.6bpw-base pre-tuning OOD tw KLD={la_tw:.5f} "
            f"(Unsloth={u_tw:.5f}) -> entering Phase 3 Block-Scale KL Tuning!"
        )

    # 4.5 Build (or reuse) Phase 3 teacher train logprobs cache ONLY after Gate 2 passes!
    if not train_cache_path.exists():
        try:
            dl_tc = hf_hub_download(
                repo_id=args.staging_repo,
                filename=f"phase25_staging/{train_cache_path.name}",
                local_dir=str(p2_dir),
            )
            shutil.copy2(dl_tc, train_cache_path)
            log(f"Reused HF-checkpointed train cache -> {train_cache_path}")
        except Exception:
            pass
    if train_cache_path.exists():
        train_cache = torch.load(train_cache_path, map_location="cpu", weights_only=False)
        log(
            f"Loaded cached train teacher logprobs ({len(train_cache)} items) from {train_cache_path}"
        )
    else:
        vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
        if vram_gb >= 60.0:
            teacher = _load_inkling2_model(UPSTREAM_DIR)
            skeleton_cache = WORK_ROOT / "non_expert_state.pt"
            if not skeleton_cache.exists() or skeleton_cache.stat().st_size < 1_000_000_000:
                non_exp: dict[str, torch.Tensor] = {}
                for k, v in teacher.state_dict().items():
                    if ".mlp.experts." in k or k.endswith("lm_head.weight"):
                        continue
                    if v.device.type != "meta":
                        non_exp[k] = v.detach().to("cpu", dtype=v.dtype).clone()
                if len(non_exp) >= 1000:
                    torch.save(non_exp, skeleton_cache)
                    log(
                        f"Cached {len(non_exp)} non-expert tensors from teacher -> {skeleton_cache}"
                    )
                del non_exp
        else:
            # On 24-48 GB GPUs (L4), use 100% GPU-resident NVFP4 + Q8_0-Coda teacher (~25x faster than CPU offload!)
            base_auto_gguf = WORK_ROOT / "inkling2_base_auto.gguf"
            if not base_auto_gguf.exists() or base_auto_gguf.stat().st_size < 10_000_000_000:
                log(
                    "Converting upstream Inkling-2-Mini -> base auto GGUF for lossless GPU-resident L4 teacher..."
                )
                subprocess.run(
                    [
                        "python3",
                        str(convert_py),
                        str(UPSTREAM_DIR),
                        "--outfile",
                        str(base_auto_gguf),
                        "--outtype",
                        "auto",
                    ],
                    check=True,
                )
            teacher = _load_gpu_resident_l4_teacher(base_auto_gguf, eval_cache)
        train_items = build_tuning_corpus(
            processor,
            dec,
            WORK_ROOT / "tune_images",
            target_tokens=args.tokens,
            seq_len=512,
            vision_ratio=args.vision_ratio,
        )
        train_cache = cache_training_teacher_logprobs(
            teacher, train_items, top_k=64, batch_size=args.teacher_batch_size
        )
        torch.save(train_cache, train_cache_path)
        log(f"Saved train teacher cache -> {train_cache_path}")
        del teacher
        gc.collect()
        torch.cuda.empty_cache()
        if not args.skip_upload:
            api_chk.upload_file(
                path_or_fileobj=str(train_cache_path),
                path_in_repo=f"phase25_staging/{train_cache_path.name}",
                repo_id=args.staging_repo,
                commit_message=f"chore(v200): checkpoint Phase 3 teacher train cache ({args.tokens} tokens)",
            )

    # 5. Phase 3 Scale Tuning: LA-Quant-2.6bpw
    rep_26 = run_phase3_for_target(
        target="2.6bpw",
        base_gguf=la_26_base,
        eval_cache=eval_cache,
        train_cache=train_cache,
        llama_bin_dir=llama_bin_dir,
        staging_repo=args.staging_repo,
        init_eval_cached=eval_results["la_quant_2.6bpw_base"],
        epochs=args.epochs,
        lr=args.lr,
        scale_anchor_wd=args.scale_anchor_wd,
        grad_accum=args.grad_accum,
        micro_batch_size=args.micro_batch_size,
        skip_upload=args.skip_upload,
    )

    # 6. Phase 3 Scale Tuning: LA-Quant-2.4bpw (reuses cached train_cache in 0s!)
    rep_24 = None
    elapsed_min = (time.monotonic() - t_all) / 60.0
    if (
        not args.skip_24
        and elapsed_min > 70.0
        and torch.cuda.get_device_properties(0).total_memory < 60e9
    ):
        log(
            f"[Budget Guard] Skipping LA-Quant-2.4bpw Phase 3 ({elapsed_min:.1f} min elapsed on L4; "
            f"preserving >= 37.87 Colab unit reserve floor)."
        )
    elif not args.skip_24:
        rep_24 = run_phase3_for_target(
            target="2.4bpw",
            base_gguf=la_24_base,
            eval_cache=eval_cache,
            train_cache=train_cache,
            llama_bin_dir=llama_bin_dir,
            staging_repo=args.staging_repo,
            init_eval_cached=eval_results["la_quant_2.4bpw_base"],
            epochs=args.epochs,
            lr=args.lr,
            scale_anchor_wd=args.scale_anchor_wd,
            grad_accum=args.grad_accum,
            micro_batch_size=args.micro_batch_size,
            skip_upload=args.skip_upload,
        )

    # Final paired comparison summary against Unsloth & Ora
    final_paired: dict[str, Any] = {
        "la_2.6_tuned_vs_unsloth_iq2_xxs": paired_kld_comparison(
            {"summary": rep_26["disk_verified_eval"], "per_item": rep_26["disk_verified_per_item"]},
            eval_results["unsloth_ud_iq2_xxs"],
        ),
        "la_2.6_tuned_vs_ora_2.6": paired_kld_comparison(
            {"summary": rep_26["disk_verified_eval"], "per_item": rep_26["disk_verified_per_item"]},
            eval_results["ora_2.6bpw"],
        ),
        "la_2.6_tuned_vs_ora_2.6_vision": paired_kld_comparison(
            {"summary": rep_26["disk_verified_eval"], "per_item": rep_26["disk_verified_per_item"]},
            eval_results["ora_2.6bpw"],
            domain="vision_ui",
        ),
    }
    if rep_24 is not None:
        final_paired["la_2.4_tuned_vs_ora_2.4"] = paired_kld_comparison(
            {"summary": rep_24["disk_verified_eval"], "per_item": rep_24["disk_verified_per_item"]},
            eval_results["ora_2.4bpw"],
        )

    summary_path = WORK_ROOT / "phase3_final_paired_summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "elapsed_s": round(time.monotonic() - t_all, 1),
                "gate2_summary": p25_report["summary_by_model"],
                "la_2.6_tuned_summary": rep_26["disk_verified_eval"],
                "la_2.4_tuned_summary": rep_24["disk_verified_eval"] if rep_24 else None,
                "final_paired_comparisons": final_paired,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    if not args.skip_upload:
        api = HfApi()
        api.upload_file(
            path_or_fileobj=str(summary_path),
            path_in_repo="phase3_final_paired_summary.json",
            repo_id=args.staging_repo,
            commit_message="feat(v200): upload Phase 3 final paired KLD summary vs Unsloth & Ora",
        )
    log("=== ALL PHASE 2.5 + PHASE 3 WORK COMPLETE ===")
    log(json.dumps(final_paired, indent=2))


if __name__ == "__main__":
    main()
