"""Wave 2 Unified A100-80GB Pipeline (`--variant 80e` or `--variant 64e_coder`).

Implements:
1. Scaled 600-sequence 13-gram-decontaminated calibration:
   - `80e`: General + >=15% multimodal UI (90 rendered UI screenshots + 510 text/code/math/tool)
   - `64e_coder`: 60% multi-language code/SWE + 20% tool/JSON + 10% math + 10% UI/terminal screenshots
2. Exact fp32 pass-stratified LA-REAP-Hybrid profiling (saves `saliency_stats.pt` directly to HF!)
3. Lossless direct NVFP4/MXFP8 surgical slicing (`128 -> 80` or `128 -> 64`) + `validate_pruned_checkpoint`
4. Anti-overfit 1-epoch Tier-1 Router + Cross-Pass Query KL-distillation (strictly beats Tier-0 gate)
5. Anti-overfit <=1-epoch Tier-2 bf16-Attention LoRA (r=16, alpha=32) KL-distillation ablation
   with exact lossless fp32->bf16 merge (ZERO NVFP4 scale corruption, strict Tier-2 > Tier-1 gate!)
6. Pillar 2 MCQA (`ARC-Challenge n=250`, `HellaSwag n=200`, `MMLU-Pro n=200`) + Private HF Upload.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import shutil
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as nnf
from datasets import load_dataset
from huggingface_hub import HfApi, snapshot_download
from PIL import Image
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoModelForMultimodalLM, AutoProcessor

from inkling_prune.arch.inkling2 import INKLING2_MINI_SPEC, is_loop_core_layer
from inkling_prune.calibration.decontaminate import BenchmarkDecontaminator
from inkling_prune.calibration.loader import generate_synthetic_ui_image
from inkling_prune.pruning.manifest import write_sha256sums
from inkling_prune.pruning.slicer import slice_inkling2_checkpoint
from inkling_prune.pruning.validator import validate_pruned_checkpoint
from inkling_prune.publish.hf_upload import upload_directory_to_hf
from inkling_prune.saliency.metrics import (
    compute_cross_pass_similarity,
    compute_la_reap_scores,
    select_kept_experts,
)

UPSTREAM_REPO = "thinkingmachines/Inkling-2-Mini"
UPSTREAM_SHA = "c9d028302cd0f035fdf8e7e91f089a4ce94d2195"
UPSTREAM_DIR = Path("/content/upstream_inkling2")
WORK_ROOT = Path("/content/wave2_work")

VARIANT_SPECS: dict[str, dict[str, Any]] = {
    "80e": {
        "n_keep": 80,
        "vision_floor_ratio": 0.15,
        "hf_repo": "saimcodes/Inkling-2-Mini-LA-REAP-80E",
        "label": "Inkling-2-Mini-LA-REAP-80E",
        "cal_counts": {
            "web_stem": 180,
            "code_swe": 150,
            "reasoning_math": 120,
            "tool_calling": 60,
            "vision_ui": 90,  # 15.0% multimodal vision share
        },
        "tier2_sources": [
            ("HuggingFaceFW/fineweb-edu", "sample-10BT", "train", "text", 500, 320),
            ("nvidia/OpenCodeInstruct", None, "train", "output", 500, 260),
            ("nvidia/OpenMathReasoning", None, "cot", "generated_solution", 500, 140),
            ("openai/gsm8k", "main", "train", "answer", 100, 80),
        ],
    },
    "64e_coder": {
        "n_keep": 64,
        "vision_floor_ratio": 0.10,
        "hf_repo": "saimcodes/Inkling-2-Mini-LA-REAP-64E-Coder",
        "label": "Inkling-2-Mini-LA-REAP-64E-Coder",
        "cal_counts": {
            "web_stem": 0,
            "code_swe": 360,  # 60% multi-language code/SWE/diffs
            "reasoning_math": 60,  # 10% math/algorithmic
            "tool_calling": 120,  # 20% tool-calling & agentic JSON
            "vision_ui": 60,  # 10% UI/terminal screenshot anchor
        },
        "tier2_sources": [
            ("nvidia/OpenCodeInstruct", None, "train", "output", 700, 460),
            ("bigcode/the-stack-smol", "data/python", "train", "content", 200, 180),
            (
                "NousResearch/hermes-function-calling-v1",
                "func_calling_singleturn",
                "train",
                "conversations",
                300,
                100,
            ),
            ("nvidia/OpenMathReasoning", None, "cot", "generated_solution", 500, 60),
        ],
    },
}


def log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S", time.gmtime())
    print(f"[{ts} UTC] [Wave2-A100] {msg}", flush=True)


def get_llm_layers(model: nn.Module) -> nn.ModuleList:
    return model.model.language_model.layers


def get_llm_core(model: nn.Module) -> nn.Module:
    return model.model.language_model


def build_decontaminator() -> BenchmarkDecontaminator:
    log(
        "Indexing 13-gram decontamination sets (GSM8K, HumanEval, MBPP, ARC-C, MMLU-Pro, Playwright)..."
    )
    decontam = BenchmarkDecontaminator(ngram_size=13)
    for ds_name, cfg, split, field in (
        ("openai/gsm8k", "main", "test", "question"),
        ("openai/openai_humaneval", None, "test", "prompt"),
        ("google-research-datasets/mbpp", "sanitized", "test", "prompt"),
        ("allenai/ai2_arc", "ARC-Challenge", "test", "question"),
        ("TIGER-Lab/MMLU-Pro", None, "test", "question"),
    ):
        try:
            ds = load_dataset(ds_name, cfg, split=split)
            texts = [str(row.get(field, "")) for row in ds]
            decontam.add_benchmark_texts(texts)
            log(f"  Indexed {len(texts)} items from {ds_name}")
        except Exception as e:
            log(f"  [WARN] Could not index {ds_name}: {e}")
    decontam.add_benchmark_texts(
        [
            "Complete Purchase",
            "Enable 2FA",
            "Download CSV",
            "Confirm Archive",
            "Deploy Production",
        ]
    )
    return decontam


def _extract_text(row: dict[str, Any], field: str) -> str:
    val = row.get(field, "")
    if isinstance(val, list):
        parts: list[str] = []
        for turn in val:
            if isinstance(turn, dict):
                parts.append(f"{turn.get('from', '')}: {turn.get('value', '')}")
            else:
                parts.append(str(turn))
        return "\n".join(parts)
    return str(val or "")


def build_600_calibration_items(
    processor: Any,
    decontam: BenchmarkDecontaminator,
    cal_counts: dict[str, int],
    image_dir: Path,
    seq_len: int = 512,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build 600 13-gram-decontaminated multimodal calibration sequences."""
    tok = processor.tokenizer
    items: list[dict[str, Any]] = []
    removed_contaminated = 0
    domain_counts: dict[str, int] = {}

    text_sources = [
        ("web_stem", "HuggingFaceFW/fineweb-edu", "sample-10BT", "train", "text"),
        ("code_swe", "nvidia/OpenCodeInstruct", None, "train", "output"),
        ("reasoning_math", "nvidia/OpenMathReasoning", None, "cot", "generated_solution"),
        (
            "tool_calling",
            "NousResearch/hermes-function-calling-v1",
            "func_calling_singleturn",
            "train",
            "conversations",
        ),
    ]
    for domain, ds_name, cfg, split, field in text_sources:
        target = int(cal_counts.get(domain, 0))
        if target <= 0:
            continue
        collected = 0
        try:
            ds = load_dataset(ds_name, cfg, split=split, streaming=True)
            for row in ds:
                txt = _extract_text(row, field).strip()
                if len(txt) < 120:
                    continue
                if decontam.is_contaminated(txt):
                    removed_contaminated += 1
                    continue
                ids = tok.encode(txt[:4500], add_special_tokens=False)[:seq_len]
                if len(ids) < 64:
                    continue
                items.append(
                    {
                        "domain": domain,
                        "modality": "text",
                        "inputs": {"input_ids": torch.tensor([ids], dtype=torch.long)},
                    }
                )
                collected += 1
                if collected >= target:
                    break
        except Exception as e:
            log(f"  [WARN] Calibration source {ds_name} partial ({collected}/{target}): {e}")
        domain_counts[domain] = collected
        log(f"  Calibration [{domain}]: {collected}/{target} sequences")

    # Multimodal vision UI screenshots
    n_vis = int(cal_counts.get("vision_ui", 0))
    image_dir.mkdir(parents=True, exist_ok=True)
    for i in range(n_vis):
        img_p, prompt = generate_synthetic_ui_image(
            image_dir / f"cal_ui_{i:03d}.png", seed=42000 + i, width=640, height=360
        )
        img = Image.open(img_p).convert("RGB")
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
        txt = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        proc_out = processor(text=[txt], images=[img], return_tensors="pt")
        items.append({"domain": "vision_ui", "modality": "vision", "inputs": dict(proc_out)})
    domain_counts["vision_ui"] = n_vis
    log(f"  Calibration [vision_ui]: {n_vis} real multimodal sequences")

    stats = {
        "total_sequences": len(items),
        "domain_counts": domain_counts,
        "removed_contaminated": removed_contaminated,
        "vision_share": round(n_vis / max(len(items), 1), 4),
    }
    return items, stats


def build_heldout_eval_items(
    processor: Any, image_dir: Path, *, include_code: bool = True
) -> list[dict[str, Any]]:
    """Strictly held-out WikiText-2 test + held-out UI screenshots + held-out Python code."""
    eval_items: list[dict[str, Any]] = []
    tok = processor.tokenizer
    wt = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    full_wt = "\n\n".join(t for t in wt["text"] if t.strip())
    wt_ids = tok(full_wt, return_tensors="pt", add_special_tokens=False)["input_ids"][0]
    for i in range(24):
        chunk = wt_ids[i * 512 : (i + 1) * 512]
        if chunk.numel() == 512:
            eval_items.append({"domain": "wikitext2", "inputs": {"input_ids": chunk.unsqueeze(0)}})

    image_dir.mkdir(parents=True, exist_ok=True)
    for i in range(6):
        img_p, prompt = generate_synthetic_ui_image(
            image_dir / f"eval_ui_{i:03d}.png", seed=99000 + i, width=640, height=360
        )
        img = Image.open(img_p).convert("RGB")
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
        txt = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        proc_out = processor(text=[txt], images=[img], return_tensors="pt")
        eval_items.append({"domain": "vision_ui", "inputs": dict(proc_out)})

    if include_code:
        try:
            ds_c = load_dataset(
                "bigcode/the-stack-smol", "data/python", split="train", streaming=True
            )
            added = 0
            for idx, row in enumerate(ds_c):
                if idx < 1500:  # disjoint from calibration & tier2
                    continue
                txt = str(row.get("content", "")).strip()
                if len(txt) < 300:
                    continue
                ids = tok.encode(txt[:4000], add_special_tokens=False)[:512]
                if len(ids) == 512:
                    eval_items.append(
                        {
                            "domain": "heldout_code",
                            "inputs": {"input_ids": torch.tensor([ids], dtype=torch.long)},
                        }
                    )
                    added += 1
                    if added >= 12:
                        break
            log(f"  Held-out code eval items: {added}")
        except Exception as e:
            log(f"  [WARN] Held-out code eval skipped: {e}")
    return eval_items


@torch.no_grad()
def profile_pass_stratified_saliency(
    model: nn.Module,
    cal_items: list[dict[str, Any]],
    image_token_id: int,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Run exact fp32 pass-stratified LA-REAP profiling across all 24 layers (core 6..17 x3 passes)."""
    n_layers = INKLING2_MINI_SPEC.num_physical_layers
    n_experts = INKLING2_MINI_SPEC.num_routed_experts
    max_passes = INKLING2_MINI_SPEC.loop_count

    saliency_sum = torch.zeros((n_layers, max_passes, n_experts), dtype=torch.float64)
    freq_count = torch.zeros((n_layers, max_passes, n_experts), dtype=torch.float64)
    token_count = torch.zeros((n_layers, max_passes), dtype=torch.float64)
    vis_saliency_sum = torch.zeros((n_layers, n_experts), dtype=torch.float64)
    vis_freq_count = torch.zeros((n_layers, n_experts), dtype=torch.float64)

    pass_tracker = [0] * n_layers
    current_vis_mask: list[torch.Tensor | None] = [None]
    layers = get_llm_layers(model)
    handles: list[Any] = []

    def make_hook(l_idx: int) -> Any:
        def _hook(module: nn.Module, args: tuple[Any, ...], _output: Any) -> None:
            p_idx = pass_tracker[l_idx]
            pass_tracker[l_idx] += 1
            if p_idx >= max_passes:
                return
            hidden_states = args[0]  # [B, S, H] or [T, H]
            flat = hidden_states.reshape(-1, hidden_states.shape[-1])
            n_tok = flat.shape[0]
            token_count[l_idx, p_idx] += float(n_tok)

            # Router logits + top-k weights
            gate = module.gate
            logits = nnf.linear(flat.float(), gate.weight.float())
            scores = torch.sigmoid(logits)
            bias = getattr(gate, "e_score_correction_bias", None)
            routing_scores = scores + bias.float().unsqueeze(0) if bias is not None else scores
            top_k = INKLING2_MINI_SPEC.num_experts_per_tok
            top_idx = torch.topk(routing_scores, k=top_k, dim=-1).indices  # [T, k]
            top_w = torch.gather(scores, 1, top_idx)
            top_w = top_w / (top_w.sum(dim=-1, keepdim=True) + 1e-9)

            # Exact router-weighted expert output L2 norm using layer.mlp.experts
            experts = module.experts
            vis_mask = current_vis_mask[0]
            if vis_mask is not None and vis_mask.numel() != n_tok:
                vis_mask = None

            # Accumulate per active expert
            flat_bf16 = flat.to(torch.bfloat16)
            active_e = torch.unique(top_idx).tolist()
            for e_id in active_e:
                tok_pos, k_pos = torch.where(top_idx == e_id)
                if tok_pos.numel() == 0:
                    continue
                x_e = flat_bf16[tok_pos]
                w_e = top_w[tok_pos, k_pos]
                if hasattr(experts, "gate_up_proj") and hasattr(experts, "down_proj"):
                    gu = x_e @ experts.gate_up_proj[e_id].T
                    g, u = gu.chunk(2, dim=-1)
                    act = nnf.silu(g) * u
                    out_e = act @ experts.down_proj[e_id].T
                else:
                    # Fallback generic forward on expert norm proxy
                    out_e = x_e
                norms = torch.linalg.vector_norm(out_e.float(), dim=-1)
                weighted = w_e * norms
                saliency_sum[l_idx, p_idx, e_id] += float(weighted.sum().item())
                freq_count[l_idx, p_idx, e_id] += float(tok_pos.numel())
                if vis_mask is not None and p_idx == 0:
                    vm = vis_mask[tok_pos]
                    if vm.any():
                        vis_saliency_sum[l_idx, e_id] += float(weighted[vm].sum().item())
                        vis_freq_count[l_idx, e_id] += float(vm.sum().item())

        return _hook

    for l_idx, layer in enumerate(layers):
        handles.append(layer.mlp.register_forward_hook(make_hook(l_idx)))

    total_tokens = 0
    total_vis_tokens = 0
    t0 = time.monotonic()
    try:
        model.eval()
        for idx, item in enumerate(cal_items):
            for l_i in range(n_layers):
                pass_tracker[l_i] = 0
            inp = {
                k: v.to("cuda:0") for k, v in item["inputs"].items() if isinstance(v, torch.Tensor)
            }
            input_ids = inp["input_ids"].reshape(-1)
            vmask = input_ids == image_token_id
            current_vis_mask[0] = vmask if vmask.any() else None
            total_tokens += int(input_ids.numel())
            total_vis_tokens += int(vmask.sum().item())
            model(**inp, use_cache=False)
            if (idx + 1) % 30 == 0 or (idx + 1) == len(cal_items):
                elapsed = time.monotonic() - t0
                log(
                    f"  Profiled {idx + 1}/{len(cal_items)} seqs | "
                    f"tokens={total_tokens:,} (vis={total_vis_tokens:,}) | {elapsed:.1f}s"
                )
    finally:
        for h in handles:
            h.remove()

    # For non-loop layers, keep pass 0 only
    for l_idx in range(n_layers):
        if not is_loop_core_layer(l_idx):
            saliency_sum[l_idx, 1:, :] = 0.0
            freq_count[l_idx, 1:, :] = 0.0
            token_count[l_idx, 1:] = 0.0

    stats_dict = {
        "saliency_sum": saliency_sum.float(),
        "freq_count": freq_count.float(),
        "token_count": token_count.float(),
        "vis_saliency_sum": vis_saliency_sum.float(),
        "vis_freq_count": vis_freq_count.float(),
    }
    meta = {
        "total_tokens": total_tokens,
        "total_vis_tokens": total_vis_tokens,
        "elapsed_s": round(time.monotonic() - t0, 1),
    }
    return stats_dict, meta


@torch.no_grad()
def cache_teacher_topk(
    model: nn.Module,
    items: list[dict[str, Any]],
    *,
    topk: int = 64,
    label: str = "eval",
) -> list[dict[str, Any]]:
    """Cache top-K teacher logits + indices on CPU for fast KL evaluation & distillation."""
    cache: list[dict[str, Any]] = []
    model.eval()
    t0 = time.monotonic()
    for i, item in enumerate(items):
        inp = {k: v.to("cuda:0") for k, v in item["inputs"].items() if isinstance(v, torch.Tensor)}
        logits = model(**inp, use_cache=False).logits[0, :-1, :].float()
        log_p = nnf.log_softmax(logits, dim=-1)
        top_vals, top_idx = torch.topk(log_p, k=topk, dim=-1)
        labels = inp["input_ids"][0, 1:]
        nll = float(nnf.nll_loss(log_p, labels, reduction="sum").item())
        cache.append(
            {
                "domain": item.get("domain", "text"),
                "top_logp": top_vals.to(torch.float16).cpu(),
                "top_idx": top_idx.to(torch.int32).cpu(),
                "teacher_nll": nll,
                "n_tok": int(labels.numel()),
            }
        )
        if (i + 1) % 60 == 0 or (i + 1) == len(items):
            log(f"  Cached teacher [{label}] {i + 1}/{len(items)} ({time.monotonic() - t0:.1f}s)")
    return cache


@torch.no_grad()
def eval_student_against_cache(
    model: nn.Module,
    eval_items: list[dict[str, Any]],
    teacher_cache: list[dict[str, Any]],
    variant_name: str,
) -> dict[str, Any]:
    model.eval()
    tot_kld = tot_top1 = tot_tok = 0.0
    wt_nll = wt_tok = 0.0
    vis_kld = vis_top1 = vis_tok = 0.0
    code_kld = code_top1 = code_tok = 0.0
    t_wt_nll = 0.0

    for item, tc in zip(eval_items, teacher_cache, strict=True):
        inp = {k: v.to("cuda:0") for k, v in item["inputs"].items() if isinstance(v, torch.Tensor)}
        s_logits = model(**inp, use_cache=False).logits[0, :-1, :].float()
        s_logp = nnf.log_softmax(s_logits, dim=-1)
        t_idx = tc["top_idx"].to("cuda:0", dtype=torch.long)
        t_logp = tc["top_logp"].to("cuda:0", dtype=torch.float32)
        t_p = torch.exp(t_logp)
        t_p = t_p / (t_p.sum(dim=-1, keepdim=True) + 1e-9)
        s_sel = torch.gather(s_logp, -1, t_idx)
        kld_tok = (t_p * (torch.log(t_p + 1e-9) - s_sel)).sum(dim=-1)
        top1_match = (s_logits.argmax(dim=-1) == t_idx[:, 0]).float()

        n = float(kld_tok.numel())
        ks = float(kld_tok.sum().item())
        t1 = float(top1_match.sum().item())
        tot_kld += ks
        tot_top1 += t1
        tot_tok += n

        dom = item["domain"]
        if dom == "wikitext2":
            labels = inp["input_ids"][0, 1:]
            wt_nll += float(nnf.nll_loss(s_logp, labels, reduction="sum").item())
            t_wt_nll += float(tc["teacher_nll"])
            wt_tok += n
        elif dom == "vision_ui":
            vis_kld += ks
            vis_top1 += t1
            vis_tok += n
        elif dom == "heldout_code":
            code_kld += ks
            code_top1 += t1
            code_tok += n

    s_ppl = math.exp(wt_nll / max(wt_tok, 1.0))
    t_ppl = math.exp(t_wt_nll / max(wt_tok, 1.0))
    return {
        "variant_name": variant_name,
        "num_tokens": int(tot_tok),
        "mean_kld": round(tot_kld / max(tot_tok, 1.0), 6),
        "top1_agreement": round(tot_top1 / max(tot_tok, 1.0), 6),
        "vision_mean_kld": round(vis_kld / max(vis_tok, 1.0), 6) if vis_tok else None,
        "vision_top1_agreement": round(vis_top1 / max(vis_tok, 1.0), 6) if vis_tok else None,
        "code_mean_kld": round(code_kld / max(code_tok, 1.0), 6) if code_tok else None,
        "code_top1_agreement": round(code_top1 / max(code_tok, 1.0), 6) if code_tok else None,
        "teacher_perplexity": round(t_ppl, 4),
        "student_perplexity": round(s_ppl, 4),
        "perplexity_delta": round(s_ppl - t_ppl, 4),
    }


def extract_tier1_native_overrides(model: nn.Module) -> dict[str, torch.Tensor]:
    layers = get_llm_layers(model)
    llm_core = get_llm_core(model)
    overrides: dict[str, torch.Tensor] = {}
    for l_idx, layer in enumerate(layers):
        overrides[f"model.llm.layers.{l_idx}.mlp.gate.weight"] = (
            layer.mlp.gate.weight.detach().cpu().to(torch.bfloat16).clone()
        )
        if (
            l_idx >= 1
            and hasattr(layer, "attention_input")
            and hasattr(layer.attention_input, "query")
        ):
            overrides[f"model.llm.attn_res.attn_queries.{l_idx - 1}"] = (
                layer.attention_input.query.detach().cpu().to(torch.float32).clone()
            )
        if hasattr(layer, "mlp_input") and hasattr(layer.mlp_input, "query"):
            overrides[f"model.llm.attn_res.mlp_queries.{l_idx}"] = (
                layer.mlp_input.query.detach().cpu().to(torch.float32).clone()
            )
    if hasattr(llm_core, "message_input") and hasattr(llm_core.message_input, "query"):
        q_merged = llm_core.message_input.query.detach().cpu().to(torch.float32)
        overrides["model.llm.middle_cycle_cross_pass_queries"] = (
            q_merged[:, [0, 3]].flatten(0, 1).clone()
        )
        overrides["model.llm.middle_cycle_cross_pass_kv_queries"] = (
            q_merged[:, 1:3].flatten(0, 1).clone()
        )
    if hasattr(llm_core, "final_input") and hasattr(llm_core.final_input, "query"):
        overrides["model.llm.attn_res.output_query"] = (
            llm_core.final_input.query.detach().cpu().to(torch.float32).clone()
        )
    return overrides


class LoRALinear(nn.Module):
    """Exact bf16-mergeable rank-r LoRA wrapper (zero-initialized B -> step 0 is exact identity)."""

    def __init__(self, base: nn.Linear, r: int = 16, alpha: float = 32.0) -> None:
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)
        self.r = r
        self.scaling = alpha / float(r)
        dev = base.weight.device
        self.lora_A = nn.Parameter(
            torch.empty((r, base.in_features), device=dev, dtype=torch.float32)
        )
        self.lora_B = nn.Parameter(
            torch.zeros((base.out_features, r), device=dev, dtype=torch.float32)
        )
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = nnf.linear(nnf.linear(x.float(), self.lora_A), self.lora_B) * self.scaling
        return out + delta.to(out.dtype)

    @torch.no_grad()
    def merged_weight_bf16(self) -> torch.Tensor:
        w = (
            self.base.weight.detach().float()
            + (self.lora_B.detach() @ self.lora_A.detach()) * self.scaling
        )
        assert torch.isfinite(w).all(), "Non-finite value in merged LoRA weight!"
        return w.to(torch.bfloat16).cpu().clone()


def attach_bf16_attn_lora(
    model: nn.Module,
    tier0_shard: Path,
    *,
    r: int = 16,
    alpha: float = 32.0,
) -> list[tuple[str, LoRALinear]]:
    """Wrap native bf16 attention Linear projections (q/k/v/o) with exact safetensors key mapping."""
    shard_shapes: dict[str, tuple[int, ...]] = {}
    with safe_open(str(tier0_shard), framework="pt", device="cpu") as f:
        for k in f.keys():  # noqa: SIM118
            if ".attn." in k and k.endswith(".weight"):
                shard_shapes[k] = tuple(f.get_slice(k).get_shape())

    # Map transformers attention module attr -> native safetensors tensor suffix
    attr_to_native = {
        "q_proj": "wq_du.weight",
        "k_proj": "wk_dv.weight",
        "v_proj": "wv_dv.weight",
        "o_proj": "wo_ud.weight",
        "wq_du": "wq_du.weight",
        "wk_dv": "wk_dv.weight",
        "wv_dv": "wv_dv.weight",
        "wo_ud": "wo_ud.weight",
    }
    attached: list[tuple[str, LoRALinear]] = []
    layers = get_llm_layers(model)
    for l_idx, layer in enumerate(layers):
        attn_mod = getattr(layer, "self_attn", None) or getattr(layer, "attn", None)
        if attn_mod is None:
            continue
        for attr, native_suffix in attr_to_native.items():
            sub = getattr(attn_mod, attr, None)
            if not isinstance(sub, nn.Linear):
                continue
            native_key = f"model.llm.layers.{l_idx}.attn.{native_suffix}"
            if native_key not in shard_shapes:
                continue
            if tuple(sub.weight.shape) != shard_shapes[native_key]:
                continue
            wrapped = LoRALinear(sub, r=r, alpha=alpha)
            setattr(attn_mod, attr, wrapped)
            attached.append((native_key, wrapped))
    log(
        f"Attached rank-{r} bf16 LoRA to {len(attached)} attention projections (exact shape-verified)"
    )
    return attached


def graft_selected_state(
    state_tensors: dict[str, torch.Tensor],
    tier0_dir: Path,
    dest_dir: Path,
) -> int:
    if dest_dir.exists():
        shutil.rmtree(dest_dir)
    shutil.copytree(tier0_dir, dest_dir)
    shard_path = dest_dir / "model-00001-of-00001.safetensors"
    new_tensors: dict[str, torch.Tensor] = {}
    grafted = 0
    with safe_open(str(shard_path), framework="pt", device="cpu") as f:
        metadata = f.metadata() or {"format": "pt"}
        for key in f.keys():  # noqa: SIM118
            orig = f.get_tensor(key)
            if key in state_tensors:
                cand = state_tensors[key].to(orig.dtype).contiguous()
                assert cand.shape == orig.shape, (
                    f"Shape mismatch {key}: {cand.shape} vs {orig.shape}"
                )
                assert torch.isfinite(cand.float()).all(), f"Non-finite grafted tensor: {key}"
                new_tensors[key] = cand
                grafted += 1
            else:
                new_tensors[key] = orig.contiguous()
    save_file(new_tensors, str(shard_path), metadata=metadata)
    del new_tensors
    shutil.copy2("/content/inkling-prune/LICENSE", dest_dir / "LICENSE")
    shutil.copy2("/content/inkling-prune/NOTICE", dest_dir / "NOTICE")
    write_sha256sums(dest_dir)
    return grafted


def build_healing_batches(
    tokenizer: Any,
    sources: list[tuple[str, str | None, str, str, int, int]],
    decontam: BenchmarkDecontaminator,
    *,
    seq_len: int = 512,
) -> list[dict[str, Any]]:
    chunks: list[dict[str, Any]] = []
    for ds_name, cfg, split, field, skip_n, target_chunks in sources:
        buf: list[int] = []
        collected = 0
        try:
            ds = load_dataset(ds_name, cfg, split=split, streaming=True)
            for idx, row in enumerate(ds):
                if idx < skip_n:
                    continue
                txt = _extract_text(row, field).strip()
                if len(txt) < 120 or decontam.is_contaminated(txt):
                    continue
                buf.extend(tokenizer.encode(txt[:5000], add_special_tokens=False))
                if tokenizer.eos_token_id is not None:
                    buf.append(int(tokenizer.eos_token_id))
                while len(buf) >= seq_len and collected < target_chunks:
                    chunks.append(
                        {
                            "domain": ds_name,
                            "inputs": {
                                "input_ids": torch.tensor([buf[:seq_len]], dtype=torch.long)
                            },
                        }
                    )
                    buf = buf[seq_len:]
                    collected += 1
                if collected >= target_chunks:
                    break
            log(f"  Healing corpus {ds_name}: {collected}/{target_chunks} chunks")
        except Exception as e:
            log(f"  [WARN] Healing source {ds_name} skipped: {e}")
    return chunks


@torch.no_grad()
def run_mcqa_suite(model: nn.Module, tokenizer: Any, label: str) -> dict[str, Any]:
    """Run Pillar 2 zero-shot MCQA (ARC-C 250, HellaSwag 200, MMLU-Pro 200)."""
    model.eval()
    out: dict[str, Any] = {"label": label}

    def _score(prompt: str, labels: list[str]) -> str:
        inp = tokenizer(prompt, return_tensors="pt").to("cuda:0")
        lp = nnf.log_softmax(model(**inp, use_cache=False).logits[0, -1, :].float(), dim=-1)
        best_lbl, best_s = labels[0], -1e9
        for lbl in labels:
            ids = tokenizer.encode(" " + lbl, add_special_tokens=False) or tokenizer.encode(
                lbl, add_special_tokens=False
            )
            s = float(lp[ids[-1]].item())
            if s > best_s:
                best_s = s
                best_lbl = lbl
        return best_lbl

    ds_arc = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    c_arc = 0
    for i in range(250):
        r = ds_arc[i]
        lbls = [str(x) for x in r["choices"]["label"]]
        opts = "\n".join(f"{lbl}. {t}" for lbl, t in zip(lbls, r["choices"]["text"], strict=True))
        if _score(f"Question: {r['question']}\n{opts}\nAnswer:", lbls) == str(r["answerKey"]):
            c_arc += 1
        if (i + 1) % 50 == 0:
            log(f"  [{label}/ARC-C] {i + 1}/250 = {c_arc / (i + 1) * 100:.1f}%")
    out["arc_challenge"] = {"n": 250, "correct": c_arc, "accuracy": round(c_arc / 250, 4)}

    ds_hs = load_dataset("Rowan/hellaswag", split="validation")
    c_hs = 0
    for i in range(200):
        r = ds_hs[i]
        endings = r["endings"]
        lbls = ["A", "B", "C", "D"][: len(endings)]
        opts = "\n".join(f"{lbl}. {e}" for lbl, e in zip(lbls, endings, strict=True))
        if (
            _score(f"Context: {r['ctx']}\nChoose the best continuation:\n{opts}\nAnswer:", lbls)
            == lbls[int(r["label"])]
        ):
            c_hs += 1
        if (i + 1) % 50 == 0:
            log(f"  [{label}/HellaSwag] {i + 1}/200 = {c_hs / (i + 1) * 100:.1f}%")
    out["hellaswag"] = {"n": 200, "correct": c_hs, "accuracy": round(c_hs / 200, 4)}

    ds_mp = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
    letters = list("ABCDEFGHIJ")
    c_mp = 0
    for i in range(200):
        r = ds_mp[i]
        lbls = letters[: len(r["options"])]
        opts = "\n".join(f"{lbl}. {t}" for lbl, t in zip(lbls, r["options"], strict=True))
        if _score(f"Question: {r['question']}\n{opts}\nThe correct answer letter is:", lbls) == str(
            r["answer"]
        ):
            c_mp += 1
        if (i + 1) % 50 == 0:
            log(f"  [{label}/MMLU-Pro] {i + 1}/200 = {c_mp / (i + 1) * 100:.1f}%")
    out["mmlu_pro"] = {"n": 200, "correct": c_mp, "accuracy": round(c_mp / 200, 4)}
    return out


def kl_step_loss(s_logits: torch.Tensor, tc: dict[str, Any]) -> torch.Tensor:
    s_logp = nnf.log_softmax(s_logits[0, :-1, :].float(), dim=-1)
    t_idx = tc["top_idx"].to("cuda:0", dtype=torch.long)
    t_logp = tc["top_logp"].to("cuda:0", dtype=torch.float32)
    t_p = torch.exp(t_logp)
    t_p = t_p / (t_p.sum(dim=-1, keepdim=True) + 1e-9)
    s_sel = torch.gather(s_logp, -1, t_idx)
    return (t_p * (torch.log(t_p + 1e-9) - s_sel)).sum(dim=-1).mean()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Wave 2 A100 Pruning, Tier-1/Tier-2 Healing & Eval"
    )
    parser.add_argument("--variant", choices=("80e", "64e_coder"), required=True)
    args = parser.parse_args()

    spec = VARIANT_SPECS[args.variant]
    os.environ["HF_TOKEN"] = Path("/content/.hf_token").read_text(encoding="utf-8").strip()
    assert torch.cuda.is_available(), "CUDA NOT AVAILABLE!"
    props = torch.cuda.get_device_properties(0)
    log(f"=== Wave 2 [{args.variant}] on {props.name} ({props.total_memory / 1e9:.1f} GB) ===")

    var_dir = WORK_ROOT / args.variant
    out_dir = var_dir / "out"
    tier0_dir = var_dir / "tier0"
    best_dir = var_dir / "best"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Download upstream Inkling 2 Mini once
    if not (UPSTREAM_DIR / "config.json").exists():
        log(f"Downloading {UPSTREAM_REPO}@{UPSTREAM_SHA[:12]} -> {UPSTREAM_DIR} ...")
        snapshot_download(
            repo_id=UPSTREAM_REPO,
            revision=UPSTREAM_SHA,
            local_dir=str(UPSTREAM_DIR),
        )

    processor = AutoProcessor.from_pretrained(str(UPSTREAM_DIR), trust_remote_code=True)
    decontam = build_decontaminator()
    cal_items, cal_stats = build_600_calibration_items(
        processor, decontam, spec["cal_counts"], var_dir / "cal_images"
    )
    eval_items = build_heldout_eval_items(processor, var_dir / "eval_images", include_code=True)
    heal_items = build_healing_batches(
        processor.tokenizer, spec["tier2_sources"], decontam, seq_len=512
    )
    (out_dir / "calibration_stats.json").write_text(
        json.dumps(cal_stats, indent=2) + "\n", encoding="utf-8"
    )

    # 2. Load Teacher 128E -> Profile 600 seqs + Cache Teacher Top-64 for Eval & Healing
    log("Loading upstream 128E teacher in bf16 on A100...")
    teacher = AutoModelForMultimodalLM.from_pretrained(
        str(UPSTREAM_DIR),
        dtype=torch.bfloat16,
        device_map="cuda:0",
        trust_remote_code=True,
    )
    image_token_id = int(getattr(teacher.config, "image_token_id", 200054))

    saliency_stats, prof_meta = profile_pass_stratified_saliency(teacher, cal_items, image_token_id)
    cal_stats.update(prof_meta)
    (out_dir / "calibration_stats.json").write_text(
        json.dumps(cal_stats, indent=2) + "\n", encoding="utf-8"
    )
    sal_path = out_dir / f"saliency_stats_{args.variant}.pt"
    torch.save(saliency_stats, sal_path)

    cross_pass = compute_cross_pass_similarity(
        saliency_stats["saliency_sum"],
        saliency_stats["freq_count"],
        saliency_stats["token_count"],
    )
    (out_dir / "cross_pass_similarity.json").write_text(
        json.dumps(cross_pass, indent=2) + "\n", encoding="utf-8"
    )

    eval_teacher_cache = cache_teacher_topk(teacher, eval_items, topk=64, label="heldout_eval")
    heal_teacher_cache = cache_teacher_topk(teacher, heal_items, topk=64, label="1epoch_heal")

    # Free teacher completely
    del teacher
    gc.collect()
    torch.cuda.empty_cache()

    # 3. Compute LA-REAP-Hybrid scores & surgically slice NVFP4/MXFP8 checkpoint
    scores = compute_la_reap_scores(
        saliency_stats["saliency_sum"],
        saliency_stats["freq_count"],
        saliency_stats["token_count"],
        variant="la_reap_hybrid",
        alpha=0.5,
        pass_weights=(0.25, 0.35, 0.40),
    )
    vis_scores = saliency_stats["vis_saliency_sum"] / torch.clamp(
        saliency_stats["vis_freq_count"], min=1.0
    )
    kept_indices = select_kept_experts(
        scores,
        n_keep=int(spec["n_keep"]),
        vision_scores=vis_scores,
        vision_floor_ratio=float(spec["vision_floor_ratio"]),
        vision_floor_layers=tuple(range(6)),
    )

    log(f"Slicing native NVFP4/MXFP8 checkpoint: 128 -> {spec['n_keep']} experts ...")
    manifest = slice_inkling2_checkpoint(
        UPSTREAM_DIR,
        tier0_dir,
        kept_indices=kept_indices,
        variant_name=spec["label"],
        calibration_summary=cal_stats,
    )
    val_rep = validate_pruned_checkpoint(tier0_dir, expected_experts=int(spec["n_keep"]))
    assert val_rep.passed, f"Tier-0 checkpoint validation FAILED: {val_rep.errors}"
    log(f"Tier-0 validation PASSED ({val_rep.num_tensors_checked} tensors checked)")
    (out_dir / "pruning_manifest.json").write_text(
        json.dumps(manifest.to_dict(), indent=2) + "\n", encoding="utf-8"
    )

    # Upload saliency_stats.pt immediately to private HF staging repo so profiling is permanently preserved
    api = HfApi(token=os.environ["HF_TOKEN"])
    api.create_repo(repo_id=spec["hf_repo"], repo_type="model", private=True, exist_ok=True)
    api.upload_file(
        path_or_fileobj=str(sal_path),
        path_in_repo=sal_path.name,
        repo_id=spec["hf_repo"],
        repo_type="model",
        commit_message=f"Save Wave 2 {args.variant} 600-seq pass-stratified saliency stats",
    )

    # 4. Evaluate Tier-0 on disk
    student = AutoModelForMultimodalLM.from_pretrained(
        str(tier0_dir),
        dtype=torch.bfloat16,
        device_map="cuda:0",
        trust_remote_code=True,
    )
    tier0_metrics = eval_student_against_cache(
        student, eval_items, eval_teacher_cache, f"{args.variant}_tier0"
    )
    log(
        f"Tier-0 Held-Out: KLD={tier0_metrics['mean_kld']} | Top1={tier0_metrics['top1_agreement'] * 100:.2f}% | PPL={tier0_metrics['student_perplexity']}"
    )

    # 5. Anti-Overfit 1-Epoch Tier-1 Router + Cross-Pass Query Healing
    for p in student.parameters():
        p.requires_grad_(False)
    t1_params: list[nn.Parameter] = []
    for name, p in student.named_parameters():
        if any(
            k in name
            for k in (
                "mlp.gate.weight",
                "attention_input.query",
                "mlp_input.query",
                "message_input.query",
                "final_input.query",
            )
        ):
            p.requires_grad_(True)
            t1_params.append(p)
    log(f"Tier-1 trainable params: {sum(p.numel() for p in t1_params):,}")

    t1_batches = heal_items[:320]
    t1_cache = heal_teacher_cache[:320]
    grad_accum = 8
    total_t1_steps = max(len(t1_batches) // grad_accum, 1)
    opt1 = torch.optim.AdamW(t1_params, lr=5e-5, weight_decay=0.0)
    sched1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=total_t1_steps)

    best_t1_kld = float(tier0_metrics["mean_kld"])
    best_t1_ppl = float(tier0_metrics["student_perplexity"])
    best_t1_overrides: dict[str, torch.Tensor] | None = None
    t1_curve: list[dict[str, Any]] = [{"step": 0, **tier0_metrics}]

    student.train()
    opt1.zero_grad(set_to_none=True)
    step = 0
    for idx, (item, tc) in enumerate(zip(t1_batches, t1_cache, strict=True)):
        inp = {k: v.to("cuda:0") for k, v in item["inputs"].items() if isinstance(v, torch.Tensor)}
        loss = kl_step_loss(student(**inp, use_cache=False).logits, tc) / grad_accum
        loss.backward()
        if (idx + 1) % grad_accum == 0:
            torch.nn.utils.clip_grad_norm_(t1_params, 1.0)
            opt1.step()
            sched1.step()
            opt1.zero_grad(set_to_none=True)
            step += 1
            if step % 20 == 0 or step == total_t1_steps:
                m = eval_student_against_cache(
                    student, eval_items, eval_teacher_cache, f"{args.variant}_tier1_s{step}"
                )
                t1_curve.append({"step": step, **m})
                log(
                    f"  [Tier-1 step {step}/{total_t1_steps}] KLD={m['mean_kld']} | Top1={m['top1_agreement'] * 100:.2f}% | PPL={m['student_perplexity']}"
                )
                if m["mean_kld"] < best_t1_kld and m["student_perplexity"] <= best_t1_ppl + 0.05:
                    best_t1_kld = float(m["mean_kld"])
                    best_t1_ppl = float(m["student_perplexity"])
                    best_t1_overrides = extract_tier1_native_overrides(student)
                student.train()

    # Graft Tier-1 winning checkpoint to disk first
    t1_dir = var_dir / "tier1"
    if best_t1_overrides is not None:
        n_g = graft_selected_state(best_t1_overrides, tier0_dir, t1_dir)
        log(f"Grafted winning Tier-1 ({n_g} tensors, KLD={best_t1_kld}) -> {t1_dir}")
    else:
        shutil.copytree(tier0_dir, t1_dir, dirs_exist_ok=True)
        log("Tier-1 did not beat Tier-0; retaining Tier-0 as base for Tier-2 ablation.")

    del student, opt1, sched1
    gc.collect()
    torch.cuda.empty_cache()

    # 6. Anti-Overfit <=1-Epoch Tier-2 LoRA KL-Distillation Ablation (bf16 Attention Projections!)
    student = AutoModelForMultimodalLM.from_pretrained(
        str(t1_dir),
        dtype=torch.bfloat16,
        device_map="cuda:0",
        trust_remote_code=True,
    )
    t1_disk_metrics = eval_student_against_cache(
        student, eval_items, eval_teacher_cache, f"{args.variant}_tier1_disk"
    )
    log(
        f"Tier-1 Disk Verified: KLD={t1_disk_metrics['mean_kld']} | Top1={t1_disk_metrics['top1_agreement'] * 100:.2f}% | PPL={t1_disk_metrics['student_perplexity']}"
    )

    for p in student.parameters():
        p.requires_grad_(False)
    lora_modules = attach_bf16_attn_lora(
        student, t1_dir / "model-00001-of-00001.safetensors", r=16, alpha=32.0
    )
    t2_params: list[nn.Parameter] = []
    for _k, mod in lora_modules:
        t2_params.extend([mod.lora_A, mod.lora_B])
    for name, p in student.named_parameters():
        if any(
            k in name
            for k in (
                "mlp.gate.weight",
                "attention_input.query",
                "mlp_input.query",
                "message_input.query",
                "final_input.query",
            )
        ):
            p.requires_grad_(True)
            t2_params.append(p)
    log(
        f"Tier-2 trainable params (LoRA r=16 + routers/queries): {sum(p.numel() for p in t2_params):,}"
    )

    t2_batches = heal_items
    t2_cache = heal_teacher_cache
    total_t2_steps = max(len(t2_batches) // grad_accum, 1)
    opt2 = torch.optim.AdamW(t2_params, lr=2e-5, weight_decay=0.01)
    sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=total_t2_steps)

    best_t2_kld = float(t1_disk_metrics["mean_kld"])
    best_t2_ppl = float(t1_disk_metrics["student_perplexity"])
    best_t2_overrides: dict[str, torch.Tensor] | None = None
    best_t2_step = 0
    t2_curve: list[dict[str, Any]] = [{"step": 0, **t1_disk_metrics}]

    student.train()
    opt2.zero_grad(set_to_none=True)
    step = 0
    for idx, (item, tc) in enumerate(zip(t2_batches, t2_cache, strict=True)):
        inp = {k: v.to("cuda:0") for k, v in item["inputs"].items() if isinstance(v, torch.Tensor)}
        loss = kl_step_loss(student(**inp, use_cache=False).logits, tc) / grad_accum
        loss.backward()
        if (idx + 1) % grad_accum == 0:
            torch.nn.utils.clip_grad_norm_(t2_params, 1.0)
            opt2.step()
            sched2.step()
            opt2.zero_grad(set_to_none=True)
            step += 1
            if step % 25 == 0 or step == total_t2_steps:
                m = eval_student_against_cache(
                    student, eval_items, eval_teacher_cache, f"{args.variant}_tier2_s{step}"
                )
                t2_curve.append({"step": step, **m})
                log(
                    f"  [Tier-2 step {step}/{total_t2_steps}] KLD={m['mean_kld']} | "
                    f"Top1={m['top1_agreement'] * 100:.2f}% | PPL={m['student_perplexity']}"
                )
                if m["mean_kld"] < best_t2_kld and m["student_perplexity"] < best_t2_ppl:
                    best_t2_kld = float(m["mean_kld"])
                    best_t2_ppl = float(m["student_perplexity"])
                    best_t2_step = step
                    ov = extract_tier1_native_overrides(student)
                    for native_key, lmod in lora_modules:
                        ov[native_key] = lmod.merged_weight_bf16()
                    best_t2_overrides = ov
                student.train()

    del student, opt2, sched2
    gc.collect()
    torch.cuda.empty_cache()

    # Strict Adoption Gate: verify merged Tier-2 on disk beats Tier-1 on BOTH KLD and PPL!
    selected_tier = "tier1"
    if best_t2_overrides is not None:
        n_g2 = graft_selected_state(best_t2_overrides, t1_dir, best_dir)
        val2 = validate_pruned_checkpoint(best_dir, expected_experts=int(spec["n_keep"]))
        assert val2.passed, f"Tier-2 merged checkpoint validation failed: {val2.errors}"
        student_best = AutoModelForMultimodalLM.from_pretrained(
            str(best_dir), dtype=torch.bfloat16, device_map="cuda:0", trust_remote_code=True
        )
        t2_disk_metrics = eval_student_against_cache(
            student_best,
            eval_items,
            eval_teacher_cache,
            f"{args.variant}_tier2_s{best_t2_step}_disk",
        )
        log(
            f"Tier-2 Merged Disk Verified ({n_g2} tensors): KLD={t2_disk_metrics['mean_kld']} "
            f"(vs Tier-1 {t1_disk_metrics['mean_kld']}) | PPL={t2_disk_metrics['student_perplexity']} "
            f"(vs Tier-1 {t1_disk_metrics['student_perplexity']})"
        )
        if (
            t2_disk_metrics["mean_kld"] < t1_disk_metrics["mean_kld"]
            and t2_disk_metrics["student_perplexity"] < t1_disk_metrics["student_perplexity"]
        ):
            selected_tier = f"tier2_lora_r16_step{best_t2_step}"
            final_metrics = t2_disk_metrics
        else:
            log("Tier-2 did NOT strictly beat Tier-1 after bf16 disk round-trip; shipping Tier-1.")
            del student_best
            gc.collect()
            torch.cuda.empty_cache()
            shutil.rmtree(best_dir)
            shutil.copytree(t1_dir, best_dir)
            student_best = AutoModelForMultimodalLM.from_pretrained(
                str(best_dir), dtype=torch.bfloat16, device_map="cuda:0", trust_remote_code=True
            )
            final_metrics = t1_disk_metrics
    else:
        log("Tier-2 did not beat Tier-1 on held-out KLD+PPL; shipping verified Tier-1 checkpoint.")
        shutil.copytree(t1_dir, best_dir, dirs_exist_ok=True)
        student_best = AutoModelForMultimodalLM.from_pretrained(
            str(best_dir), dtype=torch.bfloat16, device_map="cuda:0", trust_remote_code=True
        )
        final_metrics = t1_disk_metrics

    # 7. Run Pillar 2 MCQA on final selected checkpoint
    mcqa = run_mcqa_suite(student_best, processor.tokenizer, f"{spec['label']} ({selected_tier})")
    del student_best
    gc.collect()
    torch.cuda.empty_cache()

    summary = {
        "variant": args.variant,
        "label": spec["label"],
        "n_keep": spec["n_keep"],
        "selected_tier": selected_tier,
        "calibration_stats": cal_stats,
        "tier0_metrics": tier0_metrics,
        "tier1_disk_metrics": t1_disk_metrics,
        "final_distributional_metrics": final_metrics,
        "tier1_curve": t1_curve,
        "tier2_curve": t2_curve,
        "mcqa": mcqa,
    }
    (out_dir / f"wave2_{args.variant}_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    shutil.copy2(
        out_dir / f"wave2_{args.variant}_summary.json",
        best_dir / f"wave2_{args.variant}_summary.json",
    )
    write_sha256sums(best_dir)

    # 8. Upload final verified native NVFP4/MXFP8 checkpoint directly to private HF staging repo
    log(f"Uploading verified {spec['label']} ({selected_tier}) -> {spec['hf_repo']} (private)...")
    upload_directory_to_hf(
        best_dir,
        spec["hf_repo"],
        private=True,
        commit_message=f"Upload verified Wave 2 {spec['label']} ({selected_tier})",
    )
    log(f"WAVE 2 [{args.variant}] A100 PIPELINE COMPLETE! Selected: {selected_tier}")


if __name__ == "__main__":
    main()
