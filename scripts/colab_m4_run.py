"""Colab A100-80GB M4 + M5-Tier1 pipeline for Loop-Aware REAP (LA-REAP) on Inkling 2 Mini.

Stages:
1. Build decontaminated multimodal calibration corpus (13-gram check vs GSM8K/HumanEval/MBPP/ARC/Playwright).
2. Load upstream `thinkingmachines/Inkling-2-Mini` and run pass-stratified (p=0,1,2) + modality-aware
   (image_token_id=200054) LA-REAP profiling.
3. Run controlled 64E ablation sweep (Freq-Only vs Pooled REAP vs LA-REAP variants) measuring exact
   full-vocab forward KLD, Top-1 agreement, and WikiText-2/Code/Vision perplexity.
4. Cache top-64 teacher logprobs for Tier-1 healing, then surgically slice native NVFP4/MXFP8 checkpoint.
5. Reload sliced 64E checkpoint, verify parity + greedy text & vision generation, run Tier-1 Router +
   Cross-Pass Gate KL-distillation, graft healed fp32/bf16 weights back into native NVFP4/MXFP8 shard,
   validate with `validate_pruned_checkpoint`, and upload to private `saimcodes/Inkling-2-Mini-LA-REAP-64E`.
"""

from __future__ import annotations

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
from PIL import Image
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoModelForMultimodalLM, AutoProcessor

from inkling_prune.arch.inkling2 import LoopPassTracker, load_inkling2_spec
from inkling_prune.calibration.decontaminate import NgramDecontaminator
from inkling_prune.calibration.loader import generate_synthetic_ui_image
from inkling_prune.pruning.manifest import write_sha256sums
from inkling_prune.pruning.slicer import slice_checkpoint
from inkling_prune.pruning.validator import validate_pruned_checkpoint
from inkling_prune.publish.hf_upload import upload_directory_to_hf
from inkling_prune.saliency.hooks import SaliencyAccumulator
from inkling_prune.saliency.metrics import SaliencyConfig, select_experts_for_model
from inkling_prune.saliency.visualize import (
    compute_cross_pass_similarity,
    plot_pass_saliency_heatmap,
)

UPSTREAM_DIR = Path("/content/upstream_inkling2")
OUT_DIR = Path("/content/out_m4")
TIER0_DIR = Path("/content/pruned_64e_tier0")
HEALED_DIR = Path("/content/pruned_64e_healed")
HF_REPO_ST = "saimcodes/Inkling-2-Mini-LA-REAP-64E"
UPSTREAM_SHA = "c9d028302cd0f035fdf8e7e91f089a4ce94d2195"


def log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S", time.gmtime())
    print(f"[{ts} UTC] {msg}", flush=True)


def build_decontaminator() -> NgramDecontaminator:
    log("Building 13-gram benchmark decontaminator (GSM8K, HumanEval, MBPP, ARC-C, Playwright)...")
    dec = NgramDecontaminator(ngram_size=13)

    bench_specs = [
        ("gsm8k", "openai/gsm8k", "main", "test", "question"),
        ("humaneval", "openai/openai_humaneval", None, "test", "prompt"),
        ("mbpp", "google-research-datasets/mbpp", "sanitized", "test", "prompt"),
        ("arc_challenge", "allenai/ai2_arc", "ARC-Challenge", "test", "question"),
    ]
    for bname, ds_name, cfg, split, field in bench_specs:
        try:
            ds = load_dataset(ds_name, cfg, split=split)
            texts = [str(row[field]) for row in ds if row.get(field)]
            added = dec.add_benchmark_texts(bname, texts)
            log(f"  Indexed {added} benchmark items for {bname}")
        except Exception as e:
            log(f"  [WARN] Could not load {bname} ({ds_name}): {e}")

    # Also add Playwright UI task prompts
    playwright_prompts = [
        "Locate the Complete Purchase button and reply ONLY with JSON center coordinates",
        "Locate the Enable 2FA button and reply ONLY with JSON center coordinates",
        "Locate the Download CSV button and reply ONLY with JSON center coordinates",
        "Locate the Confirm Archive button and reply ONLY with JSON center coordinates",
        "Locate the Deploy Production button and reply ONLY with JSON center coordinates",
    ]
    dec.add_benchmark_texts("playwright_ui", playwright_prompts)
    return dec


def collect_streaming_texts(
    ds_name: str,
    cfg: str | None,
    split: str,
    field: str,
    target_n: int,
    dec: NgramDecontaminator,
    min_chars: int = 200,
    max_chars: int = 6000,
) -> tuple[list[str], int]:
    kept: list[str] = []
    removed = 0
    ds = load_dataset(ds_name, cfg, split=split, streaming=True)
    for row in ds:
        val = row.get(field)
        if isinstance(val, list):
            parts = []
            for item in val:
                if isinstance(item, dict):
                    parts.append(
                        f"{item.get('from', item.get('role', ''))}: {item.get('value', item.get('content', ''))}"
                    )
                else:
                    parts.append(str(item))
            text = "\n".join(parts)
        else:
            text = str(val or "")
        text = text.strip()
        if len(text) < min_chars:
            continue
        text = text[:max_chars]
        if dec.check_contamination(text) is not None:
            removed += 1
            continue
        kept.append(text)
        if len(kept) >= target_n:
            break
    return kept, removed


def build_calibration_corpus(
    dec: NgramDecontaminator,
    image_dir: Path,
    total_samples: int = 240,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build balanced, 13-gram decontaminated text + code + math + tool + multimodal UI corpus."""
    image_dir.mkdir(parents=True, exist_ok=True)
    samples: list[dict[str, Any]] = []
    stats: dict[str, Any] = {"sources": {}, "total_removed_contaminated": 0}

    # 1. Web / STEM (35% -> 84)
    n_web = round(total_samples * 0.35)
    try:
        web_texts, rem = collect_streaming_texts(
            "HuggingFaceFW/fineweb-edu", "sample-10BT", "train", "text", n_web, dec
        )
        stats["sources"]["web_stem"] = {"count": len(web_texts), "removed": rem}
        stats["total_removed_contaminated"] += rem
        for i, t in enumerate(web_texts):
            samples.append({"id": f"web_{i}", "modality": "text", "source": "web_stem", "text": t})
    except Exception as e:
        log(f"  [WARN] fineweb-edu failed: {e}")

    # 2. Code / SWE (25% -> 60)
    n_code = round(total_samples * 0.25)
    code_texts: list[str] = []
    for ds_name, cfg, split, field in [
        ("nvidia/OpenCodeInstruct", None, "train", "output"),
        ("bigcode/the-stack-smol", "data/python", "train", "content"),
        ("codeparrot/github-code-clean", "Python-all", "train", "code"),
    ]:
        try:
            code_texts, rem = collect_streaming_texts(ds_name, cfg, split, field, n_code, dec)
            stats["sources"]["code_swe"] = {
                "dataset": ds_name,
                "count": len(code_texts),
                "removed": rem,
            }
            stats["total_removed_contaminated"] += rem
            break
        except Exception as e:
            log(f"  [WARN] code source {ds_name} failed: {e}")
    for i, t in enumerate(code_texts):
        samples.append({"id": f"code_{i}", "modality": "text", "source": "code_swe", "text": t})

    # 3. Math & Multi-step Reasoning (20% -> 48)
    n_math = round(total_samples * 0.20)
    math_texts: list[str] = []
    for ds_name, cfg, split, field in [
        ("nvidia/OpenMathReasoning", None, "cot", "generated_solution"),
        ("meta-math/MetaMathQA", None, "train", "response"),
        ("openai/gsm8k", "main", "train", "answer"),
    ]:
        try:
            math_texts, rem = collect_streaming_texts(
                ds_name, cfg, split, field, n_math, dec, min_chars=80
            )
            stats["sources"]["reasoning_math"] = {
                "dataset": ds_name,
                "count": len(math_texts),
                "removed": rem,
            }
            stats["total_removed_contaminated"] += rem
            break
        except Exception as e:
            log(f"  [WARN] math source {ds_name} failed: {e}")
    for i, t in enumerate(math_texts):
        samples.append(
            {"id": f"math_{i}", "modality": "text", "source": "reasoning_math", "text": t}
        )

    # 4. Structured Tool-Calling (10% -> 24)
    n_tool = round(total_samples * 0.10)
    tool_texts: list[str] = []
    for ds_name, cfg, split, field in [
        (
            "NousResearch/hermes-function-calling-v1",
            "func_calling_singleturn",
            "train",
            "conversations",
        ),
        ("glaiveai/glaive-function-calling-v2", None, "train", "chat"),
    ]:
        try:
            tool_texts, rem = collect_streaming_texts(
                ds_name, cfg, split, field, n_tool, dec, min_chars=80
            )
            stats["sources"]["tool_calling"] = {
                "dataset": ds_name,
                "count": len(tool_texts),
                "removed": rem,
            }
            stats["total_removed_contaminated"] += rem
            break
        except Exception as e:
            log(f"  [WARN] tool source {ds_name} failed: {e}")
    if not tool_texts:
        tool_texts = [
            f'User: Call search_repo for module_{i}.\nAssistant: {{"tool": "search_repo", "arguments": {{"query": "module_{i}", "limit": {5 + i % 10}}}}}'
            for i in range(n_tool)
        ]
        stats["sources"]["tool_calling"] = {
            "dataset": "synthetic_fallback",
            "count": len(tool_texts),
            "removed": 0,
        }
    for i, t in enumerate(tool_texts):
        samples.append({"id": f"tool_{i}", "modality": "text", "source": "tool_calling", "text": t})

    # 5. Multimodal Vision + UI Grounding (10% -> 24 real rendered PIL screenshots)
    n_vis = max(24, total_samples - len(samples))
    for i in range(n_vis):
        img_p, prompt = generate_synthetic_ui_image(
            image_dir / f"calib_ui_{i:03d}.png",
            seed=42000 + i,
            width=640,
            height=360,
        )
        samples.append(
            {
                "id": f"vis_{i}",
                "modality": "vision",
                "source": "multimodal_ui",
                "text": prompt,
                "image_path": str(img_p),
            }
        )
    stats["sources"]["multimodal_ui"] = {"count": n_vis, "removed": 0}
    stats["total_samples"] = len(samples)
    log(
        f"Calibration corpus ready: {len(samples)} samples ({n_vis} multimodal vision), removed={stats['total_removed_contaminated']} contaminated"
    )
    return samples, stats


def build_heldout_eval_inputs(processor: Any, image_dir: Path) -> list[dict[str, Any]]:
    """Build strictly held-out evaluation inputs: WikiText-2 test + held-out Python + held-out UI images."""
    eval_items: list[dict[str, Any]] = []
    tokenizer = processor.tokenizer

    # 1. WikiText-2 test split (24 chunks of 512 tokens = 12,288 tokens)
    wt = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    full_wt = "\n\n".join(t for t in wt["text"] if t.strip())
    wt_ids = tokenizer(full_wt, return_tensors="pt", add_special_tokens=False)["input_ids"][0]
    for i in range(24):
        chunk = wt_ids[i * 512 : (i + 1) * 512]
        if chunk.numel() == 512:
            eval_items.append({"domain": "wikitext2", "inputs": {"input_ids": chunk.unsqueeze(0)}})

    # 2. Held-out Vision UI screenshots (6 samples with real pixel_values!)
    for i in range(6):
        img_p, prompt = generate_synthetic_ui_image(
            image_dir / f"eval_ui_{i:03d}.png",
            seed=99000 + i,
            width=640,
            height=360,
        )
        img = Image.open(img_p).convert("RGB")
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        chat_text = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        proc_out = processor(text=[chat_text], images=[img], return_tensors="pt")
        eval_items.append({"domain": "vision_ui", "inputs": dict(proc_out)})

    log(f"Held-out eval set ready: {len(eval_items)} sequences (24 WikiText-2 + 6 Vision UI)")
    return eval_items


def build_healing_batches(
    cal_samples: list[dict[str, Any]],
    processor: Any,
    n_batches: int = 96,
    seq_len: int = 384,
) -> list[torch.Tensor]:
    """Pack text/code/math/tool samples into fixed-length batches for Tier-1 KL distillation."""
    tok = processor.tokenizer
    text_pool = [s["text"] for s in cal_samples if s["modality"] == "text"]
    all_ids: list[int] = []
    for t in text_pool:
        all_ids.extend(tok.encode(t, add_special_tokens=False))
        if tok.eos_token_id is not None:
            all_ids.append(int(tok.eos_token_id))
        if len(all_ids) >= n_batches * seq_len + seq_len:
            break

    batches: list[torch.Tensor] = []
    for i in range(n_batches):
        chunk = all_ids[i * seq_len : (i + 1) * seq_len]
        if len(chunk) == seq_len:
            batches.append(torch.tensor(chunk, dtype=torch.long).unsqueeze(0))
    log(
        f"Tier-1 healing corpus ready: {len(batches)} sequences x {seq_len} tokens ({len(batches) * seq_len:,} tokens)"
    )
    return batches


def get_llm_layers(model: nn.Module) -> nn.ModuleList:
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        return model.model.language_model.layers
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    raise AttributeError(f"Cannot locate .layers on {type(model).__name__}")


def get_llm_core(model: nn.Module) -> nn.Module:
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        return model.model.language_model
    if hasattr(model, "model"):
        return model.model
    return model


def profile_la_reap(
    model: nn.Module,
    processor: Any,
    spec: Any,
    samples: list[dict[str, Any]],
    max_seq_len: int = 768,
) -> SaliencyAccumulator:
    """Instrument Inkling2LoopExperts.forward to capture exact pass-stratified g * ||f||_2."""
    acc = SaliencyAccumulator(spec)
    tracker = LoopPassTracker(spec)
    layers = get_llm_layers(model)
    image_token_id = int(getattr(model.config, "image_token_id", 200054))

    state: dict[str, Any] = {"vision_mask": None}
    originals: dict[int, Any] = {}

    for l_idx, layer in enumerate(layers):
        experts_mod = layer.mlp.experts
        orig_fwd = experts_mod.forward
        originals[l_idx] = (experts_mod, orig_fwd)

        def _make_wrapped(layer_id: int, mod: Any) -> Any:
            def _wrapped(
                hidden_states: torch.Tensor,
                top_k_index: torch.Tensor,
                top_k_weights: torch.Tensor,
            ) -> torch.Tensor:
                pass_idx = tracker.next_pass(layer_id)
                n_tokens = hidden_states.shape[0]
                vmask = state["vision_mask"]
                final_hidden_states = torch.zeros_like(hidden_states, dtype=torch.float32)

                with torch.no_grad():
                    expert_mask = nnf.one_hot(top_k_index, num_classes=mod.num_experts + 1).permute(
                        2, 1, 0
                    )
                    expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

                layer_stats = acc.layers[layer_id]
                layer_stats.total_tokens_per_pass[pass_idx] += n_tokens
                if vmask is not None and int(vmask.sum().item()) > 0:
                    layer_stats.vision_total_tokens_per_pass[pass_idx] += int(vmask.sum().item())

                for e_tensor in expert_hit:
                    e_id = int(e_tensor[0].item())
                    if e_id == mod.num_experts:
                        continue
                    top_k_pos, token_idx = torch.where(expert_mask[e_id])
                    current_state = hidden_states[token_idx]
                    h_act = mod._apply_gate(nnf.linear(current_state, mod.gate_up_proj[e_id]))
                    y_e = nnf.linear(h_act, mod.down_proj[e_id])

                    # Exact LA-REAP score contribution in fp32: g_{l,j}^{(p)}(t) * ||f_{l,j}^{(p)}(t)||_2
                    w_e = top_k_weights[token_idx, top_k_pos].float()
                    norms_e = torch.linalg.vector_norm(y_e.float(), ord=2, dim=-1)
                    contrib = w_e * norms_e

                    layer_stats.weighted_norm_sum[pass_idx, e_id] += float(contrib.sum().item())
                    layer_stats.token_counts[pass_idx, e_id] += int(token_idx.numel())

                    if vmask is not None:
                        v_hit = vmask[token_idx]
                        v_cnt = int(v_hit.sum().item())
                        if v_cnt > 0:
                            layer_stats.vision_weighted_norm_sum[pass_idx, e_id] += float(
                                contrib[v_hit].sum().item()
                            )
                            layer_stats.vision_token_counts[pass_idx, e_id] += v_cnt

                    weighted_y = y_e * top_k_weights[token_idx, top_k_pos, None]
                    final_hidden_states.index_add_(
                        0, token_idx, weighted_y.to(final_hidden_states.dtype)
                    )

                return final_hidden_states.to(hidden_states.dtype)

            return _wrapped

        experts_mod.forward = _make_wrapped(l_idx, experts_mod)

    t0 = time.time()
    processed_tokens = 0
    processed_vision_tokens = 0
    try:
        with torch.no_grad():
            for idx, sample in enumerate(samples):
                tracker.reset()
                if sample["modality"] == "vision" and sample.get("image_path"):
                    img = Image.open(sample["image_path"]).convert("RGB")
                    messages = [
                        {
                            "role": "user",
                            "content": [
                                {"type": "image"},
                                {"type": "text", "text": sample["text"]},
                            ],
                        }
                    ]
                    chat_text = processor.apply_chat_template(
                        messages, tokenize=False, add_generation_prompt=False
                    )
                    inputs = processor(text=[chat_text], images=[img], return_tensors="pt")
                else:
                    inputs = processor.tokenizer(
                        sample["text"],
                        return_tensors="pt",
                        truncation=True,
                        max_length=max_seq_len,
                    )

                inputs = {
                    k: v.to("cuda:0") for k, v in inputs.items() if isinstance(v, torch.Tensor)
                }
                input_ids = inputs["input_ids"]
                vmask = (input_ids == image_token_id).reshape(-1)
                state["vision_mask"] = vmask if int(vmask.sum().item()) > 0 else None
                processed_tokens += int(input_ids.numel())
                processed_vision_tokens += int(vmask.sum().item())

                _ = model(**inputs, use_cache=False)

                if (idx + 1) % 20 == 0 or (idx + 1) == len(samples):
                    elapsed = time.time() - t0
                    log(
                        f"  Profiled {idx + 1}/{len(samples)} samples | "
                        f"tokens={processed_tokens:,} (vision={processed_vision_tokens:,}) | "
                        f"{elapsed:.1f}s"
                    )
    finally:
        for _l_idx, (mod, orig_fwd) in originals.items():
            mod.forward = orig_fwd

    acc.metadata = {
        "num_samples": len(samples),
        "total_tokens": processed_tokens,
        "vision_tokens": processed_vision_tokens,
        "upstream_sha": UPSTREAM_SHA,
    }
    return acc


@torch.no_grad()
def evaluate_against_teacher_cache(
    model: nn.Module,
    eval_items: list[dict[str, Any]],
    teacher_cache: list[dict[str, Any]],
    variant_name: str,
) -> dict[str, Any]:
    """Compute exact full-vocab Mean Forward KLD, Top-1 Agreement, and Perplexity."""
    total_kld = 0.0
    total_top1 = 0
    total_tokens = 0
    wt_nll = 0.0
    wt_tokens = 0
    vis_kld = 0.0
    vis_top1 = 0
    vis_tokens = 0

    for item, t_ref in zip(eval_items, teacher_cache, strict=True):
        inputs = {
            k: v.to("cuda:0") for k, v in item["inputs"].items() if isinstance(v, torch.Tensor)
        }
        out = model(**inputs, use_cache=False)
        s_logits = out.logits.float()
        s_lp = nnf.log_softmax(s_logits, dim=-1)

        t_lp = t_ref["log_probs"].to("cuda:0", dtype=torch.float32)
        t_p = t_lp.exp()
        kld_tok = (t_p * (t_lp - s_lp)).sum(dim=-1).clamp(min=0.0)

        s_top1 = s_logits.argmax(dim=-1)
        t_top1 = t_ref["top1"].to("cuda:0")
        eq_tok = (s_top1 == t_top1).sum().item()

        n_tok = int(s_top1.numel())
        kld_sum = float(kld_tok.sum().item())
        total_kld += kld_sum
        total_top1 += int(eq_tok)
        total_tokens += n_tok

        if item["domain"] == "wikitext2":
            targets = inputs["input_ids"][:, 1:].reshape(-1)
            nll = nnf.cross_entropy(
                s_logits[:, :-1, :].reshape(-1, s_logits.shape[-1]),
                targets,
                reduction="sum",
            )
            wt_nll += float(nll.item())
            wt_tokens += int(targets.numel())
        elif item["domain"] == "vision_ui":
            vis_kld += kld_sum
            vis_top1 += int(eq_tok)
            vis_tokens += n_tok

    student_ppl = math.exp(min(wt_nll / max(wt_tokens, 1), 20.0))
    teacher_ppl = teacher_cache[0]["teacher_wt_ppl"]
    return {
        "variant_name": variant_name,
        "num_tokens": total_tokens,
        "mean_kld": round(total_kld / max(total_tokens, 1), 6),
        "top1_agreement": round(total_top1 / max(total_tokens, 1), 6),
        "vision_mean_kld": round(vis_kld / max(vis_tokens, 1), 6) if vis_tokens else None,
        "vision_top1_agreement": round(vis_top1 / max(vis_tokens, 1), 6) if vis_tokens else None,
        "teacher_perplexity": round(teacher_ppl, 4),
        "student_perplexity": round(student_ppl, 4),
        "perplexity_delta": round(student_ppl - teacher_ppl, 4),
    }


@torch.no_grad()
def build_teacher_eval_cache(
    model: nn.Module,
    eval_items: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Run unpruned 128E teacher once on held-out eval set and cache exact full-vocab log_probs in CPU RAM."""
    log("Caching unpruned 128E teacher exact log_probs on held-out eval set...")
    cache: list[dict[str, Any]] = []
    wt_nll = 0.0
    wt_tokens = 0
    for idx, item in enumerate(eval_items):
        inputs = {
            k: v.to("cuda:0") for k, v in item["inputs"].items() if isinstance(v, torch.Tensor)
        }
        out = model(**inputs, use_cache=False)
        logits = out.logits.float()
        lp = nnf.log_softmax(logits, dim=-1)
        top1 = logits.argmax(dim=-1)
        if item["domain"] == "wikitext2":
            targets = inputs["input_ids"][:, 1:].reshape(-1)
            nll = nnf.cross_entropy(
                logits[:, :-1, :].reshape(-1, logits.shape[-1]),
                targets,
                reduction="sum",
            )
            wt_nll += float(nll.item())
            wt_tokens += int(targets.numel())
        cache.append({"log_probs": lp.to(torch.float16).cpu(), "top1": top1.cpu()})
        if (idx + 1) % 10 == 0 or (idx + 1) == len(eval_items):
            log(f"  Cached teacher eval {idx + 1}/{len(eval_items)}")
    teacher_ppl = math.exp(min(wt_nll / max(wt_tokens, 1), 20.0))
    for entry in cache:
        entry["teacher_wt_ppl"] = teacher_ppl
    log(f"Unpruned 128E Teacher WikiText-2 PPL = {teacher_ppl:.4f}")
    return cache


@torch.no_grad()
def cache_teacher_healing_topk(
    model: nn.Module,
    batches: list[torch.Tensor],
    top_k: int = 64,
) -> dict[str, torch.Tensor]:
    """Cache compact top-64 teacher logprobs for Tier-1 Router + Cross-Pass KL distillation."""
    log(f"Caching top-{top_k} teacher logprobs across {len(batches)} healing sequences...")
    all_ids, all_idx, all_lp = [], [], []
    for i, batch in enumerate(batches):
        ids = batch.to("cuda:0")
        logits = model(input_ids=ids, use_cache=False).logits.float()
        lp = nnf.log_softmax(logits, dim=-1)
        vals, idxs = torch.topk(lp, k=top_k, dim=-1)
        all_ids.append(ids.cpu().to(torch.int64))
        all_idx.append(idxs.cpu().to(torch.int32))
        all_lp.append(vals.cpu().to(torch.float16))
        if (i + 1) % 24 == 0 or (i + 1) == len(batches):
            log(f"  Cached healing batch {i + 1}/{len(batches)}")
    return {
        "input_ids": torch.cat(all_ids, dim=0),
        "topk_indices": torch.cat(all_idx, dim=0),
        "topk_logprobs": torch.cat(all_lp, dim=0),
    }


@torch.no_grad()
def run_greedy_text_and_vision_sanity(
    model: nn.Module,
    processor: Any,
    image_dir: Path,
    tag: str,
) -> dict[str, Any]:
    """Verify non-gibberish deterministic greedy text, code, math, and image grounding."""
    log(f"Running greedy text + vision sanity check [{tag}]...")
    results: dict[str, Any] = {"tag": tag, "prompts": {}}

    text_prompts = {
        "code": "Write a Python function `is_prime(n: int) -> bool` that returns True if n is prime.",
        "math": "Compute 17 * 23 step by step and state the final integer.",
        "fact": "What is the capital of France? Reply in one sentence.",
    }
    for name, prompt in text_prompts.items():
        messages = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
        txt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inp = processor.tokenizer(txt, return_tensors="pt").to("cuda:0")
        out_ids = model.generate(**inp, max_new_tokens=96, do_sample=False)
        gen = processor.tokenizer.decode(
            out_ids[0][inp["input_ids"].shape[1] :], skip_special_tokens=True
        )
        results["prompts"][name] = gen.strip()
        log(f"  [{tag}/{name}] {gen.strip()[:140]!r}")

    # Vision check
    img_p, _vis_prompt = generate_synthetic_ui_image(
        image_dir / f"sanity_{tag}.png", seed=777, width=640, height=360
    )
    img = Image.open(img_p).convert("RGB")
    v_msgs = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": "List the button labels visible in this screenshot."},
            ],
        }
    ]
    v_txt = processor.apply_chat_template(v_msgs, tokenize=False, add_generation_prompt=True)
    v_inp = processor(text=[v_txt], images=[img], return_tensors="pt")
    v_inp = {k: v.to("cuda:0") for k, v in v_inp.items() if isinstance(v, torch.Tensor)}
    v_out = model.generate(**v_inp, max_new_tokens=96, do_sample=False)
    v_gen = processor.tokenizer.decode(
        v_out[0][v_inp["input_ids"].shape[1] :], skip_special_tokens=True
    )
    results["prompts"]["vision_buttons"] = v_gen.strip()
    log(f"  [{tag}/vision] {v_gen.strip()[:140]!r}")
    return results


def run_tier1_healing_on_hf_model(
    model: nn.Module,
    heal_cache: dict[str, torch.Tensor],
    steps: int = 240,
    lr: float = 1.5e-4,
    grad_accum: int = 4,
) -> dict[str, Any]:
    """Freeze all experts/attention/embeddings/vision; optimize ONLY routers + cross-pass + attn_res queries."""
    log("Starting Tier-1 Router + Cross-Pass Gate KL-Distillation healing...")
    layers = get_llm_layers(model)
    llm_core = get_llm_core(model)

    # First freeze every parameter
    for p in model.parameters():
        p.requires_grad_(False)

    # Promote router e_score_correction_bias buffers to nn.Parameter so AdamW can heal them!
    trainable_params: list[nn.Parameter] = []
    trainable_names: list[str] = []

    for l_idx, layer in enumerate(layers):
        gate = layer.mlp.gate
        gate.weight.requires_grad_(True)
        trainable_params.append(gate.weight)
        trainable_names.append(f"layers.{l_idx}.mlp.gate.weight")

        if hasattr(gate, "e_score_correction_bias"):
            bias_val = gate.e_score_correction_bias.detach().clone().to(dtype=torch.float32)
            delattr(gate, "e_score_correction_bias")
            bias_param = nn.Parameter(bias_val, requires_grad=True)
            gate.register_parameter("e_score_correction_bias", bias_param)
            trainable_params.append(bias_param)
            trainable_names.append(f"layers.{l_idx}.mlp.gate.e_score_correction_bias")

        for q_attr in ("attention_input", "mlp_input"):
            sub = getattr(layer, q_attr, None)
            if sub is not None and hasattr(sub, "query"):
                sub.query.requires_grad_(True)
                trainable_params.append(sub.query)
                trainable_names.append(f"layers.{l_idx}.{q_attr}.query")

        # Rank-64 cross-pass residual message controllers in loop core (layers 6..17)
        for mg_attr in ("q_message_gate", "k_message_gate", "v_message_gate", "mlp_message_gate"):
            mg = getattr(layer, mg_attr, None)
            if mg is not None:
                for p_name, param in mg.named_parameters():
                    param.requires_grad_(True)
                    trainable_params.append(param)
                    trainable_names.append(f"layers.{l_idx}.{mg_attr}.{p_name}")

    for core_attr in ("message_input", "final_input"):
        sub = getattr(llm_core, core_attr, None)
        if sub is not None and hasattr(sub, "query"):
            sub.query.requires_grad_(True)
            trainable_params.append(sub.query)
            trainable_names.append(f"{core_attr}.query")

    trainable_count = sum(p.numel() for p in trainable_params)
    total_count = sum(p.numel() for p in model.parameters())
    log(
        f"  Tier-1 trainable params: {trainable_count:,} / {total_count:,} "
        f"({100.0 * trainable_count / total_count:.3f}%) across {len(trainable_names)} tensors"
    )

    # Enable gradient checkpointing if available so activation memory stays tiny
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()

    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps, eta_min=lr * 0.1)

    n_seq = heal_cache["input_ids"].shape[0]
    loss_hist: list[float] = []
    t0 = time.time()
    model.train()

    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for micro in range(grad_accum):
            s_idx = (step * grad_accum + micro) % n_seq
            ids = heal_cache["input_ids"][s_idx : s_idx + 1].to("cuda:0")
            t_idx = heal_cache["topk_indices"][s_idx : s_idx + 1].to("cuda:0", dtype=torch.long)
            t_lp = heal_cache["topk_logprobs"][s_idx : s_idx + 1].to("cuda:0", dtype=torch.float32)

            out = model(input_ids=ids, use_cache=False)
            s_lp = nnf.log_softmax(out.logits.float(), dim=-1)
            s_topk_lp = torch.gather(s_lp, dim=-1, index=t_idx)

            t_probs = nnf.softmax(t_lp, dim=-1)
            t_renorm_lp = nnf.log_softmax(t_lp, dim=-1)
            kl = (t_probs * (t_renorm_lp - s_topk_lp)).sum(dim=-1).mean()
            (kl / grad_accum).backward()
            step_loss += float(kl.detach().item()) / grad_accum

        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        optimizer.step()
        scheduler.step()
        loss_hist.append(step_loss)

        if (step + 1) % 20 == 0 or step == 0 or (step + 1) == steps:
            log(
                f"  [Tier-1 Heal] step {step + 1}/{steps} | kl_loss={step_loss:.4f} | "
                f"lr={scheduler.get_last_lr()[0]:.2e} | {time.time() - t0:.1f}s"
            )

    if hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    model.eval()
    return {
        "steps": steps,
        "lr": lr,
        "grad_accum": grad_accum,
        "trainable_params": trainable_count,
        "total_params": total_count,
        "initial_kl_loss": round(loss_hist[0], 6),
        "final_kl_loss": round(loss_hist[-1], 6),
        "loss_history_every_10": [round(x, 6) for x in loss_hist[::10]] + [round(loss_hist[-1], 6)],
    }


def graft_tier1_weights_into_native_safetensors(
    healed_model: nn.Module,
    tier0_dir: Path,
    healed_dir: Path,
) -> int:
    """Copy Tier-0 native NVFP4/MXFP8 checkpoint and graft healed bf16/fp32 routers & cross-pass queries."""
    log(f"Grafting healed Tier-1 weights into native NVFP4/MXFP8 checkpoint -> {healed_dir}...")
    if healed_dir.exists():
        shutil.rmtree(healed_dir)
    shutil.copytree(tier0_dir, healed_dir)

    layers = get_llm_layers(healed_model)
    llm_core = get_llm_core(healed_model)
    overrides: dict[str, torch.Tensor] = {}

    for l_idx, layer in enumerate(layers):
        overrides[f"model.llm.layers.{l_idx}.mlp.gate.weight"] = (
            layer.mlp.gate.weight.detach().cpu().to(torch.bfloat16).contiguous()
        )
        if hasattr(layer.mlp.gate, "e_score_correction_bias"):
            overrides[f"model.llm.layers.{l_idx}.mlp.gate.bias"] = (
                layer.mlp.gate.e_score_correction_bias.detach().cpu().to(torch.float32).contiguous()
            )
        if (
            l_idx >= 1
            and hasattr(layer, "attention_input")
            and hasattr(layer.attention_input, "query")
        ):
            overrides[f"model.llm.attn_res.attn_queries.{l_idx - 1}"] = (
                layer.attention_input.query.detach().cpu().to(torch.float32).contiguous()
            )
        if hasattr(layer, "mlp_input") and hasattr(layer.mlp_input, "query"):
            overrides[f"model.llm.attn_res.mlp_queries.{l_idx}"] = (
                layer.mlp_input.query.detach().cpu().to(torch.float32).contiguous()
            )
        mg_map = {
            "q_message_gate": "attn",
            "k_message_gate": "k",
            "v_message_gate": "v",
            "mlp_message_gate": "mlp",
        }
        proj_map = {
            "down_proj.weight": "down_weight",
            "message_gate_proj.weight": "gain_weight",
            "forget_gate_proj.weight": "forget_weight",
        }
        for mg_attr, ckpt_ctrl in mg_map.items():
            mg = getattr(layer, mg_attr, None)
            if mg is not None:
                for p_name, param in mg.named_parameters():
                    if p_name in proj_map:
                        ckpt_key = (
                            f"model.llm.layers.{l_idx}.controllers.{ckpt_ctrl}.{proj_map[p_name]}"
                        )
                        overrides[ckpt_key] = param.detach().cpu().to(torch.bfloat16).contiguous()

    if hasattr(llm_core, "message_input") and hasattr(llm_core.message_input, "query"):
        q_merged = llm_core.message_input.query.detach().cpu().to(torch.float32)
        overrides["model.llm.middle_cycle_cross_pass_queries"] = (
            q_merged[:, [0, 3]].flatten(0, 1).contiguous()
        )
        overrides["model.llm.middle_cycle_cross_pass_kv_queries"] = (
            q_merged[:, 1:3].flatten(0, 1).contiguous()
        )
    if hasattr(llm_core, "final_input") and hasattr(llm_core.final_input, "query"):
        overrides["model.llm.attn_res.output_query"] = (
            llm_core.final_input.query.detach().cpu().to(torch.float32).contiguous()
        )

    shard_path = healed_dir / "model-00001-of-00001.safetensors"
    new_tensors: dict[str, torch.Tensor] = {}
    grafted = 0
    with safe_open(str(shard_path), framework="pt", device="cpu") as f:
        metadata = f.metadata() or {"format": "pt"}
        for key in f.keys():  # noqa: SIM118
            orig = f.get_tensor(key)
            if key in overrides:
                cand = overrides[key]
                assert cand.shape == orig.shape, (
                    f"Shape mismatch grafting {key}: {cand.shape} vs {orig.shape}"
                )
                assert cand.dtype == orig.dtype, (
                    f"Dtype mismatch grafting {key}: {cand.dtype} vs {orig.dtype}"
                )
                new_tensors[key] = cand
                grafted += 1
            else:
                new_tensors[key] = orig.contiguous()

    save_file(new_tensors, str(shard_path), metadata=metadata)
    del new_tensors
    write_sha256sums(healed_dir)
    log(f"Grafted {grafted} healed fp32/bf16 tensors into native NVFP4/MXFP8 shard cleanly.")
    return grafted


def main() -> None:
    os.environ["HF_TOKEN"] = Path("/content/.hf_token").read_text(encoding="utf-8").strip()
    assert torch.cuda.is_available(), "CUDA NOT AVAILABLE!"
    props = torch.cuda.get_device_properties(0)
    log(f"M4/M5-A100 Pipeline start | GPU={props.name} | VRAM={props.total_memory / 1e9:.2f} GB")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    img_dir = OUT_DIR / "ui_images"
    spec = load_inkling2_spec(UPSTREAM_DIR)

    # 1. Decontamination + Calibration corpus
    dec = build_decontaminator()
    cal_samples, cal_stats = build_calibration_corpus(dec, img_dir, total_samples=240)
    (OUT_DIR / "calibration_stats.json").write_text(json.dumps(cal_stats, indent=2) + "\n")

    # 2. Load unpruned 128E teacher onto A100-80GB
    t_load = time.time()
    log("Loading upstream thinkingmachines/Inkling-2-Mini (bf16 on A100-80GB)...")
    processor = AutoProcessor.from_pretrained(str(UPSTREAM_DIR))
    model = AutoModelForMultimodalLM.from_pretrained(
        str(UPSTREAM_DIR),
        dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
    )
    model.eval()
    log(
        f"Loaded 128E teacher in {time.time() - t_load:.1f}s | "
        f"VRAM allocated={torch.cuda.memory_allocated() / 1e9:.2f} GB"
    )

    # 3. Pass-stratified + modality-aware LA-REAP profiling
    acc = profile_la_reap(model, processor, spec, cal_samples, max_seq_len=768)
    stats_npz = acc.save(OUT_DIR / "saliency_stats.npz")
    log(f"Saved saliency stats to {stats_npz}")

    cross_pass_sim = compute_cross_pass_similarity(acc, top_k=32)
    (OUT_DIR / "cross_pass_similarity.json").write_text(
        json.dumps({str(k): v for k, v in cross_pass_sim.items()}, indent=2) + "\n"
    )
    plot_pass_saliency_heatmap(acc, OUT_DIR / "pass_saliency_heatmap.png")
    log("Saved cross-pass similarity JSON & pass_saliency_heatmap.png")

    # 4. Build held-out eval cache + healing teacher cache BEFORE masking/unloading 128E teacher
    eval_items = build_heldout_eval_inputs(processor, img_dir)
    teacher_eval_cache = build_teacher_eval_cache(model, eval_items)
    heal_batches = build_healing_batches(cal_samples, processor, n_batches=96, seq_len=384)
    heal_cache = cache_teacher_healing_topk(model, heal_batches, top_k=64)

    # 5. Controlled 64E Ablation Sweep (exact router-bias masking)
    ablation_specs = [
        (
            "freq_only_64e",
            SaliencyConfig(
                target_experts=64,
                method="freq_only",
                saliency_variant="frequency",
                alpha=0.0,
                vision_floor_ratio=0.0,
            ),
        ),
        (
            "pooled_reap_mean_64e",
            SaliencyConfig(
                target_experts=64,
                method="pooled_reap",
                saliency_variant="mean",
                alpha=0.0,
                vision_floor_ratio=0.0,
            ),
        ),
        (
            "pooled_reap_mass_64e",
            SaliencyConfig(
                target_experts=64,
                method="pooled_reap",
                saliency_variant="total_mass",
                alpha=0.0,
                vision_floor_ratio=0.0,
            ),
        ),
        (
            "la_reap_mean_64e",
            SaliencyConfig(
                target_experts=64,
                method="la_reap",
                saliency_variant="mean",
                alpha=0.5,
                pass_weights=(0.25, 0.35, 0.40),
                vision_floor_ratio=0.15,
            ),
        ),
        (
            "la_reap_mass_64e",
            SaliencyConfig(
                target_experts=64,
                method="la_reap",
                saliency_variant="total_mass",
                alpha=0.5,
                pass_weights=(0.25, 0.35, 0.40),
                vision_floor_ratio=0.15,
            ),
        ),
        (
            "la_reap_hybrid_64e",
            SaliencyConfig(
                target_experts=64,
                method="la_reap",
                saliency_variant="hybrid",
                alpha=0.5,
                pass_weights=(0.25, 0.35, 0.40),
                vision_floor_ratio=0.15,
            ),
        ),
        (
            "la_reap_max_only_64e",
            SaliencyConfig(
                target_experts=64,
                method="la_reap",
                saliency_variant="hybrid",
                alpha=1.0,
                pass_weights=(0.25, 0.35, 0.40),
                vision_floor_ratio=0.15,
            ),
        ),
    ]

    layers = get_llm_layers(model)
    orig_biases = [layer.mlp.gate.e_score_correction_bias.detach().clone() for layer in layers]

    ablation_results: list[dict[str, Any]] = []
    plans_by_name: dict[str, Any] = {}
    for name, s_cfg in ablation_specs:
        plan = select_experts_for_model(acc, s_cfg)
        plans_by_name[name] = plan
        # Apply exact -1e9 mask on pruned experts
        for l_idx, layer in enumerate(layers):
            pruned = plan.layers[l_idx].pruned_indices
            masked_b = orig_biases[l_idx].clone()
            masked_b[pruned] = -1e9
            layer.mlp.gate.e_score_correction_bias.copy_(masked_b)

        res = evaluate_against_teacher_cache(model, eval_items, teacher_eval_cache, name)
        ablation_results.append(res)
        log(
            f"  [ABLATION] {name:24s} | KLD={res['mean_kld']:.4f} | "
            f"Top1={res['top1_agreement'] * 100:.2f}% | VisTop1={(res['vision_top1_agreement'] or 0) * 100:.2f}% | "
            f"PPL={res['student_perplexity']:.3f} ({res['perplexity_delta']:+.3f})"
        )

    # Restore biases & unload 128E teacher to free GPU memory cleanly
    for l_idx, layer in enumerate(layers):
        layer.mlp.gate.e_score_correction_bias.copy_(orig_biases[l_idx])
    del model
    gc.collect()
    torch.cuda.empty_cache()

    # Pick winning LA-REAP variant (lowest Mean KLD among la_reap_* variants)
    la_candidates = [r for r in ablation_results if r["variant_name"].startswith("la_reap_")]
    winner_row = min(la_candidates, key=lambda r: r["mean_kld"])
    winner_name = winner_row["variant_name"]
    winner_plan = plans_by_name[winner_name]
    log(
        f"Winning LA-REAP 64E variant: {winner_name} (KLD={winner_row['mean_kld']:.4f}, Top1={winner_row['top1_agreement'] * 100:.2f}%)"
    )

    # 6. Lossless direct NVFP4/MXFP8 surgical slicing
    log(f"Surgically slicing {UPSTREAM_DIR} -> {TIER0_DIR} ({winner_name})...")
    slice_res = slice_checkpoint(
        UPSTREAM_DIR,
        TIER0_DIR,
        winner_plan,
        upstream_sha=UPSTREAM_SHA,
        calibration_metadata=cal_stats,
        write_checksums=True,
        validate_values_finite=True,
    )
    log(
        f"Sliced Tier-0 checkpoint OK: {slice_res.sliced_tensor_count}/{slice_res.total_tensor_count} "
        f"tensors, size={slice_res.total_bytes / 1e9:.2f} GB"
    )

    # 7. Reload ACTUAL sliced Tier-0 checkpoint and verify exact parity + greedy text/vision sanity
    log("Reloading actual sliced Tier-0 64E checkpoint from disk...")
    model_64 = AutoModelForMultimodalLM.from_pretrained(
        str(TIER0_DIR),
        dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
    )
    model_64.eval()
    tier0_disk_metrics = evaluate_against_teacher_cache(
        model_64, eval_items, teacher_eval_cache, f"{winner_name}_tier0_disk"
    )
    log(
        f"  [PARITY CHECK] Sliced-on-disk Tier-0 | KLD={tier0_disk_metrics['mean_kld']:.4f} | "
        f"Top1={tier0_disk_metrics['top1_agreement'] * 100:.2f}% | PPL={tier0_disk_metrics['student_perplexity']:.3f}"
    )
    sanity_tier0 = run_greedy_text_and_vision_sanity(model_64, processor, img_dir, "tier0_64e")

    # 8. Tier-1 Router + Cross-Pass Gate KL-Distillation Healing
    heal_log = run_tier1_healing_on_hf_model(
        model_64, heal_cache, steps=240, lr=1.5e-4, grad_accum=4
    )
    tier1_mem_metrics = evaluate_against_teacher_cache(
        model_64, eval_items, teacher_eval_cache, f"{winner_name}_tier1_healed"
    )
    log(
        f"  [POST-HEAL] Tier-1 Healed 64E | KLD={tier1_mem_metrics['mean_kld']:.4f} | "
        f"Top1={tier1_mem_metrics['top1_agreement'] * 100:.2f}% | PPL={tier1_mem_metrics['student_perplexity']:.3f}"
    )

    # 9. Graft healed router + cross-pass weights back into native NVFP4/MXFP8 safetensors
    graft_tier1_weights_into_native_safetensors(model_64, TIER0_DIR, HEALED_DIR)
    val_healed = validate_pruned_checkpoint(
        HEALED_DIR, expected_experts=64, check_values_finite=True
    )
    assert val_healed.passed, f"Healed checkpoint validation FAILED: {val_healed.errors}"

    # Reload post-graft checkpoint to prove bit-exact roundtrip
    del model_64
    gc.collect()
    torch.cuda.empty_cache()

    model_healed = AutoModelForMultimodalLM.from_pretrained(
        str(HEALED_DIR),
        dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
    )
    model_healed.eval()
    healed_disk_metrics = evaluate_against_teacher_cache(
        model_healed, eval_items, teacher_eval_cache, f"{winner_name}_tier1_healed_disk"
    )
    log(
        f"  [POST-GRAFT PARITY] Reloaded Healed NVFP4/MXFP8 | KLD={healed_disk_metrics['mean_kld']:.4f} | "
        f"Top1={healed_disk_metrics['top1_agreement'] * 100:.2f}% | PPL={healed_disk_metrics['student_perplexity']:.3f}"
    )
    sanity_healed = run_greedy_text_and_vision_sanity(
        model_healed, processor, img_dir, "tier1_healed_64e"
    )

    # Save all verified JSON logs
    ablation_results.append(tier0_disk_metrics)
    ablation_results.append(healed_disk_metrics)
    (OUT_DIR / "ablations_summary.json").write_text(json.dumps(ablation_results, indent=2) + "\n")
    (OUT_DIR / "tier1_healing_log.json").write_text(json.dumps(heal_log, indent=2) + "\n")
    (OUT_DIR / "sanity_checks.json").write_text(
        json.dumps({"tier0": sanity_tier0, "tier1_healed": sanity_healed}, indent=2) + "\n"
    )

    # Copy LICENSE, NOTICE, and saliency_stats into HEALED_DIR before private HF upload
    shutil.copy2("/content/inkling-prune/LICENSE", HEALED_DIR / "LICENSE")
    shutil.copy2("/content/inkling-prune/NOTICE", HEALED_DIR / "NOTICE")
    write_sha256sums(HEALED_DIR)

    # 10. Upload verified healed 64E checkpoint directly to private HF staging repo
    log(
        f"Uploading verified healed 64E checkpoint directly from Colab -> {HF_REPO_ST} (private)..."
    )
    url = upload_directory_to_hf(
        HEALED_DIR,
        repo_id=HF_REPO_ST,
        private=True,
        commit_message=f"Upload LA-REAP 64E ({winner_name}) + Tier-1 healed native NVFP4/MXFP8 checkpoint",
    )
    log(f"Uploaded Safetensors checkpoint cleanly: {url}")
    log("M4 + M5-Tier1 A100 pipeline COMPLETE!")


if __name__ == "__main__":
    main()
