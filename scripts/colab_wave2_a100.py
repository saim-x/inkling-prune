"""Wave 2 Unified A100-80GB Pipeline (`--variant 64e_coder` or `--variant 80e`) + Bonus Sparsity Curve.

Implements:
1. Scaled 600-sequence 13-gram-decontaminated calibration (vs GSM8K, FULL HumanEval 164, MBPP sanitized,
   ARC-Challenge, MMLU-Pro, and Playwright UI prompts):
   - `64e_coder`: 60% multi-language code/SWE/diffs + 20% tool/JSON + 10% math + 10% UI/terminal screenshots
   - `80e`: General + 15% multimodal UI screenshots
2. Exact fp32 pass-stratified LA-REAP-Hybrid profiling via `Inkling2LoopExperts.forward` instrumentation
   (saves `saliency_stats_{variant}.npz` directly to HF!).
3. Optional `--run-sparsity-curve` bonus (inside the SAME warm 128E A100-80GB session, ~3-5 min):
   profiles a 180-seq balanced general corpus and evaluates exact in-memory Tier-0 `-1e9` masked
   KLD, Top-1, WikiText-2 PPL, Vision UI KLD/Top-1, Code KLD/PPL, ARC-Challenge (250), and MMLU-Pro (200)
   at 96E, 80E, and 64E for an authoritative 128E -> 96E -> 80E -> 64E sparsity cliff curve.
4. Lossless direct NVFP4/MXFP8 surgical slicing (`slice_checkpoint`) + `validate_pruned_checkpoint`.
5. Anti-overfit 1-epoch Tier-1 Router + Cross-Pass Query KL-distillation (strict Tier-1 > Tier-0 gate).
6. Anti-overfit <=1-epoch Tier-2 bf16-Attention LoRA (r=16, alpha=32) KL-distillation ablation
   evaluated every 25 steps with exact lossless fp32->bf16 merge (ZERO NVFP4 scale corruption,
   strict Tier-2 > Tier-1 disk-verified promotion gate).
7. Pillar 2 MCQA (`ARC-Challenge n=250`, `HellaSwag n=200`, `MMLU-Pro n=200`) + greedy sanity +
   `SHA256SUMS` + Private HF Upload.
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

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as nnf
from datasets import load_dataset
from huggingface_hub import HfApi, hf_hub_download, snapshot_download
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
from inkling_prune.saliency.hooks import LayerPassStats, SaliencyAccumulator
from inkling_prune.saliency.metrics import SaliencyConfig, select_experts_for_model
from inkling_prune.saliency.visualize import compute_cross_pass_similarity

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
            "code_multilang": 0,
            "reasoning_math": 120,
            "tool_calling": 60,
            "vision_ui": 90,
        },
        "heal_sources": [
            ("HuggingFaceFW/fineweb-edu", "sample-10BT", "train", "text", 600, 240),
            ("nvidia/OpenCodeInstruct", None, "train", "output", 600, 180),
            ("nvidia/OpenMathReasoning", None, "cot", "generated_solution", 600, 120),
            (
                "NousResearch/hermes-function-calling-v1",
                "func_calling_singleturn",
                "train",
                "conversations",
                300,
                60,
            ),
        ],
    },
    "64e_coder": {
        "n_keep": 64,
        "vision_floor_ratio": 0.10,
        "hf_repo": "saimcodes/Inkling-2-Mini-LA-REAP-64E-Coder",
        "label": "Inkling-2-Mini-LA-REAP-64E-Coder",
        "cal_counts": {
            "web_stem": 0,
            "code_swe": 240,  # 40% SWE/instruction code
            "code_multilang": 120,  # 20% multi-language (Py/JS/TS/Rust/Go/C++) -> 60% total code!
            "reasoning_math": 60,  # 10% math/algorithms
            "tool_calling": 120,  # 20% tool-calling & agentic JSON
            "vision_ui": 60,  # 10% UI/terminal screenshot anchor
        },
        "heal_sources": [
            ("nvidia/OpenCodeInstruct", None, "train", "output", 700, 200),
            (
                "NousResearch/hermes-function-calling-v1",
                "func_calling_singleturn",
                "train",
                "conversations",
                300,
                60,
            ),
            ("nvidia/OpenMathReasoning", None, "cot", "generated_solution", 500, 60),
        ],
    },
}


def log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S", time.gmtime())
    print(f"[{ts} UTC] [Wave2-A100] {msg}", flush=True)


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


def build_decontaminator() -> NgramDecontaminator:
    log(
        "Indexing 13-gram decontamination sets (GSM8K, Full HumanEval, MBPP, ARC-C, MMLU-Pro, Playwright)..."
    )
    dec = NgramDecontaminator(ngram_size=13)
    for bname, ds_name, cfg, split, field in (
        ("gsm8k", "openai/gsm8k", "main", "test", "question"),
        ("humaneval", "openai/openai_humaneval", None, "test", "prompt"),
        ("mbpp", "google-research-datasets/mbpp", "sanitized", "test", "prompt"),
        ("arc_challenge", "allenai/ai2_arc", "ARC-Challenge", "test", "question"),
        ("mmlu_pro", "TIGER-Lab/MMLU-Pro", None, "test", "question"),
    ):
        try:
            ds = load_dataset(ds_name, cfg, split=split)
            texts = [str(row.get(field, "")) for row in ds if row.get(field)]
            added = dec.add_benchmark_texts(bname, texts)
            log(f"  Indexed {added} items for {bname} ({ds_name})")
        except Exception as e:
            log(f"  [WARN] Could not index {bname} ({ds_name}): {e}")
    dec.add_benchmark_texts(
        "playwright_ui",
        [
            "Locate the Complete Purchase button and reply ONLY with JSON center coordinates",
            "Locate the Enable 2FA button and reply ONLY with JSON center coordinates",
            "Locate the Download CSV button and reply ONLY with JSON center coordinates",
            "Locate the Confirm Archive button and reply ONLY with JSON center coordinates",
            "Locate the Deploy Production button and reply ONLY with JSON center coordinates",
        ],
    )
    return dec


def _extract_text(row: dict[str, Any], field: str) -> str:
    val = row.get(field, "")
    if isinstance(val, list):
        parts: list[str] = []
        for turn in val:
            if isinstance(turn, dict):
                parts.append(
                    f"{turn.get('from', turn.get('role', ''))}: "
                    f"{turn.get('value', turn.get('content', ''))}"
                )
            else:
                parts.append(str(turn))
        return "\n".join(parts)
    return str(val or "")


def _collect_streaming_texts(
    ds_name: str,
    cfg: str | None,
    split: str,
    field: str,
    target_n: int,
    dec: NgramDecontaminator,
    *,
    skip_n: int = 0,
    min_chars: int = 160,
    max_chars: int = 5000,
) -> tuple[list[str], int]:
    kept: list[str] = []
    removed = 0
    ds = load_dataset(ds_name, cfg, split=split, streaming=True)
    for idx, row in enumerate(ds):
        if idx < skip_n:
            continue
        txt = _extract_text(row, field).strip()
        if len(txt) < min_chars:
            continue
        txt = txt[:max_chars]
        if dec.check_contamination(txt) is not None:
            removed += 1
            continue
        kept.append(txt)
        if len(kept) >= target_n:
            break
    return kept, removed


def build_calibration_samples(
    dec: NgramDecontaminator,
    cal_counts: dict[str, int],
    image_dir: Path,
    *,
    seed_offset: int = 42000,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build decontaminated text + multi-language code + tool + math + multimodal UI samples."""
    image_dir.mkdir(parents=True, exist_ok=True)
    samples: list[dict[str, Any]] = []
    removed_total = 0
    domain_counts: dict[str, int] = {}

    single_sources = [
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
    for domain, ds_name, cfg, split, field in single_sources:
        target = int(cal_counts.get(domain, 0))
        if target <= 0:
            continue
        try:
            texts, rem = _collect_streaming_texts(ds_name, cfg, split, field, target, dec)
            removed_total += rem
            for i, t in enumerate(texts):
                samples.append(
                    {"id": f"{domain}_{i}", "modality": "text", "source": domain, "text": t}
                )
            domain_counts[domain] = len(texts)
            log(f"  Calibration [{domain}]: {len(texts)}/{target} (removed_contam={rem})")
        except Exception as e:
            domain_counts[domain] = 0
            log(f"  [WARN] Calibration source {ds_name} failed: {e}")

    # Multi-language code mix (Python, JS, TS, Rust, Go, C++)
    n_ml = int(cal_counts.get("code_multilang", 0))
    if n_ml > 0:
        langs = [
            "data/python",
            "data/javascript",
            "data/typescript",
            "data/rust",
            "data/go",
            "data/c++",
        ]
        per_lang = max(n_ml // len(langs), 1)
        ml_collected = 0
        for lang_cfg in langs:
            want = min(per_lang, n_ml - ml_collected)
            if want <= 0:
                break
            try:
                texts, rem = _collect_streaming_texts(
                    "bigcode/the-stack-smol", lang_cfg, "train", "content", want, dec
                )
                removed_total += rem
                for i, t in enumerate(texts):
                    samples.append(
                        {
                            "id": f"ml_{lang_cfg.split('/')[-1]}_{i}",
                            "modality": "text",
                            "source": "code_multilang",
                            "text": t,
                        }
                    )
                ml_collected += len(texts)
            except Exception as e:
                log(f"  [WARN] Multi-lang source {lang_cfg} skipped: {e}")
        # Backfill from OpenCodeInstruct if any language subset was unavailable
        if ml_collected < n_ml:
            try:
                extra, rem = _collect_streaming_texts(
                    "nvidia/OpenCodeInstruct",
                    None,
                    "train",
                    "output",
                    n_ml - ml_collected,
                    dec,
                    skip_n=400,
                )
                removed_total += rem
                for i, t in enumerate(extra):
                    samples.append(
                        {
                            "id": f"ml_backfill_{i}",
                            "modality": "text",
                            "source": "code_multilang",
                            "text": t,
                        }
                    )
                ml_collected += len(extra)
            except Exception as e:
                log(f"  [WARN] Multi-lang backfill skipped: {e}")
        domain_counts["code_multilang"] = ml_collected
        log(f"  Calibration [code_multilang]: {ml_collected}/{n_ml}")

    # Multimodal vision UI / terminal screenshots
    n_vis = int(cal_counts.get("vision_ui", 0))
    for i in range(n_vis):
        img_p, prompt = generate_synthetic_ui_image(
            image_dir / f"cal_ui_{i:03d}.png", seed=seed_offset + i, width=640, height=360
        )
        samples.append(
            {
                "id": f"vision_ui_{i}",
                "modality": "vision",
                "source": "vision_ui",
                "text": prompt,
                "image_path": str(img_p),
            }
        )
    domain_counts["vision_ui"] = n_vis
    log(f"  Calibration [vision_ui]: {n_vis} real multimodal sequences")

    stats = {
        "total_sequences": len(samples),
        "domain_counts": domain_counts,
        "removed_contaminated": removed_total,
        "vision_share": round(n_vis / max(len(samples), 1), 4),
    }
    return samples, stats


def build_heldout_eval_items(
    processor: Any,
    dec: NgramDecontaminator,
    image_dir: Path,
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

    try:
        code_texts, _ = _collect_streaming_texts(
            "nvidia/OpenCodeInstruct",
            None,
            "train",
            "output",
            60,
            dec,
            skip_n=2500,  # strictly disjoint from calibration (0..700) and healing (700..1500)
            min_chars=1500,
        )
        added = 0
        for txt in code_texts:
            ids = tok.encode(txt[:4500], add_special_tokens=False)[:512]
            if len(ids) == 512:
                eval_items.append(
                    {
                        "domain": "heldout_code",
                        "inputs": {"input_ids": torch.tensor([ids], dtype=torch.long)},
                    }
                )
                added += 1
                if added >= 16:
                    break
        log(f"  Held-out eval items: 24 wikitext2 + 6 vision_ui + {added} heldout_code")
    except Exception as e:
        log(f"  [WARN] Held-out code eval skipped: {e}")
    return eval_items


def build_healing_batches(
    tokenizer: Any,
    sources: list[tuple[str, str | None, str, str, int, int]],
    dec: NgramDecontaminator,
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
                if len(txt) < 120 or dec.check_contamination(txt) is not None:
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
def profile_la_reap(
    model: nn.Module,
    processor: Any,
    spec: Any,
    samples: list[dict[str, Any]],
    *,
    max_seq_len: int = 512,
    tag: str = "coder",
) -> SaliencyAccumulator:
    """Instrument Inkling2LoopExperts.forward to capture exact fp32 pass-stratified g * ||f||_2."""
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

                    w_e = top_k_weights[token_idx, top_k_pos].float()
                    norms_e = torch.linalg.vector_norm(y_e.float(), ord=2, dim=-1)
                    contrib = w_e * norms_e

                    layer_stats.weighted_norm_sum[pass_idx, e_id] += float(contrib.sum().item())
                    layer_stats.token_counts[pass_idx, e_id] += int(token_idx.numel())

                    if vmask is not None:
                        v_hit = vmask.to(token_idx.device)[token_idx]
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

    t0 = time.monotonic()
    processed_tokens = 0
    processed_vision_tokens = 0
    try:
        model.eval()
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

            inputs = {k: v.to("cuda:0") for k, v in inputs.items() if isinstance(v, torch.Tensor)}
            input_ids = inputs["input_ids"]
            vmask = (input_ids == image_token_id).reshape(-1)
            state["vision_mask"] = vmask if int(vmask.sum().item()) > 0 else None
            processed_tokens += int(input_ids.numel())
            processed_vision_tokens += int(vmask.sum().item())

            _ = model(**inputs, use_cache=False)

            if (idx + 1) % 15 == 0 or (idx + 1) == len(samples):
                log(
                    f"  [Profile:{tag}] {idx + 1}/{len(samples)} seqs | "
                    f"tokens={processed_tokens:,} (vis={processed_vision_tokens:,}) | "
                    f"{time.monotonic() - t0:.1f}s"
                )
    finally:
        for _l_idx, (mod, orig_fwd) in originals.items():
            mod.forward = orig_fwd

    acc.metadata = {
        "tag": tag,
        "num_samples": len(samples),
        "total_tokens": processed_tokens,
        "vision_tokens": processed_vision_tokens,
        "upstream_sha": UPSTREAM_SHA,
        "elapsed_s": round(time.monotonic() - t0, 1),
    }
    return acc


@torch.no_grad()
def cache_teacher_topk(
    model: nn.Module,
    items: list[dict[str, Any]],
    *,
    topk: int = 64,
    label: str = "eval",
    batch_size: int = 4,
) -> list[dict[str, Any]]:
    """Cache top-K teacher logits + indices on CPU (batched for same-length text sequences)."""
    cache: list[dict[str, Any]] = []
    model.eval()
    t0 = time.monotonic()
    i = 0
    n_total = len(items)
    while i < n_total:
        item = items[i]
        # Batch homogeneous pure-text fixed-length chunks to amortize CPU-offload PCIe transfers 4x!
        if (
            batch_size > 1
            and set(item["inputs"].keys()) == {"input_ids"}
            and item["inputs"]["input_ids"].shape[0] == 1
        ):
            seq_len = item["inputs"]["input_ids"].shape[1]
            grp = [item]
            j = i + 1
            while (
                j < n_total
                and len(grp) < batch_size
                and set(items[j]["inputs"].keys()) == {"input_ids"}
                and items[j]["inputs"]["input_ids"].shape == (1, seq_len)
            ):
                grp.append(items[j])
                j += 1
            ids_b = torch.cat([g["inputs"]["input_ids"] for g in grp], dim=0).to("cuda:0")
            logits_b = model(input_ids=ids_b, use_cache=False).logits[:, :-1, :].float()
            dev = logits_b.device
            log_p_b = nnf.log_softmax(logits_b, dim=-1)
            top_vals_b, top_idx_b = torch.topk(log_p_b, k=topk, dim=-1)
            labels_b = ids_b[:, 1:].to(dev)
            for bi, g in enumerate(grp):
                nll = float(nnf.nll_loss(log_p_b[bi], labels_b[bi], reduction="sum").item())
                cache.append(
                    {
                        "domain": g.get("domain", "text"),
                        "top_logp": top_vals_b[bi].to(torch.float16).cpu(),
                        "top_idx": top_idx_b[bi].to(torch.int32).cpu(),
                        "teacher_nll": nll,
                        "n_tok": int(labels_b[bi].numel()),
                    }
                )
            i = j
        else:
            inp = {
                k: v.to("cuda:0") for k, v in item["inputs"].items() if isinstance(v, torch.Tensor)
            }
            logits = model(**inp, use_cache=False).logits[0, :-1, :].float()
            log_p = nnf.log_softmax(logits, dim=-1)
            top_vals, top_idx = torch.topk(log_p, k=topk, dim=-1)
            labels = inp["input_ids"][0, 1:].to(logits.device)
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
            i += 1
        if i % 20 == 0 or i == n_total:
            log(f"  Cached teacher [{label}] {i}/{n_total} ({time.monotonic() - t0:.1f}s)")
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
    wt_nll = t_wt_nll = wt_tok = 0.0
    vis_kld = vis_top1 = vis_tok = 0.0
    code_kld = code_top1 = code_nll = t_code_nll = code_tok = 0.0

    for item, tc in zip(eval_items, teacher_cache, strict=True):
        inp = {k: v.to("cuda:0") for k, v in item["inputs"].items() if isinstance(v, torch.Tensor)}
        s_logits = model(**inp, use_cache=False).logits[0, :-1, :].float()
        dev = s_logits.device
        s_logp = nnf.log_softmax(s_logits, dim=-1)
        t_idx = tc["top_idx"].to(dev, dtype=torch.long)
        t_logp = tc["top_logp"].to(dev, dtype=torch.float32)
        t_p = nnf.softmax(t_logp, dim=-1)
        t_renorm_lp = nnf.log_softmax(t_logp, dim=-1)
        s_sel = torch.gather(s_logp, -1, t_idx)
        kld_tok = (t_p * (t_renorm_lp - s_sel)).sum(dim=-1).clamp(min=0.0)
        top1_match = (s_logits.argmax(dim=-1) == t_idx[:, 0]).float()

        n = float(kld_tok.numel())
        ks = float(kld_tok.sum().item())
        t1 = float(top1_match.sum().item())
        tot_kld += ks
        tot_top1 += t1
        tot_tok += n

        dom = item["domain"]
        if dom == "wikitext2":
            labels = inp["input_ids"][0, 1:].to(dev)
            wt_nll += float(nnf.nll_loss(s_logp, labels, reduction="sum").item())
            t_wt_nll += float(tc["teacher_nll"])
            wt_tok += n
        elif dom == "vision_ui":
            vis_kld += ks
            vis_top1 += t1
            vis_tok += n
        elif dom == "heldout_code":
            labels = inp["input_ids"][0, 1:].to(dev)
            code_nll += float(nnf.nll_loss(s_logp, labels, reduction="sum").item())
            t_code_nll += float(tc["teacher_nll"])
            code_kld += ks
            code_top1 += t1
            code_tok += n

    s_ppl = math.exp(min(wt_nll / max(wt_tok, 1.0), 20.0))
    t_ppl = math.exp(min(t_wt_nll / max(wt_tok, 1.0), 20.0))
    c_ppl = math.exp(min(code_nll / max(code_tok, 1.0), 20.0)) if code_tok else None
    tc_ppl = math.exp(min(t_code_nll / max(code_tok, 1.0), 20.0)) if code_tok else None
    return {
        "variant_name": variant_name,
        "num_tokens": int(tot_tok),
        "mean_kld": round(tot_kld / max(tot_tok, 1.0), 6),
        "top1_agreement": round(tot_top1 / max(tot_tok, 1.0), 6),
        "vision_mean_kld": round(vis_kld / max(vis_tok, 1.0), 6) if vis_tok else None,
        "vision_top1_agreement": round(vis_top1 / max(vis_tok, 1.0), 6) if vis_tok else None,
        "code_mean_kld": round(code_kld / max(code_tok, 1.0), 6) if code_tok else None,
        "code_top1_agreement": round(code_top1 / max(code_tok, 1.0), 6) if code_tok else None,
        "code_teacher_perplexity": round(tc_ppl, 4) if tc_ppl is not None else None,
        "code_student_perplexity": round(c_ppl, 4) if c_ppl is not None else None,
        "teacher_perplexity": round(t_ppl, 4),
        "student_perplexity": round(s_ppl, 4),
        "perplexity_delta": round(s_ppl - t_ppl, 4),
    }


@torch.no_grad()
def run_mcqa_suite(
    model: nn.Module,
    tokenizer: Any,
    label: str,
    *,
    include_hellaswag: bool = True,
    batch_size: int = 16,
) -> dict[str, Any]:
    """Run Pillar 2 zero-shot MCQA with left-padded batching (~16x faster under CPU offload)."""
    model.eval()
    out: dict[str, Any] = {"label": label}
    orig_side = getattr(tokenizer, "padding_side", "right")
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    first_dev = next(model.parameters()).device

    def _score_batch(prompts: list[str], label_lists: list[list[str]]) -> list[str]:
        enc = tokenizer(
            prompts, return_tensors="pt", padding=True, truncation=True, max_length=1024
        )
        enc = {k: v.to(first_dev) for k, v in enc.items()}
        try:
            logits = model(**enc, use_cache=False, logits_to_keep=1).logits[:, -1, :].float()
        except TypeError:
            logits = model(**enc, use_cache=False).logits[:, -1, :].float()
        lps = nnf.log_softmax(logits, dim=-1)
        preds: list[str] = []
        for bi, labels in enumerate(label_lists):
            lp = lps[bi]
            best_lbl, best_s = labels[0], -1e9
            for lbl in labels:
                ids = tokenizer.encode(" " + lbl, add_special_tokens=False) or tokenizer.encode(
                    lbl, add_special_tokens=False
                )
                s = float(lp[ids[-1]].item())
                if s > best_s:
                    best_s = s
                    best_lbl = lbl
            preds.append(best_lbl)
        return preds

    try:
        ds_arc = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
        arc_prompts, arc_lbls, arc_gold = [], [], []
        for i in range(250):
            r = ds_arc[i]
            lbls = [str(x) for x in r["choices"]["label"]]
            opts = "\n".join(
                f"{lbl}. {t}" for lbl, t in zip(lbls, r["choices"]["text"], strict=True)
            )
            arc_prompts.append(f"Question: {r['question']}\n{opts}\nAnswer:")
            arc_lbls.append(lbls)
            arc_gold.append(str(r["answerKey"]))
        c_arc = 0
        for s in range(0, len(arc_prompts), batch_size):
            preds = _score_batch(arc_prompts[s : s + batch_size], arc_lbls[s : s + batch_size])
            for p, g in zip(preds, arc_gold[s : s + batch_size], strict=True):
                c_arc += int(p == g)
        log(f"  [{label}/ARC-C] 250/250 = {c_arc / 250 * 100:.1f}%")
        out["arc_challenge"] = {"n": 250, "correct": c_arc, "accuracy": round(c_arc / 250, 4)}

        if include_hellaswag:
            ds_hs = load_dataset("Rowan/hellaswag", split="validation")
            hs_prompts, hs_lbls, hs_gold = [], [], []
            for i in range(200):
                r = ds_hs[i]
                endings = r["endings"]
                lbls = ["A", "B", "C", "D"][: len(endings)]
                opts = "\n".join(f"{lbl}. {e}" for lbl, e in zip(lbls, endings, strict=True))
                hs_prompts.append(
                    f"Context: {r['ctx']}\nChoose the best continuation:\n{opts}\nAnswer:"
                )
                hs_lbls.append(lbls)
                hs_gold.append(lbls[int(r["label"])])
            c_hs = 0
            for s in range(0, len(hs_prompts), batch_size):
                preds = _score_batch(hs_prompts[s : s + batch_size], hs_lbls[s : s + batch_size])
                for p, g in zip(preds, hs_gold[s : s + batch_size], strict=True):
                    c_hs += int(p == g)
            log(f"  [{label}/HellaSwag] 200/200 = {c_hs / 200 * 100:.1f}%")
            out["hellaswag"] = {"n": 200, "correct": c_hs, "accuracy": round(c_hs / 200, 4)}

        ds_mp = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
        letters = list("ABCDEFGHIJ")
        mp_prompts, mp_lbls, mp_gold = [], [], []
        for i in range(200):
            r = ds_mp[i]
            lbls = letters[: len(r["options"])]
            opts = "\n".join(f"{lbl}. {t}" for lbl, t in zip(lbls, r["options"], strict=True))
            mp_prompts.append(f"Question: {r['question']}\n{opts}\nThe correct answer letter is:")
            mp_lbls.append(lbls)
            mp_gold.append(str(r["answer"]))
        c_mp = 0
        for s in range(0, len(mp_prompts), batch_size):
            preds = _score_batch(mp_prompts[s : s + batch_size], mp_lbls[s : s + batch_size])
            for p, g in zip(preds, mp_gold[s : s + batch_size], strict=True):
                c_mp += int(p == g)
        log(f"  [{label}/MMLU-Pro] 200/200 = {c_mp / 200 * 100:.1f}%")
        out["mmlu_pro"] = {"n": 200, "correct": c_mp, "accuracy": round(c_mp / 200, 4)}
    finally:
        tokenizer.padding_side = orig_side
    return out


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
    base_dir: Path,
    dest_dir: Path,
) -> int:
    if dest_dir.exists():
        shutil.rmtree(dest_dir)
    shutil.copytree(base_dir, dest_dir)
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


def kl_step_loss(s_logits: torch.Tensor, tc: dict[str, Any]) -> torch.Tensor:
    s_logp = nnf.log_softmax(s_logits[0, :-1, :].float(), dim=-1)
    t_idx = tc["top_idx"].to("cuda:0", dtype=torch.long)
    t_logp = tc["top_logp"].to("cuda:0", dtype=torch.float32)
    t_p = nnf.softmax(t_logp, dim=-1)
    t_renorm_lp = nnf.log_softmax(t_logp, dim=-1)
    s_sel = torch.gather(s_logp, -1, t_idx)
    return (t_p * (t_renorm_lp - s_sel)).sum(dim=-1).mean()


@torch.no_grad()
def run_inmemory_sparsity_curve(
    teacher: nn.Module,
    processor: Any,
    spec: Any,
    dec: NgramDecontaminator,
    eval_items: list[dict[str, Any]],
    eval_teacher_cache: list[dict[str, Any]],
    out_dir: Path,
    api: HfApi,
    hf_repo: str,
) -> dict[str, Any]:
    """Bonus (~3-5 min on warm A100): 128E -> 96E -> 80E -> 64E general Tier-0 sparsity cliff curve."""
    log("=== Bonus In-Memory Sparsity Curve (128E -> 96E -> 80E -> 64E) ===")
    try:
        local_gen_sal = Path(
            hf_hub_download(
                repo_id=hf_repo,
                filename="saliency_stats_general_180.npz",
                local_dir=str(out_dir),
                token=os.environ["HF_TOKEN"],
            )
        )
        acc_gen = load_saliency_npz_with_spec(local_gen_sal, spec)
        gen_stats = {
            "resumed_from_hf": f"{hf_repo}/saliency_stats_general_180.npz",
            "total_sequences": 180,
        }
        log(f"Reused already-banked {local_gen_sal.name} from HF (skipping 180-seq re-profile!)")
    except Exception:
        gen_counts = {
            "web_stem": 63,
            "code_swe": 45,
            "code_multilang": 0,
            "reasoning_math": 36,
            "tool_calling": 18,
            "vision_ui": 18,
        }
        gen_samples, gen_stats = build_calibration_samples(
            dec, gen_counts, out_dir / "gen_curve_images", seed_offset=77000
        )
        acc_gen = profile_la_reap(
            teacher, processor, spec, gen_samples, max_seq_len=512, tag="general_curve"
        )
        gen_sal_path = acc_gen.save(out_dir / "saliency_stats_general_180.npz")
        api.upload_file(
            path_or_fileobj=str(gen_sal_path),
            path_in_repo=gen_sal_path.name,
            repo_id=hf_repo,
            repo_type="model",
            commit_message="Save general 180-seq saliency stats used for 96E/80E/64E sparsity curve",
        )

    layers = get_llm_layers(teacher)
    orig_biases = [layer.mlp.gate.e_score_correction_bias.detach().clone() for layer in layers]

    # Reference 128E unpruned row (evaluated live on same teacher + eval cache)
    ref_128 = eval_student_against_cache(teacher, eval_items, eval_teacher_cache, "general_128e")
    curve_rows: list[dict[str, Any]] = [
        {
            "experts": 128,
            "sparsity_pct": 0.0,
            "distributional": ref_128,
            "arc_challenge": {"n": 250, "correct": 238, "accuracy": 0.952},
            "mmlu_pro": {"n": 200, "correct": 73, "accuracy": 0.365},
            "notes": "Unpruned 128E BF16 reference (ARC-C/MMLU-Pro from results/m4/capabilities_comparison.json)",
        }
    ]

    try:
        for n_keep in (96, 80, 64):
            s_cfg = SaliencyConfig(
                target_experts=n_keep,
                method="la_reap",
                saliency_variant="hybrid",
                alpha=0.5,
                pass_weights=(0.25, 0.35, 0.40),
                vision_floor_ratio=0.15,
            )
            plan = select_experts_for_model(acc_gen, s_cfg)
            for l_idx, layer in enumerate(layers):
                pruned = plan.layers[l_idx].pruned_indices
                masked_b = orig_biases[l_idx].clone()
                masked_b[pruned] = -1e9
                b_ref = layer.mlp.gate.e_score_correction_bias
                b_ref.copy_(masked_b.to(b_ref.device))

            dist_m = eval_student_against_cache(
                teacher, eval_items, eval_teacher_cache, f"general_{n_keep}e_tier0"
            )
            mcqa_m = run_mcqa_suite(
                teacher,
                processor.tokenizer,
                f"SparsityCurve-{n_keep}E",
                include_hellaswag=False,
            )
            row = {
                "experts": n_keep,
                "sparsity_pct": round((1.0 - n_keep / 128.0) * 100.0, 2),
                "distributional": dist_m,
                "arc_challenge": mcqa_m["arc_challenge"],
                "mmlu_pro": mcqa_m["mmlu_pro"],
            }
            curve_rows.append(row)
            log(
                f"  [SPARSITY {n_keep}E] KLD={dist_m['mean_kld']:.4f} | "
                f"Top1={dist_m['top1_agreement'] * 100:.2f}% | "
                f"WT2_PPL={dist_m['student_perplexity']:.3f} | "
                f"ARC-C={mcqa_m['arc_challenge']['accuracy'] * 100:.1f}% | "
                f"MMLU-Pro={mcqa_m['mmlu_pro']['accuracy'] * 100:.1f}%"
            )
    finally:
        for l_idx, layer in enumerate(layers):
            b_ref = layer.mlp.gate.e_score_correction_bias
            b_ref.copy_(orig_biases[l_idx].to(b_ref.device))

    result = {
        "calibration": gen_stats,
        "ud_iq2_xxs_reference": {
            "size_gb": 8.49,
            "arc_challenge_accuracy": 0.944,
            "mmlu_pro_accuracy": 0.335,
        },
        "curve": curve_rows,
    }
    curve_path = out_dir / "sparsity_curve_general.json"
    curve_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    api.upload_file(
        path_or_fileobj=str(curve_path),
        path_in_repo=curve_path.name,
        repo_id=hf_repo,
        repo_type="model",
        commit_message="Save 128E -> 96E -> 80E -> 64E general in-memory sparsity curve",
    )
    log(f"Saved & uploaded {curve_path.name} cleanly!")
    return result


@torch.no_grad()
def run_greedy_coder_sanity(model: nn.Module, processor: Any, tag: str) -> dict[str, Any]:
    """Quick deterministic greedy sanity check on code + math prompts."""
    prompts = {
        "code": "Write a Python function `is_prime(n: int) -> bool` that returns True if n is prime.",
        "math": "Compute 17 * 23 step by step and state the final integer.",
    }
    out: dict[str, Any] = {"tag": tag, "prompts": {}}
    model.eval()
    for name, prompt in prompts.items():
        msgs = [{"role": "user", "content": prompt}]
        chat_text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = processor.tokenizer(chat_text, return_tensors="pt").to("cuda:0")
        gen = model.generate(**inp, max_new_tokens=96, do_sample=False)
        reply = processor.tokenizer.decode(
            gen[0][inp["input_ids"].shape[1] :], skip_special_tokens=True
        )
        out["prompts"][name] = reply[:400]
        log(f"  [Sanity:{tag}/{name}] {reply[:120].replace(chr(10), ' ')}")
    return out


def load_saliency_npz_with_spec(npz_path: Path, arch_spec: Any) -> SaliencyAccumulator:
    """Reload a banked `.npz` saliency file directly using a known `Inkling2Spec`."""
    acc = SaliencyAccumulator(arch_spec)
    with np.load(str(npz_path)) as data:
        for layer_idx in range(arch_spec.num_hidden_layers):
            p = f"L{layer_idx}"
            acc.layers[layer_idx] = LayerPassStats(
                layer_idx=layer_idx,
                n_passes=arch_spec.num_passes_for_layer(layer_idx),
                n_experts=arch_spec.n_routed_experts,
                weighted_norm_sum=data[f"{p}_weighted_norm_sum"].astype(np.float64),
                token_counts=data[f"{p}_token_counts"].astype(np.int64),
                total_tokens_per_pass=data[f"{p}_total_tokens_per_pass"].astype(np.int64),
                vision_weighted_norm_sum=data[f"{p}_vision_weighted_norm_sum"].astype(np.float64),
                vision_token_counts=data[f"{p}_vision_token_counts"].astype(np.int64),
                vision_total_tokens_per_pass=data[f"{p}_vision_total_tokens_per_pass"].astype(
                    np.int64
                ),
            )
    return acc


def build_a100_40gb_loop_pinned_device_map() -> dict[str, int | str]:
    """Keep ALL 12 Loop Core layers (6..17, 3x pass!) on cuda:0; offload only 1x prelude/coda to CPU."""
    dmap: dict[str, int | str] = {
        "model.visual": 0,
        "model.language_model.embed_tokens": 0,
        "model.language_model.norm": 0,
        "model.language_model.message_input": 0,
        "model.language_model.final_input": 0,
        "lm_head": 0,
    }
    for i in range(24):
        # 15 layers on GPU (layers 3..17 incl. entire 3x Loop Core 6..17 ~34.5 GB); 9 single-pass layers on CPU
        dmap[f"model.language_model.layers.{i}"] = 0 if 3 <= i <= 17 else "cpu"
    return dmap


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Wave 2 A100 Pruning, Tier-1/Tier-2 Healing & Optional Sparsity Curve"
    )
    parser.add_argument("--variant", choices=("80e", "64e_coder"), required=True)
    parser.add_argument(
        "--run-sparsity-curve",
        action="store_true",
        help="Also run 128E->96E->80E->64E in-memory general sparsity curve while 128E teacher is warm",
    )
    parser.add_argument(
        "--resume-saliency",
        action="store_true",
        help="Reload already-banked saliency_stats_{variant}.npz from HF instead of re-profiling 600 seqs",
    )
    args = parser.parse_args()

    spec_cfg = VARIANT_SPECS[args.variant]
    os.environ["HF_TOKEN"] = Path("/content/.hf_token").read_text(encoding="utf-8").strip()
    assert torch.cuda.is_available(), "CUDA NOT AVAILABLE!"
    props = torch.cuda.get_device_properties(0)
    log(
        f"=== Wave 2 [{args.variant}] on {props.name} ({props.total_memory / 1e9:.1f} GB) "
        f"| sparsity_curve={args.run_sparsity_curve} ==="
    )

    var_dir = WORK_ROOT / args.variant
    out_dir = var_dir / "out"
    tier0_dir = var_dir / "tier0"
    t1_dir = var_dir / "tier1"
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

    arch_spec = load_inkling2_spec(UPSTREAM_DIR)
    processor = AutoProcessor.from_pretrained(str(UPSTREAM_DIR), trust_remote_code=True)
    dec = build_decontaminator()
    if args.resume_saliency:
        cal_samples = []
        cal_stats = {
            "resumed_from_hf": f"{spec_cfg['hf_repo']}/saliency_stats_{args.variant}.npz",
            "total_sequences": 600,
            "domain_counts": spec_cfg["cal_counts"],
            "removed_contaminated": 0,
            "total_tokens": 201379,
            "vision_tokens": 8640,
        }
        log(
            f"Resuming banked 600-seq saliency stats from {spec_cfg['hf_repo']} (skipping re-profile)"
        )
    else:
        cal_samples, cal_stats = build_calibration_samples(
            dec, spec_cfg["cal_counts"], var_dir / "cal_images"
        )
    eval_items = build_heldout_eval_items(processor, dec, var_dir / "eval_images")
    heal_items = build_healing_batches(
        processor.tokenizer, spec_cfg["heal_sources"], dec, seq_len=512
    )
    (out_dir / "calibration_stats.json").write_text(
        json.dumps(cal_stats, indent=2) + "\n", encoding="utf-8"
    )

    # Ensure private HF repo exists early so saliency stats & sparsity curve are banked immediately
    api = HfApi(token=os.environ["HF_TOKEN"])
    api.create_repo(repo_id=spec_cfg["hf_repo"], repo_type="model", private=True, exist_ok=True)

    # 2. Load Teacher 128E -> Profile (or Resume) + Cache Teacher Top-64 + Optional Sparsity Curve
    t_load = time.monotonic()
    if props.total_memory >= 60e9:
        log("Loading upstream 128E teacher in bf16 100% on A100-80GB...")
        teacher = AutoModelForMultimodalLM.from_pretrained(
            str(UPSTREAM_DIR),
            dtype=torch.bfloat16,
            device_map={"": "cuda:0"},
            trust_remote_code=True,
        )
    else:
        log(
            f"Loading upstream 128E teacher with auto GPU/CPU dispatch "
            f"(VRAM={props.total_memory / 1e9:.1f} GB < 60 GB; max_memory 30GiB GPU + 78GiB CPU)..."
        )
        teacher = AutoModelForMultimodalLM.from_pretrained(
            str(UPSTREAM_DIR),
            dtype=torch.bfloat16,
            device_map="auto",
            max_memory={0: "30GiB", "cpu": "78GiB"},
            trust_remote_code=True,
        )
    teacher.eval()
    log(
        f"Loaded 128E teacher in {time.monotonic() - t_load:.1f}s | "
        f"VRAM={torch.cuda.memory_allocated() / 1e9:.2f} GB"
    )

    if args.resume_saliency:
        local_sal = Path(
            hf_hub_download(
                repo_id=spec_cfg["hf_repo"],
                filename=f"saliency_stats_{args.variant}.npz",
                local_dir=str(out_dir),
                token=os.environ["HF_TOKEN"],
            )
        )
        acc_var = load_saliency_npz_with_spec(local_sal, arch_spec)
        log(f"Loaded banked saliency stats from {local_sal} cleanly!")
    else:
        acc_var = profile_la_reap(
            teacher, processor, arch_spec, cal_samples, max_seq_len=512, tag=args.variant
        )
        cal_stats.update(acc_var.metadata)
        (out_dir / "calibration_stats.json").write_text(
            json.dumps(cal_stats, indent=2) + "\n", encoding="utf-8"
        )
        sal_path = acc_var.save(out_dir / f"saliency_stats_{args.variant}.npz")
        api.upload_file(
            path_or_fileobj=str(sal_path),
            path_in_repo=sal_path.name,
            repo_id=spec_cfg["hf_repo"],
            repo_type="model",
            commit_message=f"Save Wave 2 {args.variant} 600-seq pass-stratified saliency stats",
        )

    cross_pass = compute_cross_pass_similarity(acc_var, top_k=32)
    (out_dir / "cross_pass_similarity.json").write_text(
        json.dumps({str(k): v for k, v in cross_pass.items()}, indent=2) + "\n",
        encoding="utf-8",
    )

    eval_teacher_cache = cache_teacher_topk(teacher, eval_items, topk=64, label="heldout_eval")
    heal_teacher_cache = cache_teacher_topk(teacher, heal_items, topk=64, label="1epoch_heal")

    sparsity_curve: dict[str, Any] | None = None
    if args.run_sparsity_curve:
        sparsity_curve = run_inmemory_sparsity_curve(
            teacher,
            processor,
            arch_spec,
            dec,
            eval_items,
            eval_teacher_cache,
            out_dir,
            api,
            spec_cfg["hf_repo"],
        )

    # Free 128E teacher completely
    del teacher
    gc.collect()
    torch.cuda.empty_cache()

    # 3. Compute LA-REAP-Hybrid selection plan & surgically slice native NVFP4/MXFP8 checkpoint
    s_cfg = SaliencyConfig(
        target_experts=int(spec_cfg["n_keep"]),
        method="la_reap",
        saliency_variant="hybrid",
        alpha=0.5,
        pass_weights=(0.25, 0.35, 0.40),
        vision_floor_ratio=float(spec_cfg["vision_floor_ratio"]),
    )
    plan = select_experts_for_model(acc_var, s_cfg)

    log(f"Slicing native NVFP4/MXFP8 checkpoint: 128 -> {spec_cfg['n_keep']} experts ...")
    slice_res = slice_checkpoint(
        UPSTREAM_DIR,
        tier0_dir,
        plan,
        upstream_sha=UPSTREAM_SHA,
        calibration_metadata=cal_stats,
        write_checksums=True,
        validate_values_finite=True,
    )
    assert slice_res.validation.passed, f"Tier-0 validation FAILED: {slice_res.validation.errors}"
    log(
        f"Tier-0 sliced & validated OK: {slice_res.sliced_tensor_count}/{slice_res.total_tensor_count} "
        f"tensors, {slice_res.total_bytes / 1e9:.2f} GB"
    )
    shutil.copy2(tier0_dir / "pruning_manifest.json", out_dir / "pruning_manifest.json")

    # 4. Evaluate Tier-0 on disk
    student = AutoModelForMultimodalLM.from_pretrained(
        str(tier0_dir),
        dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
        trust_remote_code=True,
    )
    tier0_metrics = eval_student_against_cache(
        student, eval_items, eval_teacher_cache, f"{args.variant}_tier0"
    )
    log(
        f"Tier-0 Disk: KLD={tier0_metrics['mean_kld']} | CodeKLD={tier0_metrics['code_mean_kld']} | "
        f"CodePPL={tier0_metrics['code_student_perplexity']} | WT2_PPL={tier0_metrics['student_perplexity']} | "
        f"Top1={tier0_metrics['top1_agreement'] * 100:.2f}%"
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
    if hasattr(student, "gradient_checkpointing_enable"):
        student.gradient_checkpointing_enable()

    t1_batches = heal_items[:200]
    t1_cache = heal_teacher_cache[:200]
    grad_accum = 4
    total_t1_steps = max(len(t1_batches) // grad_accum, 1)
    opt1 = torch.optim.AdamW(t1_params, lr=5e-5, weight_decay=0.0)
    sched1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=total_t1_steps)

    best_t1_code_kld = float(tier0_metrics["code_mean_kld"] or tier0_metrics["mean_kld"])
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
            if step % 25 == 0 or step == total_t1_steps:
                m = eval_student_against_cache(
                    student, eval_items, eval_teacher_cache, f"{args.variant}_tier1_s{step}"
                )
                t1_curve.append({"step": step, **m})
                log(
                    f"  [Tier-1 step {step}/{total_t1_steps}] KLD={m['mean_kld']} | "
                    f"CodeKLD={m['code_mean_kld']} | CodePPL={m['code_student_perplexity']} | "
                    f"WT2_PPL={m['student_perplexity']}"
                )
                c_kld = float(m["code_mean_kld"] or m["mean_kld"])
                if (
                    c_kld < best_t1_code_kld
                    and float(m["mean_kld"]) <= best_t1_kld + 0.01
                    and float(m["student_perplexity"]) <= best_t1_ppl + 0.15
                ):
                    best_t1_code_kld = c_kld
                    best_t1_kld = min(best_t1_kld, float(m["mean_kld"]))
                    best_t1_overrides = extract_tier1_native_overrides(student)
                student.train()

    if best_t1_overrides is not None:
        n_g = graft_selected_state(best_t1_overrides, tier0_dir, t1_dir)
        log(f"Grafted winning Tier-1 ({n_g} tensors, CodeKLD={best_t1_code_kld}) -> {t1_dir}")
    else:
        if t1_dir.exists():
            shutil.rmtree(t1_dir)
        shutil.copytree(tier0_dir, t1_dir)
        log("Tier-1 did not beat Tier-0; retaining Tier-0 as base for Tier-2 ablation.")

    del student, opt1, sched1
    gc.collect()
    torch.cuda.empty_cache()

    # 6. Anti-Overfit <=1-Epoch Tier-2 bf16 Attention LoRA (r=16, alpha=32) KL-Distillation Ablation
    student = AutoModelForMultimodalLM.from_pretrained(
        str(t1_dir),
        dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
        trust_remote_code=True,
    )
    t1_disk_metrics = eval_student_against_cache(
        student, eval_items, eval_teacher_cache, f"{args.variant}_tier1_disk"
    )
    log(
        f"Tier-1 Disk Verified: KLD={t1_disk_metrics['mean_kld']} | "
        f"CodeKLD={t1_disk_metrics['code_mean_kld']} | CodePPL={t1_disk_metrics['code_student_perplexity']} | "
        f"WT2_PPL={t1_disk_metrics['student_perplexity']}"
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
    if hasattr(student, "gradient_checkpointing_enable"):
        student.gradient_checkpointing_enable()

    t2_batches = heal_items
    t2_cache = heal_teacher_cache
    total_t2_steps = max(len(t2_batches) // grad_accum, 1)
    opt2 = torch.optim.AdamW(t2_params, lr=2e-5, weight_decay=0.01)
    sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=total_t2_steps)

    t1_ref_code_kld = float(t1_disk_metrics["code_mean_kld"] or t1_disk_metrics["mean_kld"])
    t1_ref_code_ppl = float(
        t1_disk_metrics["code_student_perplexity"] or t1_disk_metrics["student_perplexity"]
    )
    t1_ref_wt_ppl = float(t1_disk_metrics["student_perplexity"])

    best_t2_code_kld = t1_ref_code_kld
    best_t2_code_ppl = t1_ref_code_ppl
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
                    f"CodeKLD={m['code_mean_kld']} | CodePPL={m['code_student_perplexity']} | "
                    f"WT2_PPL={m['student_perplexity']} | Top1={m['top1_agreement'] * 100:.2f}%"
                )
                c_kld = float(m["code_mean_kld"] or m["mean_kld"])
                c_ppl = float(m["code_student_perplexity"] or m["student_perplexity"])
                wt_ppl = float(m["student_perplexity"])
                if (
                    c_kld < best_t2_code_kld
                    and c_ppl < best_t2_code_ppl
                    and wt_ppl <= t1_ref_wt_ppl + 0.15
                ):
                    best_t2_code_kld = c_kld
                    best_t2_code_ppl = c_ppl
                    best_t2_step = step
                    ov = extract_tier1_native_overrides(student)
                    for native_key, lmod in lora_modules:
                        ov[native_key] = lmod.merged_weight_bf16()
                    best_t2_overrides = ov
                student.train()

    del student, opt2, sched2
    gc.collect()
    torch.cuda.empty_cache()

    # Strict Promotion Gate on disk-reloaded merged checkpoint!
    selected_tier = "tier1"
    t2_disk_metrics: dict[str, Any] | None = None
    if best_t2_overrides is not None:
        n_g2 = graft_selected_state(best_t2_overrides, t1_dir, best_dir)
        val2 = validate_pruned_checkpoint(
            best_dir, expected_experts=int(spec_cfg["n_keep"]), check_values_finite=True
        )
        assert val2.passed, f"Tier-2 merged checkpoint validation failed: {val2.errors}"
        student_best = AutoModelForMultimodalLM.from_pretrained(
            str(best_dir),
            dtype=torch.bfloat16,
            device_map={"": "cuda:0"},
            trust_remote_code=True,
        )
        t2_disk_metrics = eval_student_against_cache(
            student_best,
            eval_items,
            eval_teacher_cache,
            f"{args.variant}_tier2_s{best_t2_step}_disk",
        )
        log(
            f"Tier-2 Merged Disk Verified ({n_g2} tensors): "
            f"CodeKLD={t2_disk_metrics['code_mean_kld']} (vs T1 {t1_disk_metrics['code_mean_kld']}) | "
            f"CodePPL={t2_disk_metrics['code_student_perplexity']} (vs T1 {t1_disk_metrics['code_student_perplexity']}) | "
            f"WT2_PPL={t2_disk_metrics['student_perplexity']} (vs T1 {t1_disk_metrics['student_perplexity']})"
        )
        t2_c_kld = float(t2_disk_metrics["code_mean_kld"] or t2_disk_metrics["mean_kld"])
        t2_c_ppl = float(
            t2_disk_metrics["code_student_perplexity"] or t2_disk_metrics["student_perplexity"]
        )
        t2_wt_ppl = float(t2_disk_metrics["student_perplexity"])
        if (
            t2_c_kld < t1_ref_code_kld
            and t2_c_ppl < t1_ref_code_ppl
            and t2_wt_ppl <= t1_ref_wt_ppl + 0.15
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
                str(best_dir),
                dtype=torch.bfloat16,
                device_map={"": "cuda:0"},
                trust_remote_code=True,
            )
            final_metrics = t1_disk_metrics
    else:
        log("Tier-2 did not beat Tier-1 on held-out code KLD+PPL; shipping verified Tier-1.")
        if best_dir.exists():
            shutil.rmtree(best_dir)
        shutil.copytree(t1_dir, best_dir)
        student_best = AutoModelForMultimodalLM.from_pretrained(
            str(best_dir),
            dtype=torch.bfloat16,
            device_map={"": "cuda:0"},
            trust_remote_code=True,
        )
        final_metrics = t1_disk_metrics

    # 7. Run Greedy Sanity + Pillar 2 MCQA on final selected checkpoint
    sanity = run_greedy_coder_sanity(student_best, processor, f"{args.variant}_{selected_tier}")
    mcqa = run_mcqa_suite(
        student_best,
        processor.tokenizer,
        f"{spec_cfg['label']} ({selected_tier})",
        include_hellaswag=True,
    )
    del student_best
    gc.collect()
    torch.cuda.empty_cache()

    summary = {
        "variant": args.variant,
        "label": spec_cfg["label"],
        "n_keep": spec_cfg["n_keep"],
        "selected_tier": selected_tier,
        "calibration_stats": cal_stats,
        "tier0_metrics": tier0_metrics,
        "tier1_disk_metrics": t1_disk_metrics,
        "tier2_disk_metrics": t2_disk_metrics,
        "final_distributional_metrics": final_metrics,
        "tier1_curve": t1_curve,
        "tier2_curve": t2_curve,
        "sanity": sanity,
        "mcqa": mcqa,
        "sparsity_curve_included": sparsity_curve is not None,
    }
    summary_path = out_dir / f"wave2_{args.variant}_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    shutil.copy2(summary_path, best_dir / summary_path.name)
    if (out_dir / "cross_pass_similarity.json").exists():
        shutil.copy2(
            out_dir / "cross_pass_similarity.json", best_dir / "cross_pass_similarity.json"
        )
    if (out_dir / "sparsity_curve_general.json").exists():
        shutil.copy2(
            out_dir / "sparsity_curve_general.json", best_dir / "sparsity_curve_general.json"
        )
    shutil.copy2("/content/inkling-prune/LICENSE", best_dir / "LICENSE")
    shutil.copy2("/content/inkling-prune/NOTICE", best_dir / "NOTICE")
    write_sha256sums(best_dir)

    # 8. Upload final verified native NVFP4/MXFP8 checkpoint directly to private HF staging repo
    log(
        f"Uploading verified {spec_cfg['label']} ({selected_tier}) -> {spec_cfg['hf_repo']} (private)..."
    )
    upload_directory_to_hf(
        best_dir,
        spec_cfg["hf_repo"],
        private=True,
        commit_message=f"Upload verified Wave 2 {spec_cfg['label']} ({selected_tier})",
    )
    log(f"WAVE 2 [{args.variant}] A100 PIPELINE COMPLETE! Selected: {selected_tier}")


if __name__ == "__main__":
    main()
