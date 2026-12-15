"""Phase 2 (`v2.0.0` `LA-Quant`) — Loop-Aware Sensitivity Profiling, MCKP Allocation & Pre-Tuning GGUFs.

Runs on Colab A100 80 GB (budget cap <= 18 Colab units, ~45-55 min total):
1. Builds 13-gram-decontaminated multimodal + coding + math + tool + chat calibration corpora
   (strictly decontaminated against GSM8K, HumanEval-164, MBPP, ARC-C, MMLU-Pro, IFEval,
   MATH-500, Playwright UI prompts, and our held-out 64 `open-perfectblend` OOD KLD prompts).
2. Generates original 128E teacher replies & caches top-256 teacher logprobs on:
   - `ood_perfectblend_64` (64 out-of-domain prompts from `mlabonne/open-perfectblend`,
     directly comparable to Ora Computing's OOD KLD benchmark!)
   - `vision_ui_12` (12 held-out multimodal UI grounding screenshots)
   - `heldout_code_16` (16 held-out Python/SWE sequences)
3. Profiles pass-stratified Loop-Aware + Multimodal Vision sensitivity on original 128E
   `thinkingmachines/Inkling-2-Mini` and solves exact MCKP for:
   - `LA-Quant-2.6bpw` (<= 8.45 GB, loop_aware=True, vision_aware=True)
   - `LA-Quant-2.4bpw` (<= 7.75 GB, loop_aware=True, vision_aware=True)
   - `ablation_loop_agnostic_2.6bpw` (loop_aware=False) & `ablation_text_only_2.6bpw` (vision_aware=False)
4. Generates decontaminated multimodal `imatrix_multimodal_v200.gguf` and mainline `llama-quantize`
   base GGUFs (`Inkling-2-Mini-LA-Quant-2.6bpw-base.gguf`, `Inkling-2-Mini-LA-Quant-2.4bpw-base.gguf`).
5. Evaluates exact paired held-out OOD KLD & Vision KLD across Unsloth (`UD-IQ2_XXS`, `UD-IQ1_S`),
   Ora (`2.6bpw`, `2.4bpw`), and `LA-Quant` (`2.6bpw-base`, `2.4bpw-base`) on the exact same harness.
6. Checkpoints all tables, prompts, imatrix, and base GGUFs to private HF staging repo.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import torch
import torch.nn as nn
import torch.nn.functional as nnf
from datasets import load_dataset
from huggingface_hub import HfApi, hf_hub_download, snapshot_download
from PIL import Image
from scripts.colab_wave2_a100 import (
    UPSTREAM_REPO,
    UPSTREAM_SHA,
    _collect_streaming_texts,
    build_decontaminator,
    get_llm_layers,
)
from scripts.colab_wave2_gguf_l4 import _native_completion, setup_llama_toolchain
from transformers import AutoModelForMultimodalLM, AutoProcessor

from inkling_prune.arch.inkling2 import LoopPassTracker, load_inkling2_spec
from inkling_prune.calibration.decontaminate import NgramDecontaminator
from inkling_prune.calibration.loader import generate_synthetic_ui_image
from inkling_prune.gguf.sanity import DEFAULT_GREEDY_PROMPTS, run_llama_cli_sanity
from inkling_prune.pruning.manifest import write_sha256sums
from inkling_prune.quant.allocator import (
    ORA_GATE_UP_CANDIDATES,
    AllocationResult,
    LoopAwareWeightingConfig,
    QuantOption,
    TensorSensitivity,
    compute_loop_aware_multiplier,
    simulate_quant_error,
    solve_mckp,
    tensor_quant_bytes,
)
from inkling_prune.quant.gguf_blocks import index_gguf_file, upgrade_q2_0_tensors_in_gguf
from inkling_prune.quant.inkling2_adapter import (
    _materialize_param,
    attach_gguf_scales_to_hf_inkling2,
    load_gguf_weights_into_hf_inkling2,
)

WORK_ROOT = Path("/content/v200_phase2")
UPSTREAM_DIR = Path("/content/upstream_inkling2")
DEFAULT_STAGING_REPO = "saimcodes/Inkling-2-Mini-LA-Quant-GGUF"

# Exact budgets matching Gate 0 targets (bytes, decimal GB)
BUDGET_2_6BPW_BYTES = 8_445_000_000  # <= 8.45 GB (beats Ora 8.449 GB & Unsloth 8.486 GB)
BUDGET_2_4BPW_BYTES = 7_745_000_000  # <= 7.75 GB (beats Ora 7.76 GB & Unsloth 7.76 GB)
# Non-expert + metadata + alignment overhead observed in Phase 0 forensics (~1.236 GB)
FIXED_NON_EXPERT_OVERHEAD_BYTES = 1_240_000_000


def log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S", time.gmtime())
    print(f"[{ts} UTC] [v200-Phase2] {msg}", flush=True)


def build_v200_decontaminator(ood_prompts: list[str]) -> NgramDecontaminator:
    """Extend base 13-gram decontaminator with IFEval, MATH-500, and our 64 OOD KLD prompts."""
    dec = build_decontaminator()
    for bname, ds_name, cfg, split, field in (
        ("ifeval", "google/IFEval", None, "train", "prompt"),
        ("math500", "HuggingFaceH4/MATH-500", None, "test", "problem"),
    ):
        try:
            ds = load_dataset(ds_name, cfg, split=split)
            texts = [str(row.get(field, "")) for row in ds if row.get(field)]
            added = dec.add_benchmark_texts(bname, texts)
            log(f"  Indexed {added} items for {bname} ({ds_name})")
        except Exception as exc:
            log(f"  [WARN] Could not index {bname} ({ds_name}): {exc}")
    added_ood = dec.add_benchmark_texts("ood_perfectblend_64", ood_prompts)
    log(f"  Indexed {added_ood} held-out OOD open-perfectblend prompts for 0-leak decontamination")
    return dec


def sample_ood_perfectblend_prompts(n: int = 64, seed: int = 2026) -> list[dict[str, Any]]:
    """Deterministically sample `n` diverse prompts from `mlabonne/open-perfectblend`."""
    log(f"Sampling {n} OOD prompts from mlabonne/open-perfectblend (seed={seed})...")
    ds = load_dataset("mlabonne/open-perfectblend", split="train", streaming=True)
    rng = np.random.default_rng(seed)
    pool: list[dict[str, Any]] = []
    for idx, row in enumerate(ds):
        convs = row.get("conversations", [])
        if not isinstance(convs, list) or not convs:
            continue
        first = convs[0]
        prompt = str(first.get("value", "") if isinstance(first, dict) else first).strip()
        if 40 <= len(prompt) <= 1800:
            pool.append({"idx": idx, "prompt": prompt})
        if len(pool) >= n * 8:
            break
    chosen_ids = sorted(rng.choice(len(pool), size=min(n, len(pool)), replace=False).tolist())
    selected = [
        {"id": f"ood_{i:02d}", "source_idx": pool[c]["idx"], "prompt": pool[c]["prompt"]}
        for i, c in enumerate(chosen_ids)
    ]
    assert len(selected) == n, f"Expected {n} OOD prompts, got {len(selected)}"
    return selected


def _wait_for_llama_server(base_url: str, timeout_s: float = 240.0) -> None:
    import urllib.request

    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"{base_url}/health", timeout=5) as resp:
                if resp.status == 200:
                    return
        except Exception:
            pass
        time.sleep(2.0)
    raise TimeoutError(f"llama-server did not become healthy at {base_url} within {timeout_s}s")


def _auto_ngl_for_gguf(gguf_path: Path) -> int:
    """Choose `-ngl` safely so 22.9 GB `base_auto.gguf` fits cleanly on L4 24 GB without CUDA OOM."""
    vram_bytes = torch.cuda.get_device_properties(0).total_memory
    file_bytes = gguf_path.stat().st_size
    if file_bytes + 3_000_000_000 <= vram_bytes:
        return 99
    # On L4 24 GB, blk.0..19 are compact NVFP4 (~16 GB) while blk.20..23 are BF16 (~6.8 GB)
    return 18


def generate_teacher_ood_replies_via_llama(
    llama_bin_dir: Path,
    base_auto_gguf: Path,
    processor: Any,
    ood_prompts: list[dict[str, Any]],
    *,
    max_new_tokens: int = 256,
) -> list[dict[str, Any]]:
    """Generate greedy OOD replies via `llama-server` on lossless `base_auto.gguf`."""
    tok = processor.tokenizer
    port = 8096
    base_url = f"http://127.0.0.1:{port}"
    log_p = WORK_ROOT / "llama_teacher_ood.log"
    ngl = _auto_ngl_for_gguf(base_auto_gguf)
    cmd = [
        str(llama_bin_dir / "llama-server"),
        "-m",
        str(base_auto_gguf),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "-ngl",
        str(ngl),
        "-c",
        "4096",
        "-np",
        "1",
        "-ctk",
        "q8_0",
        "-ctv",
        "q8_0",
    ]
    log(
        f"Starting llama-server (-ngl {ngl}) on lossless {base_auto_gguf.name} for OOD reply generation..."
    )
    replies: list[dict[str, Any]] = []
    t0 = time.monotonic()
    with log_p.open("w", encoding="utf-8") as fh:
        proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT)
        try:
            _wait_for_llama_server(base_url, timeout_s=300.0)
            for i, item in enumerate(ood_prompts):
                reply_text, _ = _native_completion(
                    base_url,
                    item["prompt"],
                    effort="none",
                    n_predict=max_new_tokens,
                )
                prompt_str = (
                    "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
                    f"<|message_user|><|content_text|>{item['prompt']}<|end_message|>"
                    "<|message_model|><|content_text|>"
                )
                prompt_ids = tok.encode(prompt_str, add_special_tokens=False)[:1024]
                reply_ids = tok.encode(reply_text, add_special_tokens=False)[:max_new_tokens]
                if not reply_ids:
                    reply_ids = [int(tok.eos_token_id or 2)]
                replies.append(
                    {
                        **item,
                        "prompt_len": len(prompt_ids),
                        "reply_len": len(reply_ids),
                        "full_ids": prompt_ids + reply_ids,
                        "reply_text": reply_text,
                    }
                )
                if (i + 1) % 8 == 0 or (i + 1) == len(ood_prompts):
                    log(
                        f"  Generated teacher OOD replies (GPU): {i + 1}/{len(ood_prompts)} "
                        f"(last_reply={len(reply_ids)} tok, {time.monotonic() - t0:.1f}s)"
                    )
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except Exception:
                proc.kill()
            time.sleep(2.0)
    return replies


@torch.no_grad()
def generate_teacher_ood_replies(
    model: nn.Module,
    processor: Any,
    ood_prompts: list[dict[str, Any]],
    *,
    max_new_tokens: int = 256,
) -> list[dict[str, Any]]:
    """Generate greedy replies from original 128E teacher so KLD is measured on model-generated text."""
    tok = processor.tokenizer
    model.eval()
    replies: list[dict[str, Any]] = []
    t0 = time.monotonic()
    for i, item in enumerate(ood_prompts):
        msgs = [{"role": "user", "content": item["prompt"]}]
        try:
            chat_txt = processor.apply_chat_template(
                msgs,
                tokenize=False,
                add_generation_prompt=True,
                reasoning_effort=0,
            )
        except TypeError:
            chat_txt = processor.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True
            )
        enc = tok(chat_txt, return_tensors="pt", truncation=True, max_length=1024).to("cuda:0")
        prompt_len = int(enc["input_ids"].shape[1])
        gen = model.generate(  # type: ignore[operator]
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
        )
        full_ids = gen[0].detach().cpu().tolist()
        reply_ids = full_ids[prompt_len:]
        reply_text = tok.decode(reply_ids, skip_special_tokens=False)
        replies.append(
            {
                **item,
                "prompt_len": prompt_len,
                "reply_len": len(reply_ids),
                "full_ids": full_ids,
                "reply_text": reply_text,
            }
        )
        if (i + 1) % 8 == 0 or (i + 1) == len(ood_prompts):
            log(
                f"  Generated teacher OOD replies: {i + 1}/{len(ood_prompts)} "
                f"(last_reply={len(reply_ids)} tok, {time.monotonic() - t0:.1f}s)"
            )
    return replies


@torch.no_grad()
def build_eval_teacher_cache(
    model: nn.Module,
    processor: Any,
    ood_replies: list[dict[str, Any]],
    dec: NgramDecontaminator,
    image_dir: Path,
    *,
    top_k: int = 256,
) -> list[dict[str, Any]]:
    """Cache top-K teacher logprobs on OOD replies (reply tokens only), Vision UI, and Held-out Code."""
    tok = processor.tokenizer
    eval_items: list[dict[str, Any]] = []

    # 1. OOD open-perfectblend 64 replies (score ONLY the reply tokens, matching Ora's methodology!)
    for rec in ood_replies:
        ids = torch.tensor([rec["full_ids"]], dtype=torch.long)
        eval_items.append(
            {
                "id": rec["id"],
                "domain": "ood_perfectblend",
                "score_start": max(0, int(rec["prompt_len"]) - 1),
                "inputs": {"input_ids": ids},
            }
        )

    # 2. Held-out Vision UI screenshots (12 images, disjoint seeds 99000..99011)
    image_dir.mkdir(parents=True, exist_ok=True)
    for i in range(12):
        img_p, prompt = generate_synthetic_ui_image(
            image_dir / f"eval_ui_{i:03d}.png", seed=99000 + i, width=640, height=360
        )
        img = Image.open(img_p).convert("RGB")
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
        txt = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        proc_out = processor(text=[txt], images=[img], return_tensors="pt")
        # Score only post-image text tokens (avoid scoring unconstrained visual patch placeholders)
        image_token_id = int(getattr(model.config, "image_token_id", 200054))
        ids_1d = proc_out["input_ids"][0]
        img_pos = (ids_1d == image_token_id).nonzero(as_tuple=False).reshape(-1)
        vis_start = int(img_pos[-1].item()) + 1 if img_pos.numel() > 0 else 0
        if vis_start >= int(ids_1d.numel()) - 2:
            vis_start = 0
        eval_items.append(
            {
                "id": f"vision_ui_{i:02d}",
                "domain": "vision_ui",
                "score_start": vis_start,
                "inputs": dict(proc_out),
            }
        )

    # 3. Held-out Code (16 sequences, skip_n=5000 strictly disjoint from calibration)
    code_texts, _ = _collect_streaming_texts(
        "nvidia/OpenCodeInstruct",
        None,
        "train",
        "output",
        40,
        dec,
        skip_n=5000,
        min_chars=1500,
    )
    code_added = 0
    for txt in code_texts:
        ids_list = tok.encode(txt[:4500], add_special_tokens=False)[:512]
        if len(ids_list) == 512:
            eval_items.append(
                {
                    "id": f"heldout_code_{code_added:02d}",
                    "domain": "heldout_code",
                    "score_start": 0,
                    "inputs": {"input_ids": torch.tensor([ids_list], dtype=torch.long)},
                }
            )
            code_added += 1
            if code_added >= 16:
                break

    log(f"Caching top-{top_k} teacher logprobs across {len(eval_items)} held-out eval items...")
    model.eval()
    cached: list[dict[str, Any]] = []
    t0 = time.monotonic()
    for idx, item in enumerate(eval_items):
        dev_in = {
            k: v.to("cuda:0") for k, v in item["inputs"].items() if isinstance(v, torch.Tensor)
        }
        logits = model(**dev_in, use_cache=False).logits[0].float()  # [T, V]
        start = int(item["score_start"])
        sliced = logits[start:]
        lp = nnf.log_softmax(sliced, dim=-1)
        k = min(top_k, lp.shape[-1])
        vals, idxs = torch.topk(lp, k=k, dim=-1)
        cached.append(
            {
                "id": item["id"],
                "domain": item["domain"],
                "score_start": start,
                "inputs": item["inputs"],
                "topk_indices": idxs.cpu().to(torch.int32),
                "topk_logprobs": vals.cpu().to(torch.float16),
            }
        )
        if (idx + 1) % 16 == 0 or (idx + 1) == len(eval_items):
            log(f"  Cached teacher eval {idx + 1}/{len(eval_items)} ({time.monotonic() - t0:.1f}s)")
    return cached


def _load_inkling2_model(model_dir: Path) -> nn.Module:
    """Load Inkling-2-Mini cleanly on A100 80 GB, A100 40 GB, or L4 24 GB."""
    assert torch.cuda.is_available(), "CUDA NOT AVAILABLE!"
    props = torch.cuda.get_device_properties(0)
    if props.total_memory >= 60e9:
        log(f"Loading Inkling-2-Mini 100% on {props.name} ({props.total_memory / 1e9:.1f} GB)...")
        m = AutoModelForMultimodalLM.from_pretrained(
            str(model_dir),
            dtype=torch.bfloat16,
            device_map={"": "cuda:0"},
            trust_remote_code=True,
        )
    else:
        gpu_gib = max(14, int(props.total_memory / (1024**3)) - 7)
        avail_ram_gib = int(psutil.virtual_memory().available / (1024**3))
        cpu_gib = (
            min(34, max(24, avail_ram_gib - 14))
            if avail_ram_gib < 64
            else max(36, avail_ram_gib - 8)
        )
        offload_dir = WORK_ROOT / "hf_offload"
        offload_dir.mkdir(parents=True, exist_ok=True)
        log(
            f"Loading Inkling-2-Mini with auto GPU/CPU dispatch on {props.name} "
            f"(VRAM={props.total_memory / 1e9:.1f} GB -> {gpu_gib}GiB GPU + {cpu_gib}GiB CPU)..."
        )
        m = AutoModelForMultimodalLM.from_pretrained(
            str(model_dir),
            dtype=torch.bfloat16,
            device_map="auto",
            max_memory={0: f"{gpu_gib}GiB", "cpu": f"{cpu_gib}GiB"},
            offload_folder=str(offload_dir),
            trust_remote_code=True,
        )
    m.eval()
    return m


@torch.no_grad()
def evaluate_model_on_teacher_cache(
    model: nn.Module,
    teacher_cache: list[dict[str, Any]],
    *,
    label: str,
) -> dict[str, Any]:
    """Compute exact per-item and per-domain forward KLD against cached teacher top-K logprobs."""
    model.eval()
    per_item: dict[str, dict[str, Any]] = {}
    by_domain: dict[str, list[float]] = {}
    t0 = time.monotonic()

    for idx, rec in enumerate(teacher_cache):
        dev_in = {
            k: v.to("cuda:0") for k, v in rec["inputs"].items() if isinstance(v, torch.Tensor)
        }
        logits = model(**dev_in, use_cache=False).logits[0].float()
        start = int(rec["score_start"])
        s_lp_full = nnf.log_softmax(logits[start:], dim=-1)
        out_dev = s_lp_full.device
        t_idx = rec["topk_indices"].to(out_dev, dtype=torch.long)
        t_lp = rec["topk_logprobs"].to(out_dev, dtype=torch.float32)

        s_topk_lp = torch.gather(s_lp_full, dim=-1, index=t_idx)
        t_p = nnf.softmax(t_lp, dim=-1)
        t_renorm = nnf.log_softmax(t_lp, dim=-1)
        kl_tok = (t_p * (t_renorm - s_topk_lp)).sum(dim=-1)
        mean_kl = float(kl_tok.mean().item())
        top1 = float((s_lp_full.argmax(dim=-1) == t_idx[:, 0]).float().mean().item())

        per_item[rec["id"]] = {
            "domain": rec["domain"],
            "n_tokens": int(kl_tok.numel()),
            "kld": round(mean_kl, 6),
            "top1": round(top1, 5),
        }
        by_domain.setdefault(rec["domain"], []).append(mean_kl)

        if (idx + 1) % 32 == 0 or (idx + 1) == len(teacher_cache):
            log(f"  [Eval:{label}] {idx + 1}/{len(teacher_cache)} ({time.monotonic() - t0:.1f}s)")

    summary: dict[str, Any] = {}
    for dom, vals in sorted(by_domain.items()):
        dom_recs = [v for v in per_item.values() if v["domain"] == dom]
        tot_toks = sum(int(v["n_tokens"]) for v in dom_recs)
        tw_kld = sum(float(v["kld"]) * int(v["n_tokens"]) for v in dom_recs) / max(1, tot_toks)
        summary[dom] = {
            "n_items": len(vals),
            "total_tokens": tot_toks,
            "mean_kld": round(float(np.mean(vals)), 6),
            "median_kld": round(float(np.median(vals)), 6),
            "token_weighted_kld": round(float(tw_kld), 6),
        }
    return {"label": label, "summary": summary, "per_item": per_item}


def paired_kld_comparison(
    eval_cand: dict[str, Any],
    eval_ref: dict[str, Any],
    *,
    domain: str = "ood_perfectblend",
    n_boot: int = 2000,
) -> dict[str, Any]:
    """Compute paired per-reply KLD difference, 95% bootstrap CI, and win rate (matching Ora's table)."""
    diffs: list[float] = []
    wins = 0
    for item_id, rec_c in eval_cand["per_item"].items():
        if rec_c["domain"] != domain:
            continue
        rec_r = eval_ref["per_item"][item_id]
        d = rec_c["kld"] - rec_r["kld"]
        diffs.append(d)
        if d < 0.0:
            wins += 1
    arr = np.asarray(diffs, dtype=np.float64)
    rng = np.random.default_rng(42)
    boots = [float(np.mean(rng.choice(arr, size=len(arr), replace=True))) for _ in range(n_boot)]
    return {
        "domain": domain,
        "n_pairs": len(diffs),
        "cand_mean_kld": round(float(eval_cand["summary"][domain]["mean_kld"]), 6),
        "ref_mean_kld": round(float(eval_ref["summary"][domain]["mean_kld"]), 6),
        "mean_diff": round(float(np.mean(arr)), 6),
        "ci95_low": round(float(np.percentile(boots, 2.5)), 6),
        "ci95_high": round(float(np.percentile(boots, 97.5)), 6),
        "pct_closer": round(100.0 * wins / max(1, len(diffs)), 2),
    }


@torch.no_grad()
def profile_real_inkling2_sensitivity(
    model: nn.Module,
    processor: Any,
    dec: NgramDecontaminator,
    image_dir: Path,
    *,
    weighting: LoopAwareWeightingConfig,
    n_text_per_domain: int = 40,
    n_vision: int = 40,
) -> tuple[list[TensorSensitivity], dict[str, Any]]:
    """Profile pass-stratified text + vision activation Hessians & quantization errors on all 24 layers."""
    spec = load_inkling2_spec(UPSTREAM_DIR)
    layers = get_llm_layers(model)
    assert len(layers) == spec.num_hidden_layers == 24
    tracker = LoopPassTracker(spec)
    image_token_id = int(getattr(model.config, "image_token_id", 200054))

    # Build balanced 13-gram-decontaminated profiling corpus (4 text domains + multimodal vision)
    samples: list[dict[str, Any]] = []
    for dom, ds_name, cfg, split, field in (
        ("code", "nvidia/OpenCodeInstruct", None, "train", "output"),
        ("math", "nvidia/OpenMathReasoning", None, "cot", "generated_solution"),
        (
            "tool",
            "NousResearch/hermes-function-calling-v1",
            "func_calling_singleturn",
            "train",
            "conversations",
        ),
        ("chat", "HuggingFaceFW/fineweb-edu", "sample-10BT", "train", "text"),
    ):
        texts, rem = _collect_streaming_texts(ds_name, cfg, split, field, n_text_per_domain, dec)
        log(f"  Profile corpus [{dom}]: {len(texts)} seqs (decontam_removed={rem})")
        for i, t in enumerate(texts):
            samples.append({"id": f"{dom}_{i}", "modality": "text", "text": t})

    image_dir.mkdir(parents=True, exist_ok=True)
    for i in range(n_vision):
        img_p, prompt = generate_synthetic_ui_image(
            image_dir / f"prof_ui_{i:03d}.png", seed=42000 + i, width=640, height=360
        )
        samples.append(
            {"id": f"vis_{i}", "modality": "vision", "text": prompt, "image_path": str(img_p)}
        )

    # Accumulate diagonal Hessians H = E[x^2] on CPU so both GPU & CPU-offloaded layers work cleanly
    h_in_text = [torch.zeros(spec.hidden_size, dtype=torch.float64) for _ in range(24)]
    h_in_vis = [torch.zeros(spec.hidden_size, dtype=torch.float64) for _ in range(24)]
    h_mid_text = [torch.zeros(spec.intermediate_size, dtype=torch.float64) for _ in range(24)]
    h_mid_vis = [torch.zeros(spec.intermediate_size, dtype=torch.float64) for _ in range(24)]
    cnt_text = [0] * 24
    cnt_vis = [0] * 24
    pass_e_text: list[dict[int, float]] = [{} for _ in range(24)]
    pass_e_vis: list[dict[int, float]] = [{} for _ in range(24)]

    state: dict[str, Any] = {"vmask": None}
    originals: dict[int, tuple[Any, Any]] = {}

    for l_idx, layer in enumerate(layers):
        experts_mod = layer.mlp.experts
        orig_fwd = experts_mod.forward
        originals[l_idx] = (experts_mod, orig_fwd)

        def _make_hook(layer_id: int, mod: Any) -> Any:
            def _wrapped(
                hidden_states: torch.Tensor,
                top_k_index: torch.Tensor,
                top_k_weights: torch.Tensor,
            ) -> torch.Tensor:
                p_idx = tracker.next_pass(layer_id)
                raw_vmask = state["vmask"]
                vmask = raw_vmask.to(hidden_states.device) if raw_vmask is not None else None
                x_d = torch.nan_to_num(
                    hidden_states.detach().double(), nan=0.0, posinf=0.0, neginf=0.0
                )
                if vmask is not None and bool(vmask.any()):
                    xv = x_d[vmask]
                    xt = x_d[~vmask]
                    h_in_vis[layer_id] += (xv * xv).sum(dim=0).cpu()
                    cnt_vis[layer_id] += int(xv.shape[0])
                    if xt.numel() > 0:
                        h_in_text[layer_id] += (xt * xt).sum(dim=0).cpu()
                        cnt_text[layer_id] += int(xt.shape[0])
                else:
                    h_in_text[layer_id] += (x_d * x_d).sum(dim=0).cpu()
                    cnt_text[layer_id] += int(x_d.shape[0])

                # Run original expert forward while capturing down-proj input Hessian H_mid
                final_hidden = torch.zeros_like(hidden_states, dtype=torch.float32)
                expert_mask = nnf.one_hot(top_k_index, num_classes=mod.num_experts + 1).permute(
                    2, 1, 0
                )
                expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
                for e_tensor in expert_hit:
                    e_id = int(e_tensor[0].item())
                    if e_id == mod.num_experts:
                        continue
                    top_k_pos, token_idx = torch.where(expert_mask[e_id])
                    h_act = mod._apply_gate(
                        nnf.linear(hidden_states[token_idx], mod.gate_up_proj[e_id])
                    )
                    h_d = torch.nan_to_num(h_act.detach().double(), nan=0.0, posinf=0.0, neginf=0.0)
                    if vmask is not None:
                        vh = vmask[token_idx]
                        if bool(vh.any()):
                            h_mid_vis[layer_id] += (h_d[vh] * h_d[vh]).sum(dim=0).cpu()
                        if bool((~vh).any()):
                            h_mid_text[layer_id] += (h_d[~vh] * h_d[~vh]).sum(dim=0).cpu()
                    else:
                        h_mid_text[layer_id] += (h_d * h_d).sum(dim=0).cpu()
                    y_e = nnf.linear(h_act, mod.down_proj[e_id])
                    final_hidden.index_add_(
                        0, token_idx, (y_e * top_k_weights[token_idx, top_k_pos, None]).float()
                    )

                fh_d = torch.nan_to_num(
                    final_hidden.detach().double(), nan=0.0, posinf=0.0, neginf=0.0
                )
                out_e = float((fh_d * fh_d).mean().item())
                if vmask is not None and bool(vmask.any()):
                    pass_e_vis[layer_id][p_idx] = pass_e_vis[layer_id].get(p_idx, 0.0) + out_e
                else:
                    pass_e_text[layer_id][p_idx] = pass_e_text[layer_id].get(p_idx, 0.0) + out_e
                return final_hidden.to(hidden_states.dtype)

            return _wrapped

        experts_mod.forward = _make_hook(l_idx, experts_mod)

    t0 = time.monotonic()
    try:
        model.eval()
        for idx, sample in enumerate(samples):
            tracker.reset()
            if sample["modality"] == "vision":
                img = Image.open(sample["image_path"]).convert("RGB")
                msgs = [
                    {
                        "role": "user",
                        "content": [{"type": "image"}, {"type": "text", "text": sample["text"]}],
                    }
                ]
                txt = processor.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=False
                )
                inputs = processor(text=[txt], images=[img], return_tensors="pt")
            else:
                inputs = processor.tokenizer(
                    sample["text"], return_tensors="pt", truncation=True, max_length=512
                )
            inputs = {k: v.to("cuda:0") for k, v in inputs.items() if isinstance(v, torch.Tensor)}
            vmask = (inputs["input_ids"] == image_token_id).reshape(-1)
            state["vmask"] = vmask if bool(vmask.any()) else None
            _ = model(**inputs, use_cache=False)
            if (idx + 1) % 40 == 0 or (idx + 1) == len(samples):
                log(
                    f"  Sensitivity profiling: {idx + 1}/{len(samples)} ({time.monotonic() - t0:.1f}s)"
                )
    finally:
        for _l_idx, (mod, orig_fwd) in originals.items():
            mod.forward = orig_fwd

    # Compute Hessian-weighted quantization error per candidate format for all 48 expert tensors
    items: list[TensorSensitivity] = []
    for l_idx in range(24):
        experts = layers[l_idx].mlp.experts
        role = spec.layer_role(l_idx).value
        w13 = _materialize_param(experts, "gate_up_proj")
        w2 = _materialize_param(experts, "down_proj")
        ht13 = (h_in_text[l_idx] / max(1, cnt_text[l_idx])).float().to(w13.device)
        hv13 = (h_in_vis[l_idx] / max(1, cnt_vis[l_idx])).float().to(w13.device)
        ht2 = (h_mid_text[l_idx] / max(1, cnt_text[l_idx])).float().to(w2.device)
        hv2 = (h_mid_vis[l_idx] / max(1, cnt_vis[l_idx])).float().to(w2.device)

        merged_pe: dict[int, float] = {}
        for p in range(spec.num_passes_for_layer(l_idx)):
            et = pass_e_text[l_idx].get(p, 0.0) / max(1, n_text_per_domain * 4)
            ev = pass_e_vis[l_idx].get(p, et) / max(1, n_vision)
            merged_pe[p] = (
                (1.0 - weighting.vision_alpha) * et + weighting.vision_alpha * ev
                if weighting.vision_aware
                else et
            )
        loop_mult = compute_loop_aware_multiplier(
            spec,
            l_idx,
            merged_pe,
            loop_aware=weighting.loop_aware,
            gamma=weighting.pass_compounding_gamma,
            residual_beta=0.65,
            late_prelude_mult=1.25,
            coda_mult=1.35,
        )

        # Gate+Up (ne[0]=2304, divisible by 256)
        n_elem_13 = int(w13.numel())
        opts_13: list[QuantOption] = []
        for tname in ORA_GATE_UP_CANDIDATES:
            tid, nb, bpw = tensor_quant_bytes(n_elem_13, tname, row_size=spec.hidden_size)
            et = simulate_quant_error(w13, ht13, tname)
            ev = simulate_quant_error(w13, hv13, tname)
            opts_13.append(QuantOption(tname, tid, bpw, nb, text_error=et, vision_error=ev))
        items.append(
            TensorSensitivity(
                name=f"blk.{l_idx}.ffn_gate_up_exps.weight",
                layer_idx=l_idx,
                region=role,
                category="ffn_gate_up_exps",
                n_elements=n_elem_13,
                pass_energies=merged_pe,
                loop_multiplier=loop_mult,
                options=tuple(opts_13),
            )
        )

        # Down (ne[0]=1152, divisible by 64 & 32; NVFP4 is native lossless on blk.0..19!)
        n_elem_2 = int(w2.numel())
        down_cands = ("Q2_0", "NVFP4") if l_idx <= 19 else ("Q2_0", "IQ4_NL")
        opts_2: list[QuantOption] = []
        for tname in down_cands:
            tid, nb, bpw = tensor_quant_bytes(n_elem_2, tname, row_size=spec.intermediate_size)
            if tname == "NVFP4" and l_idx <= 19:
                # Native lossless NVFP4 on blk.0..19 -> zero additional quantization distortion!
                et, ev = 0.0, 0.0
            else:
                et = simulate_quant_error(w2, ht2, tname)
                ev = simulate_quant_error(w2, hv2, tname)
            opts_2.append(QuantOption(tname, tid, bpw, nb, text_error=et, vision_error=ev))
        items.append(
            TensorSensitivity(
                name=f"blk.{l_idx}.ffn_down_exps.weight",
                layer_idx=l_idx,
                region=role,
                category="ffn_down_exps",
                n_elements=n_elem_2,
                pass_energies=merged_pe,
                loop_multiplier=loop_mult,
                options=tuple(opts_2),
            )
        )

    assert len(items) == 48
    diag = {
        "n_samples": len(samples),
        "n_vision": n_vision,
        "text_tokens_blk0": cnt_text[0],
        "vision_tokens_blk0": cnt_vis[0],
        "elapsed_s": round(time.monotonic() - t0, 1),
    }
    return items, diag


def build_non_moe_tensor_rules_from_reference(ref_gguf: Path) -> list[str]:
    """Extract verified non-MoE (attention/embed/output) `--tensor-type` rules from Unsloth UD-IQ2_XXS."""
    idx = index_gguf_file(ref_gguf)
    rules: list[str] = []
    for name, info in sorted(idx.tensors.items()):
        if "ffn_gate_up_exps" in name or "ffn_down_exps" in name:
            continue
        if info.type_name == "F32":
            continue
        rules.append(f"^{re.escape(name)}$={info.type_name.lower()}")
    log(f"Extracted {len(rules)} non-MoE quantization rules from {ref_gguf.name}")
    return rules


def build_multimodal_imatrix_corpus(dst: Path, dec: NgramDecontaminator) -> Path:
    """Build 13-gram-decontaminated multi-domain text + UI grounding imatrix corpus (~120 docs)."""
    parts: list[str] = []
    for ds_name, cfg, split, field, target in (
        ("nvidia/OpenCodeInstruct", None, "train", "output", 35),
        ("nvidia/OpenMathReasoning", None, "cot", "generated_solution", 30),
        (
            "NousResearch/hermes-function-calling-v1",
            "func_calling_singleturn",
            "train",
            "conversations",
            25,
        ),
        ("HuggingFaceFW/fineweb-edu", "sample-10BT", "train", "text", 30),
    ):
        texts, rem = _collect_streaming_texts(ds_name, cfg, split, field, target, dec, skip_n=100)
        parts.extend(texts)
        log(f"  imatrix source {ds_name}: {len(texts)} docs (decontam_removed={rem})")
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text("\n\n".join(parts) + "\n", encoding="utf-8")
    return dst


def quantize_allocation_to_gguf(
    *,
    llama_bin_dir: Path,
    base_auto_gguf: Path,
    imatrix_path: Path,
    alloc: AllocationResult,
    non_moe_rules: list[str],
    out_gguf: Path,
    rules_file: Path,
) -> dict[str, Any]:
    """Run mainline `llama-quantize --allow-requantize --imatrix --tensor-type-file`."""
    all_rules = list(non_moe_rules)
    for tname, qtype in sorted(alloc.assignments.items()):
        # llama-quantize b12818 accepts lowercase GGML type names directly (including nvfp4, q2_0, iq2_s)
        all_rules.append(f"^{re.escape(tname)}$={qtype.lower()}")

    rules_file.parent.mkdir(parents=True, exist_ok=True)
    rules_file.write_text("\n".join(all_rules) + "\n", encoding="utf-8")

    cmd = [
        str(llama_bin_dir / "llama-quantize"),
        "--allow-requantize",
        "--imatrix",
        str(imatrix_path),
        "--tensor-type-file",
        str(rules_file),
        str(base_auto_gguf),
        str(out_gguf),
        "IQ2_XXS",
        str(max(4, os.cpu_count() or 8)),
    ]
    if out_gguf.exists() and out_gguf.stat().st_size > 1_000_000_000:
        log(
            f"Reusing existing quantized GGUF {out_gguf.name} ({out_gguf.stat().st_size / 1e9:.3f} GB)..."
        )
        elapsed = 0.0
        q2_upgrade_info: dict[str, Any] = {"upgraded_count": 0, "reused": True}
    else:
        log(f"Quantizing {out_gguf.name} ({len(all_rules)} rules)...")
        t0 = time.monotonic()
        subprocess.run(cmd, check=True)
        q2_t0 = time.monotonic()
        q2_upgrade_info = upgrade_q2_0_tensors_in_gguf(
            out_gguf, base_auto_gguf, imatrix_path=imatrix_path
        )
        if q2_upgrade_info["upgraded_count"] > 0:
            cos_vals = [v["cosine"] for v in q2_upgrade_info["tensors"].values()]
            n_im = sum(1 for v in q2_upgrade_info["tensors"].values() if v.get("imatrix_weighted"))
            log(
                f"  Upgraded {q2_upgrade_info['upgraded_count']} Q2_0 tensors to imatrix-weighted "
                f"signed 4-level optimal ({n_im} imatrix-weighted) in {time.monotonic() - q2_t0:.1f}s "
                f"(min_cos={min(cos_vals):.5f}, mean_cos={np.mean(cos_vals):.5f})"
            )
        elapsed = time.monotonic() - t0

    # Verify exact resulting file size and all 48 expert tensor types
    idx = index_gguf_file(out_gguf)
    matched = 0
    for tname, expected_q in alloc.assignments.items():
        actual_q = idx.tensors[tname].type_name
        assert actual_q == expected_q, (
            f"{out_gguf.name}: {tname} quantized as {actual_q} != expected {expected_q}"
        )
        matched += 1
    assert matched == 48
    sz = out_gguf.stat().st_size
    assert sz <= alloc.budget_bytes + 50_000_000, (
        f"{out_gguf.name} size {sz / 1e9:.3f} GB exceeded budget {alloc.budget_bytes / 1e9:.3f} GB"
    )

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    san = run_llama_cli_sanity(
        llama_bin_dir / "llama-cli",
        out_gguf,
        prompt=DEFAULT_GREEDY_PROMPTS[0][0],
        expected_anchors=DEFAULT_GREEDY_PROMPTS[0][1],
        n_predict=512,
        n_gpu_layers=99,
    )
    log(f"  Built {out_gguf.name}: {sz / 1e9:.3f} GB ({elapsed:.1f}s) | sanity_passed={san.passed}")
    return {
        "file": out_gguf.name,
        "size_bytes": sz,
        "size_gb": round(sz / 1e9, 4),
        "elapsed_s": round(elapsed, 1),
        "matched_expert_tensors": matched,
        "q2_0_upgrade": q2_upgrade_info,
        "sanity_passed": san.passed,
        "sanity": san.to_dict(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="v2.0.0 Phase 2: LA-Quant Allocation & Base GGUFs")
    parser.add_argument("--staging-repo", default=DEFAULT_STAGING_REPO)
    parser.add_argument("--skip-upload", action="store_true")
    parser.add_argument("--n-ood", type=int, default=64)
    args = parser.parse_args()

    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    if not os.environ.get("HF_TOKEN") and Path("/content/.hf_token").exists():
        os.environ["HF_TOKEN"] = Path("/content/.hf_token").read_text(encoding="utf-8").strip()
    assert torch.cuda.is_available(), "CUDA NOT AVAILABLE!"
    t_start = time.monotonic()

    # 1. Toolchain + Upstream 128E + Reference GGUFs (Unsloth & Ora)
    llama_bin_dir, convert_py = setup_llama_toolchain(WORK_ROOT / "toolchain")
    os.environ["LD_LIBRARY_PATH"] = (
        f"{llama_bin_dir}:/usr/lib64-nvidia:/usr/local/cuda/lib64:{os.environ.get('LD_LIBRARY_PATH', '')}"
    )
    log(f"Downloading upstream {UPSTREAM_REPO}@{UPSTREAM_SHA[:10]}...")
    snapshot_download(
        repo_id=UPSTREAM_REPO,
        revision=UPSTREAM_SHA,
        local_dir=str(UPSTREAM_DIR),
        max_workers=8,
    )

    ref_dir = WORK_ROOT / "ref_ggufs"
    ref_dir.mkdir(parents=True, exist_ok=True)
    ref_files: dict[str, Path] = {}
    for label, repo_id, fname in (
        ("unsloth_ud_iq2_xxs", "unsloth/Inkling-2-Mini-GGUF", "Inkling-2-Mini-UD-IQ2_XXS.gguf"),
        ("unsloth_ud_iq1_s", "unsloth/Inkling-2-Mini-GGUF", "Inkling-2-Mini-UD-IQ1_S.gguf"),
        ("ora_2.6bpw", "oracomputing/Inkling-2-Mini-Ora-GGUF", "Inkling-2-Mini-Ora-2.6bpw.gguf"),
        ("ora_2.4bpw", "oracomputing/Inkling-2-Mini-Ora-GGUF", "Inkling-2-Mini-Ora-2.4bpw.gguf"),
    ):
        log(f"Fetching reference GGUF {label} ({repo_id}/{fname})...")
        p = Path(hf_hub_download(repo_id=repo_id, filename=fname, local_dir=str(ref_dir)))
        ref_files[label] = p

    # 2. Ensure private HF staging repo exists early for incremental checkpointing & resume
    api = HfApi(token=os.environ.get("HF_TOKEN"))
    if not args.skip_upload:
        api.create_repo(args.staging_repo, private=True, exist_ok=True)

    def _try_pull_staging(rel_name: str, local_dst: Path) -> bool:
        if local_dst.exists() and local_dst.stat().st_size > 0:
            return True
        if args.skip_upload:
            return False
        try:
            dl = hf_hub_download(
                repo_id=args.staging_repo,
                filename=f"phase2_staging/{rel_name}",
                token=os.environ.get("HF_TOKEN"),
            )
            local_dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(dl, local_dst)
            log(f"  Resumed cached artifact from HF staging: {rel_name}")
            return True
        except Exception:
            return False

    def _push_staging_file(local_src: Path, rel_name: str) -> None:
        if args.skip_upload:
            return
        api.upload_file(
            path_or_fileobj=str(local_src),
            path_in_repo=f"phase2_staging/{rel_name}",
            repo_id=args.staging_repo,
            commit_message=f"chore(v200): checkpoint Phase 2 {rel_name}",
        )
        log(f"  Checkpointed to private HF staging: phase2_staging/{rel_name}")

    # Sample OOD prompts + build 13-gram decontaminator
    ood_prompts = sample_ood_perfectblend_prompts(n=args.n_ood, seed=2026)
    dec = build_v200_decontaminator([x["prompt"] for x in ood_prompts])
    processor = AutoProcessor.from_pretrained(str(UPSTREAM_DIR), trust_remote_code=True)

    # 3. Convert upstream -> base_auto.gguf FIRST so we can generate 64 OOD teacher replies
    #    on GPU and build multimodal imatrix before loading 52 GB HF teacher!
    out_dir = WORK_ROOT / "release_staging"
    out_dir.mkdir(parents=True, exist_ok=True)
    base_auto_gguf = WORK_ROOT / "inkling2_base_auto.gguf"
    if not base_auto_gguf.exists():
        log("Converting upstream Inkling-2-Mini -> base_auto.gguf (--outtype auto)...")
        subprocess.run(
            [
                sys.executable,
                str(convert_py),
                str(UPSTREAM_DIR),
                "--outfile",
                str(base_auto_gguf),
                "--outtype",
                "auto",
            ],
            check=True,
        )

    ood_replies_path = WORK_ROOT / "ood_eval_prompts_and_replies.json"
    if _try_pull_staging("ood_eval_prompts_and_replies.json", ood_replies_path):
        ood_replies = json.loads(ood_replies_path.read_text(encoding="utf-8"))
        log(f"Reusing cached {len(ood_replies)} teacher OOD replies from {ood_replies_path}")
    else:
        ood_replies = generate_teacher_ood_replies_via_llama(
            llama_bin_dir, base_auto_gguf, processor, ood_prompts, max_new_tokens=256
        )
        ood_replies_path.write_text(json.dumps(ood_replies, indent=2) + "\n", encoding="utf-8")
        _push_staging_file(ood_replies_path, "ood_eval_prompts_and_replies.json")

    # 4. Load original 128E teacher (only on GPU if caches missing) -> cache top-256 logprobs + profile sensitivity
    tcache_path = WORK_ROOT / "teacher_eval_cache.pt"
    prof_cache_path = WORK_ROOT / "sensitivity_profile.pt"
    cos_cache_path = WORK_ROOT / "layout_cosine_audit.json"
    need_gpu_teacher = not (tcache_path.exists() and prof_cache_path.exists())
    need_cpu_model = not cos_cache_path.exists()
    model: Any = None
    if need_gpu_teacher:
        model = _load_inkling2_model(UPSTREAM_DIR)
    elif need_cpu_model:
        log(
            "Both teacher eval cache and sensitivity profile exist -> loading CPU-only model for cosine audit..."
        )
        model = AutoModelForMultimodalLM.from_pretrained(
            str(UPSTREAM_DIR),
            dtype=torch.bfloat16,
            device_map="cpu",
            low_cpu_mem_usage=True,
            trust_remote_code=True,
        )
    else:
        log(
            "Reusing cached teacher eval, sensitivity profile, and layout cosine audit (skipping teacher load)!"
        )

    if tcache_path.exists():
        teacher_cache = torch.load(tcache_path, map_location="cpu", weights_only=False)
        log(
            f"Reusing cached teacher eval top-256 logprobs ({len(teacher_cache)} items) from {tcache_path}"
        )
    else:
        teacher_cache = build_eval_teacher_cache(
            model, processor, ood_replies, dec, WORK_ROOT / "eval_images", top_k=256
        )
        torch.save(teacher_cache, tcache_path)
        log(f"Saved teacher eval cache -> {tcache_path}")

    weighting = LoopAwareWeightingConfig(
        loop_aware=True, vision_aware=True, pass_compounding_gamma=1.35, vision_alpha=0.25
    )
    if prof_cache_path.exists():
        log(f"Reusing cached sensitivity profile from {prof_cache_path}")
        sens_items, prof_diag = torch.load(prof_cache_path, map_location="cpu", weights_only=False)
    else:
        sens_items, prof_diag = profile_real_inkling2_sensitivity(
            model,
            processor,
            dec,
            WORK_ROOT / "prof_images",
            weighting=weighting,
            n_text_per_domain=16,
            n_vision=20,
        )
        torch.save((sens_items, prof_diag), prof_cache_path)
        log(f"Saved sensitivity profile cache -> {prof_cache_path}")

    total_params = 26_070_000_000
    alloc_26 = solve_mckp(
        sens_items,
        BUDGET_2_6BPW_BYTES,
        fixed_overhead_bytes=FIXED_NON_EXPERT_OVERHEAD_BYTES,
        total_params=total_params,
        loop_aware=True,
        vision_aware=True,
        vision_alpha=0.25,
    )
    alloc_24 = solve_mckp(
        sens_items,
        BUDGET_2_4BPW_BYTES,
        fixed_overhead_bytes=FIXED_NON_EXPERT_OVERHEAD_BYTES,
        total_params=total_params,
        loop_aware=True,
        vision_aware=True,
        vision_alpha=0.25,
    )
    alloc_ablation_loop_agnostic = solve_mckp(
        sens_items,
        BUDGET_2_6BPW_BYTES,
        fixed_overhead_bytes=FIXED_NON_EXPERT_OVERHEAD_BYTES,
        total_params=total_params,
        loop_aware=False,
        vision_aware=True,
        vision_alpha=0.25,
    )
    alloc_ablation_text_only = solve_mckp(
        sens_items,
        BUDGET_2_6BPW_BYTES,
        fixed_overhead_bytes=FIXED_NON_EXPERT_OVERHEAD_BYTES,
        total_params=total_params,
        loop_aware=True,
        vision_aware=False,
        vision_alpha=0.0,
    )

    alloc_report = {
        "profiling_diagnostics": prof_diag,
        "la_quant_2.6bpw": alloc_26.__dict__,
        "la_quant_2.4bpw": alloc_24.__dict__,
        "ablation_loop_agnostic_2.6bpw": alloc_ablation_loop_agnostic.__dict__,
        "ablation_text_only_2.6bpw": alloc_ablation_text_only.__dict__,
        "loop_aware_vs_agnostic_diffs": {
            k: {
                "loop_aware": alloc_26.assignments[k],
                "loop_agnostic": alloc_ablation_loop_agnostic.assignments[k],
            }
            for k in sorted(alloc_26.assignments)
            if alloc_26.assignments[k] != alloc_ablation_loop_agnostic.assignments[k]
        },
        "vision_aware_vs_text_only_diffs": {
            k: {
                "vision_aware": alloc_26.assignments[k],
                "text_only": alloc_ablation_text_only.assignments[k],
            }
            for k in sorted(alloc_26.assignments)
            if alloc_26.assignments[k] != alloc_ablation_text_only.assignments[k]
        },
    }
    (WORK_ROOT / "phase2_allocations.json").write_text(
        json.dumps(alloc_report, indent=2) + "\n", encoding="utf-8"
    )
    _push_staging_file(WORK_ROOT / "phase2_allocations.json", "phase2_allocations.json")
    log(
        f"Loop-aware vs loop-agnostic changed {len(alloc_report['loop_aware_vs_agnostic_diffs'])}/48 expert tensors; "
        f"vision-aware vs text-only changed {len(alloc_report['vision_aware_vs_text_only_diffs'])}/48."
    )

    # Verify cosine alignment of our GGUF loader on Unsloth UD-IQ2_XXS while original weights are loaded
    if cos_cache_path.exists():
        cos_audit = json.loads(cos_cache_path.read_text(encoding="utf-8"))
        log(
            f"  Reusing cached layout verification: {cos_audit['matched_count']} tensors | "
            f"min_cos={cos_audit['min_cosine']} | mean_cos={cos_audit['mean_cosine']}"
        )
    else:
        log(
            "Verifying exact GGUF->HF tensor layout alignment (cosine check on Unsloth UD-IQ2_XXS)..."
        )
        cos_audit = load_gguf_weights_into_hf_inkling2(
            model,
            ref_files["unsloth_ud_iq2_xxs"],
            verify_against_current=True,
            min_cosine_threshold=0.75,
            expected_mapped_count=194,
            device="cpu",
        )
        cos_cache_path.write_text(
            json.dumps({k: v for k, v in cos_audit.items() if k != "mapped_tensors"}, indent=2)
            + "\n",
            encoding="utf-8",
        )
        log(
            f"  Layout verification PASSED: {cos_audit['matched_count']} tensors | "
            f"min_cos={cos_audit['min_cosine']} | mean_cos={cos_audit['mean_cosine']}"
        )

    # Free 52 GB BF16 model before running imatrix + quantize
    if model is not None:
        del model
        gc.collect()
        torch.cuda.empty_cache()

    # 5. Build decontaminated multimodal imatrix + quantize LA-Quant base GGUFs
    imatrix_txt = build_multimodal_imatrix_corpus(WORK_ROOT / "imatrix_corpus_v200.txt", dec)
    imatrix_gguf = out_dir / "imatrix_multimodal_v200.gguf"
    if not _try_pull_staging("imatrix_multimodal_v200.gguf", imatrix_gguf):
        imatrix_ngl = _auto_ngl_for_gguf(base_auto_gguf)
        log(f"Computing multimodal imatrix via llama-imatrix (-ngl {imatrix_ngl})...")
        subprocess.run(
            [
                str(llama_bin_dir / "llama-imatrix"),
                "-m",
                str(base_auto_gguf),
                "-f",
                str(imatrix_txt),
                "-o",
                str(imatrix_gguf),
                "-ngl",
                str(imatrix_ngl),
                "--chunks",
                "120",
                "-c",
                "512",
            ],
            check=True,
        )
        _push_staging_file(imatrix_gguf, "imatrix_multimodal_v200.gguf")

    non_moe_rules = build_non_moe_tensor_rules_from_reference(ref_files["unsloth_ud_iq2_xxs"])
    la_26_path = out_dir / "Inkling-2-Mini-LA-Quant-2.6bpw-base.gguf"
    la_24_path = out_dir / "Inkling-2-Mini-LA-Quant-2.4bpw-base.gguf"

    q_meta_26 = quantize_allocation_to_gguf(
        llama_bin_dir=llama_bin_dir,
        base_auto_gguf=base_auto_gguf,
        imatrix_path=imatrix_gguf,
        alloc=alloc_26,
        non_moe_rules=non_moe_rules,
        out_gguf=la_26_path,
        rules_file=WORK_ROOT / "tensor_types_2.6bpw.txt",
    )
    if q_meta_26["elapsed_s"] > 0:
        _push_staging_file(la_26_path, la_26_path.name)
    q_meta_24 = quantize_allocation_to_gguf(
        llama_bin_dir=llama_bin_dir,
        base_auto_gguf=base_auto_gguf,
        imatrix_path=imatrix_gguf,
        alloc=alloc_24,
        non_moe_rules=non_moe_rules,
        out_gguf=la_24_path,
        rules_file=WORK_ROOT / "tensor_types_2.4bpw.txt",
    )
    if q_meta_24["elapsed_s"] > 0:
        _push_staging_file(la_24_path, la_24_path.name)

    # 6. Exact paired held-out OOD KLD & Vision KLD evaluation across all 6 GGUF models
    #    Load skeleton on CPU (A100 has 81 GiB RAM -> zero meta tensors!), swap in 100% GPU-resident
    #    QuantizedInkling2Experts (~10.5 GB VRAM), and reuse that compact skeleton across all 6 GGUFs!
    eval_candidates = [
        ("unsloth_ud_iq2_xxs", ref_files["unsloth_ud_iq2_xxs"]),
        ("unsloth_ud_iq1_s", ref_files["unsloth_ud_iq1_s"]),
        ("ora_2.6bpw", ref_files["ora_2.6bpw"]),
        ("ora_2.4bpw", ref_files["ora_2.4bpw"]),
        ("la_quant_2.6bpw_base", la_26_path),
        ("la_quant_2.4bpw_base", la_24_path),
    ]
    eval_results: dict[str, Any] = {}
    load_audits: dict[str, Any] = {
        "layout_cosine_check_unsloth": {k: v for k, v in cos_audit.items() if k != "mapped_tensors"}
    }
    eval_model = AutoModelForMultimodalLM.from_pretrained(
        str(UPSTREAM_DIR),
        dtype=torch.bfloat16,
        device_map="cpu",
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )
    for label, gpath in eval_candidates:
        log(
            f"Evaluating GGUF 100% GPU-resident via QuantizedInkling2Experts: {label} ({gpath.name})..."
        )
        matched = attach_gguf_scales_to_hf_inkling2(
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
        vram_gb = torch.cuda.memory_allocated() / 1e9
        log(f"  [{label}] attached {len(matched)} quant tensors | 100% GPU VRAM={vram_gb:.2f} GB")
        load_audits[label] = {"matched_quant_tensors": len(matched), "vram_gb": round(vram_gb, 2)}
        eval_results[label] = evaluate_model_on_teacher_cache(
            eval_model, teacher_cache, label=label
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
        "la_2.4_base_vs_unsloth_iq1_s": paired_kld_comparison(
            eval_results["la_quant_2.4bpw_base"], eval_results["unsloth_ud_iq1_s"]
        ),
        "la_2.4_base_vs_ora_2.4": paired_kld_comparison(
            eval_results["la_quant_2.4bpw_base"], eval_results["ora_2.4bpw"]
        ),
        "la_2.6_base_vs_ora_2.6_vision": paired_kld_comparison(
            eval_results["la_quant_2.6bpw_base"], eval_results["ora_2.6bpw"], domain="vision_ui"
        ),
    }

    full_report = {
        "elapsed_s": round(time.monotonic() - t_start, 1),
        "quantize_runs": {"la_quant_2.6bpw_base": q_meta_26, "la_quant_2.4bpw_base": q_meta_24},
        "load_audits": load_audits,
        "summary_by_model": {k: v["summary"] for k, v in eval_results.items()},
        "paired_comparisons": paired,
        "per_model_results": eval_results,
    }
    report_path = out_dir / "phase2_ood_kld_report.json"
    report_path.write_text(json.dumps(full_report, indent=2) + "\n", encoding="utf-8")
    shutil.copy2(WORK_ROOT / "phase2_allocations.json", out_dir / "phase2_allocations.json")
    shutil.copy2(
        WORK_ROOT / "ood_eval_prompts_and_replies.json",
        out_dir / "ood_eval_prompts_and_replies.json",
    )
    write_sha256sums(out_dir)

    log("=== Phase 2 Summary Table ===")
    for m, s in full_report["summary_by_model"].items():
        log(
            f"  {m:24s} | OOD-64 KLD={s['ood_perfectblend']['mean_kld']:.5f} | "
            f"Vision-12 KLD={s['vision_ui']['mean_kld']:.5f} | "
            f"Code-16 KLD={s['heldout_code']['mean_kld']:.5f}"
        )

    if not args.skip_upload:
        log(f"Uploading Phase 2 staging artifacts to private HF repo {args.staging_repo}...")
        api = HfApi()
        api.create_repo(args.staging_repo, private=True, exist_ok=True)
        api.upload_folder(
            folder_path=str(out_dir),
            repo_id=args.staging_repo,
            path_in_repo="phase2_staging",
            commit_message="chore(v200): upload Phase 2 LA-Quant allocations, imatrix, base GGUFs, and OOD KLD report",
        )
        log("Phase 2 upload complete!")


if __name__ == "__main__":
    main()
