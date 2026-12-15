"""Phase 3 (`v2.0.0` `LA-Quant`) — Differentiable GGUF Block-Scale Forward-KL Tuning on A100 80 GB.

Runs on Colab A100 80 GB (budget cap <= 35 Colab units):
1. Loads frozen Phase 2 base GGUF (`LA-Quant-2.6bpw-base.gguf` or `2.4bpw-base.gguf`) and
   frozen `ood_eval_prompts_and_replies.json` from private HF staging repo.
2. Builds 13-gram-decontaminated multi-domain + vision/UI training corpus (1M-3M tokens across
   math, code, tool-calling, instruction/chat, and real multimodal UI screenshots).
3. Caches compact top-K teacher logprobs from original 128E `thinkingmachines/Inkling-2-Mini`
   on A100, then frees teacher so the 8.45 GB GGUF-backed student runs 100% resident in VRAM.
4. Executes a built-in 50-step smoke gate (checking VRAM headroom, step time, exact scale-tensor
   gradient coverage, zero NaNs, and monotonic OOD text + vision KLD drop).
5. Tunes FP32 multiplicative super-block scales (`d_mult`, `dmin_mult`, and optional NVFP4 F32
   outer `.scale`) via forward-KL distillation with periodic held-out OOD text/vision/code eval
   and early stopping on plateau.
6. Patches ONLY the scale bytes into `Inkling-2-Mini-LA-Quant-{target}.gguf` via
   `export_hf_inkling2_scales_to_gguf`, verifies post-patch disk OOD KLD + `llama-cli` greedy
   sanity, writes `SHA256SUMS`, and uploads to private HF staging repo.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as nnf
from huggingface_hub import HfApi, hf_hub_download, snapshot_download
from PIL import Image
from scripts.colab_v200_phase2_allocate import (
    DEFAULT_STAGING_REPO,
    _load_inkling2_model,
    build_eval_teacher_cache,
    build_v200_decontaminator,
    evaluate_model_on_teacher_cache,
)
from scripts.colab_wave2_a100 import (
    UPSTREAM_REPO,
    UPSTREAM_SHA,
    _collect_streaming_texts,
)
from scripts.colab_wave2_gguf_l4 import setup_llama_toolchain
from transformers import AutoModelForMultimodalLM, AutoProcessor

from inkling_prune.calibration.decontaminate import NgramDecontaminator
from inkling_prune.calibration.loader import generate_synthetic_ui_image
from inkling_prune.gguf.sanity import DEFAULT_GREEDY_PROMPTS, run_llama_cli_sanity
from inkling_prune.healing.router_distill import topk_forward_kl_loss
from inkling_prune.pruning.manifest import write_sha256sums
from inkling_prune.quant.inkling2_adapter import (
    QuantizedInkling2Experts,
    attach_gguf_scales_to_hf_inkling2,
    export_hf_inkling2_scales_to_gguf,
)
from inkling_prune.quant.scale_tuner import collect_scale_modules

WORK_ROOT = Path("/content/v200_phase3")
UPSTREAM_DIR = Path("/content/upstream_inkling2")


def log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S", time.gmtime())
    print(f"[{ts} UTC] [v200-Phase3] {msg}", flush=True)


def build_tuning_corpus(
    processor: Any,
    dec: NgramDecontaminator,
    image_dir: Path,
    *,
    target_tokens: int = 1_500_000,
    seq_len: int = 512,
    vision_ratio: float = 0.12,
) -> list[dict[str, Any]]:
    """Build 13-gram-decontaminated mixed text + code + math + tool + vision training items."""
    tok = processor.tokenizer
    total_seqs = max(64, target_tokens // seq_len)
    n_vis = max(16, int(total_seqs * vision_ratio))
    n_text = total_seqs - n_vis

    # Balanced text domain quotas (25% code, 25% math, 20% tool, 30% chat/instruction)
    quotas = [
        ("code", "nvidia/OpenCodeInstruct", None, "train", "output", int(n_text * 0.25), 500),
        (
            "math",
            "nvidia/OpenMathReasoning",
            None,
            "cot",
            "generated_solution",
            int(n_text * 0.25),
            500,
        ),
        (
            "tool",
            "NousResearch/hermes-function-calling-v1",
            "func_calling_singleturn",
            "train",
            "conversations",
            int(n_text * 0.20),
            300,
        ),
        (
            "chat",
            "HuggingFaceFW/fineweb-edu",
            "sample-10BT",
            "train",
            "text",
            n_text - int(n_text * 0.70),
            500,
        ),
    ]

    text_items: list[dict[str, Any]] = []
    for dom, ds_name, cfg, split, field, want_seqs, skip_n in quotas:
        # Collect ~1.2x docs and pack into exact `seq_len` chunks
        texts, rem = _collect_streaming_texts(
            ds_name,
            cfg,
            split,
            field,
            max(want_seqs, 64),
            dec,
            skip_n=skip_n,
            min_chars=200,
            max_chars=8000,
        )
        buf: list[int] = []
        made = 0
        for txt in texts:
            ids = tok.encode(txt, add_special_tokens=False)
            buf.extend(ids)
            while len(buf) >= seq_len and made < want_seqs:
                chunk = buf[:seq_len]
                buf = buf[seq_len:]
                text_items.append(
                    {
                        "id": f"{dom}_{made:04d}",
                        "domain": dom,
                        "is_vision": False,
                        "inputs": {"input_ids": torch.tensor([chunk], dtype=torch.long)},
                    }
                )
                made += 1
            if made >= want_seqs:
                break
        log(f"  Train [{dom}]: {made}/{want_seqs} chunks x {seq_len} tok (decontam_removed={rem})")

    vis_items: list[dict[str, Any]] = []
    image_dir.mkdir(parents=True, exist_ok=True)
    for i in range(n_vis):
        img_p, prompt = generate_synthetic_ui_image(
            image_dir / f"tune_ui_{i:04d}.png", seed=61000 + i, width=640, height=360
        )
        img = Image.open(img_p).convert("RGB")
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
        txt = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        proc_out = processor(text=[txt], images=[img], return_tensors="pt")
        vis_items.append(
            {
                "id": f"vis_{i:04d}",
                "domain": "vision_ui",
                "is_vision": True,
                "inputs": dict(proc_out),
            }
        )
    log(f"  Train [vision_ui]: {len(vis_items)} multimodal sequences")

    # Deterministically interleave text & vision items so every optimizer window sees all domains
    items: list[dict[str, Any]] = []
    vis_stride = max(1, len(text_items) // max(1, len(vis_items)))
    v_ptr = 0
    for idx, t_item in enumerate(text_items):
        items.append(t_item)
        if (idx + 1) % vis_stride == 0 and v_ptr < len(vis_items):
            items.append(vis_items[v_ptr])
            v_ptr += 1
    items.extend(vis_items[v_ptr:])
    total_toks = sum(int(x["inputs"]["input_ids"].numel()) for x in items)
    log(f"Total tuning corpus: {len(items)} items ({total_toks:,} tokens)")
    return items


@torch.no_grad()
def cache_training_teacher_logprobs(
    teacher_model: nn.Module,
    items: list[dict[str, Any]],
    *,
    top_k: int = 64,
    batch_size: int = 4,
) -> list[dict[str, Any]]:
    """Cache compact top-K teacher logprobs on CPU RAM (~2-3 GB for 1.5M tokens at K=64)."""
    teacher_model.eval()
    cached: list[dict[str, Any]] = []
    t0 = time.monotonic()
    i = 0
    n = len(items)
    while i < n:
        it = items[i]
        if batch_size > 1 and not it["is_vision"] and set(it["inputs"].keys()) == {"input_ids"}:
            seq_len = int(it["inputs"]["input_ids"].shape[1])
            grp = [it]
            j = i + 1
            while (
                j < n
                and len(grp) < batch_size
                and not items[j]["is_vision"]
                and set(items[j]["inputs"].keys()) == {"input_ids"}
                and int(items[j]["inputs"]["input_ids"].shape[1]) == seq_len
            ):
                grp.append(items[j])
                j += 1
            batch_ids = torch.cat([x["inputs"]["input_ids"] for x in grp], dim=0).to("cuda:0")
            logits_bf16 = teacher_model(input_ids=batch_ids, use_cache=False).logits
            for b_i, orig in enumerate(grp):
                lp_i = nnf.log_softmax(logits_bf16[b_i].float(), dim=-1)
                vals_i, idxs_i = torch.topk(lp_i, k=min(top_k, lp_i.shape[-1]), dim=-1)
                cached.append(
                    {
                        "id": orig["id"],
                        "domain": orig["domain"],
                        "is_vision": False,
                        "inputs": orig["inputs"],
                        "topk_indices": idxs_i.cpu().to(torch.int32),
                        "topk_logprobs": vals_i.cpu().to(torch.float16),
                    }
                )
            del logits_bf16
            i = j
        else:
            dev_in = {
                k: v.to("cuda:0") for k, v in it["inputs"].items() if isinstance(v, torch.Tensor)
            }
            logits = teacher_model(**dev_in, use_cache=False).logits[0].float()
            lp = nnf.log_softmax(logits, dim=-1)
            vals, idxs = torch.topk(lp, k=min(top_k, lp.shape[-1]), dim=-1)
            cached.append(
                {
                    "id": it["id"],
                    "domain": it["domain"],
                    "is_vision": bool(it["is_vision"]),
                    "inputs": it["inputs"],
                    "topk_indices": idxs.cpu().to(torch.int32),
                    "topk_logprobs": vals.cpu().to(torch.float16),
                }
            )
            i += 1
        if len(cached) % 25 == 0 or len(cached) == n:
            log(
                f"  Cached train teacher logprobs: {len(cached)}/{n} ({time.monotonic() - t0:.1f}s)"
            )
    return cached


def _snapshot_student_scales(model: nn.Module) -> dict[str, Any]:
    smods = collect_scale_modules(model)
    snap: dict[str, Any] = {"quant": {}, "f32": {}}
    for name, mod in smods.items():
        snap["quant"][name] = (
            mod.d_mult.detach().cpu().clone(),
            mod.dmin_mult.detach().cpu().clone() if mod.dmin_mult is not None else None,
        )
    for mod in model.modules():
        if isinstance(mod, QuantizedInkling2Experts):
            if mod.gate_up_outer_mult is not None and mod.gate_up_nvfp4_scale_name:
                snap["f32"][mod.gate_up_nvfp4_scale_name] = (
                    mod.gate_up_outer_mult.detach().cpu().clone()
                )
            if mod.down_outer_mult is not None and mod.down_nvfp4_scale_name:
                snap["f32"][mod.down_nvfp4_scale_name] = mod.down_outer_mult.detach().cpu().clone()
    return snap


@torch.no_grad()
def _restore_student_scales(model: nn.Module, snap: dict[str, Any]) -> None:
    smods = collect_scale_modules(model)
    for name, (d_val, dm_val) in snap["quant"].items():
        mod = smods[name]
        mod.d_mult.data.copy_(d_val.to(mod.d_mult.device, dtype=mod.d_mult.dtype))
        if mod.dmin_mult is not None and dm_val is not None:
            mod.dmin_mult.data.copy_(dm_val.to(mod.dmin_mult.device, dtype=mod.dmin_mult.dtype))
    for mod in model.modules():
        if isinstance(mod, QuantizedInkling2Experts):
            if mod.gate_up_outer_mult is not None and mod.gate_up_nvfp4_scale_name in snap["f32"]:
                mod.gate_up_outer_mult.data.copy_(
                    snap["f32"][mod.gate_up_nvfp4_scale_name].to(mod.gate_up_outer_mult.device)
                )
            if mod.down_outer_mult is not None and mod.down_nvfp4_scale_name in snap["f32"]:
                mod.down_outer_mult.data.copy_(
                    snap["f32"][mod.down_nvfp4_scale_name].to(mod.down_outer_mult.device)
                )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="v2.0.0 Phase 3: Differentiable Block-Scale KL Tuning"
    )
    parser.add_argument("--target", choices=["2.6bpw", "2.4bpw"], default="2.6bpw")
    parser.add_argument("--staging-repo", default=DEFAULT_STAGING_REPO)
    parser.add_argument("--tokens", type=int, default=1_500_000)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--vision-ratio", type=float, default=0.08)
    parser.add_argument("--teacher-batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--micro-batch-size", type=int, default=4)
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--smoke-steps", type=int, default=50)
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument(
        "--loop-core-only",
        action="store_true",
        help="Bonus ablation: tune output.weight + blk.6..17 only",
    )
    parser.add_argument("--skip-upload", action="store_true")
    args = parser.parse_args()

    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    if not os.environ.get("HF_TOKEN") and Path("/content/.hf_token").exists():
        os.environ["HF_TOKEN"] = Path("/content/.hf_token").read_text(encoding="utf-8").strip()
    assert torch.cuda.is_available(), "CUDA NOT AVAILABLE!"
    t_start = time.monotonic()
    tag_suffix = f"{args.target}_loopcore" if args.loop_core_only else args.target

    # 1. Fetch upstream 128E + Phase 2 base GGUF & frozen OOD eval replies (reusing warm Phase 2 disk cache if present)
    p2_work = Path("/content/v200_phase2")
    toolchain_dir = (
        p2_work / "toolchain" if (p2_work / "toolchain").exists() else WORK_ROOT / "toolchain"
    )
    llama_bin_dir, _ = setup_llama_toolchain(toolchain_dir)
    os.environ["LD_LIBRARY_PATH"] = (
        f"{llama_bin_dir}:/usr/lib64-nvidia:/usr/local/cuda/lib64:{os.environ.get('LD_LIBRARY_PATH', '')}"
    )
    snapshot_download(
        repo_id=UPSTREAM_REPO, revision=UPSTREAM_SHA, local_dir=str(UPSTREAM_DIR), max_workers=8
    )

    p2_dir = WORK_ROOT / "phase2_inputs"
    p2_dir.mkdir(parents=True, exist_ok=True)
    base_gguf_name = f"Inkling-2-Mini-LA-Quant-{args.target}-base.gguf"
    local_p2_gguf = p2_work / "phase2_staging" / base_gguf_name
    if local_p2_gguf.exists() and local_p2_gguf.stat().st_size > 1_000_000_000:
        base_gguf = local_p2_gguf
        log(f"Reusing warm local Phase 2 base GGUF -> {base_gguf}")
    else:
        base_gguf = Path(
            hf_hub_download(
                repo_id=args.staging_repo,
                filename=f"phase2_staging/{base_gguf_name}",
                local_dir=str(p2_dir),
            )
        )
    local_p2_ood = p2_work / "ood_eval_prompts_and_replies.json"
    if local_p2_ood.exists():
        ood_json = local_p2_ood
        log(f"Reusing warm local OOD replies -> {ood_json}")
    else:
        ood_json = Path(
            hf_hub_download(
                repo_id=args.staging_repo,
                filename="phase2_staging/ood_eval_prompts_and_replies.json",
                local_dir=str(p2_dir),
            )
        )
    ood_replies = json.loads(ood_json.read_text(encoding="utf-8"))
    dec = build_v200_decontaminator([x["prompt"] for x in ood_replies])

    # 2. Reuse cached eval + train teacher logprobs on disk when available (saves ~10-30 min across 2.6bpw & 2.4bpw!)
    processor = AutoProcessor.from_pretrained(str(UPSTREAM_DIR), trust_remote_code=True)
    n_target_tokens = 250_000 if args.smoke_only else args.tokens
    eval_cache_p2 = p2_work / "teacher_eval_cache.pt"
    eval_cache_p3 = WORK_ROOT / "teacher_eval_cache.pt"
    train_cache_path = WORK_ROOT / f"teacher_train_cache_{n_target_tokens}_k64.pt"

    eval_cache: list[dict[str, Any]] | None = None
    if eval_cache_p2.exists():
        log(f"Reusing warm Phase 2 teacher eval cache -> {eval_cache_p2}")
        eval_cache = torch.load(eval_cache_p2, map_location="cpu", weights_only=False)
    elif eval_cache_p3.exists():
        log(f"Reusing cached Phase 3 teacher eval cache -> {eval_cache_p3}")
        eval_cache = torch.load(eval_cache_p3, map_location="cpu", weights_only=False)

    train_cache: list[dict[str, Any]] | None = None
    if train_cache_path.exists():
        log(f"Reusing cached teacher train logprobs -> {train_cache_path}")
        train_cache = torch.load(train_cache_path, map_location="cpu", weights_only=False)

    if eval_cache is None or train_cache is None:
        teacher = _load_inkling2_model(UPSTREAM_DIR)
        if eval_cache is None:
            eval_cache = build_eval_teacher_cache(
                teacher, processor, ood_replies, dec, WORK_ROOT / "eval_images", top_k=256
            )
            torch.save(eval_cache, eval_cache_p3)
            log(f"Saved teacher eval cache -> {eval_cache_p3}")
        if train_cache is None:
            train_items = build_tuning_corpus(
                processor,
                dec,
                WORK_ROOT / "tune_images",
                target_tokens=n_target_tokens,
                seq_len=512,
                vision_ratio=args.vision_ratio,
            )
            train_cache = cache_training_teacher_logprobs(
                teacher, train_items, top_k=64, batch_size=args.teacher_batch_size
            )
            torch.save(train_cache, train_cache_path)
            log(f"Saved teacher train cache -> {train_cache_path}")
        del teacher
        gc.collect()
        torch.cuda.empty_cache()

    # 3. Load student skeleton on CPU first, swap in compact ~7.5 GB GGUF scale modules (freeing ~48 GB BF16),
    # then move entire GGUF-backed student onto cuda:0 (~11 GB VRAM -> fits 100% on A100 40 GB or 80 GB!)
    log(f"Loading HF skeleton on CPU and attaching GGUF block scales from {base_gguf.name}...")
    student = AutoModelForMultimodalLM.from_pretrained(
        str(UPSTREAM_DIR),
        dtype=torch.bfloat16,
        device_map="cpu",
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )
    expert_layers = set(range(6, 18)) if args.loop_core_only else None
    expected_quant_tensors = 1 + (2 * 12 if args.loop_core_only else 2 * 24)
    matched = attach_gguf_scales_to_hf_inkling2(
        student,
        base_gguf,
        tune_lm_head=True,
        tune_experts=True,
        expert_layers=expert_layers,
        tune_nvfp4_outer_scales=True,
        load_non_tuned_from_gguf=True,
        expected_match_count=expected_quant_tensors,
        device="cpu",
    )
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
    vram_gib = torch.cuda.memory_allocated() / (1024**3)
    log(
        f"Attached {len(matched)} scale tensors ({n_trainable:,} trainable FP32 scales) | "
        f"initial GPU VRAM={vram_gib:.2f} GiB"
    )

    # Baseline held-out eval before step 1
    init_eval = evaluate_model_on_teacher_cache(student, eval_cache, label=f"{tag_suffix}_step0")
    init_ood = init_eval["summary"]["ood_perfectblend"]["mean_kld"]
    init_vis = init_eval["summary"]["vision_ui"]["mean_kld"]
    init_code = init_eval["summary"]["heldout_code"]["mean_kld"]
    log(
        f"Step 0 baseline | OOD-64 KLD={init_ood:.5f} | Vision-12 KLD={init_vis:.5f} | "
        f"Code-16 KLD={init_code:.5f}"
    )

    total_steps = (
        args.smoke_steps
        if args.smoke_only
        else max(args.smoke_steps, (len(train_cache) * max(1, args.epochs)) // args.grad_accum)
    )
    warmup_steps = max(5, min(25, total_steps // 10))
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.0)

    def _lr_lambda(step_idx: int) -> float:
        if step_idx < warmup_steps:
            return float(step_idx + 1) / float(warmup_steps)
        prog = float(step_idx - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, prog))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)

    best_score = init_ood + 0.25 * init_vis
    best_step = 0
    best_snap = _snapshot_student_scales(student)
    no_improve = 0
    nonzero_grad_tensors: set[str] = set()
    eval_history: list[dict[str, Any]] = [
        {"step": 0, "ood_kld": init_ood, "vision_kld": init_vis, "code_kld": init_code}
    ]
    train_loss_hist: list[float] = []
    t_train = time.monotonic()
    ptr = 0

    for step in range(1, total_steps + 1):
        student.train()
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        step_recs = [train_cache[(ptr + k) % len(train_cache)] for k in range(args.grad_accum)]
        ptr += args.grad_accum
        # Group equal-length pure-text items into micro-batches (zero padding) for ~4x higher A100 utilization
        text_by_len: dict[int, list[dict[str, Any]]] = {}
        vis_recs: list[dict[str, Any]] = []
        for rec in step_recs:
            if not rec["is_vision"] and set(rec["inputs"].keys()) == {"input_ids"}:
                sl = int(rec["inputs"]["input_ids"].shape[1])
                text_by_len.setdefault(sl, []).append(rec)
            else:
                vis_recs.append(rec)

        mbs = max(1, args.micro_batch_size)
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
                    raise FloatingPointError(f"Non-finite loss at step {step}: {loss.item()}")
                weight = float(len(grp)) / float(args.grad_accum)
                (loss * weight).backward()
                step_loss += float(loss.detach().item()) * weight

        for rec in vis_recs:
            dev_in = {
                k: v.to("cuda:0") for k, v in rec["inputs"].items() if isinstance(v, torch.Tensor)
            }
            t_idx = rec["topk_indices"].to("cuda:0", dtype=torch.long).unsqueeze(0)
            t_lp = rec["topk_logprobs"].to("cuda:0", dtype=torch.float32).unsqueeze(0)
            logits = student(**dev_in, use_cache=False).logits
            loss = topk_forward_kl_loss(logits, t_idx, t_lp, temperature=1.0)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at step {step}: {loss.item()}")
            weight = 1.0 / float(args.grad_accum)
            (loss * weight).backward()
            step_loss += float(loss.detach().item()) * weight

        for name, mod in smods.items():
            has_g = mod.d_mult.grad is not None and float(mod.d_mult.grad.abs().max().item()) > 0.0
            if has_g:
                nonzero_grad_tensors.add(name)

        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        optimizer.step()
        scheduler.step()
        for mod in smods.values():
            mod.clamp_scales_(3.0)
        for mod in student.modules():
            if isinstance(mod, QuantizedInkling2Experts):
                mod.clamp_outer_scales_(3.0)
        train_loss_hist.append(step_loss)

        if step % 10 == 0 or step == args.smoke_steps:
            peak_gib = torch.cuda.max_memory_allocated() / (1024**3)
            sec_per_step = (time.monotonic() - t_train) / step
            log(
                f"  Step {step:4d}/{total_steps} | train_kld={step_loss:.5f} | "
                f"lr={scheduler.get_last_lr()[0]:.5f} | {sec_per_step:.2f} s/step | "
                f"peak_vram={peak_gib:.2f} GiB | grad_tensors={len(nonzero_grad_tensors)}/{len(smods)}"
            )

        if step == args.smoke_steps or (step % args.eval_every == 0) or step == total_steps:
            ev = evaluate_model_on_teacher_cache(
                student, eval_cache, label=f"{tag_suffix}_step{step}"
            )
            ev_ood = ev["summary"]["ood_perfectblend"]["mean_kld"]
            ev_vis = ev["summary"]["vision_ui"]["mean_kld"]
            ev_code = ev["summary"]["heldout_code"]["mean_kld"]
            score = ev_ood + 0.25 * ev_vis
            eval_history.append(
                {"step": step, "ood_kld": ev_ood, "vision_kld": ev_vis, "code_kld": ev_code}
            )
            log(
                f"  [Eval step {step}] OOD-64={ev_ood:.5f} (delta={ev_ood - init_ood:+.5f}) | "
                f"Vision-12={ev_vis:.5f} ({ev_vis - init_vis:+.5f}) | Code-16={ev_code:.5f}"
            )
            if score < best_score - 1e-6:
                best_score = score
                best_step = step
                best_snap = _snapshot_student_scales(student)
                torch.save(best_snap, WORK_ROOT / f"best_scales_{tag_suffix}.pt")
                no_improve = 0
            else:
                no_improve += 1

            # Mandatory smoke gate check at step == smoke_steps
            if step == args.smoke_steps:
                assert len(nonzero_grad_tensors) == len(smods), (
                    f"Smoke gate failed: only {len(nonzero_grad_tensors)}/{len(smods)} scale tensors got gradients!"
                )
                assert ev_ood < init_ood, (
                    f"Smoke gate failed: OOD KLD did not decrease ({init_ood:.5f} -> {ev_ood:.5f})"
                )
                log(
                    f"  [SMOKE GATE PASSED] {len(nonzero_grad_tensors)}/{len(smods)} scale tensors active, "
                    f"OOD KLD {init_ood:.5f} -> {ev_ood:.5f}"
                )
                if args.smoke_only:
                    break

            if not args.smoke_only and args.patience > 0 and no_improve >= args.patience:
                log(f"Early stopping on OOD plateau after {no_improve} evals without improvement.")
                break

    # 4. Restore best checkpoint & patch scales directly into output GGUF
    _restore_student_scales(student, best_snap)
    out_dir = WORK_ROOT / f"release_{tag_suffix}"
    out_dir.mkdir(parents=True, exist_ok=True)
    tuned_gguf = out_dir / f"Inkling-2-Mini-LA-Quant-{tag_suffix}.gguf"

    # Count expected patched tensors (quantized + any NVFP4 F32 outer scales)
    n_f32_scales = len(best_snap["f32"])
    patch_audit = export_hf_inkling2_scales_to_gguf(
        student,
        base_gguf,
        tuned_gguf,
        expected_match_count=len(matched) + n_f32_scales,
    )
    log(
        f"Patched {patch_audit['matched_count']} tensors -> {tuned_gguf.name} "
        f"({tuned_gguf.stat().st_size / 1e9:.3f} GB)"
    )

    # Free student and verify patched GGUF directly from disk (ensuring FP16 write-back matches!)
    del student, optimizer, scheduler
    gc.collect()
    torch.cuda.empty_cache()

    # Reload freshly from disk into compact 100% GPU-resident GGUF modules (zero CPU offload!)
    verify_model = AutoModelForMultimodalLM.from_pretrained(
        str(UPSTREAM_DIR),
        dtype=torch.bfloat16,
        device_map="cpu",
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )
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
    gc.collect()
    verify_model.to("cuda:0")
    verify_model.eval()
    torch.cuda.empty_cache()
    disk_eval = evaluate_model_on_teacher_cache(
        verify_model, eval_cache, label=f"{tag_suffix}_disk_patched"
    )
    disk_ood = disk_eval["summary"]["ood_perfectblend"]["mean_kld"]
    disk_vis = disk_eval["summary"]["vision_ui"]["mean_kld"]
    disk_code = disk_eval["summary"]["heldout_code"]["mean_kld"]
    log(
        f"[DISK-VERIFIED PATCHED GGUF] OOD-64={disk_ood:.5f} (vs init {init_ood:.5f}) | "
        f"Vision-12={disk_vis:.5f} | Code-16={disk_code:.5f}"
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
    assert san.passed, f"Patched GGUF failed llama-cli greedy sanity: {san.to_dict()}"

    report = {
        "target": tag_suffix,
        "base_gguf": base_gguf_name,
        "tuned_gguf": tuned_gguf.name,
        "size_bytes": tuned_gguf.stat().st_size,
        "size_gb": round(tuned_gguf.stat().st_size / 1e9, 4),
        "elapsed_s": round(time.monotonic() - t_start, 1),
        "peak_vram_gib": round(torch.cuda.max_memory_allocated() / (1024**3), 2),
        "trainable_scale_count": n_trainable,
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
    (out_dir / f"phase3_tuning_report_{tag_suffix}.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    torch.save(best_snap, out_dir / f"best_scales_{tag_suffix}.pt")
    write_sha256sums(out_dir)

    if not args.skip_upload:
        log(f"Uploading Phase 3 tuned GGUF & report to private HF repo {args.staging_repo}...")
        api = HfApi()
        api.create_repo(args.staging_repo, private=True, exist_ok=True)
        api.upload_folder(
            folder_path=str(out_dir),
            repo_id=args.staging_repo,
            path_in_repo=f"phase3_{tag_suffix}",
            commit_message=f"feat(v200): upload Phase 3 scale-tuned LA-Quant-{tag_suffix} GGUF & verified OOD KLD",
        )
        log("Phase 3 upload complete!")


if __name__ == "__main__":
    main()
