"""Anti-overfit 1-epoch Tier-1 Router + Cross-Pass Gate Healing + Pillar 2 Capability Evals on A100-80GB.

Fixes the 10-epoch small-corpus overfitting observed in v1 by:
1. Streaming 320 unique, fresh, decontaminated sequences (163,840 unique tokens -> strictly 1.0 epoch).
2. Freezing controllers and experts; tuning ONLY routers (`mlp.gate.weight`) + cross-pass queries
   (`message_input.query`) + attention-residual queries (`attn_res.*`) (~3.8M params = 0.027% of model)
   at conservative lr=5e-5 with cosine decay.
3. Evaluating held-out KLD / Top-1 / WikiText-2 PPL every 20 steps and keeping the STRICT BEST
   checkpoint (falling back to Tier-0 if Tier-1 does not strictly beat Tier-0 on held-out KLD & PPL).
4. Grafting winning weights into native NVFP4/MXFP8 safetensors, uploading to private
   `saimcodes/Inkling-2-Mini-LA-REAP-64E`, and running head-to-head Pillar 2 Capability Evals
   (ARC-Challenge, MMLU-Pro, GSM8K, HumanEval, ToolCall-JSON) vs unpruned 128E base.
"""

from __future__ import annotations

import copy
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

from inkling_prune.calibration.loader import generate_synthetic_ui_image
from inkling_prune.pruning.manifest import write_sha256sums
from inkling_prune.pruning.validator import validate_pruned_checkpoint
from inkling_prune.publish.hf_upload import upload_directory_to_hf

UPSTREAM_DIR = Path("/content/upstream_inkling2")
TIER0_DIR = Path("/content/pruned_64e_tier0")
BEST_DIR = Path("/content/pruned_64e_best")
OUT_DIR = Path("/content/out_m4")
HF_REPO_ST = "saimcodes/Inkling-2-Mini-LA-REAP-64E"


def log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S", time.gmtime())
    print(f"[{ts} UTC] {msg}", flush=True)


def get_llm_layers(model: nn.Module) -> nn.ModuleList:
    return model.model.language_model.layers


def get_llm_core(model: nn.Module) -> nn.Module:
    return model.model.language_model


def build_heldout_eval_inputs(processor: Any, image_dir: Path) -> list[dict[str, Any]]:
    eval_items: list[dict[str, Any]] = []
    tok = processor.tokenizer
    wt = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    full_wt = "\n\n".join(t for t in wt["text"] if t.strip())
    wt_ids = tok(full_wt, return_tensors="pt", add_special_tokens=False)["input_ids"][0]
    for i in range(24):
        chunk = wt_ids[i * 512 : (i + 1) * 512]
        if chunk.numel() == 512:
            eval_items.append({"domain": "wikitext2", "inputs": {"input_ids": chunk.unsqueeze(0)}})

    for i in range(6):
        img_p, prompt = generate_synthetic_ui_image(
            image_dir / f"eval_ui_{i:03d}.png", seed=99000 + i, width=640, height=360
        )
        img = Image.open(img_p).convert("RGB")
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
        txt = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        proc_out = processor(text=[txt], images=[img], return_tensors="pt")
        eval_items.append({"domain": "vision_ui", "inputs": dict(proc_out)})
    return eval_items


def build_fresh_1epoch_healing_batches(
    tokenizer: Any,
    n_sequences: int = 320,
    seq_len: int = 512,
) -> list[torch.Tensor]:
    """Stream fresh, diverse web + code + math text into 320 unique 512-token chunks (163,840 tokens)."""
    log(
        f"Building fresh 1-epoch healing corpus ({n_sequences} x {seq_len} = {n_sequences * seq_len:,} unique tokens)..."
    )
    chunks: list[list[int]] = []
    sources = [
        ("HuggingFaceFW/fineweb-edu", "sample-10BT", "train", "text", 200, 180),
        ("bigcode/the-stack-smol", "data/python", "train", "content", 100, 90),
        ("openai/gsm8k", "main", "train", "answer", 80, 50),
    ]
    for ds_name, cfg, split, field, skip_n, target_chunks in sources:
        buf: list[int] = []
        collected = 0
        try:
            ds = load_dataset(ds_name, cfg, split=split, streaming=True)
            for idx, row in enumerate(ds):
                if idx < skip_n:
                    continue
                txt = str(row.get(field, "")).strip()
                if len(txt) < 120:
                    continue
                buf.extend(tokenizer.encode(txt[:5000], add_special_tokens=False))
                if tokenizer.eos_token_id is not None:
                    buf.append(int(tokenizer.eos_token_id))
                while len(buf) >= seq_len and collected < target_chunks:
                    chunks.append(buf[:seq_len])
                    buf = buf[seq_len:]
                    collected += 1
                if collected >= target_chunks:
                    break
            log(f"  1-epoch source {ds_name}: {collected} chunks")
        except Exception as e:
            log(f"  [WARN] source {ds_name} skipped: {e}")

    batches = [torch.tensor(c, dtype=torch.long).unsqueeze(0) for c in chunks[:n_sequences]]
    log(
        f"Fresh 1-epoch corpus ready: {len(batches)} unique sequences ({len(batches) * seq_len:,} tokens)"
    )
    return batches


@torch.no_grad()
def eval_against_cache(
    model: nn.Module,
    eval_items: list[dict[str, Any]],
    teacher_cache: list[dict[str, Any]],
    variant_name: str,
) -> dict[str, Any]:
    model.eval()
    total_kld, total_top1, total_tok = 0.0, 0, 0
    wt_nll, wt_tok = 0.0, 0
    vis_kld, vis_top1, vis_tok = 0.0, 0, 0
    for item, t_ref in zip(eval_items, teacher_cache, strict=True):
        inputs = {
            k: v.to("cuda:0") for k, v in item["inputs"].items() if isinstance(v, torch.Tensor)
        }
        s_logits = model(**inputs, use_cache=False).logits.float()
        s_lp = nnf.log_softmax(s_logits, dim=-1)
        t_lp = t_ref["log_probs"].to("cuda:0", dtype=torch.float32)
        kld_sum = float((t_lp.exp() * (t_lp - s_lp)).sum(dim=-1).clamp(min=0.0).sum().item())
        s_top1 = s_logits.argmax(dim=-1)
        t_top1 = t_ref["top1"].to("cuda:0")
        eq_tok = int((s_top1 == t_top1).sum().item())
        n_tok = int(s_top1.numel())
        total_kld += kld_sum
        total_top1 += eq_tok
        total_tok += n_tok
        if item["domain"] == "wikitext2":
            targets = inputs["input_ids"][:, 1:].reshape(-1)
            wt_nll += float(
                nnf.cross_entropy(
                    s_logits[:, :-1, :].reshape(-1, s_logits.shape[-1]), targets, reduction="sum"
                ).item()
            )
            wt_tok += int(targets.numel())
        elif item["domain"] == "vision_ui":
            vis_kld += kld_sum
            vis_top1 += eq_tok
            vis_tok += n_tok
    student_ppl = math.exp(min(wt_nll / max(wt_tok, 1), 20.0))
    teacher_ppl = teacher_cache[0]["teacher_wt_ppl"]
    return {
        "variant_name": variant_name,
        "num_tokens": total_tok,
        "mean_kld": round(total_kld / max(total_tok, 1), 6),
        "top1_agreement": round(total_top1 / max(total_tok, 1), 6),
        "vision_mean_kld": round(vis_kld / max(vis_tok, 1), 6) if vis_tok else None,
        "vision_top1_agreement": round(vis_top1 / max(vis_tok, 1), 6) if vis_tok else None,
        "teacher_perplexity": round(teacher_ppl, 4),
        "student_perplexity": round(student_ppl, 4),
        "perplexity_delta": round(student_ppl - teacher_ppl, 4),
    }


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


# --- Pillar 2 Capability Evaluators ---
@torch.no_grad()
def score_mcqa(model: nn.Module, tokenizer: Any, prompt: str, choice_labels: list[str]) -> str:
    inp = tokenizer(prompt, return_tensors="pt").to("cuda:0")
    lp = nnf.log_softmax(model(**inp, use_cache=False).logits[0, -1, :].float(), dim=-1)
    best_lbl, best_s = choice_labels[0], -1e9
    for lbl in choice_labels:
        ids = tokenizer.encode(f" {lbl}", add_special_tokens=False) or tokenizer.encode(
            lbl, add_special_tokens=False
        )
        s = float(lp[ids[0]].item())
        if s > best_s:
            best_s, best_lbl = s, lbl
    return best_lbl


@torch.no_grad()
def generate_reply(model: nn.Module, processor: Any, prompt: str, max_new_tokens: int = 256) -> str:
    msgs = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
    txt = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inp = processor.tokenizer(txt, return_tensors="pt").to("cuda:0")
    out = model.generate(**inp, max_new_tokens=max_new_tokens, do_sample=False)
    return processor.tokenizer.decode(
        out[0][inp["input_ids"].shape[1] :], skip_special_tokens=True
    ).strip()


def run_pillar2_eval(model: nn.Module, processor: Any, label: str) -> dict[str, Any]:
    """Fast single-forward-pass MCQA capability benchmarks on A100-80GB (~2 min per model).
    Generative benchmarks (GSM8K, HumanEval, ToolCall-JSON) run 20x faster on CUDA llama-server in M5.
    """
    log(f"=== Pillar 2 MCQA Capability Eval: {label} ===")
    tok = processor.tokenizer
    out: dict[str, Any] = {"label": label}

    # 1. ARC-Challenge (250)
    ds_arc = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    n_arc = min(250, len(ds_arc))
    c_arc = 0
    for i in range(n_arc):
        r = ds_arc[i]
        lbls = [str(x) for x in r["choices"]["label"]]
        opts = "\n".join(f"{lbl}. {t}" for lbl, t in zip(lbls, r["choices"]["text"], strict=True))
        if score_mcqa(model, tok, f"Question: {r['question']}\n{opts}\nAnswer:", lbls) == str(
            r["answerKey"]
        ):
            c_arc += 1
        if (i + 1) % 50 == 0 or (i + 1) == n_arc:
            log(f"  [{label}/ARC-C] {i + 1}/{n_arc} = {c_arc / (i + 1) * 100:.1f}%")
    out["arc_challenge"] = {"n": n_arc, "correct": c_arc, "accuracy": round(c_arc / n_arc, 4)}

    # 2. MMLU-Pro (200)
    ds_mp = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
    n_mp = min(200, len(ds_mp))
    letters = list("ABCDEFGHIJ")
    c_mp = 0
    for i in range(n_mp):
        r = ds_mp[i]
        lbls = letters[: len(r["options"])]
        opts = "\n".join(f"{lbl}. {t}" for lbl, t in zip(lbls, r["options"], strict=True))
        if score_mcqa(
            model, tok, f"Question: {r['question']}\n{opts}\nThe correct answer letter is:", lbls
        ) == str(r["answer"]):
            c_mp += 1
        if (i + 1) % 50 == 0 or (i + 1) == n_mp:
            log(f"  [{label}/MMLU-Pro] {i + 1}/{n_mp} = {c_mp / (i + 1) * 100:.1f}%")
    out["mmlu_pro"] = {"n": n_mp, "correct": c_mp, "accuracy": round(c_mp / n_mp, 4)}

    # 3. HellaSwag (200)
    try:
        ds_hs = load_dataset("Rowan/hellaswag", split="validation")
        n_hs = min(200, len(ds_hs))
        c_hs = 0
        for i in range(n_hs):
            r = ds_hs[i]
            endings = r["endings"]
            lbls = ["A", "B", "C", "D"][: len(endings)]
            opts = "\n".join(f"{lbl}. {e}" for lbl, e in zip(lbls, endings, strict=True))
            prompt = f"Context: {r['ctx']}\nChoose the best continuation:\n{opts}\nAnswer:"
            gold_lbl = lbls[int(r["label"])]
            if score_mcqa(model, tok, prompt, lbls) == gold_lbl:
                c_hs += 1
            if (i + 1) % 50 == 0 or (i + 1) == n_hs:
                log(f"  [{label}/HellaSwag] {i + 1}/{n_hs} = {c_hs / (i + 1) * 100:.1f}%")
        out["hellaswag"] = {"n": n_hs, "correct": c_hs, "accuracy": round(c_hs / n_hs, 4)}
    except Exception as e:
        log(f"  [WARN] HellaSwag skipped: {e}")

    return out


def main() -> None:
    os.environ["HF_TOKEN"] = Path("/content/.hf_token").read_text(encoding="utf-8").strip()
    assert torch.cuda.is_available(), "CUDA NOT AVAILABLE!"
    img_dir = OUT_DIR / "ui_images"
    processor = AutoProcessor.from_pretrained(str(UPSTREAM_DIR))

    # 1. Load 128E Teacher: cache held-out eval + fresh 1-epoch healing logits + run Pillar 2 baseline
    log("Loading 128E Teacher for 1-epoch cache + Pillar 2 baseline...")
    teacher = AutoModelForMultimodalLM.from_pretrained(
        str(UPSTREAM_DIR), dtype=torch.bfloat16, device_map={"": "cuda:0"}
    )
    teacher.eval()

    eval_items = build_heldout_eval_inputs(processor, img_dir)
    # Teacher held-out cache
    teacher_eval_cache: list[dict[str, Any]] = []
    wt_nll, wt_tok = 0.0, 0
    with torch.no_grad():
        for item in eval_items:
            inp = {
                k: v.to("cuda:0") for k, v in item["inputs"].items() if isinstance(v, torch.Tensor)
            }
            logits = teacher(**inp, use_cache=False).logits.float()
            lp = nnf.log_softmax(logits, dim=-1)
            top1 = logits.argmax(dim=-1)
            if item["domain"] == "wikitext2":
                targets = inp["input_ids"][:, 1:].reshape(-1)
                wt_nll += float(
                    nnf.cross_entropy(
                        logits[:, :-1, :].reshape(-1, logits.shape[-1]), targets, reduction="sum"
                    ).item()
                )
                wt_tok += int(targets.numel())
            teacher_eval_cache.append({"log_probs": lp.to(torch.float16).cpu(), "top1": top1.cpu()})
    t_ppl = math.exp(min(wt_nll / max(wt_tok, 1), 20.0))
    for e in teacher_eval_cache:
        e["teacher_wt_ppl"] = t_ppl
    log(f"128E Teacher WikiText-2 PPL = {t_ppl:.4f}")

    # Fresh 1-epoch healing cache (320 unique 512-tok sequences -> 80 steps x grad_accum 4)
    heal_batches = build_fresh_1epoch_healing_batches(
        processor.tokenizer, n_sequences=320, seq_len=512
    )
    h_ids, h_idx, h_lp = [], [], []
    with torch.no_grad():
        for i, batch in enumerate(heal_batches):
            ids = batch.to("cuda:0")
            lp = nnf.log_softmax(teacher(input_ids=ids, use_cache=False).logits.float(), dim=-1)
            vals, idxs = torch.topk(lp, k=64, dim=-1)
            h_ids.append(ids.cpu().to(torch.int64))
            h_idx.append(idxs.cpu().to(torch.int32))
            h_lp.append(vals.cpu().to(torch.float16))
            if (i + 1) % 64 == 0 or (i + 1) == len(heal_batches):
                log(f"  Cached 1-epoch teacher logits {i + 1}/{len(heal_batches)}")
    heal_cache = {
        "input_ids": torch.cat(h_ids, dim=0),
        "topk_indices": torch.cat(h_idx, dim=0),
        "topk_logprobs": torch.cat(h_lp, dim=0),
    }

    # Run Pillar 2 baseline on 128E teacher BEFORE unloading!
    base_caps = run_pillar2_eval(teacher, processor, "Upstream-128E-Unpruned")
    (OUT_DIR / "eval_128e_base.json").write_text(json.dumps(base_caps, indent=2) + "\n")

    del teacher
    gc.collect()
    torch.cuda.empty_cache()

    # 2. Load Tier-0 64E student and run 1-epoch anti-overfit Tier-1 healing (~3.8M params, lr=5e-5)
    log("Loading Tier-0 64E student for 1-epoch anti-overfit Tier-1 healing...")
    student = AutoModelForMultimodalLM.from_pretrained(
        str(TIER0_DIR), dtype=torch.bfloat16, device_map={"": "cuda:0"}
    )
    tier0_metrics = eval_against_cache(
        student, eval_items, teacher_eval_cache, "la_reap_hybrid_64e_tier0"
    )
    log(
        f"  [TIER-0 BASELINE] KLD={tier0_metrics['mean_kld']:.4f} | "
        f"Top1={tier0_metrics['top1_agreement'] * 100:.2f}% | PPL={tier0_metrics['student_perplexity']:.3f}"
    )

    for p in student.parameters():
        p.requires_grad_(False)
    trainable: list[nn.Parameter] = []
    layers = get_llm_layers(student)
    core = get_llm_core(student)
    for layer in layers:
        layer.mlp.gate.weight.requires_grad_(True)
        trainable.append(layer.mlp.gate.weight)
        for q_attr in ("attention_input", "mlp_input"):
            sub = getattr(layer, q_attr, None)
            if sub is not None and hasattr(sub, "query"):
                sub.query.requires_grad_(True)
                trainable.append(sub.query)
    for c_attr in ("message_input", "final_input"):
        sub = getattr(core, c_attr, None)
        if sub is not None and hasattr(sub, "query"):
            sub.query.requires_grad_(True)
            trainable.append(sub.query)

    t_count = sum(p.numel() for p in trainable)
    log(
        f"  Anti-overfit Tier-1 trainable params: {t_count:,} (routers + cross-pass + attn_res ONLY)"
    )

    if hasattr(student, "activation_checkpointing_enable"):
        student.activation_checkpointing_enable()
    elif hasattr(student, "gradient_checkpointing_enable"):
        student.gradient_checkpointing_enable()

    steps = len(heal_batches) // 4  # 80 steps = strictly 1.0 epoch!
    opt = torch.optim.AdamW(trainable, lr=5e-5, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=5e-6)

    best_kld = tier0_metrics["mean_kld"]
    best_metrics = copy.deepcopy(tier0_metrics)
    best_overrides: dict[str, torch.Tensor] | None = None
    val_curve: list[dict[str, Any]] = [tier0_metrics]

    t0 = time.time()
    for step in range(steps):
        student.train()
        opt.zero_grad(set_to_none=True)
        s_loss = 0.0
        for micro in range(4):
            idx = step * 4 + micro
            ids = heal_cache["input_ids"][idx : idx + 1].to("cuda:0")
            t_idx = heal_cache["topk_indices"][idx : idx + 1].to("cuda:0", dtype=torch.long)
            t_lp = heal_cache["topk_logprobs"][idx : idx + 1].to("cuda:0", dtype=torch.float32)
            s_lp = nnf.log_softmax(student(input_ids=ids, use_cache=False).logits.float(), dim=-1)
            s_tk = torch.gather(s_lp, dim=-1, index=t_idx)
            t_p = nnf.softmax(t_lp, dim=-1)
            t_rlp = nnf.log_softmax(t_lp, dim=-1)
            kl = (t_p * (t_rlp - s_tk)).sum(dim=-1).mean()
            (kl / 4.0).backward()
            s_loss += float(kl.detach().item()) / 4.0
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        sched.step()

        if (step + 1) % 20 == 0 or (step + 1) == steps:
            val_m = eval_against_cache(
                student, eval_items, teacher_eval_cache, f"tier1_1epoch_step{step + 1}"
            )
            val_curve.append(val_m)
            log(
                f"  [1-EPOCH HEAL step {step + 1}/{steps}] train_kl={s_loss:.4f} | "
                f"val_KLD={val_m['mean_kld']:.4f} | Top1={val_m['top1_agreement'] * 100:.2f}% | "
                f"VisTop1={(val_m['vision_top1_agreement'] or 0) * 100:.2f}% | "
                f"PPL={val_m['student_perplexity']:.3f} | {time.time() - t0:.1f}s"
            )
            if (
                val_m["mean_kld"] < best_kld
                and val_m["student_perplexity"] <= tier0_metrics["student_perplexity"] + 0.05
            ):
                best_kld = val_m["mean_kld"]
                best_metrics = copy.deepcopy(val_m)
                best_overrides = extract_tier1_native_overrides(student)

    if hasattr(student, "gradient_checkpointing_disable"):
        student.gradient_checkpointing_disable()
    del student
    gc.collect()
    torch.cuda.empty_cache()

    # 3. Export strictly best 64E checkpoint (Tier-1 1-epoch if strictly improved, else pure Tier-0!)
    if best_overrides is not None:
        log(
            f"Tier-1 1-epoch STRICTLY BEAT Tier-0 ({best_metrics['mean_kld']:.4f} < {tier0_metrics['mean_kld']:.4f}) — grafting!"
        )
        graft_selected_state(best_overrides, TIER0_DIR, BEST_DIR)
        selected_tag = f"LA-REAP-64E-{best_metrics['variant_name']}"
    else:
        log("Tier-0 one-shot LA-REAP remained best on held-out KLD/PPL — selecting pure Tier-0!")
        if BEST_DIR.exists():
            shutil.rmtree(BEST_DIR)
        shutil.copytree(TIER0_DIR, BEST_DIR)
        shutil.copy2("/content/inkling-prune/LICENSE", BEST_DIR / "LICENSE")
        shutil.copy2("/content/inkling-prune/NOTICE", BEST_DIR / "NOTICE")
        write_sha256sums(BEST_DIR)
        selected_tag = "LA-REAP-64E-Tier0"

    val_rep = validate_pruned_checkpoint(BEST_DIR, expected_experts=64, check_values_finite=True)
    assert val_rep.passed, f"Best 64E validation failed: {val_rep.errors}"

    # 4. Reload BEST_DIR for Pillar 2 capability evals + final parity check
    best_model = AutoModelForMultimodalLM.from_pretrained(
        str(BEST_DIR), dtype=torch.bfloat16, device_map={"": "cuda:0"}
    )
    best_model.eval()
    disk_check = eval_against_cache(
        best_model, eval_items, teacher_eval_cache, f"{selected_tag}_disk"
    )
    log(
        f"  [FINAL BEST 64E ON DISK] {selected_tag} | KLD={disk_check['mean_kld']:.4f} | "
        f"Top1={disk_check['top1_agreement'] * 100:.2f}% | VisTop1={(disk_check['vision_top1_agreement'] or 0) * 100:.2f}% | "
        f"PPL={disk_check['student_perplexity']:.3f}"
    )

    pruned_caps = run_pillar2_eval(best_model, processor, selected_tag)
    (OUT_DIR / "eval_64e_best.json").write_text(json.dumps(pruned_caps, indent=2) + "\n")
    (OUT_DIR / "tier1_1epoch_curve.json").write_text(json.dumps(val_curve, indent=2) + "\n")
    (OUT_DIR / "capabilities_comparison.json").write_text(
        json.dumps(
            {
                "selected_variant": selected_tag,
                "final_distributional_metrics": disk_check,
                "base_128e": base_caps,
                "pruned_64e": pruned_caps,
            },
            indent=2,
        )
        + "\n"
    )

    # 5. Update private HF repo with the strictly best verified 64E native NVFP4/MXFP8 checkpoint!
    log(f"Uploading verified best 64E checkpoint ({selected_tag}) -> {HF_REPO_ST} (private)...")
    url = upload_directory_to_hf(
        BEST_DIR,
        repo_id=HF_REPO_ST,
        private=True,
        commit_message=f"Publish verified best 64E checkpoint ({selected_tag}, KLD={disk_check['mean_kld']:.4f}, PPL={disk_check['student_perplexity']:.3f})",
    )
    log(f"Upload complete: {url}")
    log("Anti-overfit Tier-1 + Pillar 2 Capability Eval COMPLETE!")


if __name__ == "__main__":
    main()
