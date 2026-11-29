"""Colab A100-80GB Pillar 2 Capability Evaluation Suite (Unpruned 128E vs LA-REAP-64E Healed).

Evaluates head-to-head on identical subsets & deterministic greedy decoding:
- GSM8K (math reasoning, 100 test items)
- ARC-Challenge (science/reasoning MCQA, 200 test items)
- MMLU-Pro (general knowledge & reasoning MCQA, 150 test items)
- HumanEval (functional Python code execution via sandboxed unit tests, 60 items)
- Tool-Calling JSON Schema Adherence (100 multi-tool prompts)
"""

from __future__ import annotations

import gc
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as nnf
from datasets import load_dataset
from eval.run_coding_eval import generate_tool_call_prompts, validate_tool_call_response
from transformers import AutoModelForMultimodalLM, AutoProcessor

UPSTREAM_DIR = Path("/content/upstream_inkling2")
HEALED_DIR = Path("/content/pruned_64e_healed")
OUT_DIR = Path("/content/out_m5_eval")


def log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S", time.gmtime())
    print(f"[{ts} UTC] {msg}", flush=True)


@torch.no_grad()
def generate_chat_reply(
    model: nn.Module,
    processor: Any,
    prompt: str,
    max_new_tokens: int = 256,
) -> str:
    messages = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
    txt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inp = processor.tokenizer(txt, return_tensors="pt").to("cuda:0")
    out_ids = model.generate(**inp, max_new_tokens=max_new_tokens, do_sample=False)
    gen = processor.tokenizer.decode(
        out_ids[0][inp["input_ids"].shape[1] :], skip_special_tokens=True
    )
    return gen.strip()


@torch.no_grad()
def score_mcqa_choices(
    model: nn.Module,
    tokenizer: Any,
    prompt: str,
    choice_labels: list[str],
) -> str:
    """Zero-shot log-likelihood scoring over choice letters (A, B, C, ...)."""
    inp = tokenizer(prompt, return_tensors="pt").to("cuda:0")
    logits = model(**inp, use_cache=False).logits[0, -1, :].float()
    log_probs = nnf.log_softmax(logits, dim=-1)

    best_label = choice_labels[0]
    best_score = -1e9
    for label in choice_labels:
        ids = tokenizer.encode(f" {label}", add_special_tokens=False)
        if not ids:
            ids = tokenizer.encode(label, add_special_tokens=False)
        score = float(log_probs[ids[0]].item())
        if score > best_score:
            best_score = score
            best_label = label
    return best_label


def eval_arc_challenge(model: nn.Module, tokenizer: Any, limit: int = 200) -> dict[str, Any]:
    ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    n = min(limit, len(ds))
    correct = 0
    for i in range(n):
        row = ds[i]
        labels = [str(x) for x in row["choices"]["label"]]
        texts = [str(x) for x in row["choices"]["text"]]
        opts = "\n".join(f"{lbl}. {txt}" for lbl, txt in zip(labels, texts, strict=True))
        prompt = f"Question: {row['question']}\n{opts}\nAnswer:"
        pred = score_mcqa_choices(model, tokenizer, prompt, labels)
        if pred == str(row["answerKey"]):
            correct += 1
        if (i + 1) % 50 == 0 or (i + 1) == n:
            log(f"    [ARC-C] {i + 1}/{n} acc={correct / (i + 1) * 100:.1f}%")
    return {
        "benchmark": "ARC-Challenge",
        "n": n,
        "correct": correct,
        "accuracy": round(correct / n, 4),
    }


def eval_mmlu_pro(model: nn.Module, tokenizer: Any, limit: int = 150) -> dict[str, Any]:
    ds = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
    n = min(limit, len(ds))
    letters = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J"]
    correct = 0
    for i in range(n):
        row = ds[i]
        options = row["options"]
        labels = letters[: len(options)]
        opts = "\n".join(f"{lbl}. {txt}" for lbl, txt in zip(labels, options, strict=True))
        prompt = f"Question: {row['question']}\n{opts}\nThe correct answer letter is:"
        pred = score_mcqa_choices(model, tokenizer, prompt, labels)
        if pred == str(row["answer"]):
            correct += 1
        if (i + 1) % 50 == 0 or (i + 1) == n:
            log(f"    [MMLU-Pro] {i + 1}/{n} acc={correct / (i + 1) * 100:.1f}%")
    return {"benchmark": "MMLU-Pro", "n": n, "correct": correct, "accuracy": round(correct / n, 4)}


def _extract_last_number(text: str) -> str | None:
    cleaned = text.replace(",", "")
    nums = re.findall(r"-?\d+(?:\.\d+)?", cleaned)
    return nums[-1] if nums else None


def eval_gsm8k(model: nn.Module, processor: Any, limit: int = 80) -> dict[str, Any]:
    ds = load_dataset("openai/gsm8k", "main", split="test")
    n = min(limit, len(ds))
    correct = 0
    for i in range(n):
        row = ds[i]
        gold = row["answer"].split("####")[-1].strip().replace(",", "")
        prompt = (
            f"Solve this math problem concisely and end with '#### <final_number>'.\n\n"
            f"Problem: {row['question']}"
        )
        reply = generate_chat_reply(model, processor, prompt, max_new_tokens=256)
        pred_raw = reply.split("####")[-1] if "####" in reply else reply
        pred = _extract_last_number(pred_raw)
        if pred is not None and gold == pred:
            correct += 1
        if (i + 1) % 20 == 0 or (i + 1) == n:
            log(f"    [GSM8K] {i + 1}/{n} acc={correct / (i + 1) * 100:.1f}%")
    return {"benchmark": "GSM8K", "n": n, "correct": correct, "accuracy": round(correct / n, 4)}


def _extract_python_code(reply: str, prompt_header: str) -> str:
    if "```python" in reply:
        body = reply.split("```python", 1)[1].split("```", 1)[0]
    elif "```" in reply:
        body = reply.split("```", 1)[1].split("```", 1)[0]
    else:
        body = reply
    if "def " in body:
        return body
    return prompt_header + "\n" + body


def eval_humaneval(model: nn.Module, processor: Any, limit: int = 50) -> dict[str, Any]:
    ds = load_dataset("openai/openai_humaneval", split="test")
    n = min(limit, len(ds))
    passed = 0
    for i in range(n):
        row = ds[i]
        prompt = (
            "Complete the following Python function. Output ONLY valid Python code inside a ```python``` block.\n\n"
            + row["prompt"]
        )
        reply = generate_chat_reply(model, processor, prompt, max_new_tokens=256)
        code = _extract_python_code(reply, row["prompt"])
        test_prog = (
            f"{row['prompt']}\npass\n\n{code}\n\n{row['test']}\ncheck({row['entry_point']})\n"
        )
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
            tf.write(test_prog)
            tf_path = tf.name
        try:
            proc = subprocess.run([sys.executable, tf_path], timeout=5, capture_output=True)
            if proc.returncode == 0:
                passed += 1
        except Exception:
            pass
        finally:
            Path(tf_path).unlink(missing_ok=True)
        if (i + 1) % 10 == 0 or (i + 1) == n:
            log(f"    [HumanEval] {i + 1}/{n} pass@1={passed / (i + 1) * 100:.1f}%")
    return {"benchmark": "HumanEval", "n": n, "passed": passed, "pass_at_1": round(passed / n, 4)}


def eval_tool_json(model: nn.Module, processor: Any, limit: int = 100) -> dict[str, Any]:
    prompts = generate_tool_call_prompts(limit)
    valid_json = 0
    valid_schema = 0
    for i, item in enumerate(prompts):
        reply = generate_chat_reply(model, processor, item["prompt"], max_new_tokens=96)
        ok_json, ok_schema = validate_tool_call_response(
            reply, item["expected_tool"], item["required_args"]
        )
        valid_json += int(ok_json)
        valid_schema += int(ok_schema)
        if (i + 1) % 25 == 0 or (i + 1) == limit:
            log(f"    [ToolJSON] {i + 1}/{limit} schema={valid_schema / (i + 1) * 100:.1f}%")
    return {
        "benchmark": "ToolCall-JSON",
        "n": limit,
        "valid_json": valid_json,
        "valid_schema": valid_schema,
        "adherence_rate": round(valid_schema / limit, 4),
    }


def evaluate_checkpoint(ckpt_dir: Path, label: str) -> dict[str, Any]:
    log(f"=== Evaluating {label} ({ckpt_dir}) ===")
    processor = AutoProcessor.from_pretrained(str(ckpt_dir))
    model = AutoModelForMultimodalLM.from_pretrained(
        str(ckpt_dir),
        dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
    )
    model.eval()
    res: dict[str, Any] = {"label": label, "checkpoint": str(ckpt_dir)}
    res["arc_challenge"] = eval_arc_challenge(model, processor.tokenizer, limit=200)
    res["mmlu_pro"] = eval_mmlu_pro(model, processor.tokenizer, limit=150)
    res["gsm8k"] = eval_gsm8k(model, processor, limit=80)
    res["humaneval"] = eval_humaneval(model, processor, limit=50)
    res["tool_json"] = eval_tool_json(model, processor, limit=100)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return res


def main() -> None:
    os.environ["HF_TOKEN"] = Path("/content/.hf_token").read_text(encoding="utf-8").strip()
    assert torch.cuda.is_available(), "CUDA NOT AVAILABLE!"
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    healed_res = evaluate_checkpoint(HEALED_DIR, "LA-REAP-64E-Tier1-Healed")
    (OUT_DIR / "eval_64e_healed.json").write_text(json.dumps(healed_res, indent=2) + "\n")

    base_res = evaluate_checkpoint(UPSTREAM_DIR, "Upstream-128E-Unpruned")
    (OUT_DIR / "eval_128e_base.json").write_text(json.dumps(base_res, indent=2) + "\n")

    combined = {"base_128e": base_res, "la_reap_64e_healed": healed_res}
    (OUT_DIR / "capabilities_comparison.json").write_text(json.dumps(combined, indent=2) + "\n")
    log("Pillar 2 capability evaluation COMPLETE!")


if __name__ == "__main__":
    main()
