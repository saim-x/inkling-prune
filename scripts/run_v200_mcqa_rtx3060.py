r"""Local RTX 3060 12 GB Zero-Shot MCQA Benchmark (`v2.0.0` `LA-Quant` & `Ora` peers, `0 CU`).

Reuses the EXACT zero-shot next-token logprob prompts, HF dataset splits, and scoring logic
from `scripts/colab_v101_unpruned_baseline_l4.py` (`score_mcqa_server`) on pinned
`llama-server b12818`:
- `allenai/ai2_arc` (`ARC-Challenge`, `test[:250]`)
- `Rowan/hellaswag` (`validation[:200]`)
- `TIGER-Lab/MMLU-Pro` (`test[:200]`)

Evaluates:
- `la_quant_2.4bpw` (`Inkling-2-Mini-LA-Quant-2.4bpw.gguf`)
- `la_quant_2.6bpw` (`Inkling-2-Mini-LA-Quant-2.6bpw.gguf`)
- `ora_2.6bpw` (`Inkling-2-Mini-Ora-2.6bpw.gguf`, if cached locally)
- `ora_2.4bpw` (`Inkling-2-Mini-Ora-2.4bpw.gguf`, if cached locally)

Checkpoints incrementally after each benchmark to `results/v200/la_quant_mcqa_rtx3060.json`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from scripts.run_m6b_rtx3060 import REPO_ROOT
from scripts.run_v110_local_coding_eval import (
    UNSLOTH_MODEL_DIR,
    _load_hf_split_rows,
    _start_local_server,
    _stop_local_server,
)
from scripts.run_v200_la_quant_rtx3060 import LA_MODEL_DIR
from scripts.run_v200_ora_baseline_rtx3060 import LOG_DIR, ORA_MODEL_DIR, V200_RESULTS

OUT_JSON = V200_RESULTS / "la_quant_mcqa_rtx3060.json"
LLAMA_TAG = "b12818"


def log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S", time.gmtime())
    print(f"[{ts} UTC] [v2.0.0-MCQA-RTX3060] {msg}", flush=True)


def _post_json(url: str, payload: dict[str, Any], timeout: float = 180.0) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data: dict[str, Any] = json.loads(r.read().decode("utf-8"))
        return data


def _save_state(state: dict[str, Any]) -> None:
    V200_RESULTS.mkdir(parents=True, exist_ok=True)
    tmp = OUT_JSON.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    tmp.replace(OUT_JSON)


def _gpu_vram_used_mib() -> int:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
        ).strip()
        return int(out.splitlines()[0].strip())
    except Exception:
        return -1


def score_mcqa_server(base_url: str, prompt: str, labels: list[str]) -> str:
    """Zero-shot next-token logprob MCQA scoring via llama-server `/completion`.

    Exact parity with `scripts/colab_v101_unpruned_baseline_l4.py::score_mcqa_server`.
    """
    data = _post_json(
        f"{base_url}/completion",
        {
            "prompt": prompt,
            "n_predict": 1,
            "temperature": 0.0,
            "n_probs": 64,
            "cache_prompt": False,
        },
        timeout=60.0,
    )
    probs = data.get("completion_probabilities") or []
    best_lbl = labels[0]
    best_logp = -1e18
    if probs and isinstance(probs[0], dict):
        top = probs[0].get("top_logprobs") or probs[0].get("probs") or []
        tok_map: dict[str, float] = {}
        for item in top:
            tok_s = str(item.get("token", item.get("tok_str", ""))).strip()
            lp = item.get("logprob")
            if lp is None and "prob" in item:
                lp = math.log(max(float(item["prob"]), 1e-12))
            if tok_s and lp is not None and tok_s not in tok_map:
                tok_map[tok_s] = float(lp)
        for lbl in labels:
            lp_val = tok_map.get(lbl.strip(), -1e9)
            if lp_val > best_logp:
                best_logp = lp_val
                best_lbl = lbl
    else:
        txt = str(data.get("content", "")).strip()
        for lbl in labels:
            if txt.startswith(lbl):
                return lbl
    return best_lbl


def eval_arc_challenge(
    base_url: str, rows: list[dict[str, Any]], *, workers: int, label: str
) -> dict[str, Any]:
    n = len(rows)
    t0 = time.monotonic()

    def _one(i: int) -> bool:
        r = rows[i]
        lbls = [str(x) for x in r["choices"]["label"]]
        opts = "\n".join(f"{lbl}. {t}" for lbl, t in zip(lbls, r["choices"]["text"], strict=True))
        pred = score_mcqa_server(base_url, f"Question: {r['question']}\n{opts}\nAnswer:", lbls)
        return pred == str(r["answerKey"])

    correct = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for done_i, ok in enumerate(ex.map(_one, range(n)), 1):
            if ok:
                correct += 1
            if done_i % 50 == 0 or done_i == n:
                log(
                    f"  [{label}/ARC-C] {done_i}/{n} = {correct / done_i * 100:.1f}% "
                    f"| {time.monotonic() - t0:.1f}s"
                )
    return {
        "n": n,
        "correct": correct,
        "accuracy": round(correct / max(n, 1), 4),
        "elapsed_s": round(time.monotonic() - t0, 1),
    }


def eval_hellaswag(
    base_url: str, rows: list[dict[str, Any]], *, workers: int, label: str
) -> dict[str, Any]:
    n = len(rows)
    t0 = time.monotonic()

    def _one(i: int) -> bool:
        r = rows[i]
        endings = r["endings"]
        lbls = ["A", "B", "C", "D"][: len(endings)]
        opts = "\n".join(f"{lbl}. {e}" for lbl, e in zip(lbls, endings, strict=True))
        pred = score_mcqa_server(
            base_url,
            f"Context: {r['ctx']}\nChoose the best continuation:\n{opts}\nAnswer:",
            lbls,
        )
        return pred == lbls[int(r["label"])]

    correct = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for done_i, ok in enumerate(ex.map(_one, range(n)), 1):
            if ok:
                correct += 1
            if done_i % 50 == 0 or done_i == n:
                log(
                    f"  [{label}/HellaSwag] {done_i}/{n} = {correct / done_i * 100:.1f}% "
                    f"| {time.monotonic() - t0:.1f}s"
                )
    return {
        "n": n,
        "correct": correct,
        "accuracy": round(correct / max(n, 1), 4),
        "elapsed_s": round(time.monotonic() - t0, 1),
    }


def eval_mmlu_pro(
    base_url: str, rows: list[dict[str, Any]], *, workers: int, label: str
) -> dict[str, Any]:
    n = len(rows)
    t0 = time.monotonic()
    letters = list("ABCDEFGHIJ")

    def _one(i: int) -> bool:
        r = rows[i]
        lbls = letters[: len(r["options"])]
        opts = "\n".join(f"{lbl}. {t}" for lbl, t in zip(lbls, r["options"], strict=True))
        pred = score_mcqa_server(
            base_url,
            f"Question: {r['question']}\n{opts}\nThe correct answer letter is:",
            lbls,
        )
        return pred == str(r["answer"])

    correct = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for done_i, ok in enumerate(ex.map(_one, range(n)), 1):
            if ok:
                correct += 1
            if done_i % 50 == 0 or done_i == n:
                log(
                    f"  [{label}/MMLU-Pro] {done_i}/{n} = {correct / done_i * 100:.1f}% "
                    f"| {time.monotonic() - t0:.1f}s"
                )
    return {
        "n": n,
        "correct": correct,
        "accuracy": round(correct / max(n, 1), 4),
        "elapsed_s": round(time.monotonic() - t0, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="v2.0.0 Local RTX 3060 12 GB MCQA Benchmark")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["la_quant_2.4bpw", "la_quant_2.6bpw", "ora_2.6bpw", "ora_2.4bpw"],
        choices=["la_quant_2.4bpw", "la_quant_2.6bpw", "ora_2.6bpw", "ora_2.4bpw", "ud_iq2_xxs"],
    )
    parser.add_argument("--n-parallel", type=int, default=2)
    parser.add_argument("--port", type=int, default=8095)
    args = parser.parse_args()

    os.environ["HF_HOME"] = str(REPO_ROOT / ".cache" / "hf")
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    V200_RESULTS.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    log("Loading exact MCQA splits via HF Datasets Server (cached on D:)...")
    ds_arc = _load_hf_split_rows(
        "allenai/ai2_arc", "ARC-Challenge", "test", 250, "arc_challenge_250"
    )
    ds_hs = _load_hf_split_rows("Rowan/hellaswag", "default", "validation", 200, "hellaswag_200")
    ds_mp = _load_hf_split_rows("TIGER-Lab/MMLU-Pro", "default", "test", 200, "mmlu_pro_200")
    log(
        f"Loaded datasets cleanly: ARC-C={len(ds_arc)}, HellaSwag={len(ds_hs)}, MMLU-Pro={len(ds_mp)}"
    )

    if OUT_JSON.exists():
        state: dict[str, Any] = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        log(f"Resumed {OUT_JSON} with models={list(state.get('models', {}))}")
    else:
        state = {
            "gpu": "NVIDIA GeForce RTX 3060 12 GB",
            "llama_cpp_tag": LLAMA_TAG,
            "harness": "zero_shot_next_token_logprob_completion_parity_v101",
            "datasets": {
                "arc_challenge_250": "allenai/ai2_arc (ARC-Challenge, test[:250])",
                "hellaswag_200": "Rowan/hellaswag (default, validation[:200])",
                "mmlu_pro_200": "TIGER-Lab/MMLU-Pro (default, test[:200])",
            },
            "models": {},
        }

    specs: dict[str, Path] = {
        "la_quant_2.4bpw": LA_MODEL_DIR / "Inkling-2-Mini-LA-Quant-2.4bpw.gguf",
        "la_quant_2.6bpw": LA_MODEL_DIR / "Inkling-2-Mini-LA-Quant-2.6bpw.gguf",
        "ora_2.6bpw": ORA_MODEL_DIR / "Inkling-2-Mini-Ora-2.6bpw.gguf",
        "ora_2.4bpw": ORA_MODEL_DIR / "Inkling-2-Mini-Ora-2.4bpw.gguf",
        "ud_iq2_xxs": UNSLOTH_MODEL_DIR / "Inkling-2-Mini-UD-IQ2_XXS.gguf",
    }

    for tag in args.models:
        model_path = specs[tag]
        if not model_path.exists():
            log(f"Skipping {tag}: GGUF not found at {model_path}")
            continue

        rec: dict[str, Any] = state["models"].setdefault(
            tag,
            {
                "label": tag,
                "file": model_path.name,
                "size_gb": round(model_path.stat().st_size / 1e9, 4),
            },
        )
        if all(k in rec for k in ("arc_challenge_250", "hellaswag_200", "mmlu_pro_200")):
            log(f"[{tag}] MCQA already complete; skipping.")
            continue

        n_par = args.n_parallel
        ctx_sz = 2048 * n_par
        base_url = f"http://127.0.0.1:{args.port}"
        log(f"=== Local MCQA Suite: {tag} ({model_path.stat().st_size / 1e9:.2f} GB) ===")
        proc, fh = _start_local_server(
            model_path,
            LOG_DIR / f"v200_mcqa_{tag}.log",
            port=args.port,
            n_parallel=n_par,
            ctx_size=ctx_sz,
        )
        try:
            vram_mib = _gpu_vram_used_mib()
            rec["vram_mib_loaded"] = vram_mib
            log(f"  [{tag}] CUDA VRAM loaded={vram_mib} MiB (np={n_par}, c={ctx_sz})")
            if "arc_challenge_250" not in rec:
                rec["arc_challenge_250"] = eval_arc_challenge(
                    base_url, ds_arc, workers=n_par, label=tag
                )
                _save_state(state)
            if "hellaswag_200" not in rec:
                rec["hellaswag_200"] = eval_hellaswag(base_url, ds_hs, workers=n_par, label=tag)
                _save_state(state)
            if "mmlu_pro_200" not in rec:
                rec["mmlu_pro_200"] = eval_mmlu_pro(base_url, ds_mp, workers=n_par, label=tag)
                _save_state(state)
            log(
                f"  [{tag}] DONE: ARC-C={rec['arc_challenge_250']['accuracy'] * 100:.1f}% | "
                f"HellaSwag={rec['hellaswag_200']['accuracy'] * 100:.1f}% | "
                f"MMLU-Pro={rec['mmlu_pro_200']['accuracy'] * 100:.1f}%"
            )
        finally:
            _stop_local_server(proc, fh)

    log(f"ALL v2.0.0 LOCAL MCQA BENCHMARKS COMPLETE -> {OUT_JSON}")


if __name__ == "__main__":
    main()
