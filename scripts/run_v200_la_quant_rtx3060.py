r"""Phase 4 (`v2.0.0` `LA-Quant`) — Local RTX 3060 12 GB Full Hardware + Coding + Vision Suite.

Runs the exact apples-to-apples local RTX 3060 12 GB harness (`llama.cpp b12818`,
native `/completion` with `Thinking effort level`) on tuned `LA-Quant` GGUFs stored on `D:`:
- `la_quant_2.6bpw` (`Inkling-2-Mini-LA-Quant-2.6bpw.gguf`, <= 8.45 GB):
  1. `llama-bench` at 4K, 16K, 32K, 64K (VRAM/RSS/pp/tg)
  2. `llama-server + mmproj-F16 + DSpark` sweep (`no_draft`, `draft_max=2, 3`)
  3. Playwright `1280x800` Vision Grounding (`som` + `coords`)
  4. Coding & Tool Suite (`HumanEval-164 effort=0`, `MBPP-100 effort=0`, `Tool-100`, `GSM8K-60 effort=0.2`)
- `la_quant_2.4bpw` (`Inkling-2-Mini-LA-Quant-2.4bpw.gguf`, <= 7.75 GB):
  1. `llama-bench` at 4K, 16K, 32K, 64K
  2. `llama-server + mmproj-F16 + DSpark` sweep (`no_draft`, `draft_max=2, 3`)
  3. Playwright `1280x800` Vision Grounding (`som` + `coords`)
  4. Optional Coding & Tool Suite (`--coding-on-24`)

Checkpoints incrementally to `results/v200/la_quant_rtx3060.json`.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

from scripts.run_m6b_rtx3060 import MODEL_DIR, REPO_ROOT
from scripts.run_v110_local_coding_eval import (
    _load_hf_split_rows,
    _start_local_server,
    _stop_local_server,
    eval_gsm8k,
    eval_humaneval,
    eval_mbpp,
    eval_tool_calling_100,
)
from scripts.run_v200_ora_baseline_rtx3060 import (
    LOG_DIR,
    V200_RESULTS,
    _run_bench_depths_safe,
    _run_server_dspark_and_vision,
)

LA_MODEL_DIR = REPO_ROOT / ".cache" / "models" / "la_quant"
LA_OUT = V200_RESULTS / "la_quant_rtx3060.json"


def log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S", time.gmtime())
    print(f"[{ts} UTC] [Phase4-LAQuant-RTX3060] {msg}", flush=True)


def _save_state(state: dict[str, Any]) -> None:
    V200_RESULTS.mkdir(parents=True, exist_ok=True)
    tmp = LA_OUT.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    tmp.replace(LA_OUT)


def _run_coding_suite(
    model_gguf: Path,
    tag: str,
    rec: dict[str, Any],
    state: dict[str, Any],
    *,
    n_parallel: int = 2,
) -> None:
    coding = rec.setdefault("coding_and_tool", {})
    if all(
        k in coding
        for k in (
            "humaneval_164_direct_effort0",
            "mbpp_100_direct_effort0",
            "tool_calling_100",
            "gsm8k_60_reasoning_low",
        )
    ):
        log(f"[{tag}] Coding suite already complete; skipping.")
        return

    ds_he = _load_hf_split_rows(
        "openai/openai_humaneval", "openai_humaneval", "test", 164, "humaneval_164"
    )
    ds_mb = _load_hf_split_rows(
        "google-research-datasets/mbpp", "sanitized", "test", 100, "mbpp_sanitized_100"
    )
    ds_g = _load_hf_split_rows("openai/gsm8k", "main", "test", 60, "gsm8k_60")

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    port = 8094
    base_url = f"http://127.0.0.1:{port}"
    ctx_sz = 4096 * n_parallel
    proc, fh = _start_local_server(
        model_gguf,
        LOG_DIR / f"v200_coding_{tag}.log",
        port=port,
        n_parallel=n_parallel,
        ctx_size=ctx_sz,
    )
    try:
        if "humaneval_164_direct_effort0" not in coding:
            coding["humaneval_164_direct_effort0"] = eval_humaneval(
                base_url,
                ds_he,
                max_tokens=1024,
                reasoning_effort=None,
                workers=n_parallel,
                label=f"{tag}/HE164-eff0",
            )
            _save_state(state)
        if "mbpp_100_direct_effort0" not in coding:
            coding["mbpp_100_direct_effort0"] = eval_mbpp(
                base_url,
                ds_mb,
                max_tokens=1024,
                workers=n_parallel,
                label=f"{tag}/MBPP100-eff0",
            )
            _save_state(state)
        if "tool_calling_100" not in coding:
            coding["tool_calling_100"] = eval_tool_calling_100(
                base_url, workers=n_parallel, label=f"{tag}/Tool100"
            )
            _save_state(state)
        if "gsm8k_60_reasoning_low" not in coding:
            coding["gsm8k_60_reasoning_low"] = eval_gsm8k(
                base_url,
                ds_g,
                max_tokens=1536,
                workers=n_parallel,
                label=f"{tag}/GSM8K60-low",
            )
            _save_state(state)
    finally:
        _stop_local_server(proc, fh)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 4 LA-Quant RTX 3060 12 GB Benchmark Suite")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["la_quant_2.6bpw", "la_quant_2.4bpw"],
        choices=[
            "la_quant_2.6bpw",
            "la_quant_2.4bpw",
            "la_quant_2.6bpw_base",
            "la_quant_2.4bpw_base",
        ],
    )
    parser.add_argument("--coding-on-24", action="store_true")
    parser.add_argument("--skip-coding", action="store_true")
    parser.add_argument("--n-parallel", type=int, default=2)
    args = parser.parse_args()

    os.environ["HF_HOME"] = str(REPO_ROOT / ".cache" / "hf")
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    V200_RESULTS.mkdir(parents=True, exist_ok=True)

    mmproj = MODEL_DIR / "mmproj-F16.gguf"
    dspark = MODEL_DIR / "dspark-Inkling-2-Mini-Q8_0.gguf"
    assert mmproj.exists(), f"Missing local mmproj: {mmproj}"
    assert dspark.exists(), f"Missing local dspark: {dspark}"

    if LA_OUT.exists():
        state: dict[str, Any] = json.loads(LA_OUT.read_text(encoding="utf-8"))
        log(f"Resumed {LA_OUT} with models={list(state.get('models', {}))}")
    else:
        state = {
            "gpu": "NVIDIA GeForce RTX 3060 12 GB",
            "llama_cpp_tag": "b12818",
            "mmproj": mmproj.name,
            "dspark": dspark.name,
            "models": {},
        }

    specs: dict[str, tuple[Path, bool]] = {
        "la_quant_2.6bpw": (LA_MODEL_DIR / "Inkling-2-Mini-LA-Quant-2.6bpw.gguf", True),
        "la_quant_2.4bpw": (
            LA_MODEL_DIR / "Inkling-2-Mini-LA-Quant-2.4bpw.gguf",
            args.coding_on_24,
        ),
        "la_quant_2.6bpw_base": (LA_MODEL_DIR / "Inkling-2-Mini-LA-Quant-2.6bpw-base.gguf", True),
        "la_quant_2.4bpw_base": (
            LA_MODEL_DIR / "Inkling-2-Mini-LA-Quant-2.4bpw-base.gguf",
            args.coding_on_24,
        ),
    }

    for tag in args.models:
        model_path, run_coding = specs[tag]
        if not model_path.exists():
            log(f"Skipping {tag}: GGUF not found at {model_path}")
            continue
        rec = state["models"].setdefault(
            tag,
            {
                "file": model_path.name,
                "size_gb": round(model_path.stat().st_size / 1e9, 4),
            },
        )
        if "bench_12gb" not in rec:
            rec["bench_12gb"] = _run_bench_depths_safe(
                model_path, ((0, "4K"), (16384, "16K"), (32768, "32K"), (65536, "64K"))
            )
            _save_state(state)
        if "server_eval" not in rec:
            rec["server_eval"] = _run_server_dspark_and_vision(
                model_path,
                mmproj,
                dspark,
                tag=tag,
                draft_max_list=(None, 2, 3),
                run_playwright_on=2,
            )
            _save_state(state)
        if run_coding and not args.skip_coding:
            _run_coding_suite(model_path, tag, rec, state, n_parallel=args.n_parallel)
            _save_state(state)

    log(f"Phase 4 LA-Quant RTX 3060 suite complete -> {LA_OUT}")


if __name__ == "__main__":
    main()
