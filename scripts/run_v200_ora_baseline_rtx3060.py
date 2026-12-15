r"""Phase 0 (`v2.0.0`) — Local RTX 3060 12 GB Apples-to-Apples Baseline on Ora Computing GGUFs.

Runs the exact v1.0.1 / v1.1.0 local RTX 3060 12 GB harness (`llama.cpp b12818`,
native `/completion` with `Thinking effort level`) on:
- `ora_2.6bpw` (`Inkling-2-Mini-Ora-2.6bpw.gguf`, 8.45 GB):
  1. `llama-bench` at 4K, 16K, 32K, 64K (VRAM/RSS/pp/tg)
  2. `llama-server + mmproj-F16 + DSpark` sweep (`no_draft`, `draft_max=2, 3`)
  3. Playwright `1280x800` Vision Grounding (`som` + `coords`)
  4. Coding & Tool Suite (`HumanEval-164 effort=0`, `MBPP-100 effort=0`, `Tool-100`, `GSM8K-60 effort=0.2`)
- `ora_2.4bpw` (`Inkling-2-Mini-Ora-2.4bpw.gguf`, 7.76 GB):
  1. `llama-bench` at 4K, 16K, 32K, 64K
  2. `llama-server + mmproj-F16 + DSpark` sweep (`no_draft`, `draft_max=2, 3`)
  3. Playwright `1280x800` Vision Grounding (`som` + `coords`)

Checkpoints incrementally to `results/v200/baseline_ora_rtx3060.json`.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any

from benchmarks.bench_12gb import run_llama_bench_once
from benchmarks.bench_dspark import benchmark_server_workloads
from eval.run_vision_eval import run_playwright_vision_suite
from scripts.run_m6b_rtx3060 import LLAMA_DIR, MODEL_DIR, PORT, REPO_ROOT, wait_for_server
from scripts.run_v110_local_coding_eval import (
    _load_hf_split_rows,
    _start_local_server,
    _stop_local_server,
    eval_gsm8k,
    eval_humaneval,
    eval_mbpp,
    eval_tool_calling_100,
)

from inkling_prune.runtime.launcher import ServerLaunchConfig, build_llama_server_cmd
from inkling_prune.runtime.telemetry import HardwareTelemetrySampler

ORA_MODEL_DIR = REPO_ROOT / ".cache" / "models" / "ora"
V200_RESULTS = REPO_ROOT / "results" / "v200"
BASELINE_OUT = V200_RESULTS / "baseline_ora_rtx3060.json"
LOG_DIR = REPO_ROOT / ".cache" / "v200_logs"


def log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S", time.gmtime())
    print(f"[{ts} UTC] [Phase0-Ora-RTX3060] {msg}", flush=True)


def _save_state(state: dict[str, Any]) -> None:
    V200_RESULTS.mkdir(parents=True, exist_ok=True)
    tmp = BASELINE_OUT.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    tmp.replace(BASELINE_OUT)


def _run_bench_depths_safe(
    model_gguf: Path, depths: tuple[tuple[int, str], ...]
) -> list[dict[str, Any]]:
    bench_bin = LLAMA_DIR / "llama-bench.exe"
    runs: list[dict[str, Any]] = []
    for depth, label in depths:
        log(f"[{model_gguf.name}] llama-bench depth={depth} ({label}) ...")
        try:
            r = run_llama_bench_once(
                bench_bin,
                model_gguf,
                ctx_depth=depth,
                pp_tokens=512,
                tg_tokens=128,
                n_gpu_layers=99,
                cache_type="q8_0",
            )
            r["label"] = label
            tel = r["telemetry"]
            pp_ts = next((x["avg_ts"] for x in r["llama_bench"] if x.get("n_prompt", 0) > 0), 0.0)
            tg_ts = next((x["avg_ts"] for x in r["llama_bench"] if x.get("n_gen", 0) > 0), 0.0)
            log(
                f"  [{label}] pp512={pp_ts:.1f} tok/s | tg128={tg_ts:.1f} tok/s | "
                f"peak_vram={tel['peak_gpu_vram_mib']:.0f} MiB | "
                f"peak_rss={tel['peak_host_process_rss_mib']:.0f} MiB"
            )
            runs.append(r)
        except Exception as exc:
            log(f"  [{label}] FAILED / OOM: {exc}")
            runs.append({"label": label, "ctx_depth": depth, "error": str(exc)})
    return runs


def _run_server_dspark_and_vision(
    model_gguf: Path,
    mmproj_gguf: Path,
    dspark_gguf: Path,
    *,
    tag: str,
    draft_max_list: tuple[int | None, ...] = (None, 2, 3),
    run_playwright_on: int | None = 2,
) -> dict[str, Any]:
    server_bin = LLAMA_DIR / "llama-server.exe"
    server_url = f"http://127.0.0.1:{PORT}"
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    out: dict[str, Any] = {
        "tag": tag,
        "model": model_gguf.name,
        "dspark_runs": [],
        "playwright": {},
    }
    for n_max in draft_max_list:
        lbl = "no_draft" if n_max is None else f"draft_max_{n_max}"
        cmd = build_llama_server_cmd(
            ServerLaunchConfig(
                llama_server_bin=server_bin,
                model_gguf=model_gguf,
                mmproj_gguf=mmproj_gguf,
                draft_gguf=None if n_max is None else dspark_gguf,
                draft_max=n_max or 2,
                port=PORT,
                ctx_size=16384,
                parallel=1,
                n_gpu_layers=99,
                cache_type_k="q8_0",
                cache_type_v="q8_0",
                cache_ram_mib=0,
                load_mode="none",
            )
        )
        log(f"[{tag}] Starting llama-server [{lbl}] (-np 1 -lm none + mmproj + 16K q8_0 KV)...")
        with (LOG_DIR / f"v200_{tag}_{lbl}.log").open("w", encoding="utf-8") as fh:
            proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT)
            sampler = HardwareTelemetrySampler(pid=proc.pid, interval_s=0.1)
            try:
                wait_for_server(server_url, timeout_s=300)
                sampler.start()
                res = benchmark_server_workloads(server_url, label=lbl, max_tokens=256)
                tel = sampler.stop()
                res["telemetry"] = tel.to_dict()
                out["dspark_runs"].append(res)
                avg_tps = sum(w["decode_tok_s"] for w in res["workloads"].values()) / len(
                    res["workloads"]
                )
                acc_vals = [
                    w["acceptance_rate"]
                    for w in res["workloads"].values()
                    if w.get("acceptance_rate") is not None
                ]
                acc_str = (
                    f" | accept={sum(acc_vals) / len(acc_vals) * 100:.1f}%" if acc_vals else ""
                )
                log(
                    f"  [{tag}/{lbl}] mean_tok_s={avg_tps:.2f}{acc_str} | "
                    f"peak_vram={tel.peak_gpu_vram_mib:.0f} MiB | "
                    f"peak_rss={tel.peak_host_process_rss_mib:.0f} MiB"
                )
                if run_playwright_on is not None and n_max == run_playwright_on:
                    os.environ["PLAYWRIGHT_BROWSERS_PATH"] = str(
                        REPO_ROOT / ".cache" / "ms-playwright"
                    )
                    for mode in ("som", "coords"):
                        log(f"  [{tag}] Running Playwright 1280x800 (mode={mode})...")
                        v_res = run_playwright_vision_suite(
                            server_url,
                            V200_RESULTS / f"playwright_{tag}_{mode}.json",
                            mode=mode,
                            viewport_width=1280,
                            viewport_height=800,
                            max_tokens=1024,
                        )
                        out["playwright"][mode] = v_res
                        log(
                            f"    [{tag}/Playwright/{mode}] {v_res['tasks_passed']}/{v_res['tasks_total']} "
                            f"({v_res['pass_rate'] * 100:.0f}%) | {v_res['mean_seconds_per_step']:.2f} s/step"
                        )
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except Exception:
                    proc.kill()
                time.sleep(2.0)
    return out


def _run_coding_suite(
    model_gguf: Path, tag: str, rec: dict[str, Any], state: dict[str, Any], *, n_parallel: int = 2
) -> None:
    ds_he = _load_hf_split_rows(
        "openai/openai_humaneval", "openai_humaneval", "test", 164, "humaneval_164"
    )
    ds_mb = _load_hf_split_rows(
        "google-research-datasets/mbpp", "sanitized", "test", 100, "mbpp_sanitized_100"
    )
    ds_g = _load_hf_split_rows("openai/gsm8k", "main", "test", 60, "gsm8k_60")

    coding = rec.setdefault("coding_and_tool", {})
    needed = (
        "humaneval_164_direct_effort0",
        "mbpp_100_direct_effort0",
        "tool_calling_100",
        "gsm8k_60_reasoning_low",
    )
    if all(k in coding for k in needed):
        log(f"[{tag}] Coding & tool suite already complete; skipping.")
        return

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
    parser = argparse.ArgumentParser(description="Phase 0 Ora Computing RTX 3060 Baseline")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["ora_2.6bpw", "ora_2.4bpw"],
        choices=["ora_2.6bpw", "ora_2.4bpw"],
    )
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

    if BASELINE_OUT.exists():
        state: dict[str, Any] = json.loads(BASELINE_OUT.read_text(encoding="utf-8"))
        log(f"Resumed {BASELINE_OUT} with models={list(state.get('models', {}))}")
    else:
        state = {
            "gpu": "NVIDIA GeForce RTX 3060 12 GB",
            "llama_cpp_tag": "b12818",
            "mmproj": mmproj.name,
            "dspark": dspark.name,
            "models": {},
        }

    specs: dict[str, tuple[Path, bool]] = {
        "ora_2.6bpw": (ORA_MODEL_DIR / "Inkling-2-Mini-Ora-2.6bpw.gguf", True),
        "ora_2.4bpw": (ORA_MODEL_DIR / "Inkling-2-Mini-Ora-2.4bpw.gguf", False),
    }

    for tag in args.models:
        model_path, run_coding = specs[tag]
        assert model_path.exists(), f"Ora GGUF not found: {model_path}"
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

    log(f"Phase 0 Ora baseline complete -> {BASELINE_OUT}")


if __name__ == "__main__":
    main()
