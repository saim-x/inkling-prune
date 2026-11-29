r"""Phase A4 & A5 (v1.0.1) — Local RTX 3060 12 GB Ground-Truth Telemetry:
- A4: `LA-REAP-64E-IQ4_XS` (7.74 GB) + mmproj-F16 + DSpark (16K, -np 1 -lm none) -> verify <= 11,400 MiB VRAM headroom
- A5: Unsloth unpruned 128E `UD-IQ2_XXS` (8.49 GB) -> identical `llama-bench` (4K/16K/32K), DSpark `draft_max_2` + `no_draft`, and Playwright `som`/`coords`
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import httpx
from benchmarks.bench_12gb import run_llama_bench_once
from benchmarks.bench_dspark import benchmark_server_workloads
from eval.run_vision_eval import run_playwright_vision_suite
from scripts.run_m6b_rtx3060 import LLAMA_DIR, MODEL_DIR, PORT, REPO_ROOT, log, wait_for_server

from inkling_prune.runtime.launcher import ServerLaunchConfig, build_llama_server_cmd
from inkling_prune.runtime.telemetry import HardwareTelemetrySampler

V101_RESULTS = REPO_ROOT / "results" / "v101"
UNSLOTH_DIR = REPO_ROOT / ".cache" / "models" / "unsloth-Inkling-2-Mini-GGUF"


def run_server_eval(
    model_gguf: Path,
    mmproj_gguf: Path,
    dspark_gguf: Path,
    *,
    tag: str,
    draft_max_list: tuple[int | None, ...],
    run_playwright_on: int | None = 2,
) -> dict[str, Any]:
    """Run llama-server DSpark + optional Playwright suite with 100 ms NVML + psutil sampling."""
    server_bin = LLAMA_DIR / "llama-server.exe"
    server_url = f"http://127.0.0.1:{PORT}"
    log_dir = REPO_ROOT / ".cache" / "m6b_logs"
    log_dir.mkdir(parents=True, exist_ok=True)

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
        with (log_dir / f"v101_{tag}_{lbl}.log").open("w", encoding="utf-8") as fh:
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
                log(
                    f"  [{tag}/{lbl}] mean_tok_s={avg_tps:.2f} | "
                    f"peak_vram={tel.peak_gpu_vram_mib} MiB | peak_rss={tel.peak_host_process_rss_mib:.1f} MiB"
                )
                if run_playwright_on is not None and n_max == run_playwright_on:
                    os.environ["PLAYWRIGHT_BROWSERS_PATH"] = str(
                        REPO_ROOT / ".cache" / "ms-playwright"
                    )
                    for mode in ("som", "coords"):
                        log(f"  [{tag}] Running Playwright 1280x800 (mode={mode})...")
                        v_res = run_playwright_vision_suite(
                            server_url,
                            V101_RESULTS / f"playwright_{tag}_{mode}.json",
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


def run_bench_depths(model_gguf: Path, depths: tuple[tuple[int, str], ...]) -> list[dict[str, Any]]:
    bench_bin = LLAMA_DIR / "llama-bench.exe"
    runs: list[dict[str, Any]] = []
    for depth, label in depths:
        log(f"[{model_gguf.name}] llama-bench depth={depth} ({label}) ...")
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
        log(
            f"  [{label}] peak_vram={tel['peak_gpu_vram_mib']} MiB | "
            f"peak_rss={tel['peak_host_process_rss_mib']} MiB"
        )
        runs.append(r)
    return runs


def run_humaneval_rb0(model_gguf: Path, tag: str) -> dict[str, Any]:
    """Run untruncated 50-item HumanEval with `--reasoning-budget 0` on RTX 3060."""
    he_path = REPO_ROOT / ".cache" / "eval_sets" / "humaneval_50.json"
    if not he_path.exists():
        return {"skipped": "humaneval_50.json not cached"}
    rows = json.loads(he_path.read_text(encoding="utf-8"))
    cmd = [
        *build_llama_server_cmd(
            ServerLaunchConfig(
                llama_server_bin=LLAMA_DIR / "llama-server.exe",
                model_gguf=model_gguf,
                port=PORT,
                ctx_size=4096,
                parallel=1,
                n_gpu_layers=99,
                load_mode="none",
            )
        ),
        "--reasoning-budget",
        "0",
    ]
    log(f"[{tag}] Running untruncated HumanEval(50) (--reasoning-budget 0)...")
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        wait_for_server(f"http://127.0.0.1:{PORT}", timeout_s=300)
        passed = 0
        for i, row in enumerate(rows[:50]):
            r = httpx.post(
                f"http://127.0.0.1:{PORT}/v1/chat/completions",
                json={
                    "model": "x",
                    "temperature": 0.0,
                    "max_tokens": 512,
                    "messages": [
                        {
                            "role": "user",
                            "content": "Complete this Python function cleanly inside ```python```.\n\n"
                            + row["prompt"],
                        }
                    ],
                },
                timeout=120.0,
            ).json()
            msg = r["choices"][0]["message"]
            rep = (msg.get("content") or "") or (msg.get("reasoning_content") or "")
            body = rep.split("```python", 1)[1].split("```", 1)[0] if "```python" in rep else rep
            code = body if "def " in body else row["prompt"] + "\n" + body
            prog = (
                f"{row['prompt']}\npass\n\n{code}\n\n{row['test']}\ncheck({row['entry_point']})\n"
            )
            with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
                tf.write(prog)
                tf_p = tf.name
            try:
                ok = (
                    subprocess.run(
                        [sys.executable, tf_p], timeout=5, capture_output=True
                    ).returncode
                    == 0
                )
            finally:
                Path(tf_p).unlink(missing_ok=True)
            passed += int(ok)
            if (i + 1) % 10 == 0:
                log(f"  [{tag}/HumanEval rb0] {i + 1}/50 pass@1={passed / (i + 1) * 100:.1f}%")
        return {"n": 50, "passed": passed, "pass_at_1": round(passed / 50, 4)}
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()
        time.sleep(2.0)


def main() -> None:
    V101_RESULTS.mkdir(parents=True, exist_ok=True)
    mmproj = MODEL_DIR / "mmproj-F16.gguf"
    dspark = MODEL_DIR / "dspark-Inkling-2-Mini-Q8_0.gguf"
    iq4_gguf = MODEL_DIR / "Inkling-2-Mini-LA-REAP-64E-IQ4_XS.gguf"
    iq2_gguf = UNSLOTH_DIR / "Inkling-2-Mini-UD-IQ2_XXS.gguf"

    # A4: LA-REAP-64E IQ4_XS (7.74 GB) comfortable 12 GB VRAM headroom telemetry
    iq4_out = V101_RESULTS / "rtx3060_iq4_xs_headroom.json"
    if iq4_out.exists():
        log(f"[SKIP] {iq4_out.name} already exists")
    elif iq4_gguf.exists():
        log("=== A4: Benchmarking LA-REAP-64E-IQ4_XS (7.74 GB) on RTX 3060 12 GB ===")
        iq4_bench = run_bench_depths(iq4_gguf, ((0, "4K"), (16384, "16K"), (32768, "32K")))
        iq4_srv = run_server_eval(
            iq4_gguf,
            mmproj,
            dspark,
            tag="la_reap_64e_iq4_xs",
            draft_max_list=(None, 2, 3),
            run_playwright_on=2,
        )
        iq4_out.write_text(
            json.dumps({"bench_12gb": iq4_bench, "server": iq4_srv}, indent=2) + "\n",
            encoding="utf-8",
        )
        log("Saved results/v101/rtx3060_iq4_xs_headroom.json")
    else:
        log(f"[SKIP] {iq4_gguf} not yet downloaded")

    # A5: Unsloth unpruned 128E UD-IQ2_XXS (8.49 GB) local RTX 3060 telemetry
    if iq2_gguf.exists():
        log("=== A5: Benchmarking Unsloth UD-IQ2_XXS (8.49 GB) on RTX 3060 12 GB ===")
        iq2_bench = run_bench_depths(iq2_gguf, ((0, "4K"), (16384, "16K"), (32768, "32K")))
        iq2_srv = run_server_eval(
            iq2_gguf,
            mmproj,
            dspark,
            tag="unpruned_128e_ud_iq2_xxs",
            draft_max_list=(None, 2),
            run_playwright_on=2,
        )
        iq2_he = run_humaneval_rb0(iq2_gguf, "unpruned_128e_ud_iq2_xxs")
        (V101_RESULTS / "rtx3060_ud_iq2_xxs.json").write_text(
            json.dumps(
                {"bench_12gb": iq2_bench, "server": iq2_srv, "humaneval_50_rb0": iq2_he},
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        # Also record into rtx3060_humaneval_rb0.json
        rb0_p = V101_RESULTS / "rtx3060_humaneval_rb0.json"
        if rb0_p.exists():
            rb0 = json.loads(rb0_p.read_text(encoding="utf-8"))
            rb0["unpruned_128e_UD_IQ2_XXS"] = iq2_he
            rb0_p.write_text(json.dumps(rb0, indent=2) + "\n", encoding="utf-8")
        log("Saved results/v101/rtx3060_ud_iq2_xxs.json")
    else:
        log(f"[SKIP] {iq2_gguf} not yet downloaded")


if __name__ == "__main__":
    main()
