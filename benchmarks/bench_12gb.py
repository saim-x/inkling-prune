"""Pillar 4 — RTX 3060 12 GB + 16 GB RAM llama-bench + 100 ms VRAM/RAM telemetry runner."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Any

from inkling_prune.runtime.telemetry import HardwareTelemetrySampler

DEFAULT_CONTEXTS = (4096, 16384, 32768, 65536)


def run_llama_bench_once(
    llama_bench_bin: Path,
    model_gguf: Path,
    *,
    ctx_depth: int = 0,
    pp_tokens: int = 512,
    tg_tokens: int = 128,
    n_gpu_layers: int = 99,
    cache_type: str = "q8_0",
) -> dict[str, Any]:
    """Run `llama-bench` in JSON mode while sampling GPU VRAM & Host RAM every 100 ms."""
    cmd = [
        str(llama_bench_bin),
        "-m",
        str(model_gguf),
        "-ngl",
        str(n_gpu_layers),
        "-fa",
        "on",
        "-ctk",
        cache_type,
        "-ctv",
        cache_type,
        "-lm",
        "none",
        "-p",
        str(pp_tokens),
        "-n",
        str(tg_tokens),
        "-d",
        str(ctx_depth),
        "-o",
        "json",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    sampler = HardwareTelemetrySampler(pid=proc.pid, interval_s=0.1)
    sampler.start()
    stdout, stderr = proc.communicate(timeout=600)
    telemetry = sampler.stop()
    if proc.returncode != 0:
        raise RuntimeError(f"llama-bench failed (rc={proc.returncode}): {stderr[:600]}")

    records = json.loads(stdout)
    return {
        "cmd": cmd,
        "ctx_depth": ctx_depth,
        "telemetry": telemetry.to_dict(),
        "llama_bench": records,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 12 GB VRAM llama-bench + telemetry sweep")
    parser.add_argument("--llama-bench", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--contexts", default="0,4096,16384,32768")
    parser.add_argument("--output", type=Path, default=Path("results/bench_12gb.json"))
    args = parser.parse_args()

    depths = [int(x.strip()) for x in args.contexts.split(",") if x.strip()]
    runs: list[dict[str, Any]] = []
    for d in depths:
        print(f"[bench_12gb] Running depth={d} ...", flush=True)
        runs.append(run_llama_bench_once(args.llama_bench, args.model, ctx_depth=d))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps({"model": str(args.model), "runs": runs}, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[bench_12gb] Saved telemetry to {args.output}")


if __name__ == "__main__":
    main()
