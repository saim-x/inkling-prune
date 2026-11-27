"""Wrapper for `lm-eval-harness` (MMLU-Pro, GSM8K, IFEval, ARC-Challenge) saving raw JSON."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

DEFAULT_TASKS = ("gsm8k", "ifeval", "arc_challenge", "mmlu_pro")


def build_lm_eval_cmd(
    model_path: str,
    tasks: tuple[str, ...] = DEFAULT_TASKS,
    output_dir: Path | str = "results/lm_eval",
    *,
    batch_size: str = "auto",
    limit: int | None = None,
    backend: str = "hf",
    extra_model_args: str = "dtype=bfloat16,trust_remote_code=True",
) -> list[str]:
    """Build reproducible `lm_eval` command line."""
    model_args = f"pretrained={model_path},{extra_model_args}"
    cmd = [
        "lm_eval",
        "--model",
        backend,
        "--model_args",
        model_args,
        "--tasks",
        ",".join(tasks),
        "--batch_size",
        batch_size,
        "--output_path",
        str(output_dir),
        "--log_samples",
    ]
    if limit is not None:
        cmd.extend(["--limit", str(limit)])
    return cmd


def main() -> None:
    parser = argparse.ArgumentParser(description="Run lm-eval-harness suite for inkling-prune")
    parser.add_argument("--model", required=True, help="HF checkpoint path or local server URL")
    parser.add_argument("--tasks", default=",".join(DEFAULT_TASKS))
    parser.add_argument("--output-dir", default="results/lm_eval")
    parser.add_argument("--batch-size", default="auto")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    cmd = build_lm_eval_cmd(
        model_path=args.model,
        tasks=tuple(t.strip() for t in args.tasks.split(",") if t.strip()),
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        limit=args.limit,
    )
    print("CMD:", " ".join(cmd))
    if args.dry_run:
        return
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(cmd, check=True)
    (Path(args.output_dir) / "run_meta.json").write_text(
        json.dumps({"cmd": cmd, "returncode": proc.returncode}, indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
