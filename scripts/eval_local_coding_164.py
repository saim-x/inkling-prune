r"""Local RTX 3060 12 GB Apples-to-Apples Full HumanEval (164) & MBPP Sanitized (100) Evaluator.

Runs exact pinned `llama-server b12818` (`--reasoning-budget 0`, `temperature=0.0`, `max_tokens=1024`,
`-ngl 99 -np 1 -lm none -fa on -c 4096 --jinja`) against locally cached benchmark sets in
`D:\projects\inkling-prune\.cache\eval_sets\`, executing real Python unit tests with 5s timeout.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import httpx
from scripts.run_m6b_rtx3060 import LLAMA_DIR, MODEL_DIR, PORT, REPO_ROOT, log, wait_for_server

from inkling_prune.runtime.launcher import ServerLaunchConfig, build_llama_server_cmd

EVAL_SETS = REPO_ROOT / ".cache" / "eval_sets"
UNSLOTH_DIR = REPO_ROOT / ".cache" / "models" / "unsloth-Inkling-2-Mini-GGUF"
V110_DIR = REPO_ROOT / "results" / "v110"


def _extract_python(reply: str) -> str:
    if "```python" in reply:
        return reply.split("```python", 1)[1].split("```", 1)[0]
    if "```" in reply:
        return reply.split("```", 1)[1].split("```", 1)[0]
    return reply


def _exec_py(prog: str, timeout: float = 5.0) -> bool:
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(prog)
        tf_p = tf.name
    try:
        pr = subprocess.run([sys.executable, tf_p], timeout=timeout, capture_output=True)
        return pr.returncode == 0
    except Exception:
        return False
    finally:
        Path(tf_p).unlink(missing_ok=True)


def eval_gguf_coding(model_gguf: Path, tag: str, *, mode: str = "rb0") -> dict[str, Any]:
    """Evaluate Full HumanEval (164) and MBPP Sanitized (100) on local RTX 3060 12 GB."""
    he_rows: list[dict[str, Any]] = json.loads(
        (EVAL_SETS / "humaneval_164.json").read_text(encoding="utf-8")
    )
    mb_rows: list[dict[str, Any]] = json.loads(
        (EVAL_SETS / "mbpp_sanitized_100.json").read_text(encoding="utf-8")
    )

    cmd = build_llama_server_cmd(
        ServerLaunchConfig(
            llama_server_bin=LLAMA_DIR / "llama-server.exe",
            model_gguf=model_gguf,
            port=PORT,
            ctx_size=4096 if mode == "rb0" else 8192,
            parallel=1,
            n_gpu_layers=99,
            load_mode="none",
        )
    )
    if mode == "rb0":
        cmd = [*cmd, "--reasoning-budget", "0"]

    max_tok = 1024 if mode == "rb0" else 2048
    base_url = f"http://127.0.0.1:{PORT}"
    log(f"[{tag}/{mode}] Launching {model_gguf.name} ({model_gguf.stat().st_size / 1e9:.2f} GB)...")
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    out: dict[str, Any] = {
        "tag": tag,
        "mode": mode,
        "file": model_gguf.name,
        "size_gb": round(model_gguf.stat().st_size / 1e9, 3),
    }
    try:
        wait_for_server(base_url, timeout_s=300)

        # 1. Full HumanEval (164)
        t0 = time.monotonic()
        he_pass = he_trunc = he_empty = 0
        for i, row in enumerate(he_rows):
            payload: dict[str, Any] = {
                "model": "inkling2",
                "temperature": 0.0,
                "max_tokens": max_tok,
                "messages": [
                    {
                        "role": "user",
                        "content": "Complete this Python function cleanly inside ```python```.\n\n"
                        + row["prompt"],
                    }
                ],
            }
            if mode == "low":
                payload["chat_template_kwargs"] = {"reasoning_effort": "low"}
            try:
                r = httpx.post(f"{base_url}/v1/chat/completions", json=payload, timeout=180.0)
                data = r.json()
                choice = data["choices"][0]
                content = (choice["message"].get("content") or "").strip()
                if str(choice.get("finish_reason") or "") == "length":
                    he_trunc += 1
                if not content:
                    he_empty += 1
                else:
                    body = _extract_python(content)
                    code = body if "def " in body else row["prompt"] + "\n" + body
                    prog = (
                        f"{row['prompt']}\npass\n\n{code}\n\n{row['test']}\n"
                        f"check({row['entry_point']})\n"
                    )
                    if _exec_py(prog):
                        he_pass += 1
            except Exception as e:
                log(f"  [{tag}/HE #{i}] err: {e}")
            if (i + 1) % 41 == 0 or (i + 1) == len(he_rows):
                log(
                    f"  [{tag}/{mode}/HE164] {i + 1}/{len(he_rows)} "
                    f"pass@1={he_pass / (i + 1) * 100:.1f}% "
                    f"(trunc={he_trunc}, empty={he_empty}) | {time.monotonic() - t0:.1f}s"
                )
        out["humaneval_164"] = {
            "n": len(he_rows),
            "passed": he_pass,
            "pass_at_1": round(he_pass / len(he_rows), 4),
            "n_truncated": he_trunc,
            "n_empty_content": he_empty,
            "max_tokens": max_tok,
            "elapsed_s": round(time.monotonic() - t0, 1),
        }

        # 2. MBPP Sanitized (100) — only in direct mode
        if mode == "rb0":
            t1 = time.monotonic()
            mb_pass = mb_trunc = 0
            for i, row in enumerate(mb_rows):
                tests = "\n".join(row["test_list"])
                prompt = (
                    f"Write a Python function to solve the following task. "
                    f"Your code must pass these assertions:\n{tests}\n\nTask: {row['prompt']}\n"
                    f"Reply with clean Python inside ```python```."
                )
                try:
                    r = httpx.post(
                        f"{base_url}/v1/chat/completions",
                        json={
                            "model": "inkling2",
                            "temperature": 0.0,
                            "max_tokens": 1024,
                            "messages": [{"role": "user", "content": prompt}],
                        },
                        timeout=180.0,
                    )
                    choice = r.json()["choices"][0]
                    content = (choice["message"].get("content") or "").strip()
                    if str(choice.get("finish_reason") or "") == "length":
                        mb_trunc += 1
                    if content:
                        code = _extract_python(content)
                        if _exec_py(f"{code}\n\n{tests}\n"):
                            mb_pass += 1
                except Exception as e:
                    log(f"  [{tag}/MBPP #{i}] err: {e}")
                if (i + 1) % 25 == 0 or (i + 1) == len(mb_rows):
                    log(
                        f"  [{tag}/rb0/MBPP100] {i + 1}/{len(mb_rows)} "
                        f"pass@1={mb_pass / (i + 1) * 100:.1f}% "
                        f"(trunc={mb_trunc}) | {time.monotonic() - t1:.1f}s"
                    )
            out["mbpp_100"] = {
                "n": len(mb_rows),
                "passed": mb_pass,
                "pass_at_1": round(mb_pass / len(mb_rows), 4),
                "n_truncated": mb_trunc,
                "elapsed_s": round(time.monotonic() - t1, 1),
            }
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()
        time.sleep(2.0)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Local RTX 3060 Full HumanEval-164 + MBPP-100")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["general_iq4_xs", "ud_iq2_xxs"],
        choices=("general_iq4_xs", "general_la_q4_mix", "ud_iq2_xxs", "coder_iq4_xs"),
    )
    parser.add_argument("--modes", nargs="+", default=["rb0"], choices=("rb0", "low"))
    args = parser.parse_args()

    V110_DIR.mkdir(parents=True, exist_ok=True)
    out_path = V110_DIR / "local_rtx3060_coding_164.json"
    existing: dict[str, Any] = (
        json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {"runs": {}}
    )

    model_map = {
        "general_iq4_xs": MODEL_DIR / "Inkling-2-Mini-LA-REAP-64E-IQ4_XS.gguf",
        "general_la_q4_mix": MODEL_DIR / "Inkling-2-Mini-LA-REAP-64E-LA-Q4_Mix.gguf",
        "ud_iq2_xxs": UNSLOTH_DIR / "Inkling-2-Mini-UD-IQ2_XXS.gguf",
        "coder_iq4_xs": REPO_ROOT
        / ".cache"
        / "models"
        / "Inkling-2-Mini-LA-REAP-64E-Coder-GGUF"
        / "Inkling-2-Mini-LA-REAP-64E-Coder-IQ4_XS.gguf",
    }

    for mkey in args.models:
        gguf = model_map[mkey]
        if not gguf.exists():
            log(f"[SKIP] Missing {gguf}")
            continue
        for mode in args.modes:
            run_key = f"{mkey}_{mode}"
            existing["runs"][run_key] = eval_gguf_coding(gguf, mkey, mode=mode)
            out_path.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")
            log(f"Saved incremental {run_key} -> {out_path}")


if __name__ == "__main__":
    main()
