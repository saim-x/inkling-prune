"""Wave 2 Unified Colab L4 GGUF Export & Apples-to-Apples Full Coding Eval (`--variant 64e_coder` or `80e`).

Uses prebuilt pinned `llama.cpp b12818` Ubuntu CUDA binaries (zero compile time!) plus
pinned `convert_hf_to_gguf.py` from `ggml-org/llama.cpp@8e23278c7c` to:
1. Convert native NVFP4/MXFP8 safetensors -> BF16 GGUF -> custom code-weighted `imatrix.gguf`
2. Quantize full GGUF ladder (`IQ4_XS`, `LA-Q4_Mix`, `Q4_K_M`, `Q8_0`) + greedy sanity check each
3. Bundle verified `mmproj-F16.gguf` + `dspark-Inkling-2-Mini-Q8_0.gguf` + `imatrix.gguf` + `SHA256SUMS`
4. Upload complete GGUF suite to private HF repo FIRST (banking all artifacts before long evals!)
5. Run apples-to-apples full coding & reasoning benchmarks on L4 24 GB VRAM (verifying CUDA VRAM > 3 GiB):
   - Full HumanEval (n=164) under BOTH `--reasoning-budget 0` (direct) AND `reasoning_effort=low` (`max_tokens=2048`)
     across `64E-Coder-IQ4_XS`, `64E-Coder-LA-Q4_Mix`, `UD-IQ2_XXS`, and `UD-Q4_K_XL`
   - MBPP Sanitized (n=100, `--reasoning-budget 0`) across all 4 models
   - Tool-Calling JSON Schema Adherence (n=100, unconstrained vs native `--jinja` `json_schema` grammar)
   - GSM8K (n=60, `reasoning_effort=low`, `max_tokens=1536`)
   - Vision (`mmproj-F16`) + DSpark (`draft_max=2`) smoke test
6. Upload final `gguf_quant_report.json` + `coder_head_to_head.json` to HF repo.
"""

from __future__ import annotations

import argparse
import base64
import contextlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import torch
from datasets import load_dataset
from eval.run_coding_eval import generate_tool_call_prompts, validate_tool_call_response
from huggingface_hub import HfApi, hf_hub_download, snapshot_download

from inkling_prune.calibration.loader import generate_synthetic_ui_image
from inkling_prune.gguf.convert import build_quantize_cmd, load_gguf_recipes
from inkling_prune.gguf.sanity import DEFAULT_GREEDY_PROMPTS, run_llama_cli_sanity
from inkling_prune.pruning.manifest import write_sha256sums
from inkling_prune.publish.hf_upload import upload_directory_to_hf

PINNED_LLAMA_SHA = "8e23278c7c36f4429fb237467d50e2935a91e655"
LLAMA_TAG = "b12818"
LLAMA_TAR_URL = (
    f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_TAG}/"
    f"llama-{LLAMA_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz"
)
CUDART_TAR_URL = (
    f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_TAG}/"
    f"cudart-llama-{LLAMA_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz"
)

VARIANT_GGUF_SPECS: dict[str, dict[str, Any]] = {
    "80e": {
        "st_repo": "saimcodes/Inkling-2-Mini-LA-REAP-80E",
        "gguf_repo": "saimcodes/Inkling-2-Mini-LA-REAP-80E-GGUF",
        "prefix": "Inkling-2-Mini-LA-REAP-80E",
        "recipes": ("LA-IQ4_Mix", "IQ4_XS", "LA-Q4_Mix", "Q4_K_M", "Q8_0"),
        "flagship_quant": "LA-IQ4_Mix",
    },
    "64e_coder": {
        "st_repo": "saimcodes/Inkling-2-Mini-LA-REAP-64E-Coder",
        "gguf_repo": "saimcodes/Inkling-2-Mini-LA-REAP-64E-Coder-GGUF",
        "prefix": "Inkling-2-Mini-LA-REAP-64E-Coder",
        "recipes": ("IQ4_XS", "LA-Q4_Mix", "Q4_K_M", "Q8_0"),
        "flagship_quant": "IQ4_XS",
    },
}


def log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S", time.gmtime())
    print(f"[{ts} UTC] [Wave2-GGUF] {msg}", flush=True)


def get_gpu_vram_used_mib() -> float:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        text=True,
    )
    return float(out.strip().splitlines()[0].strip())


def setup_llama_toolchain(work_dir: Path) -> tuple[Path, Path]:
    """Download prebuilt llama.cpp b12818 CUDA binaries + shallow checkout for convert_hf_to_gguf.py."""
    bin_dir = work_dir / "llama_bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    for url in (LLAMA_TAR_URL, CUDART_TAR_URL):
        dst = work_dir / url.rsplit("/", 1)[-1]
        if not dst.exists():
            log(f"Downloading {dst.name} ...")
            urllib.request.urlretrieve(url, dst)
        with tarfile.open(dst, "r:gz") as tf:
            tf.extractall(bin_dir)

    srv = next(bin_dir.rglob("llama-server"))
    exe_dir = srv.parent
    for so_file in bin_dir.rglob("*.so*"):
        if so_file.parent != exe_dir and so_file.is_file():
            dst_so = exe_dir / so_file.name
            if not dst_so.exists():
                shutil.copy2(so_file, dst_so)
    for name in ("llama-server", "llama-cli", "llama-quantize", "llama-imatrix"):
        p = exe_dir / name
        if p.exists():
            p.chmod(0o755)

    src_dir = work_dir / "llama_src"
    if not (src_dir / "convert_hf_to_gguf.py").exists():
        log(
            f"Fetching pinned convert_hf_to_gguf.py from ggml-org/llama.cpp@{PINNED_LLAMA_SHA[:10]}..."
        )
        subprocess.run(
            [
                "git",
                "clone",
                "--depth",
                "1",
                "https://github.com/ggml-org/llama.cpp.git",
                str(src_dir),
            ],
            check=True,
        )
        subprocess.run(
            ["git", "-C", str(src_dir), "fetch", "--depth", "1", "origin", PINNED_LLAMA_SHA],
            check=True,
        )
        subprocess.run(["git", "-C", str(src_dir), "checkout", PINNED_LLAMA_SHA], check=True)
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "-q",
                "gguf",
                "sentencepiece",
                "mistral_common",
            ],
            check=True,
        )
    return exe_dir, src_dir / "convert_hf_to_gguf.py"


def build_imatrix_corpus(dst: Path, *, coder_bias: bool) -> Path:
    """Build decontaminated imatrix text corpus (~95 docs)."""
    parts: list[str] = []
    sources = (
        [
            ("nvidia/OpenCodeInstruct", None, "train", "output", 700, 55),
            ("bigcode/the-stack-smol", "data/python", "train", "content", 500, 15),
            (
                "NousResearch/hermes-function-calling-v1",
                "func_calling_singleturn",
                "train",
                "conversations",
                300,
                15,
            ),
            ("nvidia/OpenMathReasoning", None, "cot", "generated_solution", 500, 10),
        ]
        if coder_bias
        else [
            ("HuggingFaceFW/fineweb-edu", "sample-10BT", "train", "text", 400, 40),
            ("nvidia/OpenCodeInstruct", None, "train", "output", 400, 30),
            ("nvidia/OpenMathReasoning", None, "cot", "generated_solution", 400, 25),
        ]
    )
    for ds_name, cfg, split, field, skip_n, take_n in sources:
        got = 0
        try:
            ds = load_dataset(ds_name, cfg, split=split, streaming=True)
            for idx, row in enumerate(ds):
                if idx < skip_n:
                    continue
                val = row.get(field, "")
                txt = json.dumps(val) if isinstance(val, list) else str(val or "")
                txt = txt.strip()
                if len(txt) < 200:
                    continue
                parts.append(txt[:3000])
                got += 1
                if got >= take_n:
                    break
        except Exception as e:
            log(f"  [WARN] imatrix source {ds_name}: {e}")
    dst.write_text("\n\n".join(parts) + "\n", encoding="utf-8")
    log(f"Wrote imatrix corpus ({len(parts)} docs, {dst.stat().st_size / 1e3:.1f} KB) -> {dst}")
    return dst


def _post_json(url: str, payload: dict[str, Any], timeout: float = 240.0) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data: dict[str, Any] = json.loads(r.read().decode("utf-8"))
        return data


def _extract_python_code(reply: str) -> str:
    # Split off thinking trace if native <|content_text|> separator is present
    if "<|content_text|>" in reply:
        reply = reply.split("<|content_text|>")[-1]
    reply = reply.replace("<|end_message|>", "").replace("<|content_model_end_sampling|>", "")
    # Prefer the LAST fenced python block (handles self-correction cleanly)
    blocks = re.findall(r"```python\s*(.*?)```", reply, flags=re.DOTALL)
    if blocks:
        return blocks[-1]
    generic = re.findall(r"```\s*(.*?)```", reply, flags=re.DOTALL)
    if generic:
        return generic[-1]
    return reply


def _native_completion(
    base_url: str,
    user_msg: str,
    *,
    effort: str,
    n_predict: int,
    json_schema: dict[str, Any] | None = None,
) -> tuple[str, bool]:
    """Call /completion with Inkling 2 Mini's exact chat_template.jinja effort tokens.

    Workaround for llama-server b12818 ignoring per-request `reasoning_effort` (defaulting to 0.9)
    and `--reasoning-budget 0` triggering an infinite `<|content_thinking|><|end_message|>` loop.
    """
    if effort == "none":
        prompt = (
            "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
            f"<|message_user|><|content_text|>{user_msg}<|end_message|>"
            "<|message_model|><|content_text|>"
        )
        stops = ["<|end_message|>", "<|content_model_end_sampling|>"]
    else:
        eff_val = "0.2" if effort == "low" else str(effort)
        prompt = (
            f"<|message_system|><|content_text|>Thinking effort level: {eff_val}<|end_message|>"
            f"<|message_user|><|content_text|>{user_msg}<|end_message|>"
        )
        stops = ["<|content_model_end_sampling|>"]
    payload: dict[str, Any] = {
        "prompt": prompt,
        "n_predict": n_predict,
        "temperature": 0.0,
        "stop": stops,
    }
    if json_schema is not None:
        payload["json_schema"] = json_schema
    data = _post_json(f"{base_url}/completion", payload)
    content = str(data.get("content") or "")
    truncated = str(data.get("stop_type") or "") == "limit"
    return content, truncated


def _exec_python_test(prog: str, timeout: float = 5.0) -> bool:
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


def _start_llama_server(
    exe_dir: Path,
    model_gguf: Path,
    log_path: Path,
    *,
    port: int,
    n_parallel: int,
    ctx_size: int,
    reasoning_budget: int | None = None,
    mmproj_gguf: Path | None = None,
    dspark_gguf: Path | None = None,
    draft_max: int = 2,
) -> tuple[subprocess.Popen[Any], Any]:
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = (
        f"{exe_dir}:/usr/lib64-nvidia:/usr/local/cuda/lib64:{env.get('LD_LIBRARY_PATH', '')}"
    )
    cmd = [
        str(exe_dir / "llama-server"),
        "-m",
        str(model_gguf),
        "-ngl",
        "99",
        "-np",
        str(n_parallel),
        "-fa",
        "on",
        "-c",
        str(ctx_size),
        "--cache-type-k",
        "q8_0",
        "--cache-type-v",
        "q8_0",
        "--cache-ram",
        "0",
        "--jinja",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
    ]
    if reasoning_budget is not None:
        cmd.extend(["--reasoning-budget", str(reasoning_budget)])
    if mmproj_gguf is not None:
        cmd.extend(["--mmproj", str(mmproj_gguf)])
    if dspark_gguf is not None:
        cmd.extend(
            [
                "--model-draft",
                str(dspark_gguf),
                "--spec-type",
                "draft-dspark",
                "--spec-draft-n-max",
                str(draft_max),
                "-ngld",
                "99",
            ]
        )

    fh = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env)
    base_url = f"http://127.0.0.1:{port}"
    ready = False
    for _ in range(180):
        if proc.poll() is not None:
            fh.close()
            tail = log_path.read_text(encoding="utf-8", errors="ignore")[-1500:]
            raise RuntimeError(f"llama-server exited prematurely ({proc.returncode}):\n{tail}")
        try:
            with urllib.request.urlopen(f"{base_url}/health", timeout=2.0) as r:
                if r.status == 200:
                    ready = True
                    break
        except Exception:
            time.sleep(1.0)
    if not ready:
        proc.kill()
        fh.close()
        raise RuntimeError(f"llama-server timed out waiting for /health on {model_gguf.name}")

    vram_mib = get_gpu_vram_used_mib()
    log(
        f"  Server ready [{model_gguf.name}] | VRAM={vram_mib:.0f} MiB | np={n_parallel} | rb={reasoning_budget}"
    )
    assert vram_mib > 3000.0, (
        f"CRITICAL: llama-server VRAM is only {vram_mib:.0f} MiB — silent CPU fallback detected!"
    )
    return proc, fh


def _stop_llama_server(proc: subprocess.Popen[Any], fh: Any) -> None:
    proc.terminate()
    try:
        proc.wait(timeout=12)
    except Exception:
        proc.kill()
    fh.close()
    time.sleep(2.0)


def eval_humaneval(
    base_url: str,
    ds_he: Any,
    *,
    n_items: int,
    max_tokens: int,
    reasoning_effort: str | None,
    workers: int = 4,
    label: str = "he",
) -> dict[str, Any]:
    """Run Full HumanEval (n=164) with separated content vs reasoning_content & truncation tracking."""
    n = min(n_items, len(ds_he))
    t0 = time.monotonic()

    def _one(idx: int) -> tuple[bool, bool, bool]:
        row = ds_he[idx]
        user_msg = "Complete this Python function cleanly inside ```python```.\n\n" + row["prompt"]
        eff = "none" if reasoning_effort is None else reasoning_effort
        try:
            raw, truncated = _native_completion(
                base_url, user_msg, effort=eff, n_predict=max_tokens
            )
            content = (
                raw.split("<|content_text|>")[-1].strip()
                if "<|content_text|>" in raw
                else raw.strip()
            )
            if not content:
                return False, truncated, True
            body = _extract_python_code(raw)
            code = body if "def " in body else row["prompt"] + "\n" + body
            prog = (
                f"{row['prompt']}\npass\n\n{code}\n\n{row['test']}\ncheck({row['entry_point']})\n"
            )
            return _exec_python_test(prog, timeout=5.0), truncated, False
        except Exception:
            return False, False, True

    passed = truncated = empty_c = done = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_one, i) for i in range(n)]
        for fut in as_completed(futs):
            ok, tr, ec = fut.result()
            passed += int(ok)
            truncated += int(tr)
            empty_c += int(ec)
            done += 1
            if done % 40 == 0 or done == n:
                log(
                    f"    [{label}] {done}/{n} pass@1={passed / done * 100:.1f}% "
                    f"(trunc={truncated}, empty={empty_c}) | {time.monotonic() - t0:.1f}s"
                )
    return {
        "n": n,
        "passed": passed,
        "pass_at_1": round(passed / max(n, 1), 4),
        "n_truncated": truncated,
        "n_empty_content": empty_c,
        "max_tokens": max_tokens,
        "elapsed_s": round(time.monotonic() - t0, 1),
    }


def eval_mbpp(
    base_url: str,
    ds_mb: Any,
    *,
    n_items: int = 100,
    max_tokens: int = 1024,
    workers: int = 4,
    label: str = "mbpp",
) -> dict[str, Any]:
    """Run MBPP Sanitized (n=100) direct coding (`--reasoning-budget 0`)."""
    n = min(n_items, len(ds_mb))
    t0 = time.monotonic()

    def _one(idx: int) -> tuple[bool, bool]:
        row = ds_mb[idx]
        tests = "\n".join(row["test_list"])
        prompt = (
            f"Write a Python function to solve the following task. "
            f"Your code must pass these assertions:\n{tests}\n\nTask: {row['prompt']}\n"
            f"Reply with clean Python inside ```python```."
        )
        try:
            raw, truncated = _native_completion(
                base_url, prompt, effort="none", n_predict=max_tokens
            )
            if not raw.strip():
                return False, truncated
            code = _extract_python_code(raw)
            prog = f"{code}\n\n{tests}\n"
            return _exec_python_test(prog, timeout=5.0), truncated
        except Exception:
            return False, False

    passed = truncated = done = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_one, i) for i in range(n)]
        for fut in as_completed(futs):
            ok, tr = fut.result()
            passed += int(ok)
            truncated += int(tr)
            done += 1
            if done % 25 == 0 or done == n:
                log(
                    f"    [{label}] {done}/{n} pass@1={passed / done * 100:.1f}% "
                    f"(trunc={truncated}) | {time.monotonic() - t0:.1f}s"
                )
    return {
        "n": n,
        "passed": passed,
        "pass_at_1": round(passed / max(n, 1), 4),
        "n_truncated": truncated,
        "elapsed_s": round(time.monotonic() - t0, 1),
    }


def eval_gsm8k(
    base_url: str,
    ds_g: Any,
    *,
    n_items: int = 60,
    max_tokens: int = 1536,
    workers: int = 4,
    label: str = "gsm8k",
) -> dict[str, Any]:
    """Run GSM8K (n=60, reasoning_effort=low, max_tokens=1536)."""
    n = min(n_items, len(ds_g))
    t0 = time.monotonic()

    def _one(idx: int) -> bool:
        row = ds_g[idx]
        gold = row["answer"].split("####")[-1].strip().replace(",", "")
        try:
            raw, _ = _native_completion(
                base_url,
                f"Solve concisely and end with '#### <number>'.\n\n{row['question']}",
                effort="low",
                n_predict=max_tokens,
            )
            rep = (
                raw.split("<|content_text|>")[-1].strip()
                if "<|content_text|>" in raw
                else raw.strip()
            )
            tail = rep.split("####")[-1] if "####" in rep else rep
            nums = re.findall(r"-?\d+(?:\.\d+)?", tail.replace(",", ""))
            return bool(nums and nums[-1] == gold)
        except Exception:
            return False

    correct = done = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_one, i) for i in range(n)]
        for fut in as_completed(futs):
            correct += int(fut.result())
            done += 1
            if done % 20 == 0 or done == n:
                log(f"    [{label}] {done}/{n} acc={correct / done * 100:.1f}%")
    return {
        "n": n,
        "correct": correct,
        "accuracy": round(correct / max(n, 1), 4),
        "elapsed_s": round(time.monotonic() - t0, 1),
    }


def eval_tool_calling_100(
    base_url: str, *, workers: int = 8, label: str = "tool100"
) -> dict[str, Any]:
    """Test Tool-Calling JSON Schema Adherence (n=100): unconstrained vs native json_schema grammar."""
    prompts = generate_tool_call_prompts(100)
    tool_schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "tool": {"type": "string"},
            "arguments": {"type": "object"},
        },
        "required": ["tool", "arguments"],
        "additionalProperties": False,
    }

    def _one(item: dict[str, Any]) -> tuple[int, int, int, int]:
        uj = us = gj = gs = 0
        for constrained in (False, True):
            try:
                raw, _ = _native_completion(
                    base_url,
                    item["prompt"],
                    effort="none",
                    n_predict=256,
                    json_schema=tool_schema if constrained else None,
                )
                oj, os_ok = validate_tool_call_response(
                    raw.strip(), item["expected_tool"], item["required_args"]
                )
                if constrained:
                    gj, gs = int(oj), int(os_ok)
                else:
                    uj, us = int(oj), int(os_ok)
            except Exception:
                pass
        return uj, us, gj, gs

    u_json = u_schema = g_json = g_schema = done = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_one, item) for item in prompts]
        for fut in as_completed(futs):
            uj, us, gj, gs = fut.result()
            u_json += uj
            u_schema += us
            g_json += gj
            g_schema += gs
            done += 1
            if done % 25 == 0 or done == len(prompts):
                log(
                    f"    [{label}] {done}/100 | unconstrained={u_schema}/{done} | "
                    f"json_schema_grammar={g_schema}/{done}"
                )
    return {
        "n": 100,
        "unconstrained_valid_json_rate": round(u_json / 100, 4),
        "unconstrained_schema_adherence": round(u_schema / 100, 4),
        "grammar_valid_json_rate": round(g_json / 100, 4),
        "grammar_schema_adherence": round(g_schema / 100, 4),
    }


def eval_vision_dspark_smoke(
    exe_dir: Path,
    model_gguf: Path,
    mmproj_gguf: Path,
    dspark_gguf: Path,
    work_dir: Path,
) -> dict[str, Any]:
    """Verify multimodal vision + DSpark draft_max=2 on flagship GGUF."""
    port = 8095
    base_url = f"http://127.0.0.1:{port}"
    proc, fh = _start_llama_server(
        exe_dir,
        model_gguf,
        work_dir / "vision_dspark_smoke.log",
        port=port,
        n_parallel=1,
        ctx_size=8192,
        reasoning_budget=None,
        mmproj_gguf=mmproj_gguf,
        dspark_gguf=dspark_gguf,
        draft_max=2,
    )
    try:
        vis_img, _ = generate_synthetic_ui_image(
            work_dir / "vis_smoke.png", seed=1234, width=640, height=360
        )
        b64 = base64.b64encode(vis_img.read_bytes()).decode("ascii")
        payload = {
            "model": "inkling2",
            "temperature": 0.0,
            "max_tokens": 1536,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": "List the exact button labels visible in this UI screenshot.",
                        },
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{b64}"},
                        },
                    ],
                }
            ],
        }
        data = _post_json(f"{base_url}/v1/chat/completions", payload)
        rep = (data["choices"][0]["message"].get("content") or "").strip()
        tim = data.get("timings", {})
        res = {
            "reply": rep[:300],
            "passed": any(
                lbl.lower() in rep.lower()
                for lbl in ("Submit Order", "Save Draft", "Run Tests", "Export CSV")
            ),
            "tok_s": tim.get("predicted_per_second"),
            "draft_n": tim.get("draft_n"),
            "draft_n_accepted": tim.get("draft_n_accepted"),
        }
        log(
            f"  [Vision+DSpark Smoke] passed={res['passed']} | tok/s={res['tok_s']} | "
            f"draft={res['draft_n_accepted']}/{res['draft_n']}"
        )
        return res
    finally:
        _stop_llama_server(proc, fh)


def run_model_coding_suite(
    exe_dir: Path,
    model_name: str,
    model_gguf: Path,
    work_dir: Path,
    ds_he: Any,
    ds_mb: Any,
    ds_g: Any,
    *,
    run_gsm8k: bool,
    run_tool100: bool,
) -> dict[str, Any]:
    """Run BOTH `--reasoning-budget 0` and `reasoning_effort=low (max_tokens=2048)` cleanly on L4."""
    log(
        f"=== Apples-to-Apples Coding Suite: {model_name} ({model_gguf.stat().st_size / 1e9:.2f} GB) ==="
    )
    out: dict[str, Any] = {
        "model_name": model_name,
        "file": model_gguf.name,
        "size_gb": round(model_gguf.stat().st_size / 1e9, 3),
    }
    port = 8093
    base_url = f"http://127.0.0.1:{port}"

    # Use -np 8 on <11 GB models (24 GB L4 has >12 GB free) for ~1.7x speedup; -np 4 on 17.6 GB UD-Q4_K_XL
    size_bytes = model_gguf.stat().st_size
    n_par = 8 if size_bytes < 11_000_000_000 else 4
    ctx_sz = 24576 if n_par == 8 else 16384
    proc, fh = _start_llama_server(
        exe_dir,
        model_gguf,
        work_dir / f"srv_{model_name}.log",
        port=port,
        n_parallel=n_par,
        ctx_size=ctx_sz,
        reasoning_budget=None,
    )
    try:
        out["humaneval_164_direct_effort0"] = eval_humaneval(
            base_url,
            ds_he,
            n_items=164,
            max_tokens=1024,
            reasoning_effort=None,
            workers=n_par,
            label=f"{model_name}/HE164-eff0",
        )
        out["mbpp_100_direct_effort0"] = eval_mbpp(
            base_url,
            ds_mb,
            n_items=100,
            max_tokens=1024,
            workers=n_par,
            label=f"{model_name}/MBPP100-eff0",
        )
        if run_tool100:
            out["tool_calling_100"] = eval_tool_calling_100(
                base_url, workers=n_par, label=f"{model_name}/Tool100"
            )
        out["humaneval_164_reasoning_low"] = eval_humaneval(
            base_url,
            ds_he,
            n_items=164,
            max_tokens=2048,
            reasoning_effort="low",
            workers=n_par,
            label=f"{model_name}/HE164-low",
        )
        if run_gsm8k:
            out["gsm8k_60_reasoning_low"] = eval_gsm8k(
                base_url,
                ds_g,
                n_items=60,
                max_tokens=1536,
                workers=n_par,
                label=f"{model_name}/GSM8K60",
            )
    finally:
        _stop_llama_server(proc, fh)

    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Wave 2 L4 GGUF Export & Apples-to-Apples Full Coding Eval"
    )
    parser.add_argument("--variant", choices=("80e", "64e_coder"), required=True)
    parser.add_argument(
        "--skip-quant",
        action="store_true",
        help="Skip quantization if GGUFs are already uploaded and only run/re-run coding evals",
    )
    args = parser.parse_args()

    spec = VARIANT_GGUF_SPECS[args.variant]
    os.environ["HF_TOKEN"] = Path("/content/.hf_token").read_text(encoding="utf-8").strip()
    assert torch.cuda.is_available(), "CUDA NOT AVAILABLE!"
    props = torch.cuda.get_device_properties(0)
    log(f"=== Wave 2 GGUF [{args.variant}] on {props.name} ({props.total_memory / 1e9:.1f} GB) ===")

    work_dir = Path(f"/content/wave2_gguf_{args.variant}")
    st_dir = work_dir / "st_model"
    rel_dir = work_dir / "release_gguf"
    base_dir = work_dir / "unpruned_baselines"
    work_dir.mkdir(parents=True, exist_ok=True)
    rel_dir.mkdir(parents=True, exist_ok=True)
    base_dir.mkdir(parents=True, exist_ok=True)

    exe_dir, convert_py = setup_llama_toolchain(work_dir)
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = (
        f"{exe_dir}:/usr/lib64-nvidia:/usr/local/cuda/lib64:{env.get('LD_LIBRARY_PATH', '')}"
    )
    os.environ["LD_LIBRARY_PATH"] = env["LD_LIBRARY_PATH"]

    quant_report: dict[str, Any] = {
        "variant": args.variant,
        "llama_cpp_sha": PINNED_LLAMA_SHA,
        "llama_cpp_tag": LLAMA_TAG,
        "gpu": props.name,
        "quants": {},
        "companions": {},
    }

    if not args.skip_quant:
        bf16_gguf = work_dir / f"{spec['prefix']}-BF16.gguf"
        if not bf16_gguf.exists():
            # 1. Pull native NVFP4/MXFP8 safetensors from our private HF staging repo
            log(f"Downloading native safetensors from {spec['st_repo']} ...")
            snapshot_download(
                repo_id=spec["st_repo"], local_dir=str(st_dir), token=os.environ["HF_TOKEN"]
            )

            # 2. Convert to BF16 GGUF
            log("Converting pruned safetensors -> BF16 GGUF ...")
            subprocess.run(
                [
                    sys.executable,
                    str(convert_py),
                    str(st_dir),
                    "--outfile",
                    str(bf16_gguf),
                    "--outtype",
                    "bf16",
                ],
                check=True,
                env=env,
            )
            log(f"BF16 GGUF ready: {bf16_gguf.stat().st_size / 1e9:.2f} GB")
        else:
            log(f"Reusing existing BF16 GGUF: {bf16_gguf.stat().st_size / 1e9:.2f} GB")

        recipes = load_gguf_recipes(
            Path("/content/inkling-prune/configs/quant/la_gguf_recipes.yaml")
        )

        # 3. Quantize Q8_0 first (14.8 GB, fits 100% in L4 24 GB VRAM!) and compute custom imatrix on Q8_0
        q8_gguf = rel_dir / f"{spec['prefix']}-Q8_0.gguf"
        if not q8_gguf.exists():
            log(f"Quantizing Q8_0 first -> {q8_gguf.name} ...")
            subprocess.run(
                build_quantize_cmd(exe_dir / "llama-quantize", bf16_gguf, q8_gguf, recipes["Q8_0"]),
                check=True,
                env=env,
            )
        imatrix_gguf = rel_dir / "imatrix.gguf"
        if not imatrix_gguf.exists() or imatrix_gguf.stat().st_size < 1_000_000:
            imatrix_txt = build_imatrix_corpus(
                work_dir / "imatrix_corpus.txt", coder_bias=(args.variant == "64e_coder")
            )
            log("Computing custom imatrix.gguf on CUDA L4 (100% VRAM on Q8_0) ...")
            subprocess.run(
                [
                    str(exe_dir / "llama-imatrix"),
                    "-m",
                    str(q8_gguf),
                    "-f",
                    str(imatrix_txt),
                    "-o",
                    str(imatrix_gguf),
                    "--chunks",
                    "80",
                    "-c",
                    "512",
                    "-ngl",
                    "99",
                ],
                check=True,
                env=env,
            )
            log(f"imatrix.gguf ready: {imatrix_gguf.stat().st_size / 1e6:.2f} MB")
        else:
            log(f"Reusing existing imatrix.gguf: {imatrix_gguf.stat().st_size / 1e6:.2f} MB")

        # 4. Quantize remaining GGUF ladder & verify greedy sanity on EVERY quant
        for r_name in spec["recipes"]:
            out_gguf = rel_dir / f"{spec['prefix']}-{r_name}.gguf"
            if not out_gguf.exists():
                q_cmd = build_quantize_cmd(
                    exe_dir / "llama-quantize",
                    bf16_gguf,
                    out_gguf,
                    recipes[r_name],
                    imatrix_path=None if r_name == "Q8_0" else imatrix_gguf,
                )
                log(f"Quantizing {r_name} -> {out_gguf.name} ...")
                subprocess.run(q_cmd, check=True, env=env)
            size_gb = out_gguf.stat().st_size / 1e9
            san = run_llama_cli_sanity(
                exe_dir / "llama-cli",
                out_gguf,
                prompt=DEFAULT_GREEDY_PROMPTS[0][0],
                expected_anchors=DEFAULT_GREEDY_PROMPTS[0][1],
                n_predict=1536,
                n_gpu_layers=99,
            )
            quant_report["quants"][r_name] = {
                "file": out_gguf.name,
                "size_bytes": out_gguf.stat().st_size,
                "size_gb": round(size_gb, 3),
                "sanity_passed": san.passed,
                "sanity_check": san.to_dict(),
            }
            log(f"  Verified {out_gguf.name}: {size_gb:.2f} GB | sanity_passed={san.passed}")
            assert san.passed, (
                f"Greedy sanity failed on {out_gguf.name}: {san.reasons} | "
                f"preview={san.sample_output[:400]!r}"
            )

        # Free ~28 GB BF16 intermediate & safetensors dir before baseline downloads
        bf16_gguf.unlink(missing_ok=True)
        shutil.rmtree(st_dir, ignore_errors=True)

        # 5. Bundle verified companions from Wave 1 GGUF repo
        for cname in ("mmproj-F16.gguf", "dspark-Inkling-2-Mini-Q8_0.gguf"):
            c_path = Path(
                hf_hub_download(
                    repo_id="saimcodes/Inkling-2-Mini-LA-REAP-64E-GGUF",
                    filename=cname,
                    local_dir=str(rel_dir),
                )
            )
            quant_report["companions"][cname] = {
                "file": cname,
                "size_bytes": c_path.stat().st_size,
                "size_gb": round(c_path.stat().st_size / 1e9, 3),
            }
        quant_report["companions"]["imatrix.gguf"] = {
            "file": "imatrix.gguf",
            "size_bytes": imatrix_gguf.stat().st_size,
            "size_gb": round(imatrix_gguf.stat().st_size / 1e9, 3),
        }

        for meta_f in ("pruning_manifest.json", "LICENSE", "NOTICE"):
            with contextlib.suppress(Exception):
                hf_hub_download(
                    repo_id=spec["st_repo"],
                    filename=meta_f,
                    local_dir=str(rel_dir),
                    token=os.environ["HF_TOKEN"],
                )
        (rel_dir / "gguf_quant_report.json").write_text(
            json.dumps(quant_report, indent=2) + "\n", encoding="utf-8"
        )
        write_sha256sums(rel_dir)

        # Bank complete GGUF suite to HF FIRST before running the 4-model eval sweep!
        log(f"Uploading verified GGUF suite -> {spec['gguf_repo']} (private) ...")
        upload_directory_to_hf(
            rel_dir,
            spec["gguf_repo"],
            private=True,
            commit_message=f"Upload verified Wave 2 {spec['prefix']} GGUF + Vision + DSpark suite",
        )
        log("GGUF suite banked on HF cleanly!")
    else:
        log(f"--skip-quant active: pulling existing GGUFs & metadata from {spec['gguf_repo']} ...")
        for dl_name in (
            "gguf_quant_report.json",
            "mmproj-F16.gguf",
            "dspark-Inkling-2-Mini-Q8_0.gguf",
            f"{spec['prefix']}-IQ4_XS.gguf",
            f"{spec['prefix']}-LA-Q4_Mix.gguf",
        ):
            hf_hub_download(
                repo_id=spec["gguf_repo"],
                filename=dl_name,
                local_dir=str(rel_dir),
                token=os.environ["HF_TOKEN"],
            )
        qr_path = rel_dir / "gguf_quant_report.json"
        if qr_path.exists():
            quant_report = json.loads(qr_path.read_text(encoding="utf-8"))

    # 6. Vision + DSpark smoke on flagship quant
    flagship_gguf = rel_dir / f"{spec['prefix']}-{spec['flagship_quant']}.gguf"
    if not quant_report.get("vision_dspark_smoke"):
        quant_report["vision_dspark_smoke"] = eval_vision_dspark_smoke(
            exe_dir,
            flagship_gguf,
            rel_dir / "mmproj-F16.gguf",
            rel_dir / "dspark-Inkling-2-Mini-Q8_0.gguf",
            work_dir,
        )

    # 7. Apples-to-apples FULL Coding Suite (HumanEval 164 direct + low, MBPP 100, Tool-100, GSM8K 60)
    ds_he = load_dataset("openai/openai_humaneval", split="test")
    ds_mb = load_dataset("google-research-datasets/mbpp", "sanitized", split="test")
    ds_g = load_dataset("openai/gsm8k", "main", split="test")

    api = HfApi(token=os.environ["HF_TOKEN"])
    h2h_path = rel_dir / "coder_head_to_head.json"
    h2h: dict[str, Any] = {
        "gpu": props.name,
        "llama_cpp_tag": LLAMA_TAG,
        "models": {},
    }
    with contextlib.suppress(Exception):
        existing_h2h = Path(
            hf_hub_download(
                repo_id=spec["gguf_repo"],
                filename="coder_head_to_head.json",
                local_dir=str(rel_dir),
                token=os.environ["HF_TOKEN"],
            )
        )
        if existing_h2h.exists():
            loaded = json.loads(existing_h2h.read_text(encoding="utf-8"))
            if isinstance(loaded.get("models"), dict):
                h2h["models"].update(loaded["models"])
                log(f"Resumed existing coder_head_to_head.json models: {list(h2h['models'])}")

    def _checkpoint_h2h(tag: str) -> None:
        h2h_path.write_text(json.dumps(h2h, indent=2) + "\n", encoding="utf-8")
        api.upload_file(
            path_or_fileobj=str(h2h_path),
            path_in_repo="coder_head_to_head.json",
            repo_id=spec["gguf_repo"],
            repo_type="model",
            commit_message=f"Checkpoint coder_head_to_head.json after {tag}",
        )
        log(f"Checkpointed coder_head_to_head.json to HF after {tag}")

    # Evaluate LA-Q4_Mix first, then IQ4_XS (both with GSM8K-60 and Tool-100)
    mix_path = rel_dir / f"{spec['prefix']}-LA-Q4_Mix.gguf"
    iq4_path = rel_dir / f"{spec['prefix']}-IQ4_XS.gguf"
    for mkey, mpath in (
        ("la_reap_64e_coder_LA_Q4_Mix", mix_path),
        ("la_reap_64e_coder_IQ4_XS", iq4_path),
    ):
        if mkey not in h2h["models"]:
            h2h["models"][mkey] = run_model_coding_suite(
                exe_dir,
                mkey,
                mpath,
                work_dir,
                ds_he,
                ds_mb,
                ds_g,
                run_gsm8k=True,
                run_tool100=True,
            )
            _checkpoint_h2h(mkey)

    # Download Unpruned 128E UD-IQ2_XXS (8.49 GB) and UD-Q4_K_XL (17.63 GB) for identical harness eval
    for mkey, fname in (
        ("unpruned_128e_UD_IQ2_XXS", "Inkling-2-Mini-UD-IQ2_XXS.gguf"),
        ("unpruned_128e_UD_Q4_K_XL", "Inkling-2-Mini-UD-Q4_K_XL.gguf"),
    ):
        if mkey in h2h["models"]:
            continue
        log(f"Downloading unpruned baseline unsloth/Inkling-2-Mini-GGUF/{fname} ...")
        b_path = Path(
            hf_hub_download(
                repo_id="unsloth/Inkling-2-Mini-GGUF",
                filename=fname,
                local_dir=str(base_dir),
            )
        )
        h2h["models"][mkey] = run_model_coding_suite(
            exe_dir,
            mkey,
            b_path,
            work_dir,
            ds_he,
            ds_mb,
            ds_g,
            run_gsm8k=False,
            run_tool100=True,
        )
        b_path.unlink(missing_ok=True)  # keep Colab disk clean
        _checkpoint_h2h(mkey)

    quant_report["coder_head_to_head"] = h2h
    (rel_dir / "gguf_quant_report.json").write_text(
        json.dumps(quant_report, indent=2) + "\n", encoding="utf-8"
    )
    if not args.skip_quant:
        write_sha256sums(rel_dir)

    # Upload final updated JSON reports to HF repo
    up_files = (
        ("gguf_quant_report.json", "coder_head_to_head.json")
        if args.skip_quant
        else ("gguf_quant_report.json", "coder_head_to_head.json", "SHA256SUMS")
    )
    for up_name in up_files:
        api.upload_file(
            path_or_fileobj=str(rel_dir / up_name),
            path_in_repo=up_name,
            repo_id=spec["gguf_repo"],
            repo_type="model",
            commit_message=f"Add verified full coding head-to-head results ({up_name})",
        )
    log(f"WAVE 2 GGUF + FULL CODING HEAD-TO-HEAD [{args.variant}] COMPLETE!")


if __name__ == "__main__":
    main()
