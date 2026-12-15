r"""Colab A100 Original Unpruned 128E Ceiling Evaluation (`v2.0.0` Apples-to-Apples Parity).

Evaluates the official near-lossless / lossless unpruned 128E `thinkingmachines/Inkling-2-Mini`
GGUF (`ggml-org/Inkling-2-Mini-GGUF` at pinned commit `0bdc580634ceac4c4d921f452777bf44228de9af`:
- `Inkling-2-Mini-Q8_0.gguf`, 27.820 GB on A100-40GB — near-lossless Q8_0 across all matrices,
  wikitext-2 KLD=0.0030 vs BF16, 97.6% top-1 agreement
- `Inkling-2-Mini-BF16.gguf`, 52.227 GB on A100-80GB when VRAM >= 70 GB and `--quant auto|BF16`)

on pinned `llama.cpp b12818` Ubuntu CUDA binaries using the **EXACT** `v2.0.0` native
`/completion` harness from `scripts/run_v110_local_coding_eval.py` (NEVER `/v1/chat/completions`
+ `--reasoning-budget 0`, avoiding the known `b12818` bug):
1. `HumanEval-164` (`Thinking effort level: 0`, `max_tokens=1024`)
2. `MBPP-100` (`sanitized`, `Thinking effort level: 0`, `max_tokens=1024`)
3. `Tool-100` (unconstrained + `json_schema` grammar, `Thinking effort level: 0`, `n_predict=256`)
4. `GSM8K-60` (`Thinking effort level: 0.2`, `max_tokens=1536`)
5. Zero-shot next-token logprob MCQA (`ARC-Challenge 250`, `HellaSwag 200`, `MMLU-Pro 200`)
   matching `scripts/colab_v101_unpruned_baseline_l4.py` for cross-check against M4 PyTorch BF16.
6. Optional Playwright `1280x800` (`som` + `coords` with `mmproj-F16.gguf`) matching
   `eval/run_vision_eval.py`.

Checkpoints incrementally after EVERY suite to `/content/out/original_128e_ceiling.json`.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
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

WORK = Path("/content/v200_ceiling")
BIN_DIR = WORK / "llama_bin"
MODELS_DIR = WORK / "models"
DS_CACHE_DIR = WORK / "eval_datasets"
OUT_DIR = Path("/content/out")
OUT_JSON = OUT_DIR / "original_128e_ceiling.json"

LLAMA_TAG = "b12818"
LLAMA_TAR_URL = (
    f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_TAG}/"
    f"llama-{LLAMA_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz"
)
CUDART_TAR_URL = (
    f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_TAG}/"
    f"cudart-llama-{LLAMA_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz"
)

GGML_REPO = "ggml-org/Inkling-2-Mini-GGUF"
GGML_REVISION = "0bdc580634ceac4c4d921f452777bf44228de9af"
UPSTREAM_SOURCE_REPO = "thinkingmachines/Inkling-2-Mini"
UPSTREAM_SOURCE_COMMIT = "c9d028302cd0f035fdf8e7e91f089a4ce94d2195"

GGUF_SPECS: dict[str, dict[str, Any]] = {
    "Q8_0": {
        "repo_id": GGML_REPO,
        "revision": GGML_REVISION,
        "filename": "Inkling-2-Mini-Q8_0.gguf",
        "expected_sha256": "d57542f8aea5d7639beba5fc4ae7f584754916f63ac5d5a69328c27f652f45da",
        "expected_gb": 27.820,
        "min_vram_gb": 34.0,
    },
    "BF16": {
        "repo_id": GGML_REPO,
        "revision": GGML_REVISION,
        "filename": "Inkling-2-Mini-BF16.gguf",
        "expected_sha256": "7074c9762e6769a608c7b23960a7fd2444880b1174a3910149749f6d01389aec",
        "expected_gb": 52.227,
        "min_vram_gb": 68.0,
    },
}

MMPROJ_REPO = "unsloth/Inkling-2-Mini-GGUF"
MMPROJ_REVISION = "8078d149286eec7193795413b9e0643da6d11fa1"
MMPROJ_FILENAME = "mmproj-F16.gguf"
MMPROJ_SHA256 = "3bff75ffeb2d6e0371ba7bd42e30d26a7d98aea681fa44b03b5a20891cfa2c5f"

# Exact Tool-100 schemas from eval/run_coding_eval.py
TOOL_SCHEMAS: tuple[dict[str, Any], ...] = (
    {"name": "search_code", "required": ("query", "path")},
    {"name": "run_tests", "required": ("target", "verbose")},
    {"name": "edit_file", "required": ("file_path", "line_start", "replacement")},
    {"name": "fetch_metrics", "required": ("service", "window_minutes")},
)

# Exact Playwright 5-task suite from eval/run_vision_eval.py
PLAYWRIGHT_TASKS: tuple[dict[str, str], ...] = (
    {
        "id": "task1_checkout_btn",
        "title": "Checkout Confirmation",
        "target_label": "Complete Purchase",
        "html": """
        <html><body style="font-family:sans-serif;background:#f8fafc;padding:40px;">
        <h2>Order Summary</h2>
        <div style="display:flex;gap:24px;margin-top:40px;">
          <button id="cancel" style="padding:14px 24px;background:#64748b;color:#fff;border:none;border-radius:8px;">Cancel</button>
          <button id="target" style="padding:14px 24px;background:#2563eb;color:#fff;border:none;border-radius:8px;">Complete Purchase</button>
        </div></body></html>
        """,
    },
    {
        "id": "task2_settings_toggle",
        "title": "Security Settings",
        "target_label": "Enable 2FA",
        "html": """
        <html><body style="font-family:sans-serif;background:#0f172a;color:#f8fafc;padding:40px;">
        <h2>Account Security</h2>
        <div style="margin-top:80px;margin-left:220px;">
          <button id="target" style="padding:12px 22px;background:#10b981;color:#fff;border:none;border-radius:6px;">Enable 2FA</button>
        </div></body></html>
        """,
    },
    {
        "id": "task3_export_report",
        "title": "Analytics Toolbar",
        "target_label": "Download CSV",
        "html": """
        <html><body style="font-family:sans-serif;background:#ffffff;padding:30px;">
        <div style="display:flex;justify-content:space-between;border-bottom:1px solid #e2e8f0;padding-bottom:16px;">
          <strong>Q4 Telemetry</strong>
          <div>
            <button style="padding:10px 16px;margin-right:10px;">Refresh</button>
            <button id="target" style="padding:10px 16px;background:#0284c7;color:#fff;border:none;border-radius:6px;">Download CSV</button>
          </div>
        </div></body></html>
        """,
    },
    {
        "id": "task4_modal_confirm",
        "title": "Archive Confirmation",
        "target_label": "Confirm Archive",
        "html": """
        <html><body style="font-family:sans-serif;background:#e2e8f0;padding:60px;">
        <div style="background:#fff;padding:28px;border-radius:12px;width:360px;margin:60px auto;">
          <h3>Archive Project?</h3>
          <p>This action can be reversed later.</p>
          <button style="padding:10px 18px;margin-right:12px;">Keep Active</button>
          <button id="target" style="padding:10px 18px;background:#dc2626;color:#fff;border:none;border-radius:6px;">Confirm Archive</button>
        </div></body></html>
        """,
    },
    {
        "id": "task5_nav_deploy",
        "title": "Release Console",
        "target_label": "Deploy Production",
        "html": """
        <html><body style="font-family:sans-serif;background:#f1f5f9;padding:40px;">
        <nav style="display:flex;gap:16px;margin-bottom:50px;">
          <button style="padding:10px 18px;">Overview</button>
          <button style="padding:10px 18px;">Logs</button>
          <button style="padding:10px 18px;">Metrics</button>
        </nav>
        <div style="margin-top:90px;margin-left:300px;">
          <button id="target" style="padding:14px 26px;background:#7c3aed;color:#fff;border:none;border-radius:8px;">Deploy Production</button>
        </div></body></html>
        """,
    },
)

_COORD_RE = re.compile(r'"x"\s*:\s*(\d+(?:\.\d+)?)\s*,\s*"y"\s*:\s*(\d+(?:\.\d+)?)')
_SOM_ID_RE = re.compile(r'"id"\s*:\s*(\d+)|\[(\d+)\]')


def log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S", time.gmtime())
    print(f"[{ts} UTC] [v2.0.0-Ceiling-A100] {msg}", flush=True)


def _save_state(state: dict[str, Any]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp = OUT_JSON.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    tmp.replace(OUT_JSON)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            buf = f.read(16 * 1024 * 1024)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest().lower()


def install_prebuilt_llama() -> Path:
    """Download prebuilt pinned llama.cpp b12818 Ubuntu CUDA binaries and colocate cudart libs."""
    BIN_DIR.mkdir(parents=True, exist_ok=True)
    existing = list(BIN_DIR.rglob("llama-server"))
    if existing:
        srv = existing[0]
        srv.chmod(0o755)
        log(f"Reusing cached llama-server: {srv}")
        return srv

    for url in (LLAMA_TAR_URL, CUDART_TAR_URL):
        fname = url.rsplit("/", 1)[-1]
        dst = WORK / fname
        if not dst.exists():
            log(f"Downloading {fname} ...")
            urllib.request.urlretrieve(url, dst)
        with tarfile.open(dst, "r:gz") as tf:
            tf.extractall(BIN_DIR)
    matches = list(BIN_DIR.rglob("llama-server"))
    if not matches:
        raise FileNotFoundError(f"llama-server not found under {BIN_DIR}")
    srv = matches[0]
    srv.chmod(0o755)
    exe_dir = srv.parent
    for so_file in BIN_DIR.rglob("*.so*"):
        if so_file.parent != exe_dir and so_file.is_file():
            dst_so = exe_dir / so_file.name
            if not dst_so.exists():
                shutil.copy2(so_file, dst_so)
    log(f"Installed prebuilt CUDA llama-server + colocated cudart libs: {srv}")
    return srv


def _download_hf_file(
    repo_id: str,
    filename: str,
    revision: str,
    local_dir: Path,
    *,
    expected_sha256: str | None = None,
) -> Path:
    """Download pinned HF file with progress logs and optional SHA-256 verification."""
    from huggingface_hub import hf_hub_download

    local_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    log(f"Downloading {repo_id}@{revision[:10]}/{filename} ...")
    path = Path(
        hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            revision=revision,
            local_dir=str(local_dir),
        )
    )
    elapsed = time.monotonic() - t0
    sz_gb = path.stat().st_size / 1e9
    log(
        f"Downloaded {path.name} ({sz_gb:.3f} GB) in {elapsed:.1f}s ({sz_gb * 1000 / max(elapsed, 0.1):.1f} MB/s)"
    )
    if expected_sha256 is not None:
        log(f"Verifying SHA-256 of {path.name} ...")
        actual = _sha256_file(path)
        if actual != expected_sha256.lower():
            raise RuntimeError(
                f"SHA-256 mismatch for {path.name}: expected {expected_sha256}, got {actual}"
            )
        log(f"SHA-256 verified: {actual[:16]}...")
    return path


def _post_json(url: str, payload: dict[str, Any], timeout: float = 240.0) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data: dict[str, Any] = json.loads(r.read().decode("utf-8"))
        return data


def _load_hf_split_rows(
    dataset: str, config: str, split: str, limit: int, cache_name: str
) -> list[dict[str, Any]]:
    """Fetch exact benchmark rows via HF Datasets Server REST API (100% parity with local runs)."""
    DS_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = DS_CACHE_DIR / f"{cache_name}.json"
    if cache_path.exists():
        rows: list[dict[str, Any]] = json.loads(cache_path.read_text(encoding="utf-8"))
        if len(rows) >= limit:
            return rows[:limit]

    rows = []
    offset = 0
    while len(rows) < limit:
        batch = min(100, limit - len(rows))
        url = (
            "https://datasets-server.huggingface.co/rows"
            f"?dataset={dataset}&config={config}&split={split}&offset={offset}&length={batch}"
        )
        req = urllib.request.Request(url, headers={"User-Agent": "inkling-prune-eval/2.0"})
        with urllib.request.urlopen(req, timeout=45.0) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        chunk = [item["row"] for item in payload.get("rows", [])]
        if not chunk:
            break
        rows.extend(chunk)
        offset += len(chunk)
    cache_path.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    return rows[:limit]


def _gpu_vram_used_mib() -> int:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    return int(out.splitlines()[0].strip())


def _start_server(
    llama_server: Path,
    model_path: Path,
    log_path: Path,
    *,
    port: int,
    n_parallel: int,
    ctx_size: int,
    mmproj_path: Path | None = None,
) -> tuple[subprocess.Popen[Any], Any]:
    lib_dir = str(llama_server.parent)
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = (
        f"{lib_dir}:/usr/lib64-nvidia:/usr/local/cuda/lib64:{env.get('LD_LIBRARY_PATH', '')}"
    )
    cmd = [
        str(llama_server),
        "-m",
        str(model_path),
        "-ngl",
        "99",
        "-np",
        str(n_parallel),
        "-lm",
        "none",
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
    if mmproj_path is not None:
        cmd.extend(["--mmproj", str(mmproj_path)])

    log(
        f"Launching llama-server ({model_path.name}, np={n_parallel}, c={ctx_size}, "
        f"mmproj={mmproj_path.name if mmproj_path else 'none'}) ..."
    )
    fh = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env)
    base_url = f"http://127.0.0.1:{port}"
    for sec in range(240):
        if proc.poll() is not None:
            fh.close()
            tail = log_path.read_text(encoding="utf-8", errors="ignore")[-2000:]
            raise RuntimeError(f"llama-server exited ({proc.returncode}):\n{tail}")
        try:
            with urllib.request.urlopen(f"{base_url}/health", timeout=2.0) as r:
                if r.status == 200:
                    vram_mib = _gpu_vram_used_mib()
                    log(f"Server ready on {base_url} in {sec}s (CUDA VRAM={vram_mib} MiB)")
                    if vram_mib < 10000:
                        raise RuntimeError(
                            f"CUDA offload sanity FAILED (VRAM={vram_mib} MiB < 10000 MiB)!"
                        )
                    return proc, fh
        except RuntimeError:
            proc.kill()
            fh.close()
            raise
        except Exception:
            if sec > 0 and sec % 15 == 0:
                log(f"  waiting for llama-server health ({sec}s)...")
            time.sleep(1.0)
    proc.kill()
    fh.close()
    raise RuntimeError(f"Timed out waiting for llama-server on {model_path.name}")


def _stop_server(proc: subprocess.Popen[Any], fh: Any) -> None:
    proc.terminate()
    try:
        proc.wait(timeout=15)
    except Exception:
        proc.kill()
    fh.close()
    time.sleep(2.0)


# ---------------------------------------------------------------------------
# EXACT v2.0.0 Native `/completion` Harness (scripts/run_v110_local_coding_eval.py)
# ---------------------------------------------------------------------------


def _extract_python_code(reply: str) -> str:
    if "<|content_text|>" in reply:
        reply = reply.split("<|content_text|>")[-1]
    reply = reply.replace("<|end_message|>", "").replace("<|content_model_end_sampling|>", "")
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
    return str(data.get("content") or ""), str(data.get("stop_type") or "") == "limit"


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


def eval_humaneval(
    base_url: str,
    rows: list[dict[str, Any]],
    *,
    max_tokens: int,
    reasoning_effort: str | None,
    workers: int,
    label: str,
) -> dict[str, Any]:
    n = len(rows)
    t0 = time.monotonic()

    def _one(idx: int) -> tuple[bool, bool, bool]:
        row = rows[idx]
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
        for fut in as_completed([ex.submit(_one, i) for i in range(n)]):
            ok, tr, ec = fut.result()
            passed += int(ok)
            truncated += int(tr)
            empty_c += int(ec)
            done += 1
            if done % 20 == 0 or done == n:
                log(
                    f"  [{label}] {done}/{n} pass@1={passed / done * 100:.1f}% "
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
    rows: list[dict[str, Any]],
    *,
    max_tokens: int,
    workers: int,
    label: str,
) -> dict[str, Any]:
    n = len(rows)
    t0 = time.monotonic()

    def _one(idx: int) -> tuple[bool, bool]:
        row = rows[idx]
        tests = "\n".join(row["test_list"])
        prompt = (
            f"Write a clean Python function to solve the following task. "
            f"Return only the code inside ```python```.\n\n"
            f"Task: {row['prompt']}\n\n"
            f"Your function must pass these assertions:\n{tests}\n"
        )
        try:
            raw, truncated = _native_completion(
                base_url, prompt, effort="none", n_predict=max_tokens
            )
            code = _extract_python_code(raw)
            imports = "\n".join(row.get("test_imports") or [])
            prog = f"{imports}\n{code}\n\n{tests}\n"
            return _exec_python_test(prog, timeout=5.0), truncated
        except Exception:
            return False, False

    passed = truncated = done = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for fut in as_completed([ex.submit(_one, i) for i in range(n)]):
            ok, tr = fut.result()
            passed += int(ok)
            truncated += int(tr)
            done += 1
            if done % 20 == 0 or done == n:
                log(
                    f"  [{label}] {done}/{n} pass@1={passed / done * 100:.1f}% "
                    f"(trunc={truncated}) | {time.monotonic() - t0:.1f}s"
                )
    return {
        "n": n,
        "passed": passed,
        "pass_at_1": round(passed / max(n, 1), 4),
        "n_truncated": truncated,
        "elapsed_s": round(time.monotonic() - t0, 1),
    }


def generate_tool_call_prompts(n: int = 100) -> list[dict[str, Any]]:
    prompts: list[dict[str, Any]] = []
    for i in range(n):
        schema = TOOL_SCHEMAS[i % len(TOOL_SCHEMAS)]
        req_list = ", ".join(schema["required"])
        prompts.append(
            {
                "id": f"tool_{i:03d}",
                "expected_tool": schema["name"],
                "required_args": tuple(schema["required"]),
                "prompt": (
                    f"Output ONLY a single JSON object with keys 'tool' and 'arguments' calling "
                    f"'{schema['name']}' with required arguments ({req_list}) for task #{i}."
                ),
            }
        )
    return prompts


def validate_tool_call_response(
    raw_text: str, expected_tool: str, required_args: tuple[str, ...]
) -> tuple[bool, bool]:
    text = raw_text.strip()
    if "```" in text:
        parts = text.split("```")
        for chunk in parts:
            cleaned = chunk.removeprefix("json").strip()
            if cleaned.startswith("{"):
                text = cleaned
                break
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return False, False
    if not isinstance(parsed, dict):
        return True, False
    tool_name = parsed.get("tool") or parsed.get("name")
    arguments = parsed.get("arguments") or parsed.get("args")
    if tool_name != expected_tool or not isinstance(arguments, dict):
        return True, False
    return True, all(req in arguments for req in required_args)


def eval_tool_calling_100(base_url: str, *, workers: int, label: str) -> dict[str, Any]:
    t0 = time.monotonic()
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
        for fut in as_completed([ex.submit(_one, item) for item in prompts]):
            uj, us, gj, gs = fut.result()
            u_json += uj
            u_schema += us
            g_json += gj
            g_schema += gs
            done += 1
            if done % 25 == 0 or done == len(prompts):
                log(
                    f"  [{label}] {done}/100 | unconstrained={u_schema}/{done} | "
                    f"json_schema_grammar={g_schema}/{done} | {time.monotonic() - t0:.1f}s"
                )
    return {
        "n": 100,
        "unconstrained_valid_json_rate": round(u_json / 100, 4),
        "unconstrained_schema_adherence": round(u_schema / 100, 4),
        "grammar_valid_json_rate": round(g_json / 100, 4),
        "grammar_schema_adherence": round(g_schema / 100, 4),
        "elapsed_s": round(time.monotonic() - t0, 1),
    }


def eval_gsm8k(
    base_url: str,
    rows: list[dict[str, Any]],
    *,
    max_tokens: int,
    workers: int,
    label: str,
) -> dict[str, Any]:
    n = len(rows)
    t0 = time.monotonic()

    def _one(idx: int) -> bool:
        row = rows[idx]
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
        for fut in as_completed([ex.submit(_one, i) for i in range(n)]):
            correct += int(fut.result())
            done += 1
            if done % 15 == 0 or done == n:
                log(
                    f"  [{label}] {done}/{n} acc={correct / done * 100:.1f}% "
                    f"| {time.monotonic() - t0:.1f}s"
                )
    return {
        "n": n,
        "correct": correct,
        "accuracy": round(correct / max(n, 1), 4),
        "elapsed_s": round(time.monotonic() - t0, 1),
    }


# ---------------------------------------------------------------------------
# EXACT Zero-Shot Logprob MCQA Harness (scripts/colab_v101_unpruned_baseline_l4.py)
# ---------------------------------------------------------------------------


def score_mcqa_server(base_url: str, prompt: str, labels: list[str]) -> str:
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


def eval_mcqa_suite(
    base_url: str,
    ds_arc: list[dict[str, Any]],
    ds_hs: list[dict[str, Any]],
    ds_mp: list[dict[str, Any]],
    *,
    workers: int,
    label: str,
) -> dict[str, Any]:
    out: dict[str, Any] = {}

    t0 = time.monotonic()

    def _arc(i: int) -> bool:
        r = ds_arc[i]
        lbls = [str(x) for x in r["choices"]["label"]]
        opts = "\n".join(f"{lbl}. {t}" for lbl, t in zip(lbls, r["choices"]["text"], strict=True))
        return score_mcqa_server(
            base_url, f"Question: {r['question']}\n{opts}\nAnswer:", lbls
        ) == str(r["answerKey"])

    c_arc = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for done_i, ok in enumerate(ex.map(_arc, range(len(ds_arc))), 1):
            c_arc += int(ok)
            if done_i % 50 == 0 or done_i == len(ds_arc):
                log(f"  [{label}/ARC-C] {done_i}/{len(ds_arc)} = {c_arc / done_i * 100:.1f}%")
    out["arc_challenge_250"] = {
        "n": len(ds_arc),
        "correct": c_arc,
        "accuracy": round(c_arc / max(len(ds_arc), 1), 4),
        "elapsed_s": round(time.monotonic() - t0, 1),
    }

    t1 = time.monotonic()

    def _hs(i: int) -> bool:
        r = ds_hs[i]
        endings = r["endings"]
        lbls = ["A", "B", "C", "D"][: len(endings)]
        opts = "\n".join(f"{lbl}. {e}" for lbl, e in zip(lbls, endings, strict=True))
        pred = score_mcqa_server(
            base_url,
            f"Context: {r['ctx']}\nChoose the best continuation:\n{opts}\nAnswer:",
            lbls,
        )
        return pred == lbls[int(r["label"])]

    c_hs = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for done_i, ok in enumerate(ex.map(_hs, range(len(ds_hs))), 1):
            c_hs += int(ok)
            if done_i % 50 == 0 or done_i == len(ds_hs):
                log(f"  [{label}/HellaSwag] {done_i}/{len(ds_hs)} = {c_hs / done_i * 100:.1f}%")
    out["hellaswag_200"] = {
        "n": len(ds_hs),
        "correct": c_hs,
        "accuracy": round(c_hs / max(len(ds_hs), 1), 4),
        "elapsed_s": round(time.monotonic() - t1, 1),
    }

    t2 = time.monotonic()
    letters = list("ABCDEFGHIJ")

    def _mp(i: int) -> bool:
        r = ds_mp[i]
        lbls = letters[: len(r["options"])]
        opts = "\n".join(f"{lbl}. {t}" for lbl, t in zip(lbls, r["options"], strict=True))
        pred = score_mcqa_server(
            base_url,
            f"Question: {r['question']}\n{opts}\nThe correct answer letter is:",
            lbls,
        )
        return pred == str(r["answer"])

    c_mp = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for done_i, ok in enumerate(ex.map(_mp, range(len(ds_mp))), 1):
            c_mp += int(ok)
            if done_i % 50 == 0 or done_i == len(ds_mp):
                log(f"  [{label}/MMLU-Pro] {done_i}/{len(ds_mp)} = {c_mp / done_i * 100:.1f}%")
    out["mmlu_pro_200"] = {
        "n": len(ds_mp),
        "correct": c_mp,
        "accuracy": round(c_mp / max(len(ds_mp), 1), 4),
        "elapsed_s": round(time.monotonic() - t2, 1),
    }
    return out


# ---------------------------------------------------------------------------
# Optional Playwright 1280x800 Grounding Suite (eval/run_vision_eval.py parity)
# ---------------------------------------------------------------------------


def _parse_xy_coords(reply: str) -> tuple[float | None, float | None]:
    m = _COORD_RE.search(reply)
    if m:
        return float(m.group(1)), float(m.group(2))
    nums = re.findall(r"\b(\d{2,4})\b", reply)
    if len(nums) >= 2:
        return float(nums[0]), float(nums[1])
    return None, None


def _parse_som_id(reply: str) -> int | None:
    m = _SOM_ID_RE.search(reply)
    if m:
        return int(m.group(1) or m.group(2))
    nums = re.findall(r"\b(\d{1,2})\b", reply)
    return int(nums[0]) if nums else None


def _ensure_playwright_chromium() -> None:
    try:
        import playwright  # noqa: F401
    except ImportError:
        log("Installing playwright package ...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "playwright"])
    log("Ensuring Playwright Chromium binary is installed ...")
    subprocess.check_call([sys.executable, "-m", "playwright", "install", "chromium"])


def eval_playwright_mode(base_url: str, *, mode: str) -> dict[str, Any]:
    from playwright.sync_api import sync_playwright

    vw, vh = 1280, 800
    outcomes: list[dict[str, Any]] = []
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": vw, "height": vh})
        for task in PLAYWRIGHT_TASKS:
            page.set_content(task["html"])
            target_idx: int | None = None
            if mode == "som":
                target_idx = int(
                    page.evaluate(
                        """() => {
                        let targetIdx = -1;
                        document.querySelectorAll('button').forEach((btn, idx) => {
                          if (btn.id === 'target') targetIdx = idx + 1;
                          const r = btn.getBoundingClientRect();
                          const tag = document.createElement('div');
                          tag.textContent = '[' + (idx + 1) + ']';
                          tag.style.position = 'fixed';
                          tag.style.left = r.left + 'px';
                          tag.style.top = Math.max(0, r.top - 18) + 'px';
                          tag.style.background = '#facc15';
                          tag.style.color = '#000';
                          tag.style.fontSize = '12px';
                          tag.style.fontWeight = 'bold';
                          tag.style.padding = '1px 4px';
                          document.body.appendChild(tag);
                        });
                        return targetIdx;
                        }"""
                    )
                )
            box = page.locator("#target").bounding_box()
            assert box is not None
            bbox = (
                float(box["x"]),
                float(box["y"]),
                float(box["x"] + box["width"]),
                float(box["y"] + box["height"]),
            )
            b64 = base64.b64encode(page.screenshot(type="png")).decode("ascii")
            if mode == "som":
                prompt = (
                    f"This screenshot has numbered yellow [N] tags above each button. "
                    f"Which tag number corresponds to the '{task['target_label']}' button? "
                    f'Reply ONLY with JSON {{"id": <tag_int>}}.'
                )
            else:
                prompt = (
                    f"This screenshot is {vw}x{vh} pixels. "
                    f"Locate the exact center of the '{task['target_label']}' button and reply "
                    f'ONLY with JSON {{"x": <center_x_int>, "y": <center_y_int>}}.'
                )
            t0 = time.perf_counter()
            data = _post_json(
                f"{base_url}/v1/chat/completions",
                {
                    "model": "inkling-2-mini",
                    "temperature": 0.0,
                    "max_tokens": 1024,
                    "chat_template_kwargs": {"reasoning_effort": "none"},
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": prompt},
                                {
                                    "type": "image_url",
                                    "image_url": {"url": f"data:image/png;base64,{b64}"},
                                },
                            ],
                        }
                    ],
                },
                timeout=180.0,
            )
            elapsed = time.perf_counter() - t0
            msg = data["choices"][0]["message"]
            reply = (msg.get("content") or "").strip() or (
                msg.get("reasoning_content") or ""
            ).strip()
            px = py = None
            pred_id = None
            if mode == "som":
                pred_id = _parse_som_id(reply)
                hit = pred_id is not None and target_idx is not None and pred_id == target_idx
            else:
                px, py = _parse_xy_coords(reply)
                hit = (
                    px is not None
                    and py is not None
                    and bbox[0] <= px <= bbox[2]
                    and bbox[1] <= py <= bbox[3]
                )
            outcomes.append(
                {
                    "task_id": task["id"],
                    "passed": hit,
                    "pred_x": px,
                    "pred_y": py,
                    "pred_id": pred_id,
                    "target_id": target_idx,
                    "target_box": list(bbox),
                    "elapsed_s": round(elapsed, 3),
                    "raw_reply": reply[:240],
                }
            )
            log(f"  [Playwright/{mode}] {task['id']}: {'PASS' if hit else 'FAIL'} ({elapsed:.2f}s)")
        browser.close()

    passed_count = sum(1 for o in outcomes if o["passed"])
    mean_s = sum(o["elapsed_s"] for o in outcomes) / max(len(outcomes), 1)
    return {
        "mode": mode,
        "viewport": [vw, vh],
        "tasks_total": len(outcomes),
        "tasks_passed": passed_count,
        "pass_rate": round(passed_count / max(len(outcomes), 1), 4),
        "mean_seconds_per_step": round(mean_s, 3),
        "outcomes": outcomes,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Colab A100 Original 128E Ceiling Evaluation (v2.0.0 Native /completion Harness)"
    )
    parser.add_argument(
        "--quant",
        choices=["auto", "Q8_0", "BF16"],
        default="auto",
        help="auto selects BF16 on A100-80GB (>=70 GB VRAM, >=80 GB free disk), else Q8_0 (27.82 GB).",
    )
    parser.add_argument("--n-parallel", type=int, default=8)
    parser.add_argument("--port", type=int, default=8096)
    parser.add_argument("--skip-mcqa", action="store_true")
    parser.add_argument("--skip-playwright", action="store_true")
    parser.add_argument("--skip-sha256", action="store_true")
    args, _ = parser.parse_known_args()

    t_start = time.monotonic()
    assert torch.cuda.is_available(), "CUDA NOT AVAILABLE — aborting before burning compute units!"
    props = torch.cuda.get_device_properties(0)
    vram_gb = props.total_memory / 1e9
    disk_free_gb = shutil.disk_usage("/content").free / 1e9
    log(f"GPU: {props.name} ({vram_gb:.1f} GB VRAM) | /content free disk: {disk_free_gb:.1f} GB")

    if args.quant == "auto":
        chosen_quant = "BF16" if (vram_gb >= 70.0 and disk_free_gb >= 85.0) else "Q8_0"
    else:
        chosen_quant = args.quant
    spec = GGUF_SPECS[chosen_quant]
    if vram_gb < spec["min_vram_gb"]:
        raise RuntimeError(
            f"Requested {chosen_quant} ({spec['expected_gb']:.1f} GB) requires >= {spec['min_vram_gb']:.0f} GB VRAM, "
            f"but GPU has {vram_gb:.1f} GB."
        )
    log(
        f"Selected ceiling checkpoint: {spec['repo_id']}@{spec['revision'][:10]}/{spec['filename']} "
        f"({spec['expected_gb']:.3f} GB, quant={chosen_quant})"
    )

    WORK.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    llama_server = install_prebuilt_llama()

    log("Loading exact evaluation datasets via HF Datasets Server REST API...")
    ds_he = _load_hf_split_rows(
        "openai/openai_humaneval", "openai_humaneval", "test", 164, "humaneval_164"
    )
    ds_mb = _load_hf_split_rows(
        "google-research-datasets/mbpp", "sanitized", "test", 100, "mbpp_sanitized_100"
    )
    ds_g = _load_hf_split_rows("openai/gsm8k", "main", "test", 60, "gsm8k_60")
    ds_arc = _load_hf_split_rows(
        "allenai/ai2_arc", "ARC-Challenge", "test", 250, "arc_challenge_250"
    )
    ds_hs = _load_hf_split_rows("Rowan/hellaswag", "default", "validation", 200, "hellaswag_200")
    ds_mp = _load_hf_split_rows("TIGER-Lab/MMLU-Pro", "default", "test", 200, "mmlu_pro_200")
    log(
        f"Datasets ready: HE={len(ds_he)}, MBPP={len(ds_mb)}, GSM8K={len(ds_g)}, "
        f"ARC-C={len(ds_arc)}, HellaSwag={len(ds_hs)}, MMLU-Pro={len(ds_mp)}"
    )

    model_path = _download_hf_file(
        spec["repo_id"],
        spec["filename"],
        spec["revision"],
        MODELS_DIR,
        expected_sha256=None if args.skip_sha256 else spec["expected_sha256"],
    )

    state: dict[str, Any] = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "gpu": props.name,
        "gpu_vram_gb": round(vram_gb, 2),
        "llama_cpp_tag": LLAMA_TAG,
        "harness": "v2.0.0_native_completion_parity_run_v110_local_coding_eval",
        "upstream_source": {
            "repo_id": UPSTREAM_SOURCE_REPO,
            "pinned_commit": UPSTREAM_SOURCE_COMMIT,
        },
        "checkpoint": {
            "quant": chosen_quant,
            "repo_id": spec["repo_id"],
            "revision": spec["revision"],
            "filename": spec["filename"],
            "size_bytes": model_path.stat().st_size,
            "size_gb": round(model_path.stat().st_size / 1e9, 4),
            "sha256": spec["expected_sha256"],
        },
        "server_config": {
            "n_parallel": args.n_parallel,
            "ctx_per_slot": 4096,
            "ctx_total": 4096 * args.n_parallel,
            "cache_type_k": "q8_0",
            "cache_type_v": "q8_0",
            "flash_attn": "on",
            "n_gpu_layers": 99,
        },
        "coding_and_tool": {},
        "mcqa": {},
        "playwright": {},
    }
    _save_state(state)

    tag = f"original_128e_{chosen_quant}"
    base_url = f"http://127.0.0.1:{args.port}"
    ctx_total = 4096 * args.n_parallel

    proc, fh = _start_server(
        llama_server,
        model_path,
        WORK / f"server_{tag}.log",
        port=args.port,
        n_parallel=args.n_parallel,
        ctx_size=ctx_total,
    )
    try:
        state["server_config"]["vram_mib_loaded"] = _gpu_vram_used_mib()
        _save_state(state)

        log("=== [1/5] HumanEval-164 (Thinking effort level: 0, max_tokens=1024) ===")
        state["coding_and_tool"]["humaneval_164_direct_effort0"] = eval_humaneval(
            base_url,
            ds_he,
            max_tokens=1024,
            reasoning_effort=None,
            workers=args.n_parallel,
            label=f"{tag}/HE164-eff0",
        )
        _save_state(state)

        log("=== [2/5] MBPP-100 sanitized (Thinking effort level: 0, max_tokens=1024) ===")
        state["coding_and_tool"]["mbpp_100_direct_effort0"] = eval_mbpp(
            base_url,
            ds_mb,
            max_tokens=1024,
            workers=args.n_parallel,
            label=f"{tag}/MBPP100-eff0",
        )
        _save_state(state)

        log("=== [3/5] Tool-100 (unconstrained + json_schema, Thinking effort level: 0) ===")
        state["coding_and_tool"]["tool_calling_100"] = eval_tool_calling_100(
            base_url,
            workers=args.n_parallel,
            label=f"{tag}/Tool100",
        )
        _save_state(state)

        log("=== [4/5] GSM8K-60 (Thinking effort level: 0.2, max_tokens=1536) ===")
        state["coding_and_tool"]["gsm8k_60_reasoning_low"] = eval_gsm8k(
            base_url,
            ds_g,
            max_tokens=1536,
            workers=args.n_parallel,
            label=f"{tag}/GSM8K60-low",
        )
        _save_state(state)

        if not args.skip_mcqa:
            log("=== [5/5] Zero-Shot MCQA (ARC-C 250, HellaSwag 200, MMLU-Pro 200) ===")
            state["mcqa"] = eval_mcqa_suite(
                base_url,
                ds_arc,
                ds_hs,
                ds_mp,
                workers=args.n_parallel,
                label=tag,
            )
            _save_state(state)
    finally:
        _stop_server(proc, fh)

    if not args.skip_playwright:
        log("=== [Bonus] Playwright 1280x800 Vision Grounding (som + coords, mmproj-F16) ===")
        try:
            _ensure_playwright_chromium()
            mmproj_path = _download_hf_file(
                MMPROJ_REPO,
                MMPROJ_FILENAME,
                MMPROJ_REVISION,
                MODELS_DIR,
                expected_sha256=None if args.skip_sha256 else MMPROJ_SHA256,
            )
            v_proc, v_fh = _start_server(
                llama_server,
                model_path,
                WORK / f"server_{tag}_vision.log",
                port=args.port,
                n_parallel=1,
                ctx_size=8192,
                mmproj_path=mmproj_path,
            )
            try:
                state["playwright"]["mmproj"] = {
                    "repo_id": MMPROJ_REPO,
                    "revision": MMPROJ_REVISION,
                    "filename": MMPROJ_FILENAME,
                    "sha256": MMPROJ_SHA256,
                }
                state["playwright"]["som"] = eval_playwright_mode(base_url, mode="som")
                _save_state(state)
                state["playwright"]["coords"] = eval_playwright_mode(base_url, mode="coords")
                _save_state(state)
            finally:
                _stop_server(v_proc, v_fh)
        except Exception as exc:
            log(f"Playwright optional phase skipped due to error: {exc}")
            state["playwright"]["error"] = str(exc)
            _save_state(state)

    state["total_elapsed_s"] = round(time.monotonic() - t_start, 1)
    _save_state(state)

    he = state["coding_and_tool"]["humaneval_164_direct_effort0"]
    mb = state["coding_and_tool"]["mbpp_100_direct_effort0"]
    tl = state["coding_and_tool"]["tool_calling_100"]
    gs = state["coding_and_tool"]["gsm8k_60_reasoning_low"]
    log(
        f"COMPLETE ({state['total_elapsed_s']}s) -> {OUT_JSON}\n"
        f"  HumanEval-164 (eff=0): {he['passed']}/{he['n']} ({he['pass_at_1'] * 100:.2f}%)\n"
        f"  MBPP-100 (eff=0):      {mb['passed']}/{mb['n']} ({mb['pass_at_1'] * 100:.2f}%)\n"
        f"  Tool-100 (unc/gram):   {tl['unconstrained_schema_adherence'] * 100:.1f}% / "
        f"{tl['grammar_schema_adherence'] * 100:.1f}%\n"
        f"  GSM8K-60 (eff=0.2):    {gs['correct']}/{gs['n']} ({gs['accuracy'] * 100:.2f}%)"
    )


if __name__ == "__main__":
    main()
