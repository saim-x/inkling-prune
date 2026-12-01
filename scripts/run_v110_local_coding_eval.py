r"""Local RTX 3060 12 GB Apples-to-Apples Full Coding Suite (`0.00` Colab units).

Runs the EXACT same harness as `scripts/colab_wave2_gguf_l4.py` (native `/completion`
with Inkling 2 Mini's `Thinking effort level: 0` / `0.2` template tokens, `temperature=0`,
`llama-server b12818`) for all 12 GB-native models:
- `la_reap_64e_coder_IQ4_XS` (7.74 GB)
- `la_reap_64e_coder_LA_Q4_Mix` (8.86 GB)
- `unpruned_128e_UD_IQ2_XXS` (8.49 GB)
- `la_reap_64e_general_IQ4_XS` (7.74 GB, Wave 1 General control)

Zero `torch`/`datasets` dependency: loads exact HF benchmark splits via Datasets Server
REST API (cached on D:), checkpoints `results/v110/coder_head_to_head.json` AND uploads to
`saimcodes/Inkling-2-Mini-LA-REAP-64E-Coder-GGUF/coder_head_to_head.json` after EVERY model.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import httpx
from eval.run_coding_eval import generate_tool_call_prompts, validate_tool_call_response
from huggingface_hub import HfApi
from scripts.run_m6b_rtx3060 import LLAMA_DIR, MODEL_DIR, REPO_ROOT, _download_parallel_httpx

LLAMA_TAG = "b12818"
CODER_GGUF_REPO = "saimcodes/Inkling-2-Mini-LA-REAP-64E-Coder-GGUF"
CODER_MODEL_DIR = REPO_ROOT / ".cache" / "models" / "Inkling-2-Mini-LA-REAP-64E-Coder-GGUF"
UNSLOTH_MODEL_DIR = REPO_ROOT / ".cache" / "models" / "unsloth-Inkling-2-Mini-GGUF"
DS_CACHE_DIR = REPO_ROOT / ".cache" / "hf" / "eval_datasets"
V110_RESULTS = REPO_ROOT / "results" / "v110"
H2H_PATH = V110_RESULTS / "coder_head_to_head.json"


def log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S", time.gmtime())
    print(f"[{ts} UTC] [Local-Coding-RTX3060] {msg}", flush=True)


def _get_hf_token() -> str | None:
    tok_path = Path.home() / ".cache" / "huggingface" / "token"
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"]
    if tok_path.exists():
        return tok_path.read_text(encoding="utf-8").strip()
    return None


def _load_hf_split_rows(
    dataset: str, config: str, split: str, limit: int, cache_name: str
) -> list[dict[str, Any]]:
    """Fetch exact benchmark rows via HF Datasets Server API and cache locally on D:."""
    DS_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = DS_CACHE_DIR / f"{cache_name}.json"
    if cache_path.exists():
        rows: list[dict[str, Any]] = json.loads(cache_path.read_text(encoding="utf-8"))
        if len(rows) >= limit:
            return rows[:limit]

    rows = []
    offset = 0
    with httpx.Client(timeout=30.0) as client:
        while len(rows) < limit:
            batch = min(100, limit - len(rows))
            url = (
                "https://datasets-server.huggingface.co/rows"
                f"?dataset={dataset}&config={config}&split={split}&offset={offset}&length={batch}"
            )
            r = client.get(url)
            r.raise_for_status()
            chunk = [item["row"] for item in r.json().get("rows", [])]
            if not chunk:
                break
            rows.extend(chunk)
            offset += len(chunk)
    cache_path.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    return rows[:limit]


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
            if done % 40 == 0 or done == n:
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
            if done % 25 == 0 or done == n:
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
            if done % 20 == 0 or done == n:
                log(f"  [{label}] {done}/{n} acc={correct / done * 100:.1f}%")
    return {
        "n": n,
        "correct": correct,
        "accuracy": round(correct / max(n, 1), 4),
        "elapsed_s": round(time.monotonic() - t0, 1),
    }


def eval_tool_calling_100(base_url: str, *, workers: int, label: str) -> dict[str, Any]:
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
                    f"json_schema_grammar={g_schema}/{done}"
                )
    return {
        "n": 100,
        "unconstrained_valid_json_rate": round(u_json / 100, 4),
        "unconstrained_schema_adherence": round(u_schema / 100, 4),
        "grammar_valid_json_rate": round(g_json / 100, 4),
        "grammar_schema_adherence": round(g_schema / 100, 4),
    }


def _ensure_coder_file(filename: str) -> Path:
    CODER_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    target = CODER_MODEL_DIR / filename
    if target.exists():
        return target
    sums_path = V110_RESULTS / "SHA256SUMS"
    expected_sha: str | None = None
    if sums_path.exists():
        for line in sums_path.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if len(parts) >= 2 and parts[-1].lstrip("*") == filename:
                expected_sha = parts[0].lower()
                break
    url = f"https://huggingface.co/{CODER_GGUF_REPO}/resolve/main/{filename}"
    log(f"Downloading {filename} (8-stream parallel HTTP Range) -> {target} ...")
    _download_parallel_httpx(url, target, _get_hf_token(), expected_sha256=expected_sha, workers=8)
    return target


def _start_local_server(
    model_gguf: Path, log_path: Path, *, port: int = 8094, n_parallel: int = 2, ctx_size: int = 8192
) -> tuple[subprocess.Popen[Any], Any]:
    cmd = [
        str(LLAMA_DIR / "llama-server.exe"),
        "-m",
        str(model_gguf),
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
    fh = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT)
    base_url = f"http://127.0.0.1:{port}"
    for _ in range(180):
        if proc.poll() is not None:
            fh.close()
            tail = log_path.read_text(encoding="utf-8", errors="ignore")[-1500:]
            raise RuntimeError(f"llama-server exited ({proc.returncode}):\n{tail}")
        try:
            with urllib.request.urlopen(f"{base_url}/health", timeout=2.0) as r:
                if r.status == 200:
                    log(
                        f"Server ready [{model_gguf.name}] on {base_url} (np={n_parallel}, c={ctx_size})"
                    )
                    return proc, fh
        except Exception:
            time.sleep(1.0)
    proc.kill()
    fh.close()
    raise RuntimeError(f"Timed out waiting for llama-server on {model_gguf.name}")


def _stop_local_server(proc: subprocess.Popen[Any], fh: Any) -> None:
    proc.terminate()
    try:
        proc.wait(timeout=12)
    except Exception:
        proc.kill()
    fh.close()
    time.sleep(2.0)


def _save_and_upload(h2h: dict[str, Any], tag: str, *, upload: bool) -> None:
    V110_RESULTS.mkdir(parents=True, exist_ok=True)
    H2H_PATH.write_text(json.dumps(h2h, indent=2) + "\n", encoding="utf-8")
    log(f"Saved {H2H_PATH} after {tag}")
    if upload:
        tok = _get_hf_token()
        if tok:
            api = HfApi(token=tok)
            api.upload_file(
                path_or_fileobj=str(H2H_PATH),
                path_in_repo="coder_head_to_head.json",
                repo_id=CODER_GGUF_REPO,
                repo_type="model",
                commit_message=f"Checkpoint coder_head_to_head.json after {tag} (local RTX 3060)",
            )
            log(f"Uploaded coder_head_to_head.json to {CODER_GGUF_REPO} after {tag}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Local RTX 3060 12 GB Full Coding Head-to-Head")
    parser.add_argument(
        "--models",
        nargs="+",
        default=[
            "unpruned_128e_UD_IQ2_XXS",
            "la_reap_64e_coder_IQ4_XS",
            "la_reap_64e_coder_LA_Q4_Mix",
            "la_reap_64e_general_IQ4_XS",
        ],
    )
    parser.add_argument("--no-upload", action="store_true")
    parser.add_argument("--n-parallel", type=int, default=2)
    args = parser.parse_args()

    os.environ["HF_HOME"] = str(REPO_ROOT / ".cache" / "hf")
    os.environ["HF_HUB_DISABLE_XET"] = "1"

    V110_RESULTS.mkdir(parents=True, exist_ok=True)
    h2h: dict[str, Any] = {
        "gpu": "NVIDIA GeForce RTX 3060 12 GB (local) + Colab L4/A100 for 17.63 GB UD-Q4_K_XL",
        "llama_cpp_tag": LLAMA_TAG,
        "models": {},
    }
    if H2H_PATH.exists():
        loaded = json.loads(H2H_PATH.read_text(encoding="utf-8"))
        if isinstance(loaded.get("models"), dict):
            h2h["models"].update(loaded["models"])
            log(f"Resumed local coder_head_to_head.json with models: {list(h2h['models'])}")

    ds_he = _load_hf_split_rows(
        "openai/openai_humaneval", "openai_humaneval", "test", 164, "humaneval_164"
    )
    ds_mb = _load_hf_split_rows(
        "google-research-datasets/mbpp", "sanitized", "test", 100, "mbpp_sanitized_100"
    )
    ds_g = _load_hf_split_rows("openai/gsm8k", "main", "test", 60, "gsm8k_60")
    log(f"Loaded datasets cleanly: HE={len(ds_he)}, MBPP={len(ds_mb)}, GSM8K={len(ds_g)}")

    model_specs: dict[str, tuple[str, bool, bool]] = {
        "la_reap_64e_coder_IQ4_XS": (
            "Inkling-2-Mini-LA-REAP-64E-Coder-IQ4_XS.gguf",
            True,
            True,
        ),
        "la_reap_64e_coder_LA_Q4_Mix": (
            "Inkling-2-Mini-LA-REAP-64E-Coder-LA-Q4_Mix.gguf",
            True,
            True,
        ),
        "unpruned_128e_UD_IQ2_XXS": ("Inkling-2-Mini-UD-IQ2_XXS.gguf", False, True),
        "la_reap_64e_general_IQ4_XS": ("Inkling-2-Mini-LA-REAP-64E-IQ4_XS.gguf", False, True),
    }

    for mkey in args.models:
        fname, run_gsm8k, run_tool100 = model_specs[mkey]
        existing = h2h["models"].get(mkey)
        required_keys = [
            "humaneval_164_direct_effort0",
            "mbpp_100_direct_effort0",
            "humaneval_164_reasoning_low",
        ]
        if run_tool100:
            required_keys.append("tool_calling_100")
        if run_gsm8k:
            required_keys.append("gsm8k_60_reasoning_low")
        if isinstance(existing, dict) and all(k in existing for k in required_keys):
            log(f"Skipping {mkey} (all sub-benchmarks already recorded in {H2H_PATH})")
            continue
        if mkey.startswith("la_reap_64e_coder_"):
            mpath = _ensure_coder_file(fname)
        elif mkey == "unpruned_128e_UD_IQ2_XXS":
            mpath = UNSLOTH_MODEL_DIR / fname
        else:
            mpath = MODEL_DIR / fname
        assert mpath.exists(), f"Model GGUF not found: {mpath}"

        n_par = 1 if mpath.stat().st_size > 8_500_000_000 else args.n_parallel
        ctx_sz = 4096 * n_par
        port = 8094
        base_url = f"http://127.0.0.1:{port}"
        log(f"=== Local Full Coding Suite: {mkey} ({mpath.stat().st_size / 1e9:.2f} GB) ===")
        proc, fh = _start_local_server(
            mpath,
            V110_RESULTS / f"srv_{mkey}.log",
            port=port,
            n_parallel=n_par,
            ctx_size=ctx_sz,
        )
        try:
            res: dict[str, Any] = (
                dict(existing)
                if isinstance(existing, dict)
                else {
                    "model_name": mkey,
                    "file": mpath.name,
                    "size_gb": round(mpath.stat().st_size / 1e9, 3),
                    "hardware": "NVIDIA GeForce RTX 3060 12 GB",
                }
            )
            h2h["models"][mkey] = res
            if "humaneval_164_direct_effort0" not in res:
                res["humaneval_164_direct_effort0"] = eval_humaneval(
                    base_url,
                    ds_he,
                    max_tokens=1024,
                    reasoning_effort=None,
                    workers=n_par,
                    label=f"{mkey}/HE164-eff0",
                )
                _save_and_upload(h2h, f"{mkey}/HE164-eff0", upload=False)
            if "mbpp_100_direct_effort0" not in res:
                res["mbpp_100_direct_effort0"] = eval_mbpp(
                    base_url,
                    ds_mb,
                    max_tokens=1024,
                    workers=n_par,
                    label=f"{mkey}/MBPP100-eff0",
                )
                _save_and_upload(h2h, f"{mkey}/MBPP100-eff0", upload=False)
            if run_tool100 and "tool_calling_100" not in res:
                res["tool_calling_100"] = eval_tool_calling_100(
                    base_url, workers=n_par, label=f"{mkey}/Tool100"
                )
                _save_and_upload(h2h, f"{mkey}/Tool100", upload=False)
            if "humaneval_164_reasoning_low" not in res:
                res["humaneval_164_reasoning_low"] = eval_humaneval(
                    base_url,
                    ds_he,
                    max_tokens=2048,
                    reasoning_effort="low",
                    workers=n_par,
                    label=f"{mkey}/HE164-low",
                )
                _save_and_upload(h2h, f"{mkey}/HE164-low", upload=False)
            if run_gsm8k and "gsm8k_60_reasoning_low" not in res:
                res["gsm8k_60_reasoning_low"] = eval_gsm8k(
                    base_url,
                    ds_g,
                    max_tokens=1536,
                    workers=n_par,
                    label=f"{mkey}/GSM8K60",
                )
            _save_and_upload(h2h, mkey, upload=not args.no_upload)
        finally:
            _stop_local_server(proc, fh)

    log("Local RTX 3060 coding eval batch complete!")


if __name__ == "__main__":
    main()
