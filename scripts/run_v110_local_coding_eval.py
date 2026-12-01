r"""Local RTX 3060 12 GB Apples-to-Apples Full Coding Suite (`0.00` Colab units).

Runs the EXACT same harness as `scripts/colab_wave2_gguf_l4.py` (native `/completion`
with Inkling 2 Mini's `Thinking effort level: 0` / `0.2` template tokens, `temperature=0`,
`llama-server b12818`) for all 12 GB-native models:
- `la_reap_64e_coder_IQ4_XS` (7.74 GB)
- `la_reap_64e_coder_LA_Q4_Mix` (8.86 GB)
- `unpruned_128e_UD_IQ2_XXS` (8.49 GB)
- `la_reap_64e_general_IQ4_XS` (7.74 GB, Wave 1 General control)

Checkpoints `results/v110/coder_head_to_head.json` AND uploads to
`saimcodes/Inkling-2-Mini-LA-REAP-64E-Coder-GGUF/coder_head_to_head.json` after EVERY model
so Colab `--skip-quant` only needs to evaluate the 17.63 GB `UD-Q4_K_XL` reference!
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any

from datasets import load_dataset
from huggingface_hub import HfApi
from scripts.colab_wave2_gguf_l4 import (
    LLAMA_TAG,
    eval_gsm8k,
    eval_humaneval,
    eval_mbpp,
    eval_tool_calling_100,
)
from scripts.run_m6b_rtx3060 import LLAMA_DIR, MODEL_DIR, REPO_ROOT, _download_parallel_httpx

CODER_GGUF_REPO = "saimcodes/Inkling-2-Mini-LA-REAP-64E-Coder-GGUF"
CODER_MODEL_DIR = REPO_ROOT / ".cache" / "models" / "Inkling-2-Mini-LA-REAP-64E-Coder-GGUF"
UNSLOTH_MODEL_DIR = REPO_ROOT / ".cache" / "models" / "unsloth-Inkling-2-Mini-GGUF"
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
            "la_reap_64e_coder_IQ4_XS",
            "la_reap_64e_coder_LA_Q4_Mix",
            "unpruned_128e_UD_IQ2_XXS",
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

    ds_he = load_dataset("openai/openai_humaneval", split="test")
    ds_mb = load_dataset("google-research-datasets/mbpp", "sanitized", split="test")
    ds_g = load_dataset("openai/gsm8k", "main", split="test")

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
        if mkey in h2h["models"]:
            log(f"Skipping {mkey} (already recorded in {H2H_PATH})")
            continue
        fname, run_gsm8k, run_tool100 = model_specs[mkey]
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
            res: dict[str, Any] = {
                "model_name": mkey,
                "file": mpath.name,
                "size_gb": round(mpath.stat().st_size / 1e9, 3),
                "hardware": "NVIDIA GeForce RTX 3060 12 GB",
            }
            res["humaneval_164_direct_effort0"] = eval_humaneval(
                base_url,
                ds_he,
                n_items=164,
                max_tokens=1024,
                reasoning_effort=None,
                workers=n_par,
                label=f"{mkey}/HE164-eff0",
            )
            res["mbpp_100_direct_effort0"] = eval_mbpp(
                base_url,
                ds_mb,
                n_items=100,
                max_tokens=1024,
                workers=n_par,
                label=f"{mkey}/MBPP100-eff0",
            )
            if run_tool100:
                res["tool_calling_100"] = eval_tool_calling_100(
                    base_url, workers=n_par, label=f"{mkey}/Tool100"
                )
            res["humaneval_164_reasoning_low"] = eval_humaneval(
                base_url,
                ds_he,
                n_items=164,
                max_tokens=2048,
                reasoning_effort="low",
                workers=n_par,
                label=f"{mkey}/HE164-low",
            )
            if run_gsm8k:
                res["gsm8k_60_reasoning_low"] = eval_gsm8k(
                    base_url,
                    ds_g,
                    n_items=60,
                    max_tokens=1536,
                    workers=n_par,
                    label=f"{mkey}/GSM8K60",
                )
            h2h["models"][mkey] = res
            _save_and_upload(h2h, mkey, upload=not args.no_upload)
        finally:
            _stop_local_server(proc, fh)

    log("Local RTX 3060 coding eval batch complete!")


if __name__ == "__main__":
    main()
