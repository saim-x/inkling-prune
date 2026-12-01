r"""Step 3 (`v1.1.0`) — Local RTX 3060 12 GB + 16 GB RAM Verification for `LA-REAP-64E-Coder-IQ4_XS`.

Downloads ONLY `Inkling-2-Mini-LA-REAP-64E-Coder-IQ4_XS.gguf` (~7.74 GB) onto `D:`, verifies SHA-256
against `SHA256SUMS`, reuses local verified `mmproj-F16.gguf` and `dspark-Inkling-2-Mini-Q8_0.gguf`,
and measures ground-truth Windows 11 12 GB telemetry:
1. `llama-bench` at 4K, 16K, 32K, 64K (Peak VRAM & Peak Host RSS)
2. `llama-server + mmproj-F16 + DSpark (no_draft, draft_max=2, draft_max=3)` across
   Prose / New Code / Code Edit / JSON Agent (verifying Peak VRAM <= 11,800 MiB & RSS < 1.6 GB)
3. Playwright `1280x800` Set-of-Marks (`som`) & Raw Pixels (`coords`) UI/terminal grounding
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download
from scripts.run_m6b_rtx3060 import MODEL_DIR, REPO_ROOT, _download_parallel_httpx, log
from scripts.run_v101_local_rtx3060 import run_bench_depths, run_server_eval

CODER_GGUF_REPO = "saimcodes/Inkling-2-Mini-LA-REAP-64E-Coder-GGUF"
CODER_IQ4_FILE = "Inkling-2-Mini-LA-REAP-64E-Coder-IQ4_XS.gguf"
CODER_MODEL_DIR = REPO_ROOT / ".cache" / "models" / "Inkling-2-Mini-LA-REAP-64E-Coder-GGUF"
V110_RESULTS = REPO_ROOT / "results" / "v110"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(8 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def ensure_coder_iq4_gguf() -> Path:
    """Download `Inkling-2-Mini-LA-REAP-64E-Coder-IQ4_XS.gguf` onto D: and verify SHA-256."""
    CODER_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    tok_path = Path.home() / ".cache" / "huggingface" / "token"
    token = os.environ.get("HF_TOKEN") or (
        tok_path.read_text(encoding="utf-8").strip() if tok_path.exists() else None
    )
    os.environ["HF_HOME"] = str(REPO_ROOT / ".cache" / "hf")
    os.environ["HF_HUB_DISABLE_XET"] = "1"

    sums_path = Path(
        hf_hub_download(
            repo_id=CODER_GGUF_REPO,
            filename="SHA256SUMS",
            local_dir=str(CODER_MODEL_DIR),
            token=token,
        )
    )
    expected_sha: str | None = None
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) >= 2 and parts[-1].lstrip("*") == CODER_IQ4_FILE:
            expected_sha = parts[0].lower()
            break

    gguf_path = CODER_MODEL_DIR / CODER_IQ4_FILE
    if not gguf_path.exists():
        url = f"https://huggingface.co/{CODER_GGUF_REPO}/resolve/main/{CODER_IQ4_FILE}"
        log(f"Downloading {CODER_IQ4_FILE} (8-stream parallel HTTP Range) -> {gguf_path} ...")
        _download_parallel_httpx(
            url,
            gguf_path,
            token,
            expected_sha256=expected_sha,
            workers=8,
        )
    else:
        actual_sha = _sha256_file(gguf_path)
        if expected_sha is not None:
            assert actual_sha == expected_sha, (
                f"SHA-256 mismatch for {CODER_IQ4_FILE}: {actual_sha} != {expected_sha}"
            )
            log(
                f"Verified existing SHA-256 for {CODER_IQ4_FILE}: {actual_sha[:16]}... "
                f"({gguf_path.stat().st_size / 1e9:.2f} GB)"
            )
    return gguf_path


def main() -> None:
    V110_RESULTS.mkdir(parents=True, exist_ok=True)
    gguf_path = ensure_coder_iq4_gguf()
    mmproj = MODEL_DIR / "mmproj-F16.gguf"
    dspark = MODEL_DIR / "dspark-Inkling-2-Mini-Q8_0.gguf"
    assert mmproj.exists(), f"Local mmproj companion missing: {mmproj}"
    assert dspark.exists(), f"Local dspark companion missing: {dspark}"

    bench = run_bench_depths(
        gguf_path,
        ((0, "4K"), (16384, "16K"), (32768, "32K"), (65536, "64K")),
    )
    srv = run_server_eval(
        gguf_path,
        mmproj,
        dspark,
        tag="la_reap_64e_coder_iq4_xs",
        draft_max_list=(None, 2, 3),
        run_playwright_on=2,
    )

    # Copy Playwright JSONs written by run_server_eval into results/v110/
    v101_dir = REPO_ROOT / "results" / "v101"
    for mode in ("som", "coords"):
        src_p = v101_dir / f"playwright_la_reap_64e_coder_iq4_xs_{mode}.json"
        dst_p = V110_RESULTS / src_p.name
        if src_p.exists():
            dst_p.write_text(src_p.read_text(encoding="utf-8"), encoding="utf-8")
            src_p.unlink()

    out: dict[str, Any] = {
        "model_file": gguf_path.name,
        "size_gb": round(gguf_path.stat().st_size / 1e9, 3),
        "bench_12gb": bench,
        "server_eval": srv,
    }
    out_path = V110_RESULTS / "rtx3060_64e_coder_iq4_xs.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    log(f"Saved Step 3 RTX 3060 12 GB telemetry -> {out_path}")


if __name__ == "__main__":
    main()
