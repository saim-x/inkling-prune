r"""Resumable downloader for v1.0.1 local RTX 3060 benchmarks (IQ4_XS + Unsloth UD-IQ2_XXS) strictly on D:\."""

from __future__ import annotations

import os
from pathlib import Path

from huggingface_hub import HfApi
from scripts.run_m6b_rtx3060 import (
    HF_GGUF_REPO,
    MODEL_DIR,
    REPO_ROOT,
    _download_parallel_httpx,
    _load_expected_sha256,
    log,
)

UNSLOTH_REPO = "unsloth/Inkling-2-Mini-GGUF"
UNSLOTH_DIR = REPO_ROOT / ".cache" / "models" / "unsloth-Inkling-2-Mini-GGUF"


def main() -> None:
    os.environ["HF_HUB_CACHE"] = str(REPO_ROOT / ".cache" / "huggingface" / "hub")
    os.environ["HF_DATASETS_CACHE"] = str(REPO_ROOT / ".cache" / "huggingface" / "datasets")
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    UNSLOTH_DIR.mkdir(parents=True, exist_ok=True)

    token = os.environ.get("HF_TOKEN")
    if not token:
        tok_path = Path.home() / ".cache" / "huggingface" / "token"
        if tok_path.exists():
            token = tok_path.read_text(encoding="utf-8").strip()

    # 1. LA-REAP-64E IQ4_XS (7.74 GB)
    expected_hashes = _load_expected_sha256()
    iq4_name = "Inkling-2-Mini-LA-REAP-64E-IQ4_XS.gguf"
    iq4_target = MODEL_DIR / iq4_name
    if iq4_target.exists() and iq4_target.stat().st_size > 7_000_000_000:
        log(f"Using cached {iq4_name} ({iq4_target.stat().st_size / 1e9:.2f} GB)")
    else:
        url = f"https://huggingface.co/{HF_GGUF_REPO}/resolve/main/{iq4_name}"
        log(f"Downloading {iq4_name} -> {iq4_target} ...")
        _download_parallel_httpx(
            url,
            iq4_target,
            token,
            expected_sha256=expected_hashes.get(iq4_name),
            workers=8,
        )
        log(f"Downloaded & verified {iq4_name} ({iq4_target.stat().st_size / 1e9:.2f} GB)")

    # 2. Unsloth unpruned 128E UD-IQ2_XXS (8.49 GB)
    iq2_name = "Inkling-2-Mini-UD-IQ2_XXS.gguf"
    iq2_target = UNSLOTH_DIR / iq2_name
    if iq2_target.exists() and iq2_target.stat().st_size > 8_000_000_000:
        log(f"Using cached {iq2_name} ({iq2_target.stat().st_size / 1e9:.2f} GB)")
    else:
        info = HfApi().model_info(UNSLOTH_REPO, files_metadata=True)
        expected_iq2_sha: str | None = None
        for s in info.siblings or []:
            if s.rfilename == iq2_name and s.lfs:
                expected_iq2_sha = s.lfs.sha256.lower()
                break
        url = f"https://huggingface.co/{UNSLOTH_REPO}/resolve/main/{iq2_name}"
        log(
            f"Downloading {iq2_name} (expected sha={str(expected_iq2_sha)[:12]}...) -> {iq2_target} ..."
        )
        _download_parallel_httpx(
            url,
            iq2_target,
            token,
            expected_sha256=expected_iq2_sha,
            workers=8,
        )
        log(f"Downloaded & verified {iq2_name} ({iq2_target.stat().st_size / 1e9:.2f} GB)")


if __name__ == "__main__":
    main()
