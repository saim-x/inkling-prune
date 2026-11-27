"""Atomic Hugging Face Hub uploader with private staging and token-safe auth."""

from __future__ import annotations

import os
from pathlib import Path

from huggingface_hub import HfApi


def _get_api(token: str | None = None) -> HfApi:
    resolved = token or os.environ.get("HF_TOKEN") or None
    return HfApi(token=resolved)


def upload_directory_to_hf(
    local_dir: Path | str,
    repo_id: str,
    *,
    private: bool = True,
    commit_message: str = "Upload LA-REAP Inkling 2 Mini release artifacts",
    allow_patterns: list[str] | None = None,
    ignore_patterns: list[str] | None = None,
    token: str | None = None,
) -> str:
    """Create (if needed) and upload `local_dir` atomically to a Hugging Face model repo."""
    src = Path(local_dir)
    if not src.is_dir():
        raise FileNotFoundError(f"Upload directory does not exist: {src}")

    api = _get_api(token)
    api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
    result = api.upload_folder(
        folder_path=str(src),
        repo_id=repo_id,
        repo_type="model",
        commit_message=commit_message,
        allow_patterns=allow_patterns,
        ignore_patterns=ignore_patterns or [".git/*", "*.tmp", "__pycache__/*"],
    )
    return str(result)


def set_repo_visibility(
    repo_id: str,
    *,
    private: bool,
    token: str | None = None,
) -> None:
    """Flip a Hugging Face model repository between private staging and public release."""
    api = _get_api(token)
    api.update_repo_visibility(repo_id=repo_id, private=private, repo_type="model")
