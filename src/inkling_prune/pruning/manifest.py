"""Deterministic `pruning_manifest.json` and `SHA256SUMS` provenance utilities."""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from inkling_prune import __version__
from inkling_prune.arch.inkling2 import Inkling2Spec
from inkling_prune.saliency.metrics import ExpertSelectionPlan


def compute_file_sha256(path: Path | str, chunk_size: int = 8 * 1024 * 1024) -> str:
    """Stream-compute hex SHA-256 checksum for a file without loading it into RAM."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def write_sha256sums(
    directory: Path | str,
    exclude: frozenset[str] = frozenset({"SHA256SUMS"}),
) -> dict[str, str]:
    """Generate `SHA256SUMS` for all files inside `directory` in deterministic sorted order."""
    root = Path(directory)
    checksums: dict[str, str] = {}
    files = sorted(
        p
        for p in root.rglob("*")
        if p.is_file() and p.name not in exclude and ".git" not in p.parts
    )
    lines: list[str] = []
    for file_path in files:
        rel = file_path.relative_to(root).as_posix()
        digest = compute_file_sha256(file_path)
        checksums[rel] = digest
        lines.append(f"{digest}  {rel}")

    (root / "SHA256SUMS").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return checksums


def verify_sha256sums(directory: Path | str) -> tuple[bool, list[str]]:
    """Verify every entry in `directory/SHA256SUMS`."""
    root = Path(directory)
    sums_path = root / "SHA256SUMS"
    if not sums_path.exists():
        return False, [f"Missing SHA256SUMS file at {sums_path}"]

    errors: list[str] = []
    for line_no, raw_line in enumerate(sums_path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            errors.append(f"Malformed SHA256SUMS line {line_no}: {line}")
            continue
        expected, rel_path = parts[0].strip(), parts[1].strip()
        target = root / rel_path
        if not target.exists():
            errors.append(f"Missing file listed in SHA256SUMS: {rel_path}")
            continue
        actual = compute_file_sha256(target)
        if actual != expected:
            errors.append(f"Checksum mismatch for {rel_path}: expected {expected}, got {actual}")

    return len(errors) == 0, errors


def build_pruning_manifest(
    *,
    source_spec: Inkling2Spec,
    plan: ExpertSelectionPlan,
    upstream_repo: str = "thinkingmachines/Inkling-2-Mini",
    upstream_sha: str = "c9d028302cd0f035fdf8e7e91f089a4ce94d2195",
    calibration_metadata: dict[str, Any] | None = None,
    sliced_tensor_count: int = 0,
    file_checksums: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Construct a complete, deterministic `pruning_manifest.json` dictionary."""
    per_layer: dict[str, dict[str, Any]] = {}
    for layer_idx, sel in sorted(plan.layers.items()):
        per_layer[str(layer_idx)] = {
            "role": str(source_spec.layer_role(layer_idx)),
            "n_original_experts": sel.n_original_experts,
            "target_experts": sel.target_experts,
            "keep_indices": sel.keep_indices,
            "pruned_indices": sel.pruned_indices,
            "vision_protected_indices": sel.vision_protected_indices,
            "score_min": min(sel.scores) if sel.scores else 0.0,
            "score_max": max(sel.scores) if sel.scores else 0.0,
            "score_mean": (sum(sel.scores) / len(sel.scores)) if sel.scores else 0.0,
        }

    return {
        "schema_version": "1.0.0",
        "toolkit": "inkling-prune",
        "toolkit_version": __version__,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "upstream": {
            "repo": upstream_repo,
            "commit_sha": upstream_sha,
            "original_experts": source_spec.n_routed_experts,
            "num_hidden_layers": source_spec.num_hidden_layers,
            "core_start": source_spec.core_start,
            "core_end": source_spec.core_end,
            "num_passes": source_spec.num_passes,
        },
        "pruning": {
            "method": plan.config.method,
            "saliency_variant": plan.config.saliency_variant,
            "target_experts": plan.config.target_experts,
            "expert_sparsity": 1.0 - (plan.config.target_experts / source_spec.n_routed_experts),
            "alpha": plan.config.alpha,
            "pass_weights": list(plan.config.pass_weights),
            "min_token_floor": plan.config.min_token_floor,
            "vision_floor_ratio": plan.config.vision_floor_ratio,
            "vision_floor_layers": list(plan.config.vision_floor_layers),
            "sliced_tensor_count": sliced_tensor_count,
        },
        "calibration": calibration_metadata or {},
        "layers": per_layer,
        "checksums": file_checksums or {},
    }
