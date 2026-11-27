"""Lossless direct-tensor surgical slicer for NVFP4/MXFP8/BF16/FP32 Inkling 2 Mini checkpoints.

Slices expert-indexed tensors directly along axis 0 in their native storage dtypes
(zero dequantize/requantize noise!) while copying scalar tensors (like
`*_outer_scale_denominator`), dense layers, vision backbone, and `mtp.safetensors`
verbatim.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from inkling_prune.arch.inkling2 import (
    TensorAction,
    inspect_checkpoint,
    load_inkling2_spec,
)
from inkling_prune.pruning.manifest import build_pruning_manifest, write_sha256sums
from inkling_prune.pruning.validator import ValidationReport, validate_pruned_checkpoint
from inkling_prune.saliency.metrics import ExpertSelectionPlan

VERBATIM_SIDECAR_FILES: tuple[str, ...] = (
    "hf_quant_config.json",
    "mtp.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "tiktoken/tokenizer.model",
    "special_tokens_map.json",
    "chat_template.jinja",
    "processor_config.json",
    "generation_config.json",
    "LICENSE",
    "NOTICE",
)


@dataclass
class SliceResult:
    """Summary of a completed surgical checkpoint slice."""

    output_dir: Path
    manifest_path: Path
    validation: ValidationReport
    sliced_tensor_count: int
    total_tensor_count: int
    total_bytes: int


def _slice_axis0_lossless(tensor: torch.Tensor, keep_indices: list[int]) -> torch.Tensor:
    """Slice axis 0 losslessly for ANY dtype, including `float8_e4m3fn` and `uint8`."""
    idx = torch.tensor(keep_indices, dtype=torch.long, device=tensor.device)
    # PyTorch CPU index_select may not support float8 on some builds; byte-view is 100% lossless
    if tensor.element_size() == 1 and tensor.dtype != torch.uint8:
        raw = tensor.view(torch.uint8)
        sliced_raw = raw.index_select(0, idx).contiguous()
        return sliced_raw.view(tensor.dtype)
    return tensor.index_select(0, idx).contiguous()


def slice_checkpoint(
    source_dir: Path | str,
    output_dir: Path | str,
    plan: ExpertSelectionPlan,
    *,
    upstream_repo: str = "thinkingmachines/Inkling-2-Mini",
    upstream_sha: str = "c9d028302cd0f035fdf8e7e91f089a4ce94d2195",
    calibration_metadata: dict[str, Any] | None = None,
    write_checksums: bool = True,
    validate_values_finite: bool = True,
) -> SliceResult:
    """Surgically slice an Inkling 2 Mini checkpoint according to `plan`."""
    src = Path(source_dir)
    dst = Path(output_dir)
    dst.mkdir(parents=True, exist_ok=True)

    inspection = inspect_checkpoint(src)
    if not inspection.is_valid:
        raise ValueError(
            f"Source checkpoint inspection failed with {len(inspection.errors)} errors: "
            f"{inspection.errors[:3]}"
        )

    spec = load_inkling2_spec(src)
    keep_map = plan.keep_map()
    if len(keep_map) != spec.num_hidden_layers:
        raise ValueError(
            f"Plan has {len(keep_map)} layers, checkpoint has {spec.num_hidden_layers} layers"
        )

    # Validate uniform target_experts and ascending sorted indices
    target_experts = plan.config.target_experts
    for layer_idx in range(spec.num_hidden_layers):
        indices = keep_map[layer_idx]
        if len(indices) != target_experts:
            raise ValueError(
                f"Layer {layer_idx} keep_indices length {len(indices)} != target_experts {target_experts}"
            )
        if indices != sorted(set(indices)):
            raise ValueError(
                f"Layer {layer_idx} keep_indices must be strictly ascending unique ints"
            )
        if indices[0] < 0 or indices[-1] >= spec.n_routed_experts:
            raise ValueError(
                f"Layer {layer_idx} keep_indices out of bounds [0, {spec.n_routed_experts})"
            )

    # Build lookup of which tensors to slice and which layer each belongs to
    slice_lookup: dict[str, int] = {
        item.name: item.layer_idx
        for item in inspection.sliced_tensors
        if item.action == TensorAction.SLICE_AXIS0 and item.layer_idx is not None
    }

    # Discover source shards preserving exact shard topology
    index_path = src / "model.safetensors.index.json"
    if index_path.exists():
        src_index = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map_src: dict[str, str] = src_index.get("weight_map", {})
        shard_names = sorted(set(weight_map_src.values()))
    else:
        shard_names = sorted(
            p.name for p in src.glob("*.safetensors") if p.name != "mtp.safetensors"
        )

    new_weight_map: dict[str, str] = {}
    source_dtypes: dict[str, str] = {}
    total_bytes = 0
    total_tensors = 0
    sliced_count = 0

    for shard_name in shard_names:
        src_shard = src / shard_name
        dst_shard = dst / shard_name
        out_tensors: dict[str, torch.Tensor] = {}

        with safe_open(str(src_shard), framework="pt", device="cpu") as f:
            metadata = f.metadata() or {"format": "pt"}
            for key in f.keys():  # noqa: SIM118
                source_dtypes[key] = str(f.get_slice(key).get_dtype())
                tensor = f.get_tensor(key)
                if key in slice_lookup:
                    l_idx = slice_lookup[key]
                    tensor = _slice_axis0_lossless(tensor, keep_map[l_idx])
                    sliced_count += 1
                else:
                    tensor = tensor.contiguous()
                out_tensors[key] = tensor
                new_weight_map[key] = shard_name
                total_bytes += tensor.numel() * tensor.element_size()
                total_tensors += 1

        save_file(out_tensors, str(dst_shard), metadata=metadata)
        del out_tensors

    # Write updated config.json
    cfg_raw = json.loads((src / "config.json").read_text(encoding="utf-8"))
    if "text_config" in cfg_raw:
        cfg_raw["text_config"]["n_routed_experts"] = target_experts
    else:
        cfg_raw["n_routed_experts"] = target_experts
    (dst / "config.json").write_text(json.dumps(cfg_raw, indent=2) + "\n", encoding="utf-8")

    # Regenerate model.safetensors.index.json
    new_index = {
        "metadata": {"total_size": total_bytes},
        "weight_map": dict(sorted(new_weight_map.items())),
    }
    (dst / "model.safetensors.index.json").write_text(
        json.dumps(new_index, indent=2) + "\n", encoding="utf-8"
    )

    # Copy verbatim sidecar files
    for rel_file in VERBATIM_SIDECAR_FILES:
        src_f = src / rel_file
        if src_f.exists():
            dst_f = dst / rel_file
            dst_f.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_f, dst_f)

    # Validate pruned checkpoint immediately
    validation = validate_pruned_checkpoint(
        dst,
        expected_experts=target_experts,
        check_values_finite=validate_values_finite,
        source_dtypes=source_dtypes,
    )
    if not validation.passed:
        raise RuntimeError(
            f"Post-slice validation FAILED: errors={validation.errors}, "
            f"nan_or_inf={validation.nan_or_inf_tensors}"
        )

    # Write manifest first (without self-hash), then SHA256SUMS covering everything
    manifest_path = dst / "pruning_manifest.json"
    checksums = write_sha256sums(dst) if write_checksums else {}
    manifest = build_pruning_manifest(
        source_spec=spec,
        plan=plan,
        upstream_repo=upstream_repo,
        upstream_sha=upstream_sha,
        calibration_metadata=calibration_metadata,
        sliced_tensor_count=sliced_count,
        file_checksums=checksums,
    )
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    if write_checksums:
        write_sha256sums(dst)

    return SliceResult(
        output_dir=dst,
        manifest_path=manifest_path,
        validation=validation,
        sliced_tensor_count=sliced_count,
        total_tensor_count=total_tensors,
        total_bytes=total_bytes,
    )
