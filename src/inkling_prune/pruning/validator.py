"""Post-slice structural, dtype, NaN/Inf, and quant-config integrity validator."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open

from inkling_prune.arch.inkling2 import (
    EXPERT_LAYER_PATTERN,
    SLICED_EXPERT_SUFFIXES,
    VERBATIM_EXPERT_SUFFIXES,
    load_inkling2_spec,
)


@dataclass
class ValidationReport:
    """Result of validating a pruned Inkling 2 Mini checkpoint on disk."""

    checkpoint_dir: str
    expected_experts: int
    total_tensors_checked: int = 0
    sliced_tensors_verified: int = 0
    verbatim_mlp_tensors_verified: int = 0
    nan_or_inf_tensors: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return len(self.errors) == 0 and len(self.nan_or_inf_tensors) == 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "checkpoint_dir": self.checkpoint_dir,
            "expected_experts": self.expected_experts,
            "total_tensors_checked": self.total_tensors_checked,
            "sliced_tensors_verified": self.sliced_tensors_verified,
            "verbatim_mlp_tensors_verified": self.verbatim_mlp_tensors_verified,
            "nan_or_inf_tensors": list(self.nan_or_inf_tensors),
            "errors": list(self.errors),
            "warnings": list(self.warnings),
        }


def _check_finite(tensor: torch.Tensor) -> bool:
    """Check finiteness safely across float32/bf16/fp16/fp8/uint8 tensors."""
    if tensor.dtype in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64, torch.bool):
        return True
    # Upcast fp8/bf16/fp16 to float32 for universal CPU finiteness check
    t_f32 = tensor.float()
    return bool(torch.isfinite(t_f32).all().item())


def validate_pruned_checkpoint(
    checkpoint_dir: Path | str,
    expected_experts: int,
    *,
    check_values_finite: bool = True,
    source_dtypes: dict[str, str] | None = None,
) -> ValidationReport:
    """Verify every structural invariant of a pruned Inkling 2 Mini checkpoint."""
    root = Path(checkpoint_dir)
    report = ValidationReport(checkpoint_dir=str(root), expected_experts=expected_experts)

    config_path = root / "config.json"
    if not config_path.exists():
        report.errors.append(f"Missing config.json in {root}")
        return report

    spec = load_inkling2_spec(config_path)
    if spec.n_routed_experts != expected_experts:
        report.errors.append(
            f"config.json n_routed_experts={spec.n_routed_experts}, expected {expected_experts}"
        )

    index_path = root / "model.safetensors.index.json"
    shard_files: list[Path]
    indexed_keys: set[str] | None = None

    if index_path.exists():
        index_data = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map: dict[str, str] = index_data.get("weight_map", {})
        indexed_keys = set(weight_map.keys())
        shard_names = sorted(set(weight_map.values()))
        shard_files = [root / name for name in shard_names]
        for sf in shard_files:
            if not sf.exists():
                report.errors.append(f"Missing shard listed in index.json: {sf.name}")
        if report.errors:
            return report
    else:
        shard_files = sorted(
            p for p in root.glob("*.safetensors") if p.name != "mtp.safetensors"
        )
        if not shard_files:
            report.errors.append(f"No model safetensors shards found in {root}")
            return report

    seen_keys: set[str] = set()
    layer_suffixes: dict[int, set[str]] = {i: set() for i in range(spec.num_hidden_layers)}

    for shard_path in shard_files:
        with safe_open(str(shard_path), framework="pt", device="cpu") as f:
            for key in f.keys():  # noqa: SIM118
                seen_keys.add(key)
                report.total_tensors_checked += 1
                slc = f.get_slice(key)
                shape = tuple(int(d) for d in slc.get_shape())
                dtype_str = str(slc.get_dtype())

                if (
                    source_dtypes is not None
                    and key in source_dtypes
                    and source_dtypes[key] != dtype_str
                ):
                    report.errors.append(
                        f"Dtype drift on {key}: source={source_dtypes[key]}, pruned={dtype_str}"
                    )

                m = EXPERT_LAYER_PATTERN.match(key)
                if m is not None:
                    layer_idx = int(m.group(1))
                    suffix = m.group(2)
                    if layer_idx in layer_suffixes:
                        layer_suffixes[layer_idx].add(suffix)

                    if suffix in SLICED_EXPERT_SUFFIXES:
                        if len(shape) == 0 or shape[0] != expected_experts:
                            report.errors.append(
                                f"Sliced tensor {key} has shape {shape}, expected axis-0={expected_experts}"
                            )
                        else:
                            report.sliced_tensors_verified += 1
                    elif suffix in VERBATIM_EXPERT_SUFFIXES:
                        if shape != (1,):
                            report.errors.append(
                                f"Scalar outer_scale_denominator {key} altered to shape {shape}, expected (1,)"
                            )
                        else:
                            report.verbatim_mlp_tensors_verified += 1

                if check_values_finite:
                    tensor = f.get_tensor(key)
                    if not _check_finite(tensor):
                        report.nan_or_inf_tensors.append(key)

    # Verify index.json matches exact shard keys
    if indexed_keys is not None:
        missing_in_shards = sorted(indexed_keys - seen_keys)
        extra_in_shards = sorted(seen_keys - indexed_keys)
        if missing_in_shards:
            report.errors.append(
                f"model.safetensors.index.json references {len(missing_in_shards)} missing keys "
                f"(first: {missing_in_shards[0]})"
            )
        if extra_in_shards:
            report.errors.append(
                f"{len(extra_in_shards)} tensors present in shards but missing from index.json "
                f"(first: {extra_in_shards[0]})"
            )

    # Verify every layer retained gate.weight + gate.bias + w13 + w2
    for layer_idx in range(spec.num_hidden_layers):
        s = layer_suffixes[layer_idx]
        for req in ("experts.w13_weight", "experts.w2_weight", "gate.weight"):
            if req not in s:
                report.errors.append(f"Layer {layer_idx} missing required tensor suffix: {req}")
        if spec.use_gate_bias and "gate.bias" not in s:
            report.errors.append(
                f"Layer {layer_idx} missing mlp.gate.bias while use_gate_bias=True"
            )

    # Verify hf_quant_config.json tensor names remain 100% consistent
    qcfg_path = root / "hf_quant_config.json"
    if qcfg_path.exists():
        qcfg = json.loads(qcfg_path.read_text(encoding="utf-8"))
        for grp in qcfg.get("model", {}).get("parameter_groups", []):
            for t_name in grp.get("tensors", []):
                if t_name not in seen_keys:
                    report.errors.append(
                        f"hf_quant_config.json references missing tensor: {t_name}"
                    )

    return report
