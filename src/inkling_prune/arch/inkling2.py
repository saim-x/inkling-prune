"""Exact Inkling 2 Mini architecture registry, tensor classifier, and checkpoint inspector.

Verified against `thinkingmachines/Inkling-2-Mini` (sha `c9d028302cd0f035fdf8e7e91f089a4ce94d2195`).
"""

from __future__ import annotations

import json
import re
import struct
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

from safetensors import safe_open

EXPERT_LAYER_PATTERN = re.compile(r"^model\.llm\.layers\.(\d+)\.mlp\.(.+)$")

# Exact expert/router tensor suffixes observed in upstream thinkingmachines/Inkling-2-Mini
SLICED_EXPERT_SUFFIXES: frozenset[str] = frozenset(
    {
        "experts.w13_weight",
        "experts.w13_weight_scale",
        "experts.w13_weight_amax",
        "experts.w2_weight",
        "experts.w2_weight_scale",
        "experts.w2_weight_amax",
        "gate.weight",
        "gate.bias",
    }
)

VERBATIM_EXPERT_SUFFIXES: frozenset[str] = frozenset(
    {
        "experts.w13_weight_outer_scale_denominator",
        "experts.w2_weight_outer_scale_denominator",
    }
)


class LayerRole(StrEnum):
    """Logical role of a physical transformer layer in Inkling 2 Mini."""

    PRELUDE = "prelude"
    LOOP_CORE = "loop_core"
    CODA = "coda"


class QuantPrecision(StrEnum):
    """Native checkpoint precision group for a layer's MoE experts."""

    NVFP4 = "nvfp4"
    MXFP8 = "mxfp8"
    BF16 = "bfloat16"
    UNKNOWN = "unknown"


class TensorAction(StrEnum):
    """Planned surgical slicing action for a single checkpoint tensor."""

    SLICE_AXIS0 = "slice_axis0"
    COPY_VERBATIM = "copy_verbatim"


@dataclass(frozen=True)
class Inkling2Spec:
    """Verified structural specification parsed from `config.json`."""

    model_type: str = "inkling2_loop"
    text_model_type: str = "inkling2_loop_text"
    hidden_size: int = 2304
    intermediate_size: int = 1152
    num_hidden_layers: int = 24
    n_routed_experts: int = 128
    num_experts_per_tok: int = 8
    n_shared_experts: int = 0
    vocab_size: int = 201024
    route_scale: float = 8.0
    use_gate_bias: bool = True
    mlp_gate_softcap: float = 4.0
    mlp_up_softcap: float = 25.0
    core_start: int = 6
    core_end: int = 18
    num_passes: int = 3
    gate_rank: int = 64
    is_varloop: bool = False
    has_mtp: bool = True
    has_vision: bool = True

    @property
    def logical_layer_count(self) -> int:
        """Total logical layer applications per token across prelude, looped core, and coda."""
        core_len = max(0, self.core_end - self.core_start)
        return (self.num_hidden_layers - core_len) + core_len * self.num_passes

    def num_passes_for_layer(self, layer_idx: int) -> int:
        """Return how many times physical `layer_idx` executes per forward pass."""
        if self.core_start <= layer_idx < self.core_end:
            return self.num_passes
        return 1

    def layer_role(self, layer_idx: int) -> LayerRole:
        """Classify a physical layer as prelude, loop_core, or coda."""
        return classify_layer_role(layer_idx, self.core_start, self.core_end)


@dataclass(frozen=True)
class TensorPlanItem:
    """Metadata and planned slicing action for a single tensor."""

    name: str
    dtype: str
    shape: tuple[int, ...]
    action: TensorAction
    layer_idx: int | None = None
    suffix: str | None = None
    shard: str | None = None


@dataclass
class CheckpointInspection:
    """Complete inspection report of an Inkling 2 Mini checkpoint."""

    spec: Inkling2Spec
    total_tensors: int
    sliced_tensors: list[TensorPlanItem] = field(default_factory=list)
    verbatim_mlp_tensors: list[TensorPlanItem] = field(default_factory=list)
    other_verbatim_tensors: int = 0
    layer_precisions: dict[int, QuantPrecision] = field(default_factory=dict)
    quant_config_present: bool = False
    quant_config_consistent: bool = True
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    @property
    def is_valid(self) -> bool:
        """Return True when zero structural errors were detected."""
        return len(self.errors) == 0

    def to_dict(self) -> dict[str, Any]:
        """Serialize inspection summary to a JSON-friendly dictionary."""
        return {
            "is_valid": self.is_valid,
            "model_type": self.spec.model_type,
            "hidden_size": self.spec.hidden_size,
            "intermediate_size": self.spec.intermediate_size,
            "num_hidden_layers": self.spec.num_hidden_layers,
            "logical_layer_count": self.spec.logical_layer_count,
            "n_routed_experts": self.spec.n_routed_experts,
            "num_experts_per_tok": self.spec.num_experts_per_tok,
            "route_scale": self.spec.route_scale,
            "use_gate_bias": self.spec.use_gate_bias,
            "loop_config": {
                "core_start": self.spec.core_start,
                "core_end": self.spec.core_end,
                "num_passes": self.spec.num_passes,
                "gate_rank": self.spec.gate_rank,
            },
            "total_tensors": self.total_tensors,
            "sliced_tensor_count": len(self.sliced_tensors),
            "verbatim_mlp_tensor_count": len(self.verbatim_mlp_tensors),
            "other_verbatim_tensors": self.other_verbatim_tensors,
            "layer_precisions": {str(k): str(v) for k, v in sorted(self.layer_precisions.items())},
            "quant_config_present": self.quant_config_present,
            "quant_config_consistent": self.quant_config_consistent,
            "warnings": list(self.warnings),
            "errors": list(self.errors),
        }


class LoopPassTracker:
    """Deterministic per-layer pass index tracker for looped transformer cores.

    Each call to `next_pass(layer_idx)` returns `p in {0, ..., num_passes - 1}`
    for loop core layers and `0` for prelude/coda layers.
    """

    def __init__(self, spec: Inkling2Spec) -> None:
        self._spec = spec
        self._counts: dict[int, int] = {}

    def reset(self) -> None:
        """Reset all layer call counters (call at the start of every sequence/batch)."""
        self._counts.clear()

    def next_pass(self, layer_idx: int) -> int:
        """Advance and return the 0-based loop pass index for `layer_idx`."""
        n_passes = self._spec.num_passes_for_layer(layer_idx)
        count = self._counts.get(layer_idx, 0)
        pass_idx = count % n_passes
        self._counts[layer_idx] = count + 1
        return pass_idx

    def calls_seen(self, layer_idx: int) -> int:
        """Return total invocations recorded for `layer_idx` since last reset."""
        return self._counts.get(layer_idx, 0)


def classify_layer_role(layer_idx: int, core_start: int = 6, core_end: int = 18) -> LayerRole:
    """Classify a physical layer index as prelude, loop_core, or coda."""
    if layer_idx < core_start:
        return LayerRole.PRELUDE
    if layer_idx < core_end:
        return LayerRole.LOOP_CORE
    return LayerRole.CODA


def load_inkling2_spec(config_path: Path | str) -> Inkling2Spec:
    """Parse an Inkling 2 Mini `config.json` (or checkpoint directory) into `Inkling2Spec`."""
    path = Path(config_path)
    if path.is_dir():
        path = path / "config.json"
    raw: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    text_cfg: dict[str, Any] = raw.get("text_config", raw)
    loop_cfg: dict[str, Any] = text_cfg.get("loop_config", {})

    return Inkling2Spec(
        model_type=str(raw.get("model_type", "inkling2_loop")),
        text_model_type=str(text_cfg.get("model_type", "inkling2_loop_text")),
        hidden_size=int(text_cfg["hidden_size"]),
        intermediate_size=int(text_cfg["intermediate_size"]),
        num_hidden_layers=int(text_cfg["num_hidden_layers"]),
        n_routed_experts=int(text_cfg["n_routed_experts"]),
        num_experts_per_tok=int(text_cfg["num_experts_per_tok"]),
        n_shared_experts=int(text_cfg.get("n_shared_experts", 0)),
        vocab_size=int(text_cfg.get("vocab_size", 201024)),
        route_scale=float(text_cfg.get("route_scale", 8.0)),
        use_gate_bias=bool(text_cfg.get("use_gate_bias", True)),
        mlp_gate_softcap=float(text_cfg.get("mlp_gate_softcap", 4.0)),
        mlp_up_softcap=float(text_cfg.get("mlp_up_softcap", 25.0)),
        core_start=int(loop_cfg.get("core_start", 6)),
        core_end=int(loop_cfg.get("core_end", 18)),
        num_passes=int(loop_cfg.get("num_passes", 3)),
        gate_rank=int(loop_cfg.get("gate_rank", 64)),
        is_varloop=bool(loop_cfg.get("is_varloop", False)),
        has_mtp="mtp_config" in raw,
        has_vision="vision_config" in raw,
    )


def estimate_model_params(
    spec: Inkling2Spec,
    target_experts: int | None = None,
    non_expert_params: int = 1_940_000_000,
) -> dict[str, float]:
    """Estimate total and expert parameter counts for a given expert count."""
    n_experts = spec.n_routed_experts if target_experts is None else target_experts
    params_per_expert = 3 * spec.hidden_size * spec.intermediate_size
    expert_params = spec.num_hidden_layers * n_experts * params_per_expert
    total_params = expert_params + non_expert_params
    sparsity = 1.0 - (n_experts / spec.n_routed_experts)
    return {
        "experts_per_layer": float(n_experts),
        "expert_sparsity": sparsity,
        "params_per_expert": float(params_per_expert),
        "expert_params_b": expert_params / 1e9,
        "total_params_b": total_params / 1e9,
    }


def read_safetensors_header(path: Path) -> dict[str, dict[str, Any]]:
    """Read only the JSON metadata header from a `.safetensors` file (zero weight I/O)."""
    with path.open("rb") as f:
        header_len_bytes = f.read(8)
        if len(header_len_bytes) != 8:
            raise ValueError(f"Invalid safetensors file (too short): {path}")
        header_len = struct.unpack("<Q", header_len_bytes)[0]
        header_bytes = f.read(header_len)
    header: dict[str, dict[str, Any]] = json.loads(header_bytes.decode("utf-8"))
    return header


def _load_tensor_shapes_from_dir(
    checkpoint_dir: Path,
    header_json_path: Path | None = None,
) -> dict[str, tuple[str, tuple[int, ...], str]]:
    """Collect `{tensor_name: (dtype, shape, shard_name)}` without loading weights."""
    tensors: dict[str, tuple[str, tuple[int, ...], str]] = {}

    if header_json_path is not None:
        hdr = json.loads(header_json_path.read_text(encoding="utf-8"))
        for name, meta in hdr.items():
            if name == "__metadata__":
                continue
            tensors[name] = (
                str(meta["dtype"]),
                tuple(int(x) for x in meta["shape"]),
                "header.json",
            )
        return tensors

    index_path = checkpoint_dir / "model.safetensors.index.json"
    if index_path.exists():
        index_data = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map: dict[str, str] = index_data.get("weight_map", {})
        shard_names = sorted(set(weight_map.values()))
        existing_shards = [s for s in shard_names if (checkpoint_dir / s).exists()]
        if existing_shards:
            for shard_name in existing_shards:
                shard_path = checkpoint_dir / shard_name
                with safe_open(str(shard_path), framework="pt", device="cpu") as f:
                    for key in f.keys():  # noqa: SIM118
                        slc = f.get_slice(key)
                        tensors[key] = (
                            str(slc.get_dtype()),
                            tuple(int(x) for x in slc.get_shape()),
                            shard_name,
                        )
            return tensors

    # Fallback: scan model*.safetensors directly (excluding mtp.safetensors)
    st_files = sorted(
        p for p in checkpoint_dir.glob("*.safetensors") if p.name != "mtp.safetensors"
    )
    for st_path in st_files:
        with safe_open(str(st_path), framework="pt", device="cpu") as f:
            for key in f.keys():  # noqa: SIM118
                slc = f.get_slice(key)
                tensors[key] = (
                    str(slc.get_dtype()),
                    tuple(int(x) for x in slc.get_shape()),
                    st_path.name,
                )
    return tensors


def classify_layer_tensors(
    spec: Inkling2Spec,
    tensors: dict[str, tuple[str, tuple[int, ...], str]],
) -> tuple[
    list[TensorPlanItem], list[TensorPlanItem], int, dict[int, QuantPrecision], list[str], list[str]
]:
    """Classify every tensor into `SLICE_AXIS0` vs `COPY_VERBATIM` dynamically by shape & name.

    CRITICAL GUARDRAIL:
    - Only slice tensors under `model.llm.layers.<L>.mlp.*` whose `shape[0] == spec.n_routed_experts`.
    - Copy scalar/non-expert tensors (such as `*_outer_scale_denominator` with shape `[1]`) verbatim.
    - Verify `gate.bias` is present and sliced whenever `spec.use_gate_bias` is True.
    """
    sliced: list[TensorPlanItem] = []
    verbatim_mlp: list[TensorPlanItem] = []
    other_verbatim = 0
    layer_precisions: dict[int, QuantPrecision] = {}
    warnings: list[str] = []
    errors: list[str] = []

    layer_seen_suffixes: dict[int, set[str]] = {i: set() for i in range(spec.num_hidden_layers)}

    for name, (dtype, shape, shard) in sorted(tensors.items()):
        m = EXPERT_LAYER_PATTERN.match(name)
        if m is None:
            if len(shape) > 0 and shape[0] == spec.n_routed_experts and ".mlp." in name:
                warnings.append(
                    f"Unexpected MLP tensor with shape[0]=={spec.n_routed_experts}: {name}"
                )
            other_verbatim += 1
            continue

        layer_idx = int(m.group(1))
        suffix = m.group(2)
        if layer_idx not in layer_seen_suffixes:
            errors.append(
                f"Layer index {layer_idx} out of range [0, {spec.num_hidden_layers}): {name}"
            )
            continue

        layer_seen_suffixes[layer_idx].add(suffix)

        if suffix == "experts.w13_weight":
            dtype_upper = dtype.upper()
            if dtype_upper in {"U8", "UINT8"}:
                layer_precisions[layer_idx] = QuantPrecision.NVFP4
            elif dtype_upper in {"F8_E4M3", "FLOAT8_E4M3FN"}:
                layer_precisions[layer_idx] = QuantPrecision.MXFP8
            elif dtype_upper in {"BF16", "BFLOAT16", "F16", "FLOAT16", "F32", "FLOAT32"}:
                layer_precisions[layer_idx] = QuantPrecision.BF16
            else:
                layer_precisions[layer_idx] = QuantPrecision.UNKNOWN

        # Dynamic shape[0] check (never blindly slice scalar outer_scale_denominator!)
        if len(shape) > 0 and shape[0] == spec.n_routed_experts:
            if suffix not in SLICED_EXPERT_SUFFIXES:
                warnings.append(
                    f"Non-standard expert-indexed MLP suffix will be sliced on axis 0: {name} ({shape})"
                )
            sliced.append(
                TensorPlanItem(
                    name=name,
                    dtype=dtype,
                    shape=shape,
                    action=TensorAction.SLICE_AXIS0,
                    layer_idx=layer_idx,
                    suffix=suffix,
                    shard=shard,
                )
            )
        else:
            if suffix in SLICED_EXPERT_SUFFIXES:
                errors.append(
                    f"Expected shape[0]=={spec.n_routed_experts} for {name}, got shape={shape}"
                )
            elif suffix not in VERBATIM_EXPERT_SUFFIXES:
                warnings.append(f"Keeping non-expert-indexed MLP tensor verbatim: {name} ({shape})")
            verbatim_mlp.append(
                TensorPlanItem(
                    name=name,
                    dtype=dtype,
                    shape=shape,
                    action=TensorAction.COPY_VERBATIM,
                    layer_idx=layer_idx,
                    suffix=suffix,
                    shard=shard,
                )
            )

    # Verify per-layer completeness: every layer must have w13_weight, w2_weight, gate.weight, and gate.bias (if enabled)
    for layer_idx in range(spec.num_hidden_layers):
        suffixes = layer_seen_suffixes[layer_idx]
        for req in ("experts.w13_weight", "experts.w2_weight", "gate.weight"):
            if req not in suffixes:
                errors.append(f"Layer {layer_idx} missing required tensor suffix: {req}")
        if spec.use_gate_bias and "gate.bias" not in suffixes:
            errors.append(
                f"Layer {layer_idx} missing required mlp.gate.bias while use_gate_bias=True"
            )

    return sliced, verbatim_mlp, other_verbatim, layer_precisions, warnings, errors


def inspect_checkpoint(
    checkpoint_dir: Path | str,
    header_json: Path | str | None = None,
) -> CheckpointInspection:
    """Inspect a local checkpoint directory (or metadata + cached safetensors header JSON)."""
    ckpt_path = Path(checkpoint_dir)
    spec = load_inkling2_spec(ckpt_path)
    hdr_path = Path(header_json) if header_json is not None else None

    tensors = _load_tensor_shapes_from_dir(ckpt_path, header_json_path=hdr_path)
    if not tensors:
        return CheckpointInspection(
            spec=spec,
            total_tensors=0,
            errors=[f"No safetensors shards or header_json found in {ckpt_path}"],
        )

    sliced, verbatim_mlp, other_verbatim, layer_precisions, warnings, errors = (
        classify_layer_tensors(spec, tensors)
    )

    quant_cfg_path = ckpt_path / "hf_quant_config.json"
    quant_present = quant_cfg_path.exists()
    quant_consistent = True
    if quant_present:
        qcfg = json.loads(quant_cfg_path.read_text(encoding="utf-8"))
        groups = qcfg.get("model", {}).get("parameter_groups", [])
        listed_tensors: set[str] = set()
        for grp in groups:
            listed_tensors.update(grp.get("tensors", []))
        missing_in_ckpt = sorted(t for t in listed_tensors if t not in tensors)
        if missing_in_ckpt:
            quant_consistent = False
            errors.append(
                f"hf_quant_config.json references {len(missing_in_ckpt)} missing tensors "
                f"(first: {missing_in_ckpt[0]})"
            )

    return CheckpointInspection(
        spec=spec,
        total_tensors=len(tensors),
        sliced_tensors=sliced,
        verbatim_mlp_tensors=verbatim_mlp,
        other_verbatim_tensors=other_verbatim,
        layer_precisions=layer_precisions,
        quant_config_present=quant_present,
        quant_config_consistent=quant_consistent,
        warnings=warnings,
        errors=errors,
    )
