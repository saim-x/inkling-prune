"""Loop-Aware Sensitivity Profiler and Multiple-Choice Knapsack (MCKP) Bit Allocator.

Measures per-tensor quantization sensitivity across candidate GGML formats with:
1. Pass-stratified loop compounding across Loop Core passes (`p in {0, ..., P-1}`)
2. Explicit multimodal vision-token vs text-token sensitivity decomposition
3. Exact Multiple-Choice Knapsack Problem (MCKP) dynamic programming under strict byte budgets
4. Verified `llama-quantize --tensor-type` recipe generation and loop-agnostic ablation support.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as nnf

from inkling_prune.arch.inkling2 import Inkling2Spec, LayerRole
from inkling_prune.quant.gguf_blocks import GGML_TYPE_INFO, NAME_TO_TYPE_ID

# Candidate pools grounded in Phase 0 forensics (Unsloth UD-IQ2_XXS / Ora 2.6bpw & 2.4bpw)
EXPERT_GATE_UP_CANDIDATES: tuple[str, ...] = (
    "IQ1_S",
    "IQ1_M",
    "IQ2_XXS",
    "IQ2_XS",
    "IQ2_S",
    "IQ3_XXS",
    "Q2_K",
)

# Note: Inkling 2 Mini `ffn_down_exps.weight` has inner dim ne[0]=1152 (= 18*64 = 36*32),
# which is NOT divisible by 256! Only GGML formats with block_size dividing 1152 (32, 64, 128)
# are valid for `ffn_down_exps.weight`.
EXPERT_DOWN_CANDIDATES: tuple[str, ...] = (
    "Q2_0",
    "MXFP4",
    "NVFP4",
    "IQ4_NL",
    "Q4_0",
    "Q5_0",
    "Q8_0",
)

ORA_GATE_UP_CANDIDATES: tuple[str, ...] = (
    "IQ1_S",
    "IQ1_M",
    "IQ2_XXS",
    "IQ2_XS",
    "IQ2_S",
)

ORA_DOWN_CANDIDATES: tuple[str, ...] = (
    "Q2_0",
    "NVFP4",
)

# Calibrated effective distortion scale factors per GGML format (used only for fast
# synthetic/CPU error simulation when real GGML block quantization is not invoked).
_ANALYTIC_EFFECTIVE_BITS: dict[str, float] = {
    "Q1_0": 1.1250,
    "IQ1_S": 1.5625,
    "IQ1_M": 1.7500,
    "IQ2_XXS": 2.0625,
    "Q2_0": 2.1500,
    "IQ2_XS": 2.3125,
    "IQ2_S": 2.5625,
    "Q2_K": 2.6250,
    "IQ3_XXS": 3.0625,
    "IQ3_S": 3.4375,
    "Q3_K": 3.4375,
    "MXFP4": 4.1500,
    "IQ4_XS": 4.2500,
    "NVFP4": 4.3500,
    "Q4_0": 4.3000,
    "IQ4_NL": 4.4000,
    "Q4_K": 4.5000,
    "Q5_0": 5.3000,
    "Q5_K": 5.5000,
    "Q6_K": 6.5625,
    "Q8_0": 8.5000,
}


@dataclass(frozen=True)
class QuantOption:
    """One candidate GGML quantization format for a single tensor."""

    type_name: str
    type_id: int
    bpw: float
    n_bytes: int
    text_error: float
    vision_error: float = 0.0

    def weighted_error(
        self,
        *,
        loop_multiplier: float = 1.0,
        vision_alpha: float = 0.25,
        vision_aware: bool = True,
    ) -> float:
        """Compute combined loop-aware and vision-aware sensitivity cost."""
        base = (
            (1.0 - vision_alpha) * self.text_error + vision_alpha * self.vision_error
            if vision_aware
            else self.text_error
        )
        return float(loop_multiplier * base)


@dataclass(frozen=True)
class TensorSensitivity:
    """Measured quantization sensitivity profile for a single tensor across candidate formats."""

    name: str
    layer_idx: int | None
    region: str
    category: str
    n_elements: int
    pass_energies: dict[int, float]
    loop_multiplier: float
    options: tuple[QuantOption, ...]


@dataclass(frozen=True)
class LoopAwareWeightingConfig:
    """Configuration for Loop-Aware & Vision-Aware sensitivity weighting."""

    loop_aware: bool = True
    vision_aware: bool = True
    pass_compounding_gamma: float = 1.35
    vision_alpha: float = 0.25


@dataclass
class AllocationResult:
    """Optimal bit-allocation plan returned by `solve_mckp`."""

    budget_bytes: int
    total_bytes: int
    allocated_bytes: int
    fixed_overhead_bytes: int
    total_params: int
    effective_bpw: float
    total_weighted_error: float
    loop_aware: bool
    vision_aware: bool
    vision_alpha: float
    assignments: dict[str, str]
    per_tensor_bytes: dict[str, int]
    per_layer_summary: dict[str, dict[str, str]]
    tensor_type_rules: list[str]
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_llama_quantize_cli_args(self) -> list[str]:
        """Return flattened `['--tensor-type', '<rule>', ...]` CLI flags for `llama-quantize`."""
        args: list[str] = []
        for rule in self.tensor_type_rules:
            args.extend(["--tensor-type", rule])
        return args

    def save_json(self, path: Path | str) -> Path:
        """Persist allocation plan to JSON."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(asdict(self), indent=2) + "\n", encoding="utf-8")
        return out


def tensor_quant_bytes(
    n_elements: int,
    type_name: str,
    *,
    row_size: int | None = None,
) -> tuple[int, int, float]:
    """Return `(type_id, n_bytes, bpw)` for a tensor with `n_elements` in `type_name`.

    When `row_size` (`ne[0]`, innermost contiguous dimension) is provided, also validates that
    `row_size % block_size == 0` as required by `llama.cpp` GGML quantization kernels.
    """
    if type_name not in NAME_TO_TYPE_ID:
        raise ValueError(f"Unknown GGML type name: {type_name!r}")
    type_id = NAME_TO_TYPE_ID[type_name]
    _, block_size, type_size = GGML_TYPE_INFO[type_id]
    if row_size is not None and row_size % block_size != 0:
        raise ValueError(
            f"Inner dimension row_size={row_size} is not divisible by {type_name} "
            f"block_size={block_size}"
        )
    if n_elements % block_size != 0:
        raise ValueError(
            f"n_elements={n_elements} is not divisible by {type_name} block_size={block_size}"
        )
    n_bytes = (n_elements // block_size) * type_size
    bpw = (n_bytes * 8.0 / n_elements) if n_elements > 0 else 0.0
    return type_id, n_bytes, bpw


def compute_loop_aware_multiplier(
    spec: Inkling2Spec,
    layer_idx: int | None,
    pass_energies: dict[int, float] | None = None,
    *,
    loop_aware: bool = True,
    gamma: float = 1.35,
    residual_beta: float = 0.0,
    late_prelude_mult: float = 1.0,
    coda_mult: float = 1.0,
) -> float:
    """Compute pass-compounding multiplier for a physical layer.

    When `loop_aware=False`, returns `1.0` for every layer (loop-agnostic ablation).
    When `loop_aware=True` and `residual_beta == 0.0`, uses additive compounding
    `sum_p (E_p / mean_E) * gamma^(P - 1 - p)` on Loop Core and `1.0` on Prelude/Coda.
    When `residual_beta > 0.0`, uses sub-linear residual-stream compounding on Loop Core
    `1.0 + residual_beta * mean_p[(E_p / mean_E) * gamma^(P - 1 - p)]` together with
    `late_prelude_mult` (layers feeding into the 3x loop) and `coda_mult` (final logit decoder)
    so Loop Core prioritization never starves Prelude or Coda down to 1-bit cliffs.
    """
    if not loop_aware or layer_idx is None:
        return 1.0

    role = spec.layer_role(layer_idx)
    if role == LayerRole.PRELUDE:
        if residual_beta > 0.0 and layer_idx >= max(1, spec.core_start // 2):
            return float(late_prelude_mult)
        return 1.0
    if role == LayerRole.CODA:
        return float(coda_mult) if residual_beta > 0.0 else 1.0

    num_passes = spec.num_passes
    if not pass_energies:
        raw_sum = float(sum(gamma ** (num_passes - 1 - p) for p in range(num_passes)))
        if residual_beta > 0.0:
            return float(1.0 + residual_beta * (raw_sum / max(1, num_passes)))
        return raw_sum

    vals = [
        max(0.0, float(pass_energies.get(p, 0.0)))
        if math.isfinite(float(pass_energies.get(p, 0.0)))
        else 0.0
        for p in range(num_passes)
    ]
    mean_e = sum(vals) / max(1, len(vals))
    if not math.isfinite(mean_e) or mean_e <= 1e-12:
        raw_sum = float(sum(gamma ** (num_passes - 1 - p) for p in range(num_passes)))
        if residual_beta > 0.0:
            return float(1.0 + residual_beta * (raw_sum / max(1, num_passes)))
        return raw_sum

    weighted = sum((vals[p] / mean_e) * (gamma ** (num_passes - 1 - p)) for p in range(num_passes))
    if residual_beta > 0.0:
        return float(1.0 + residual_beta * (weighted / max(1, num_passes)))
    return float(weighted)


def simulate_quant_error(
    weight: torch.Tensor,
    input_hessian_diag: torch.Tensor,
    type_name: str,
    *,
    chunk_rows: int = 8192,
) -> float:
    """Estimate Hessian-weighted output squared error `sum_j h_j * (W_ij - Wq_ij)^2`.

    Streams rows in chunks of `chunk_rows` on GPU (when available) so giant 128-expert tensors
    (e.g. `679M` params, including CPU-offloaded tensors) use < 150 MB of peak scratch VRAM
    and run ~30x faster than CPU fallback while staying numerically finite via unit-mean Hessian
    normalization and float64 accumulation.
    """
    h = torch.nan_to_num(
        input_hessian_diag.detach().float(), nan=1e-12, posinf=1e12, neginf=1e-12
    ).clamp(1e-12, 1e12)
    h_mean = float(h.mean().item())
    if math.isfinite(h_mean) and h_mean > 0.0:
        h = (h / h_mean).clamp(1e-8, 1e8)
    in_dim = h.shape[-1]
    w2d_all = weight.detach().reshape(-1, in_dim)
    compute_dev = (
        torch.device("cuda:0")
        if (w2d_all.device.type == "cpu" and torch.cuda.is_available())
        else w2d_all.device
    )
    h_vec = h.reshape(1, in_dim).to(compute_dev)
    total_rows = w2d_all.shape[0]

    eff_bits: float | None = None
    if type_name != "Q8_0":
        eff_bits = _ANALYTIC_EFFECTIVE_BITS.get(type_name)
        if eff_bits is None:
            raise ValueError(f"Unsupported format for error simulation: {type_name!r}")

    weighted_err = 0.0
    weighted_sig = 0.0

    for start in range(0, total_rows, chunk_rows):
        w2d = torch.nan_to_num(
            w2d_all[start : start + chunk_rows].to(compute_dev, dtype=torch.float32),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        if type_name == "Q8_0":
            grp = 32 if in_dim % 32 == 0 else in_dim
            wb = w2d.reshape(-1, grp)
            scale = (wb.abs().amax(dim=-1, keepdim=True) / 127.0).clamp_min(1e-8)
            wq = (torch.round(wb / scale).clamp(-127.0, 127.0) * scale).reshape_as(w2d)
        else:
            assert eff_bits is not None
            grp = (
                64
                if (type_name == "Q2_0" and in_dim % 64 == 0)
                else (32 if in_dim % 32 == 0 else in_dim)
            )
            wb = w2d.reshape(-1, grp)
            qmax = max(1.0, (2.0 ** (eff_bits - 1.0)) - 0.5)
            rms = torch.sqrt((wb * wb).mean(dim=-1, keepdim=True) + 1e-12)
            clip_max = torch.minimum(wb.abs().amax(dim=-1, keepdim=True), 3.5 * rms).clamp_min(1e-8)
            step = clip_max / qmax
            wq = (torch.round((wb.clamp(-clip_max, clip_max)) / step) * step).reshape_as(w2d)

        diff = w2d - wq
        weighted_err += float(((diff * diff) * h_vec).sum(dtype=torch.float64).item())
        weighted_sig += float(((w2d * w2d) * h_vec).sum(dtype=torch.float64).item())

    ratio = weighted_err / max(weighted_sig, 1e-12)
    return float(ratio) if math.isfinite(ratio) else 1.0


def _canonical_gguf_tensor_rule(tensor_name: str, type_name: str) -> str:
    """Format an exact anchored regex rule for `llama-quantize --tensor-type`."""
    escaped = re.escape(tensor_name)
    return f"^{escaped}$={type_name}"


def verify_tensor_type_rules(
    rules: Sequence[str],
    assignments: dict[str, str],
) -> None:
    """Verify every assigned tensor matches exactly one `--tensor-type` regex rule."""
    compiled: list[tuple[re.Pattern[str], str]] = []
    for rule in rules:
        if "=" not in rule:
            raise ValueError(f"Invalid --tensor-type rule (missing '='): {rule!r}")
        pat_str, tname = rule.rsplit("=", 1)
        compiled.append((re.compile(pat_str), tname))

    matched_count = 0
    for tensor_name, expected_type in assignments.items():
        hits = [tname for pat, tname in compiled if pat.search(tensor_name)]
        assert len(hits) == 1, (
            f"Tensor {tensor_name!r} matched {len(hits)} rules ({hits}), expected exactly 1"
        )
        assert hits[0] == expected_type, (
            f"Tensor {tensor_name!r} resolved to {hits[0]!r} != expected {expected_type!r}"
        )
        matched_count += 1

    assert matched_count == len(assignments), (
        f"Rule verification matched {matched_count} != {len(assignments)} assigned tensors"
    )


def solve_mckp(
    items: Sequence[TensorSensitivity],
    budget_bytes: int,
    *,
    fixed_overhead_bytes: int = 0,
    total_params: int = 0,
    loop_aware: bool = True,
    vision_aware: bool = True,
    vision_alpha: float = 0.25,
    max_dp_states: int = 65536,
) -> AllocationResult:
    """Solve the Multiple-Choice Knapsack Problem (MCKP) under a strict byte budget.

    Selects exactly one `QuantOption` per tensor in `items` to minimize total weighted
    quantization error subject to:
        `fixed_overhead_bytes + sum(opt.n_bytes) <= budget_bytes`.

    Uses dominance pruning + GCD capacity reduction for exact dynamic programming when the
    reduced state space fits within `max_dp_states`, and ceiling-quantized capacity scaling
    otherwise (guaranteeing budget feasibility in all cases).
    """
    if not items:
        raise ValueError("Cannot solve MCKP with zero items")
    alloc_budget = budget_bytes - fixed_overhead_bytes
    if alloc_budget <= 0:
        raise ValueError(
            f"Allocatable budget must be positive: budget={budget_bytes}, fixed={fixed_overhead_bytes}"
        )

    # 1. Pre-compute weighted error and prune dominated options per item
    pruned_items: list[list[tuple[QuantOption, float]]] = []
    min_bytes_sum = 0
    for item in items:
        if not item.options:
            raise ValueError(f"Tensor {item.name!r} has zero candidate QuantOptions")
        mult = item.loop_multiplier if loop_aware else 1.0
        scored = sorted(
            (
                (
                    opt,
                    opt.weighted_error(
                        loop_multiplier=mult,
                        vision_alpha=vision_alpha,
                        vision_aware=vision_aware,
                    ),
                )
                for opt in item.options
            ),
            key=lambda pair: (pair[0].n_bytes, pair[1]),
        )
        for opt, err in scored:
            if not math.isfinite(err):
                raise ValueError(
                    f"Non-finite weighted error ({err}) for tensor {item.name!r} "
                    f"option {opt.type_name!r} (text={opt.text_error}, vis={opt.vision_error}, mult={mult})"
                )
        # Keep only strictly Pareto-optimal (smaller error for larger byte size)
        pareto: list[tuple[QuantOption, float]] = []
        best_err = math.inf
        for opt, err in scored:
            if err < best_err - 1e-15 or not pareto:
                if pareto and pareto[-1][0].n_bytes == opt.n_bytes:
                    if err < pareto[-1][1]:
                        pareto[-1] = (opt, err)
                        best_err = err
                else:
                    pareto.append((opt, err))
                    best_err = err
        pruned_items.append(pareto)
        min_bytes_sum += pareto[0][0].n_bytes

    if min_bytes_sum > alloc_budget:
        raise ValueError(
            f"Infeasible MCKP budget: minimum possible allocated bytes ({min_bytes_sum:,}) "
            f"exceeds allocatable budget ({alloc_budget:,})"
        )

    residual_budget = alloc_budget - min_bytes_sum

    # 2. Compute residual byte deltas and exact GCD / scaling unit
    deltas_per_item: list[list[int]] = []
    nonzero_deltas: list[int] = []
    for pareto in pruned_items:
        base = pareto[0][0].n_bytes
        deltas = [opt.n_bytes - base for opt, _ in pareto]
        deltas_per_item.append(deltas)
        nonzero_deltas.extend(d for d in deltas if d > 0)

    if not nonzero_deltas or residual_budget == 0:
        chosen_indices = [0] * len(items)
        unit_bytes = 1
        exact_dp = True
    else:
        gcd_val = math.gcd(*nonzero_deltas, residual_budget)
        if residual_budget // gcd_val <= max_dp_states:
            unit_bytes = gcd_val
            exact_dp = True
        else:
            # Ceiling quantization on item deltas guarantees sum(real_bytes) <= budget_bytes
            unit_bytes = max(1, math.ceil(residual_budget / max_dp_states))
            exact_dp = False

        cap_units = residual_budget // unit_bytes
        n_items = len(items)
        inf = float("inf")

        # dp[w] = minimum total weighted error achievable with <= w residual units
        dp = np.full(cap_units + 1, inf, dtype=np.float64)
        dp[0] = 0.0
        # Backpointer tables: choice_idx[i, w] stores option index chosen for item i at state w
        choice_table = np.full((n_items, cap_units + 1), -1, dtype=np.int16)
        prev_w_table = np.full((n_items, cap_units + 1), -1, dtype=np.int32)

        for i in range(n_items):
            pareto = pruned_items[i]
            deltas = deltas_per_item[i]
            new_dp = np.full(cap_units + 1, inf, dtype=np.float64)
            new_choice = np.full(cap_units + 1, -1, dtype=np.int16)
            new_prev = np.full(cap_units + 1, -1, dtype=np.int32)

            for opt_idx, ((_, err), delta_b) in enumerate(zip(pareto, deltas, strict=True)):
                cost_u = (delta_b + unit_bytes - 1) // unit_bytes
                if cost_u > cap_units:
                    continue
                if cost_u == 0:
                    cand = dp + err
                    better = cand < new_dp
                    new_dp = np.where(better, cand, new_dp)
                    new_choice = np.where(better, opt_idx, new_choice)
                    new_prev = np.where(better, np.arange(cap_units + 1, dtype=np.int32), new_prev)
                else:
                    src_len = cap_units + 1 - cost_u
                    cand = dp[:src_len] + err
                    target_slice = new_dp[cost_u:]
                    better = cand < target_slice
                    new_dp[cost_u:] = np.where(better, cand, target_slice)
                    new_choice[cost_u:] = np.where(better, opt_idx, new_choice[cost_u:])
                    new_prev[cost_u:] = np.where(
                        better, np.arange(src_len, dtype=np.int32), new_prev[cost_u:]
                    )

            dp = new_dp
            choice_table[i] = new_choice
            prev_w_table[i] = new_prev

        best_w = int(np.argmin(dp))
        if not math.isfinite(float(dp[best_w])):
            raise RuntimeError("MCKP DP failed to find a finite feasible solution")

        chosen_indices = [0] * n_items
        w_cur = best_w
        for i in range(n_items - 1, -1, -1):
            c_idx = int(choice_table[i, w_cur])
            assert c_idx >= 0, f"Invalid DP backpointer at item {i}, state {w_cur}"
            chosen_indices[i] = c_idx
            w_cur = int(prev_w_table[i, w_cur])

    # 3. Assemble final AllocationResult and strictly assert budget + rule validity
    assignments: dict[str, str] = {}
    per_tensor_bytes: dict[str, int] = {}
    per_layer_summary: dict[str, dict[str, str]] = {}
    rules: list[str] = []
    allocated_bytes = 0
    total_weighted_error = 0.0
    allocated_params = 0

    for item, pareto, c_idx in zip(items, pruned_items, chosen_indices, strict=True):
        opt, err = pareto[c_idx]
        assignments[item.name] = opt.type_name
        per_tensor_bytes[item.name] = opt.n_bytes
        rules.append(_canonical_gguf_tensor_rule(item.name, opt.type_name))
        allocated_bytes += opt.n_bytes
        total_weighted_error += err
        allocated_params += item.n_elements
        if item.layer_idx is not None:
            lkey = f"blk.{item.layer_idx}"
            lrec = per_layer_summary.setdefault(lkey, {"region": item.region})
            lrec[item.category] = opt.type_name

    total_bytes = fixed_overhead_bytes + allocated_bytes
    assert total_bytes <= budget_bytes, (
        f"MCKP exceeded byte budget: {total_bytes:,} > {budget_bytes:,}"
    )
    verify_tensor_type_rules(rules, assignments)

    denom_params = total_params if total_params > 0 else allocated_params
    effective_bpw = (total_bytes * 8.0 / denom_params) if denom_params > 0 else 0.0

    return AllocationResult(
        budget_bytes=budget_bytes,
        total_bytes=total_bytes,
        allocated_bytes=allocated_bytes,
        fixed_overhead_bytes=fixed_overhead_bytes,
        total_params=denom_params,
        effective_bpw=round(effective_bpw, 4),
        total_weighted_error=round(total_weighted_error, 8),
        loop_aware=loop_aware,
        vision_aware=vision_aware,
        vision_alpha=vision_alpha,
        assignments=assignments,
        per_tensor_bytes=per_tensor_bytes,
        per_layer_summary=per_layer_summary,
        tensor_type_rules=rules,
        metadata={
            "n_items": len(items),
            "exact_dp": exact_dp,
            "dp_unit_bytes": unit_bytes,
            "budget_slack_bytes": budget_bytes - total_bytes,
        },
    )


@torch.no_grad()
def profile_synthetic_model_sensitivity(
    model: nn.Module,
    spec: Inkling2Spec,
    text_batches: Sequence[torch.Tensor],
    vision_batches: Sequence[torch.Tensor] | None = None,
    *,
    gate_up_candidates: Sequence[str] = ORA_GATE_UP_CANDIDATES,
    down_candidates: Sequence[str] = ORA_DOWN_CANDIDATES,
    weighting: LoopAwareWeightingConfig | None = None,
    expected_layer_count: int | None = None,
) -> list[TensorSensitivity]:
    """Profile pass-stratified text & vision MoE quantization sensitivity on a looped MoE model.

    Hooks each layer's `mlp` (`w13` / `w2`) during text and vision forward passes, tracks
    per-pass activation second moments (diagonal Hessian / `imatrix` proxy), and evaluates
    every candidate GGML format for both `ffn_gate_up_exps.weight` and `ffn_down_exps.weight`.
    """
    cfg = weighting or LoopAwareWeightingConfig()
    layers = getattr(model, "layers", None)
    if layers is None:
        raise AttributeError(f"Expected model.layers ModuleList on {type(model).__name__}")
    n_layers = len(layers)
    if expected_layer_count is not None:
        assert n_layers == expected_layer_count, (
            f"Matched {n_layers} layers != expected {expected_layer_count}"
        )

    # Track per-layer pass call counter and accumulate input second moments H = E[x^2]
    hidden_size = spec.hidden_size
    inter_size = spec.intermediate_size
    device = next(model.parameters()).device

    def _collect_hessians(
        batches: Sequence[torch.Tensor],
    ) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor], dict[int, dict[int, float]]]:
        h_w13: dict[int, torch.Tensor] = {
            i: torch.zeros(hidden_size, dtype=torch.float64) for i in range(n_layers)
        }
        h_w2: dict[int, torch.Tensor] = {
            i: torch.zeros(inter_size, dtype=torch.float64) for i in range(n_layers)
        }
        pass_energy: dict[int, dict[int, float]] = {i: {} for i in range(n_layers)}
        pass_cursor: dict[int, int] = dict.fromkeys(range(n_layers), 0)
        tok_counts: dict[int, int] = dict.fromkeys(range(n_layers), 0)

        handles = []

        def _make_hook(layer_idx: int) -> Callable[..., None]:
            n_expected_passes = spec.num_passes_for_layer(layer_idx)

            def _hook(
                module: nn.Module, inputs: tuple[torch.Tensor, ...], output: torch.Tensor
            ) -> None:
                x = inputs[0].detach().float().reshape(-1, hidden_size)
                p_idx = pass_cursor[layer_idx] % n_expected_passes
                pass_cursor[layer_idx] += 1
                h_w13[layer_idx] += (x * x).sum(dim=0).double().cpu()
                tok_counts[layer_idx] += int(x.shape[0])
                out_e = float((output.detach().float() ** 2).mean().item())
                pass_energy[layer_idx][p_idx] = pass_energy[layer_idx].get(p_idx, 0.0) + out_e
                # Approximate w2 input energy from expert norms / hidden output variance
                h_w2[layer_idx] += out_e * float(x.shape[0])

            return _hook

        for i in range(n_layers):
            handles.append(layers[i].mlp.register_forward_hook(_make_hook(i)))

        model.eval()
        try:
            for batch in batches:
                _ = model(batch.to(device))
        finally:
            for h in handles:
                h.remove()

        n_batches = max(1, len(batches))
        for i in range(n_layers):
            denom = max(1, tok_counts[i])
            h_w13[i] = (h_w13[i] / denom).float()
            h_w2[i] = (h_w2[i] / denom).float()
            for p_idx in pass_energy[i]:
                pass_energy[i][p_idx] /= n_batches
        return h_w13, h_w2, pass_energy

    h_w13_text, h_w2_text, pass_e_text = _collect_hessians(text_batches)
    if vision_batches:
        h_w13_vis, h_w2_vis, pass_e_vis = _collect_hessians(vision_batches)
    else:
        h_w13_vis, h_w2_vis, pass_e_vis = h_w13_text, h_w2_text, pass_e_text

    items: list[TensorSensitivity] = []
    for layer_idx in range(n_layers):
        mlp = layers[layer_idx].mlp
        role = spec.layer_role(layer_idx).value
        # Combine text and vision pass energies
        merged_pass_e: dict[int, float] = {}
        n_p = spec.num_passes_for_layer(layer_idx)
        for p in range(n_p):
            et = pass_e_text[layer_idx].get(p, 0.0)
            ev = pass_e_vis[layer_idx].get(p, et)
            merged_pass_e[p] = (
                (1.0 - cfg.vision_alpha) * et + cfg.vision_alpha * ev if cfg.vision_aware else et
            )
        loop_mult = compute_loop_aware_multiplier(
            spec,
            layer_idx,
            merged_pass_e,
            loop_aware=cfg.loop_aware,
            gamma=cfg.pass_compounding_gamma,
        )

        # Gate+Up (`w13`)
        w13 = mlp.w13
        n_elem_13 = int(w13.numel())
        opts_13: list[QuantOption] = []
        for tname in gate_up_candidates:
            tid, n_bytes, bpw = tensor_quant_bytes(n_elem_13, tname)
            err_t = simulate_quant_error(w13, h_w13_text[layer_idx], tname)
            err_v = simulate_quant_error(w13, h_w13_vis[layer_idx], tname)
            opts_13.append(
                QuantOption(
                    type_name=tname,
                    type_id=tid,
                    bpw=bpw,
                    n_bytes=n_bytes,
                    text_error=err_t,
                    vision_error=err_v,
                )
            )
        items.append(
            TensorSensitivity(
                name=f"blk.{layer_idx}.ffn_gate_up_exps.weight",
                layer_idx=layer_idx,
                region=role,
                category="ffn_gate_up_exps",
                n_elements=n_elem_13,
                pass_energies=merged_pass_e,
                loop_multiplier=loop_mult,
                options=tuple(opts_13),
            )
        )

        # Down (`w2`)
        w2 = mlp.w2
        n_elem_2 = int(w2.numel())
        opts_2: list[QuantOption] = []
        for tname in down_candidates:
            tid, n_bytes, bpw = tensor_quant_bytes(n_elem_2, tname)
            err_t = simulate_quant_error(w2, h_w2_text[layer_idx], tname)
            err_v = simulate_quant_error(w2, h_w2_vis[layer_idx], tname)
            opts_2.append(
                QuantOption(
                    type_name=tname,
                    type_id=tid,
                    bpw=bpw,
                    n_bytes=n_bytes,
                    text_error=err_t,
                    vision_error=err_v,
                )
            )
        items.append(
            TensorSensitivity(
                name=f"blk.{layer_idx}.ffn_down_exps.weight",
                layer_idx=layer_idx,
                region=role,
                category="ffn_down_exps",
                n_elements=n_elem_2,
                pass_energies=merged_pass_e,
                loop_multiplier=loop_mult,
                options=tuple(opts_2),
            )
        )

    assert len(items) == 2 * n_layers, f"Expected {2 * n_layers} MoE tensor items, got {len(items)}"
    return items


@torch.no_grad()
def measure_forward_kld(
    teacher_logits_list: Sequence[torch.Tensor],
    student_model: nn.Module,
    batches: Sequence[torch.Tensor],
    *,
    device: str | torch.device = "cpu",
) -> float:
    """Measure exact mean per-token forward KL divergence `D_KL(P_teacher || P_student)`."""
    student_model.eval()
    total_kl = 0.0
    total_tokens = 0
    for t_logits, batch in zip(teacher_logits_list, batches, strict=True):
        s_out = student_model(batch.to(device))
        s_logits = s_out.logits if hasattr(s_out, "logits") else s_out
        t_lp = nnf.log_softmax(t_logits.to(device).float(), dim=-1)
        s_lp = nnf.log_softmax(s_logits.float(), dim=-1)
        t_p = t_lp.exp()
        kl = (t_p * (t_lp - s_lp)).sum(dim=-1)
        total_kl += float(kl.sum().item())
        total_tokens += int(kl.numel())
    return total_kl / max(1, total_tokens)
