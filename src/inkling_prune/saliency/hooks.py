"""Pass-stratified (p=0,1,2) and modality-aware online saliency accumulators and hooks.

Captures for each physical layer `l`, loop pass `p`, and expert `j`:
- A_{l,j}^{(p)} = sum_{t in T_{l,j}^{(p)}} g_{l,j}^{(p)}(t) * ||f_{l,j}^{(p)}(t)||_2  (fp64 online)
- N_{l,j}^{(p)} = |T_{l,j}^{(p)}|
- Total tokens observed per pass N_tokens^{(p)}
- Parallel vision-token-only accumulators A_vis, N_vis for Prelude multimodal protection
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from inkling_prune.arch.inkling2 import Inkling2Spec, LoopPassTracker


@dataclass
class LayerPassStats:
    """Streaming saliency accumulators for a single physical layer across its passes."""

    layer_idx: int
    n_passes: int
    n_experts: int
    weighted_norm_sum: np.ndarray  # shape [n_passes, n_experts], float64
    token_counts: np.ndarray  # shape [n_passes, n_experts], int64
    total_tokens_per_pass: np.ndarray  # shape [n_passes], int64
    vision_weighted_norm_sum: np.ndarray  # shape [n_passes, n_experts], float64
    vision_token_counts: np.ndarray  # shape [n_passes, n_experts], int64
    vision_total_tokens_per_pass: np.ndarray  # shape [n_passes], int64

    @classmethod
    def create(cls, layer_idx: int, n_passes: int, n_experts: int) -> LayerPassStats:
        return cls(
            layer_idx=layer_idx,
            n_passes=n_passes,
            n_experts=n_experts,
            weighted_norm_sum=np.zeros((n_passes, n_experts), dtype=np.float64),
            token_counts=np.zeros((n_passes, n_experts), dtype=np.int64),
            total_tokens_per_pass=np.zeros((n_passes,), dtype=np.int64),
            vision_weighted_norm_sum=np.zeros((n_passes, n_experts), dtype=np.float64),
            vision_token_counts=np.zeros((n_passes, n_experts), dtype=np.int64),
            vision_total_tokens_per_pass=np.zeros((n_passes,), dtype=np.int64),
        )

    def update(
        self,
        pass_idx: int,
        topk_indices: torch.Tensor | np.ndarray,
        topk_weights: torch.Tensor | np.ndarray,
        expert_output_norms: torch.Tensor | np.ndarray,
        vision_token_mask: torch.Tensor | np.ndarray | None = None,
    ) -> None:
        """Accumulate routing weights * expert L2 output norms for one forward call.

        Args:
            pass_idx: 0-based pass index (`0..num_passes-1` in core, `0` in prelude/coda).
            topk_indices: `[n_tokens, top_k]` integer expert IDs.
            topk_weights: `[n_tokens, top_k]` post-top-k routing weights (including route_scale).
            expert_output_norms: `[n_tokens, top_k]` L2 norms of expert outputs in fp32/fp64.
            vision_token_mask: Optional `[n_tokens]` boolean mask marking visual patch tokens.
        """
        if not (0 <= pass_idx < self.n_passes):
            raise ValueError(
                f"Layer {self.layer_idx}: pass_idx {pass_idx} out of range [0, {self.n_passes})"
            )

        idx = (
            topk_indices.detach().cpu().numpy().astype(np.int64, copy=False)
            if isinstance(topk_indices, torch.Tensor)
            else np.asarray(topk_indices, dtype=np.int64)
        )
        w = (
            topk_weights.detach().float().cpu().numpy().astype(np.float64, copy=False)
            if isinstance(topk_weights, torch.Tensor)
            else np.asarray(topk_weights, dtype=np.float64)
        )
        norms = (
            expert_output_norms.detach().float().cpu().numpy().astype(np.float64, copy=False)
            if isinstance(expert_output_norms, torch.Tensor)
            else np.asarray(expert_output_norms, dtype=np.float64)
        )

        if idx.shape != w.shape or idx.shape != norms.shape:
            raise ValueError(
                f"Shape mismatch: idx={idx.shape}, weights={w.shape}, norms={norms.shape}"
            )
        if idx.ndim != 2:
            raise ValueError(f"Expected 2D [n_tokens, top_k] arrays, got shape {idx.shape}")

        n_tokens = idx.shape[0]
        if n_tokens == 0:
            return

        weighted = w * norms
        if not np.all(np.isfinite(weighted)):
            raise ValueError(
                f"Non-finite saliency values encountered at layer {self.layer_idx} pass {pass_idx}"
            )

        flat_idx = idx.reshape(-1)
        flat_weighted = weighted.reshape(-1)

        np.add.at(self.weighted_norm_sum[pass_idx], flat_idx, flat_weighted)
        np.add.at(self.token_counts[pass_idx], flat_idx, 1)
        self.total_tokens_per_pass[pass_idx] += n_tokens

        if vision_token_mask is not None:
            vmask = (
                vision_token_mask.detach().cpu().numpy().astype(bool, copy=False).reshape(-1)
                if isinstance(vision_token_mask, torch.Tensor)
                else np.asarray(vision_token_mask, dtype=bool).reshape(-1)
            )
            if vmask.shape[0] != n_tokens:
                raise ValueError(
                    f"vision_token_mask length {vmask.shape[0]} != n_tokens {n_tokens}"
                )
            n_vis = int(vmask.sum())
            if n_vis > 0:
                vis_idx = idx[vmask].reshape(-1)
                vis_weighted = weighted[vmask].reshape(-1)
                np.add.at(self.vision_weighted_norm_sum[pass_idx], vis_idx, vis_weighted)
                np.add.at(self.vision_token_counts[pass_idx], vis_idx, 1)
                self.vision_total_tokens_per_pass[pass_idx] += n_vis


class SaliencyAccumulator:
    """Model-wide streaming saliency store with lossless JSON+NPZ persistence."""

    def __init__(self, spec: Inkling2Spec) -> None:
        self.spec = spec
        self.layers: dict[int, LayerPassStats] = {
            layer_idx: LayerPassStats.create(
                layer_idx=layer_idx,
                n_passes=spec.num_passes_for_layer(layer_idx),
                n_experts=spec.n_routed_experts,
            )
            for layer_idx in range(spec.num_hidden_layers)
        }
        self.metadata: dict[str, Any] = {}

    def update(
        self,
        layer_idx: int,
        pass_idx: int,
        topk_indices: torch.Tensor | np.ndarray,
        topk_weights: torch.Tensor | np.ndarray,
        expert_output_norms: torch.Tensor | np.ndarray,
        vision_token_mask: torch.Tensor | np.ndarray | None = None,
    ) -> None:
        self.layers[layer_idx].update(
            pass_idx=pass_idx,
            topk_indices=topk_indices,
            topk_weights=topk_weights,
            expert_output_norms=expert_output_norms,
            vision_token_mask=vision_token_mask,
        )

    def save(self, path: Path | str) -> Path:
        """Persist accumulator arrays to an `.npz` file with adjacent `.json` metadata."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        arrays: dict[str, np.ndarray] = {}
        for layer_idx, stats in self.layers.items():
            p = f"L{layer_idx}"
            arrays[f"{p}_weighted_norm_sum"] = stats.weighted_norm_sum
            arrays[f"{p}_token_counts"] = stats.token_counts
            arrays[f"{p}_total_tokens_per_pass"] = stats.total_tokens_per_pass
            arrays[f"{p}_vision_weighted_norm_sum"] = stats.vision_weighted_norm_sum
            arrays[f"{p}_vision_token_counts"] = stats.vision_token_counts
            arrays[f"{p}_vision_total_tokens_per_pass"] = stats.vision_total_tokens_per_pass

        np.savez_compressed(str(out), **arrays)  # type: ignore[arg-type]
        meta_path = out.with_suffix(".meta.json")
        meta = {
            "spec": {
                "hidden_size": self.spec.hidden_size,
                "intermediate_size": self.spec.intermediate_size,
                "num_hidden_layers": self.spec.num_hidden_layers,
                "n_routed_experts": self.spec.n_routed_experts,
                "num_experts_per_tok": self.spec.num_experts_per_tok,
                "core_start": self.spec.core_start,
                "core_end": self.spec.core_end,
                "num_passes": self.spec.num_passes,
                "route_scale": self.spec.route_scale,
                "use_gate_bias": self.spec.use_gate_bias,
            },
            "metadata": self.metadata,
        }
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return out

    @classmethod
    def load(cls, path: Path | str) -> SaliencyAccumulator:
        """Reload a previously saved `SaliencyAccumulator` from `.npz` + `.meta.json`."""
        npz_path = Path(path)
        meta_path = npz_path.with_suffix(".meta.json")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        spec_d = meta["spec"]
        spec = Inkling2Spec(
            hidden_size=int(spec_d["hidden_size"]),
            intermediate_size=int(spec_d["intermediate_size"]),
            num_hidden_layers=int(spec_d["num_hidden_layers"]),
            n_routed_experts=int(spec_d["n_routed_experts"]),
            num_experts_per_tok=int(spec_d["num_experts_per_tok"]),
            core_start=int(spec_d["core_start"]),
            core_end=int(spec_d["core_end"]),
            num_passes=int(spec_d["num_passes"]),
            route_scale=float(spec_d.get("route_scale", 8.0)),
            use_gate_bias=bool(spec_d.get("use_gate_bias", True)),
        )
        acc = cls(spec)
        acc.metadata = dict(meta.get("metadata", {}))
        with np.load(str(npz_path)) as data:
            for layer_idx in range(spec.num_hidden_layers):
                p = f"L{layer_idx}"
                acc.layers[layer_idx] = LayerPassStats(
                    layer_idx=layer_idx,
                    n_passes=spec.num_passes_for_layer(layer_idx),
                    n_experts=spec.n_routed_experts,
                    weighted_norm_sum=data[f"{p}_weighted_norm_sum"].astype(np.float64),
                    token_counts=data[f"{p}_token_counts"].astype(np.int64),
                    total_tokens_per_pass=data[f"{p}_total_tokens_per_pass"].astype(np.int64),
                    vision_weighted_norm_sum=data[f"{p}_vision_weighted_norm_sum"].astype(
                        np.float64
                    ),
                    vision_token_counts=data[f"{p}_vision_token_counts"].astype(np.int64),
                    vision_total_tokens_per_pass=data[f"{p}_vision_total_tokens_per_pass"].astype(
                        np.int64
                    ),
                )
        return acc


ExtractorFn = Callable[
    [nn.Module, tuple[Any, ...], Any],
    tuple[torch.Tensor, torch.Tensor, torch.Tensor],
]


def _default_synthetic_extractor(
    module: nn.Module,
    _inputs: tuple[Any, ...],
    _output: Any,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Read `(last_topk_idx, last_topk_weights, last_expert_norms)` exposed by MoE modules."""
    idx = getattr(module, "last_topk_idx", None)
    weights = getattr(module, "last_topk_weights", None)
    norms = getattr(module, "last_expert_norms", None)
    if idx is None or weights is None or norms is None:
        raise RuntimeError(
            f"Module {type(module).__name__} does not expose "
            "`last_topk_idx`, `last_topk_weights`, and `last_expert_norms`. "
            "Supply a custom `extractor` for third-party model implementations."
        )
    return idx, weights, norms


class PassStratifiedProfiler:
    """Context manager attaching pass-stratified forward hooks to looped-MoE layers."""

    def __init__(
        self,
        model: nn.Module,
        spec: Inkling2Spec,
        layer_modules: dict[int, nn.Module] | None = None,
        extractor: ExtractorFn | None = None,
    ) -> None:
        self.model = model
        self.spec = spec
        self.accumulator = SaliencyAccumulator(spec)
        self.tracker = LoopPassTracker(spec)
        self._extractor = extractor or _default_synthetic_extractor
        self._layer_modules = layer_modules or self._discover_mlp_modules(model, spec)
        self._handles: list[torch.utils.hooks.RemovableHandle] = []
        self._current_vision_mask: torch.Tensor | None = None

    @staticmethod
    def _discover_mlp_modules(model: nn.Module, spec: Inkling2Spec) -> dict[int, nn.Module]:
        """Find `layers.{L}.mlp` modules in either synthetic or HF Inkling2 models."""
        found: dict[int, nn.Module] = {}
        # Check common attribute paths: model.model.llm.layers, model.llm.layers, model.layers
        candidates: list[Any] = [model]
        for attr in ("model", "llm"):
            next_cands: list[Any] = []
            for c in candidates:
                if hasattr(c, attr):
                    next_cands.append(getattr(c, attr))
            candidates.extend(next_cands)

        for cand in candidates:
            layers = getattr(cand, "layers", None)
            if layers is not None and len(layers) == spec.num_hidden_layers:
                for i, layer in enumerate(layers):
                    if hasattr(layer, "mlp"):
                        found[i] = layer.mlp
                if len(found) == spec.num_hidden_layers:
                    return found

        raise ValueError(
            f"Could not discover {spec.num_hidden_layers} `.mlp` layer modules on "
            f"{type(model).__name__}. Pass `layer_modules` explicitly."
        )

    def set_vision_token_mask(self, mask: torch.Tensor | None) -> None:
        """Set the `[batch, seq]` or `[n_tokens]` boolean vision mask for the next forward."""
        self._current_vision_mask = mask

    def reset_pass_tracker(self) -> None:
        """Reset loop pass counters before a new forward call."""
        self.tracker.reset()

    def attach(self) -> None:
        """Register forward hooks on all physical MoE layers."""
        if self._handles:
            return
        for layer_idx, mlp_mod in sorted(self._layer_modules.items()):

            def _make_hook(l_idx: int) -> Callable[[nn.Module, tuple[Any, ...], Any], None]:
                def _hook(mod: nn.Module, inputs: tuple[Any, ...], output: Any) -> None:
                    pass_idx = self.tracker.next_pass(l_idx)
                    idx, weights, norms = self._extractor(mod, inputs, output)
                    self.accumulator.update(
                        layer_idx=l_idx,
                        pass_idx=pass_idx,
                        topk_indices=idx,
                        topk_weights=weights,
                        expert_output_norms=norms,
                        vision_token_mask=self._current_vision_mask,
                    )

                return _hook

            handle = mlp_mod.register_forward_hook(_make_hook(layer_idx))
            self._handles.append(handle)

    def remove(self) -> None:
        """Detach all registered hooks cleanly."""
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def __enter__(self) -> PassStratifiedProfiler:
        self.attach()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.remove()
