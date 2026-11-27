"""LA-REAP, Pooled REAP, and Frequency-Only saliency scoring & modality-protected selection."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from inkling_prune.saliency.hooks import LayerPassStats, SaliencyAccumulator

PruningMethod = Literal["freq_only", "pooled_reap", "la_reap"]
SaliencyVariant = Literal["frequency", "mean", "total_mass", "hybrid"]


@dataclass(frozen=True)
class SaliencyConfig:
    """Hyperparameters governing expert saliency computation and selection."""

    target_experts: int = 64
    method: PruningMethod = "la_reap"
    saliency_variant: SaliencyVariant = "hybrid"
    alpha: float = 0.5
    pass_weights: tuple[float, ...] = (0.25, 0.35, 0.40)
    min_token_floor: int = 1
    vision_floor_ratio: float = 0.15
    vision_floor_layers: tuple[int, ...] = (0, 1, 2, 3, 4, 5)
    eps: float = 1e-12


@dataclass(frozen=True)
class LayerSelection:
    """Per-layer saliency scores and deterministic ascending `keep_indices`."""

    layer_idx: int
    n_original_experts: int
    target_experts: int
    keep_indices: list[int]
    pruned_indices: list[int]
    scores: list[float]
    per_pass_normalized: list[list[float]]
    vision_protected_indices: list[int] = field(default_factory=list)


@dataclass
class ExpertSelectionPlan:
    """Complete model-wide pruning selection plan across all physical layers."""

    config: SaliencyConfig
    layers: dict[int, LayerSelection]

    def keep_map(self) -> dict[int, list[int]]:
        """Return `{layer_idx: sorted_keep_indices}`."""
        return {l_idx: sel.keep_indices for l_idx, sel in sorted(self.layers.items())}


def _raw_variant_score(
    weighted_sum: np.ndarray,
    counts: np.ndarray,
    total_tokens: int,
    variant: SaliencyVariant,
    min_token_floor: int,
) -> np.ndarray:
    """Compute per-expert score vector for one pass or pooled slice."""
    active = counts >= max(1, min_token_floor)
    denom_tokens = max(int(total_tokens), 1)
    safe_counts = np.maximum(counts, 1)

    if variant == "frequency":
        scores = counts.astype(np.float64) / float(denom_tokens)
    elif variant == "mean":
        scores = np.where(active, weighted_sum / safe_counts, 0.0)
    elif variant == "total_mass":
        scores = np.where(active, weighted_sum / float(denom_tokens), 0.0)
    elif variant == "hybrid":
        mean_s = np.where(active, weighted_sum / safe_counts, 0.0)
        mass_s = np.where(active, weighted_sum / float(denom_tokens), 0.0)
        scores = np.sqrt(np.maximum(mean_s * mass_s, 0.0))
    else:
        raise ValueError(f"Unknown saliency_variant: {variant}")

    return np.nan_to_num(scores, nan=0.0, posinf=0.0, neginf=0.0)


def _normalize_scores(vec: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Normalize a nonnegative expert score vector by its mean so passes are comparable."""
    mean_val = float(np.mean(vec))
    if mean_val <= eps:
        return np.zeros_like(vec, dtype=np.float64)
    return vec / (mean_val + eps)


def compute_layer_scores(
    stats: LayerPassStats,
    cfg: SaliencyConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute final composite expert scores and per-pass normalized scores for one layer.

    Returns:
        `(composite_scores [E], per_pass_normalized [P, E])`
    """
    n_passes = stats.n_passes
    n_experts = stats.n_experts

    if cfg.method == "freq_only":
        pooled_counts = stats.token_counts.sum(axis=0)
        pooled_tokens = int(stats.total_tokens_per_pass.sum())
        raw = _raw_variant_score(
            stats.weighted_norm_sum.sum(axis=0),
            pooled_counts,
            pooled_tokens,
            variant="frequency",
            min_token_floor=cfg.min_token_floor,
        )
        norm = _normalize_scores(raw, cfg.eps)
        per_pass = np.zeros((n_passes, n_experts), dtype=np.float64)
        for p in range(n_passes):
            per_pass[p] = _normalize_scores(
                _raw_variant_score(
                    stats.weighted_norm_sum[p],
                    stats.token_counts[p],
                    int(stats.total_tokens_per_pass[p]),
                    variant="frequency",
                    min_token_floor=cfg.min_token_floor,
                ),
                cfg.eps,
            )
        return norm, per_pass

    if cfg.method == "pooled_reap":
        pooled_sum = stats.weighted_norm_sum.sum(axis=0)
        pooled_counts = stats.token_counts.sum(axis=0)
        pooled_tokens = int(stats.total_tokens_per_pass.sum())
        raw = _raw_variant_score(
            pooled_sum,
            pooled_counts,
            pooled_tokens,
            variant=cfg.saliency_variant,
            min_token_floor=cfg.min_token_floor,
        )
        norm = _normalize_scores(raw, cfg.eps)
        per_pass = np.zeros((n_passes, n_experts), dtype=np.float64)
        for p in range(n_passes):
            per_pass[p] = _normalize_scores(
                _raw_variant_score(
                    stats.weighted_norm_sum[p],
                    stats.token_counts[p],
                    int(stats.total_tokens_per_pass[p]),
                    variant=cfg.saliency_variant,
                    min_token_floor=cfg.min_token_floor,
                ),
                cfg.eps,
            )
        return norm, per_pass

    if cfg.method != "la_reap":
        raise ValueError(f"Unknown pruning method: {cfg.method}")

    # Pass-stratified LA-REAP
    per_pass = np.zeros((n_passes, n_experts), dtype=np.float64)
    for p in range(n_passes):
        raw_p = _raw_variant_score(
            stats.weighted_norm_sum[p],
            stats.token_counts[p],
            int(stats.total_tokens_per_pass[p]),
            variant=cfg.saliency_variant,
            min_token_floor=cfg.min_token_floor,
        )
        per_pass[p] = _normalize_scores(raw_p, cfg.eps)

    if n_passes == 1:
        return per_pass[0].copy(), per_pass

    if len(cfg.pass_weights) == n_passes:
        weights = np.asarray(cfg.pass_weights, dtype=np.float64)
        weights = weights / max(float(weights.sum()), cfg.eps)
    else:
        weights = np.full((n_passes,), 1.0 / n_passes, dtype=np.float64)

    max_across_passes = np.max(per_pass, axis=0)
    weighted_mean = np.tensordot(weights, per_pass, axes=([0], [0]))
    composite = cfg.alpha * max_across_passes + (1.0 - cfg.alpha) * weighted_mean
    return composite, per_pass


def _select_vision_protected(
    stats: LayerPassStats,
    cfg: SaliencyConfig,
) -> list[int]:
    """Identify top-m vision-critical experts for Prelude layers when vision tokens exist."""
    if cfg.vision_floor_ratio <= 0.0 or stats.layer_idx not in cfg.vision_floor_layers:
        return []
    total_vis = int(stats.vision_total_tokens_per_pass.sum())
    if total_vis == 0:
        return []

    quota = int(math.floor(cfg.target_experts * cfg.vision_floor_ratio))
    if quota <= 0:
        return []

    vis_scores = _raw_variant_score(
        stats.vision_weighted_norm_sum.sum(axis=0),
        stats.vision_token_counts.sum(axis=0),
        total_vis,
        variant=cfg.saliency_variant if cfg.saliency_variant != "frequency" else "total_mass",
        min_token_floor=1,
    )
    # Only protect experts that actually fired on vision tokens
    nonzero = [i for i in range(stats.n_experts) if vis_scores[i] > 0.0]
    nonzero.sort(key=lambda i: (-float(vis_scores[i]), i))
    return sorted(nonzero[:quota])


def select_experts_for_model(
    accumulator: SaliencyAccumulator,
    cfg: SaliencyConfig,
) -> ExpertSelectionPlan:
    """Compute deterministic per-layer `keep_indices` (ascending order) for all 24 layers."""
    if not (1 <= cfg.target_experts <= accumulator.spec.n_routed_experts):
        raise ValueError(
            f"target_experts={cfg.target_experts} must be in [1, {accumulator.spec.n_routed_experts}]"
        )
    if cfg.target_experts < accumulator.spec.num_experts_per_tok:
        raise ValueError(
            f"target_experts={cfg.target_experts} < num_experts_per_tok="
            f"{accumulator.spec.num_experts_per_tok}"
        )

    selections: dict[int, LayerSelection] = {}
    for layer_idx in range(accumulator.spec.num_hidden_layers):
        stats = accumulator.layers[layer_idx]
        scores, per_pass = compute_layer_scores(stats, cfg)
        protected = _select_vision_protected(stats, cfg)

        # Deterministic ranking: primary descending score, tie-break ascending expert ID
        ranked = sorted(
            range(stats.n_experts),
            key=lambda e: (-float(scores[e]), e),
        )
        chosen: set[int] = set(protected)
        for e in ranked:
            if len(chosen) >= cfg.target_experts:
                break
            chosen.add(e)

        keep_indices = sorted(chosen)
        pruned_indices = [e for e in range(stats.n_experts) if e not in chosen]

        selections[layer_idx] = LayerSelection(
            layer_idx=layer_idx,
            n_original_experts=stats.n_experts,
            target_experts=cfg.target_experts,
            keep_indices=keep_indices,
            pruned_indices=pruned_indices,
            scores=[float(x) for x in scores.tolist()],
            per_pass_normalized=[[float(v) for v in row] for row in per_pass.tolist()],
            vision_protected_indices=protected,
        )

    return ExpertSelectionPlan(config=cfg, layers=selections)
