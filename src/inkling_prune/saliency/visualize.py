"""Visualization utilities for LA-REAP pass-stratified routing and specialization plots."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from inkling_prune.saliency.hooks import SaliencyAccumulator
from inkling_prune.saliency.metrics import SaliencyConfig, compute_layer_scores


def compute_cross_pass_similarity(
    accumulator: SaliencyAccumulator,
    cfg: SaliencyConfig | None = None,
    top_k: int = 32,
) -> dict[int, dict[str, float]]:
    """Compute pairwise cosine similarity and top-k Jaccard overlap across passes in core layers."""
    cfg = cfg or SaliencyConfig(target_experts=max(1, accumulator.spec.n_routed_experts // 2))
    results: dict[int, dict[str, float]] = {}

    for layer_idx in range(accumulator.spec.core_start, accumulator.spec.core_end):
        stats = accumulator.layers[layer_idx]
        _, per_pass = compute_layer_scores(stats, cfg)
        if per_pass.shape[0] < 2:
            continue
        k = min(top_k, per_pass.shape[1])
        layer_metrics: dict[str, float] = {}
        for p1 in range(per_pass.shape[0]):
            for p2 in range(p1 + 1, per_pass.shape[0]):
                v1, v2 = per_pass[p1], per_pass[p2]
                denom = float(np.linalg.norm(v1) * np.linalg.norm(v2))
                cos = float(np.dot(v1, v2) / denom) if denom > 1e-12 else 0.0
                s1 = set(np.argsort(-v1)[:k].tolist())
                s2 = set(np.argsort(-v2)[:k].tolist())
                jacc = len(s1 & s2) / max(len(s1 | s2), 1)
                layer_metrics[f"cos_p{p1}_p{p2}"] = cos
                layer_metrics[f"jaccard_top{k}_p{p1}_p{p2}"] = jacc
        results[layer_idx] = layer_metrics

    return results


def plot_pass_saliency_heatmap(
    accumulator: SaliencyAccumulator,
    output_path: Path | str,
    cfg: SaliencyConfig | None = None,
) -> Path:
    """Render a publication-quality heatmap of cross-pass expert specialization."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cfg = cfg or SaliencyConfig(target_experts=max(1, accumulator.spec.n_routed_experts // 2))
    sim = compute_cross_pass_similarity(accumulator, cfg=cfg)
    core_layers = sorted(sim.keys())
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), dpi=160)
    if core_layers:
        p01 = [sim[l_idx].get("cos_p0_p1", 0.0) for l_idx in core_layers]
        p12 = [sim[l_idx].get("cos_p1_p2", 0.0) for l_idx in core_layers]
        p02 = [sim[l_idx].get("cos_p0_p2", 0.0) for l_idx in core_layers]

        x = np.arange(len(core_layers))
        axes[0].plot(x, p01, marker="o", label="Pass 0 vs Pass 1")
        axes[0].plot(x, p12, marker="s", label="Pass 1 vs Pass 2")
        axes[0].plot(x, p02, marker="^", label="Pass 0 vs Pass 2")
        axes[0].set_xticks(x)
        axes[0].set_xticklabels([f"L{l_idx}" for l_idx in core_layers])
        axes[0].set_ylim(0.0, 1.05)
        axes[0].set_ylabel("Cosine Similarity of Normalized Saliency")
        axes[0].set_title("Loop Core Cross-Pass Expert Specialization")
        axes[0].grid(alpha=0.3)
        axes[0].legend()

        # Heatmap for middle core layer across passes
        mid_layer = core_layers[len(core_layers) // 2]
        _, per_pass = compute_layer_scores(accumulator.layers[mid_layer], cfg)
        im: Any = axes[1].imshow(per_pass, aspect="auto", cmap="viridis")
        axes[1].set_yticks(range(per_pass.shape[0]))
        axes[1].set_yticklabels([f"Pass {p}" for p in range(per_pass.shape[0])])
        axes[1].set_xlabel("Expert Index")
        axes[1].set_title(f"Normalized Saliency Across Passes (Layer {mid_layer})")
        fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)

    fig.tight_layout()
    fig.savefig(str(out))
    plt.close(fig)
    return out
