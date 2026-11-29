"""Publication-quality matplotlib figure generators for `docs/figures/`."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def plot_ablation_bar(
    ablation_json: Path,
    output_png: Path,
    capabilities_json: Path | None = None,
) -> Path:
    """Plot Mean KLD and Top-1 Agreement across Freq-Only, Pooled REAP, and LA-REAP variants.

    Excludes the rejected 10-epoch overfit experiment (`la_reap_hybrid_64e_tier1_healed_disk`)
    and appends the released 1-epoch Tier-1 winner from `capabilities_json` when supplied.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    raw_rows: list[dict[str, Any]] = json.loads(ablation_json.read_text(encoding="utf-8"))
    rows = [r for r in raw_rows if r.get("variant_name") != "la_reap_hybrid_64e_tier1_healed_disk"]
    if capabilities_json is not None and capabilities_json.exists():
        caps = json.loads(capabilities_json.read_text(encoding="utf-8"))
        final_metrics = caps.get("final_distributional_metrics")
        if isinstance(final_metrics, dict):
            rows.append(final_metrics)

    label_map = {
        "freq_only_64e": "Freq-Only (64E)",
        "pooled_reap_mean_64e": "Pooled REAP Mean (Std REAP)",
        "pooled_reap_mass_64e": "Pooled REAP Mass",
        "la_reap_mean_64e": "LA-REAP Mean",
        "la_reap_mass_64e": "LA-REAP Mass",
        "la_reap_max_only_64e": "LA-REAP Max-Only",
        "la_reap_hybrid_64e": "LA-REAP Hybrid (In-Mem)",
        "la_reap_hybrid_64e_tier0_disk": "LA-REAP Hybrid Tier-0 (Disk)",
        "LA-REAP-64E-tier1_1epoch_step40_disk": "LA-REAP + Tier-1 1-Ep (Released)",
    }
    names = [label_map.get(str(r["variant_name"]), str(r["variant_name"])) for r in rows]
    klds = [float(r["mean_kld"]) for r in rows]
    top1 = [float(r["top1_agreement"]) * 100.0 for r in rows]

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.0), dpi=180)
    colors: list[str] = []
    for r in rows:
        vn = str(r["variant_name"]).lower()
        if "tier1_1epoch" in vn:
            colors.append("#059669")  # Emerald highlight for released winner
        elif "la_reap" in vn:
            colors.append("#2563eb")
        else:
            colors.append("#94a3b8")

    bars0 = axes[0].barh(names, klds, color=colors)
    axes[0].set_xlabel("Mean Forward KL-Divergence (lower is better)")
    axes[0].set_title("Distributional Fidelity (KLD ↓)")
    axes[0].set_xlim(0, max(klds) * 1.18)
    axes[0].invert_yaxis()
    axes[0].grid(axis="x", alpha=0.3)
    for bar, val in zip(bars0, klds, strict=True):
        axes[0].text(
            val + 0.015,
            bar.get_y() + bar.get_height() / 2.0,
            f"{val:.4f}",
            va="center",
            fontsize=8.5,
        )

    bars1 = axes[1].barh(names, top1, color=colors)
    axes[1].set_xlabel("Top-1 Token Agreement vs Unpruned (%)")
    axes[1].set_title("Top-1 Token Agreement (↑)")
    axes[1].set_xlim(60, max(top1) + 3.5)
    axes[1].invert_yaxis()
    axes[1].grid(axis="x", alpha=0.3)
    for bar, val in zip(bars1, top1, strict=True):
        axes[1].text(
            val + 0.25,
            bar.get_y() + bar.get_height() / 2.0,
            f"{val:.2f}%",
            va="center",
            fontsize=8.5,
        )

    fig.tight_layout()
    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(output_png))
    plt.close(fig)
    return output_png


def plot_cross_pass_specialization(cross_pass_json: Path, output_png: Path) -> Path:
    """Plot Loop Core cross-pass cosine similarity and Top-32 Jaccard overlap (highlighting L17 cliff)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data: dict[str, dict[str, float]] = json.loads(cross_pass_json.read_text(encoding="utf-8"))
    layers = sorted(int(k) for k in data)
    x_labels = [f"L{layer}" for layer in layers]
    x = list(range(len(layers)))

    cos_01 = [data[str(layer)]["cos_p0_p1"] for layer in layers]
    cos_12 = [data[str(layer)]["cos_p1_p2"] for layer in layers]
    cos_02 = [data[str(layer)]["cos_p0_p2"] for layer in layers]

    jac_01 = [data[str(layer)]["jaccard_top32_p0_p1"] * 100.0 for layer in layers]
    jac_12 = [data[str(layer)]["jaccard_top32_p1_p2"] * 100.0 for layer in layers]
    jac_02 = [data[str(layer)]["jaccard_top32_p0_p2"] * 100.0 for layer in layers]

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.8), dpi=180)

    # Left panel: Cosine Similarity across L6..L17
    axes[0].plot(x, cos_01, marker="o", linewidth=2, label="Pass 0 vs Pass 1")
    axes[0].plot(x, cos_12, marker="s", linewidth=2, label="Pass 1 vs Pass 2")
    axes[0].plot(x, cos_02, marker="^", linewidth=2.2, label="Pass 0 vs Pass 2")
    axes[0].axvspan(len(layers) - 1.4, len(layers) - 0.6, color="#fee2e2", alpha=0.6)
    axes[0].annotate(
        f"L17 exit cliff\ncos = {cos_02[-1]:.3f}",
        xy=(len(layers) - 1, cos_02[-1]),
        xytext=(len(layers) - 4.4, 0.28),
        arrowprops={"arrowstyle": "->", "color": "#b91c1c", "lw": 1.3},
        fontsize=8.5,
        color="#991b1b",
        fontweight="bold",
    )
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(x_labels)
    axes[0].set_ylim(0.0, 1.08)
    axes[0].set_ylabel("Cosine Similarity of Normalized Saliency")
    axes[0].set_title("Loop Core Cross-Pass Saliency Cosine Similarity (L6-L17)")
    axes[0].grid(alpha=0.3)
    axes[0].legend(loc="lower left")

    # Right panel: Top-32 Expert Jaccard Overlap (explicitly spotlighting L6, L12, L16, L17)
    axes[1].plot(x, jac_01, marker="o", linewidth=2, label="Pass 0 vs Pass 1")
    axes[1].plot(x, jac_12, marker="s", linewidth=2, label="Pass 1 vs Pass 2")
    axes[1].plot(x, jac_02, marker="^", linewidth=2.2, label="Pass 0 vs Pass 2")
    axes[1].axvspan(len(layers) - 1.4, len(layers) - 0.6, color="#fee2e2", alpha=0.6)
    axes[1].annotate(
        f"L17 Pass 0 vs 2:\n{jac_02[-1]:.1f}% Top-32 overlap",
        xy=(len(layers) - 1, jac_02[-1]),
        xytext=(len(layers) - 5.6, 8.0),
        arrowprops={"arrowstyle": "->", "color": "#b91c1c", "lw": 1.3},
        fontsize=8.5,
        color="#991b1b",
        fontweight="bold",
    )
    axes[1].annotate(
        f"L6 entry:\n{jac_02[0]:.1f}%",
        xy=(0, jac_02[0]),
        xytext=(0.7, 16.0),
        arrowprops={"arrowstyle": "->", "color": "#1d4ed8", "lw": 1.1},
        fontsize=8.0,
        color="#1e3a8a",
    )
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(x_labels)
    axes[1].set_ylim(0.0, 100.0)
    axes[1].set_ylabel("Top-32 Expert Jaccard Overlap (%)")
    axes[1].set_title("Top-32 Retained Expert Overlap Across Passes (L17 Cliff)")
    axes[1].grid(alpha=0.3)
    axes[1].legend(loc="upper right")

    fig.tight_layout()
    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(output_png))
    plt.close(fig)
    return output_png


def plot_dspark_speedup(dspark_summary_json: Path, output_png: Path) -> Path:
    """Plot DSpark decode tok/s across workloads and draft-max settings."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs: list[dict[str, Any]] = json.loads(dspark_summary_json.read_text(encoding="utf-8"))
    if not runs:
        raise ValueError("No DSpark runs in summary JSON")

    workloads = list(runs[0]["workloads"].keys())
    fig, ax = plt.subplots(figsize=(10, 4.8), dpi=180)
    x = list(range(len(workloads)))
    width = 0.8 / max(len(runs), 1)

    max_val = 0.0
    for idx, run in enumerate(runs):
        vals = [float(run["workloads"][w]["decode_tok_s"]) for w in workloads]
        max_val = max(max_val, max(vals, default=0.0))
        offsets = [xi + (idx - (len(runs) - 1) / 2.0) * width for xi in x]
        ax.bar(offsets, vals, width=width, label=str(run["label"]))

    ax.set_xticks(x)
    ax.set_xticklabels(workloads)
    ax.set_ylim(0, max_val * 1.18 if max_val > 0 else 60)
    ax.set_ylabel("Decode Throughput (tok/s)")
    ax.set_title("RTX 3060 12 GB — DSpark Speculative Decoding Speedup (100% VRAM Fit)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(ncol=len(runs), loc="upper center", frameon=True)
    fig.tight_layout()
    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(output_png))
    plt.close(fig)
    return output_png


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate publication plots in docs/figures/")
    parser.add_argument("--ablations", type=Path, default=None)
    parser.add_argument("--capabilities", type=Path, default=None)
    parser.add_argument("--cross-pass", type=Path, default=None)
    parser.add_argument("--dspark", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("docs/figures"))
    args = parser.parse_args()
    if args.ablations is not None and args.ablations.exists():
        print(
            "Saved:",
            plot_ablation_bar(
                args.ablations,
                args.out_dir / "ablation_kld_top1.png",
                capabilities_json=args.capabilities,
            ),
        )
    if args.cross_pass is not None and args.cross_pass.exists():
        print(
            "Saved:",
            plot_cross_pass_specialization(
                args.cross_pass, args.out_dir / "pass_saliency_heatmap.png"
            ),
        )
    if args.dspark is not None and args.dspark.exists():
        print("Saved:", plot_dspark_speedup(args.dspark, args.out_dir / "dspark_speedup.png"))


if __name__ == "__main__":
    main()
