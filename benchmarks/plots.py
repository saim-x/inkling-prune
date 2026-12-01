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


def plot_sparsity_cliff_curve(sparsity_json: Path, output_png: Path) -> Path:
    """Plot 128E -> 96E -> 80E -> 64E general sparsity cliff vs unpruned UD-IQ2_XXS reference."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data: dict[str, Any] = json.loads(sparsity_json.read_text(encoding="utf-8"))
    curve: list[dict[str, Any]] = sorted(
        data["curve"], key=lambda r: int(r["experts"]), reverse=True
    )
    ud_ref = data.get("ud_iq2_xxs_reference", {})

    experts = [int(r["experts"]) for r in curve]
    x_labels = [f"{e}E\n({round((1 - e / 128) * 100)}%)" for e in experts]
    x = list(range(len(experts)))

    klds = [float(r["distributional"]["mean_kld"]) for r in curve]
    ppls = [float(r["distributional"]["student_perplexity"]) for r in curve]
    arc = [float(r["arc_challenge"]["accuracy"]) * 100.0 for r in curve]
    mmlu = [float(r["mmlu_pro"]["accuracy"]) * 100.0 for r in curve]

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.9), dpi=180)

    # Left panel: KLD & WikiText-2 PPL cliff
    ax0 = axes[0]
    ln1 = ax0.plot(x, klds, marker="o", linewidth=2.4, color="#2563eb", label="Mean Forward KLD ↓")
    ax0.set_xticks(x)
    ax0.set_xticklabels(x_labels)
    ax0.set_ylabel("Mean Forward KLD (lower is better)", color="#1d4ed8")
    ax0.set_ylim(0, max(klds) * 1.22 if max(klds) > 0 else 1.0)
    ax0.grid(alpha=0.3)
    for xi, val in zip(x, klds, strict=True):
        ax0.annotate(
            f"{val:.3f}",
            (xi, val),
            textcoords="offset points",
            xytext=(0, 7),
            ha="center",
            fontsize=8.5,
            color="#1d4ed8",
        )

    ax0_r = ax0.twinx()
    ln2 = ax0_r.plot(
        x,
        ppls,
        marker="s",
        linestyle="--",
        linewidth=2.0,
        color="#dc2626",
        label="WikiText-2 PPL ↓",
    )
    ax0_r.set_ylabel("WikiText-2 Perplexity (lower is better)", color="#b91c1c")
    ax0_r.set_ylim(min(ppls) * 0.9, max(ppls) * 1.12)
    lns = ln1 + ln2
    ax0.legend(lns, [line.get_label() for line in lns], loc="upper left")
    ax0.set_title("Distributional Fidelity Across Expert Sparsity (128E → 64E)")

    # Right panel: ARC-Challenge & MMLU-Pro vs Unpruned 2-bit UD-IQ2_XXS dashed line
    ax1 = axes[1]
    ax1.plot(
        x, arc, marker="o", linewidth=2.4, color="#059669", label="LA-REAP ARC-Challenge (250)"
    )
    ax1.plot(
        x, mmlu, marker="^", linewidth=2.4, color="#7c3aed", label="LA-REAP MMLU-Pro 10-way (200)"
    )
    if ud_ref.get("arc_challenge_accuracy"):
        ud_arc = float(ud_ref["arc_challenge_accuracy"]) * 100.0
        ax1.axhline(
            ud_arc,
            linestyle="--",
            linewidth=1.5,
            color="#047857",
            alpha=0.75,
            label=f"Unpruned 128E UD-IQ2_XXS ARC-C ({ud_arc:.1f}%)",
        )
    if ud_ref.get("mmlu_pro_accuracy"):
        ud_mp = float(ud_ref["mmlu_pro_accuracy"]) * 100.0
        ax1.axhline(
            ud_mp,
            linestyle=":",
            linewidth=1.6,
            color="#6d28d9",
            alpha=0.8,
            label=f"Unpruned 128E UD-IQ2_XXS MMLU-Pro ({ud_mp:.1f}%)",
        )
    for xi, av, mv in zip(x, arc, mmlu, strict=True):
        ax1.annotate(
            f"{av:.1f}%",
            (xi, av),
            textcoords="offset points",
            xytext=(0, -14),
            ha="center",
            fontsize=8.2,
            color="#065f46",
        )
        ax1.annotate(
            f"{mv:.1f}%",
            (xi, mv),
            textcoords="offset points",
            xytext=(0, 7),
            ha="center",
            fontsize=8.2,
            color="#5b21b6",
        )
    ax1.set_xticks(x)
    ax1.set_xticklabels(x_labels)
    ax1.set_ylim(0, 105)
    ax1.set_ylabel("Zero-Shot Accuracy (%)")
    ax1.set_title("General Knowledge Cliff vs Unpruned 2-Bit (8.49 GB)")
    ax1.grid(alpha=0.3)
    ax1.legend(loc="center left", fontsize=8.0)

    fig.tight_layout()
    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(output_png))
    plt.close(fig)
    return output_png


def plot_pareto_12gb_coding(pareto_json: Path, output_png: Path) -> Path:
    """Plot RTX 3060 12 GB Pareto frontier: Peak VRAM & DSpark tok/s vs HumanEval / MBPP."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data: dict[str, Any] = json.loads(pareto_json.read_text(encoding="utf-8"))
    models: list[dict[str, Any]] = data["models"]

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.0), dpi=180)

    # Left panel: Model Size (GB) vs Full HumanEval (164) & MBPP (100) Direct Pass@1
    ax0 = axes[0]
    palette = {
        "UD-Q4_K_XL": "#64748b",
        "UD-IQ2_XXS": "#d97706",
        "LA-REAP-64E (General)": "#2563eb",
        "LA-REAP-64E-Coder (IQ4_XS)": "#059669",
        "LA-REAP-64E-Coder (LA-Q4_Mix)": "#0d9488",
    }
    ax0.axvspan(0, 9.2, color="#ecfdf5", alpha=0.55, label="Fits 100% in RTX 3060 12 GB + DSpark")
    for m in models:
        lbl = str(m["label"])
        col = palette.get(lbl, "#334155")
        sz = float(m["size_gb"])
        he = float(m["humaneval_direct_pct"])
        ax0.scatter([sz], [he], s=140, color=col, edgecolors="#0f172a", linewidth=1.1, zorder=5)
        ax0.annotate(
            f"{lbl}\n({sz:.2f} GB, {he:.1f}%)",
            (sz, he),
            textcoords="offset points",
            xytext=(float(m.get("dx", 8)), float(m.get("dy", 6))),
            fontsize=8.2,
            color=col,
            fontweight="bold" if "Coder" in lbl else "normal",
        )
    max_sz = max(float(m["size_gb"]) for m in models)
    ax0.set_xlabel("GGUF Model Size on Disk (GB)")
    ax0.set_ylabel("HumanEval-164 Direct Pass@1 (%)")
    ax0.set_title("12 GB Coding Frontier: Footprint vs Direct Coding Accuracy")
    ax0.set_xlim(7.0, 19.5 if max_sz > 12.0 else max(max_sz + 2.8, 11.4))
    ax0.set_ylim(0, max(float(m["humaneval_direct_pct"]) for m in models) + 12)
    ax0.grid(alpha=0.3)
    ax0.legend(loc="lower right", fontsize=8.2)

    # Right panel: RTX 3060 12 GB Native Models — DSpark Mean tok/s vs Peak VRAM (MiB)
    ax1 = axes[1]
    native_models = [m for m in models if m.get("rtx3060_dspark_tok_s") is not None]
    names = [str(m["short_label"]) for m in native_models]
    tok_s = [float(m["rtx3060_dspark_tok_s"]) for m in native_models]
    vram = [float(m["rtx3060_vram_16k_mib"]) for m in native_models]
    cols = [palette.get(str(m["label"]), "#2563eb") for m in native_models]

    x = list(range(len(names)))
    bars = ax1.bar(x, tok_s, color=cols, width=0.52, edgecolor="#0f172a", linewidth=0.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, fontsize=8.5)
    ax1.set_ylabel("RTX 3060 12 GB + DSpark Mean Decode (tok/s)")
    ax1.set_ylim(0, max(tok_s) * 1.24 if tok_s else 65)
    ax1.set_title("RTX 3060 12 GB Native: DSpark Speed & 16K VRAM Footprint")
    ax1.grid(axis="y", alpha=0.3)
    for bar, ts, vr in zip(bars, tok_s, vram, strict=True):
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            ts + 1.0,
            f"{ts:.1f} tok/s\n({vr:.0f} MiB)",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
        )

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
    parser.add_argument("--sparsity-curve", type=Path, default=None)
    parser.add_argument("--pareto-coding", type=Path, default=None)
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
    if args.sparsity_curve is not None and args.sparsity_curve.exists():
        print(
            "Saved:",
            plot_sparsity_cliff_curve(
                args.sparsity_curve, args.out_dir / "sparsity_cliff_curve.png"
            ),
        )
    if args.pareto_coding is not None and args.pareto_coding.exists():
        print(
            "Saved:",
            plot_pareto_12gb_coding(args.pareto_coding, args.out_dir / "pareto_12gb_coding.png"),
        )


if __name__ == "__main__":
    main()
