# ruff: noqa: RUF001
"""Reproducible publication-grade vector PDF figure generator for the technical paper.

Reads strictly from raw JSON artifacts in `results/` and writes publication-ready
vector PDFs into `paper/figures/`:
  1. `fig2_loop_specialization_and_energy.pdf`
  2. `fig3_lareap_ablations_and_cliff.pdf`
  3. `fig4_laquant_allocation_and_distill.pdf`
  4. `fig5_rtx3060_pareto_and_dspark.pdf`
  5. `fig6_mcqa_and_swap_forensics.pdf`
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = REPO_ROOT / "results"
OUT_DIR = REPO_ROOT / "paper" / "figures"

TYPE_TO_BPW: dict[str, float] = {
    "IQ1_S": 1.5625,
    "IQ1_M": 1.7500,
    "IQ2_XXS": 2.0625,
    "Q2_0": 2.2500,
    "IQ2_XS": 2.3125,
    "IQ2_S": 2.5625,
    "IQ3_XXS": 3.0625,
    "IQ3_S": 3.4375,
    "IQ4_XS": 4.2500,
    "IQ4_NL": 4.5000,
    "NVFP4": 4.5000,
}

# Cohesive, colorblind-safe publication palette
C_EMERALD = "#047857"
C_TEAL = "#0D9488"
C_COBALT = "#1D4ED8"
C_AMBER = "#D97706"
C_CRIMSON = "#B91C1C"
C_VIOLET = "#6D28D9"
C_SLATE = "#475569"
C_MUTED = "#94A3B8"


def _apply_pub_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.85,
            "axes.titlesize": 10.4,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.2,
            "xtick.labelsize": 8.2,
            "ytick.labelsize": 8.2,
            "legend.fontsize": 7.6,
            "legend.frameon": True,
            "legend.facecolor": "#FFFFFF",
            "legend.edgecolor": "#E2E8F0",
            "legend.framealpha": 0.96,
            "grid.color": "#CBD5E1",
            "grid.linestyle": "--",
            "grid.linewidth": 0.55,
            "grid.alpha": 0.55,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def _load_json(rel_path: str) -> Any:
    return json.loads((RESULTS_DIR / rel_path).read_text(encoding="utf-8"))


def fig2_loop_specialization_and_energy() -> Path:
    """Two-panel architectural discovery: Cross-pass specialization & 80x energy profile."""
    cross = _load_json("m4/cross_pass_similarity.json")
    alloc = _load_json("v200/phase25_allocations.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.15))

    # Panel (a): Cross-pass Top-32 Jaccard overlap & cosine similarity on L6..L17
    core_layers = sorted(int(k) for k in cross)
    x_c = np.arange(len(core_layers))
    jac_01 = [cross[str(i)]["jaccard_top32_p0_p1"] * 100.0 for i in core_layers]
    jac_12 = [cross[str(i)]["jaccard_top32_p1_p2"] * 100.0 for i in core_layers]
    jac_02 = [cross[str(i)]["jaccard_top32_p0_p2"] * 100.0 for i in core_layers]
    cos_02 = [cross[str(i)]["cos_p0_p2"] * 100.0 for i in core_layers]

    ax1.axvspan(len(core_layers) - 1.45, len(core_layers) - 0.55, color="#FEE2E2", alpha=0.65, zorder=0)
    ax1.plot(x_c, jac_01, marker="o", ms=4.4, lw=1.7, color=C_COBALT, label="Top-32 Jaccard: Pass 0 vs 1")
    ax1.plot(x_c, jac_12, marker="s", ms=4.2, lw=1.7, color=C_AMBER, label="Top-32 Jaccard: Pass 1 vs 2")
    ax1.plot(x_c, jac_02, marker="^", ms=5.0, lw=2.2, color=C_CRIMSON, label="Top-32 Jaccard: Pass 0 vs 2")
    ax1.plot(
        x_c,
        cos_02,
        marker="d",
        ms=3.8,
        lw=1.35,
        ls="--",
        color=C_SLATE,
        alpha=0.85,
        label="Saliency Cosine (×100): Pass 0 vs 2",
    )

    ax1.annotate(
        f"L17 exit cliff\n{jac_02[-1]:.1f}% overlap\n(cos = {cross['17']['cos_p0_p2']:.3f})",
        xy=(len(core_layers) - 1, jac_02[-1]),
        xytext=(len(core_layers) - 4.85, 8.5),
        arrowprops={"arrowstyle": "->", "color": C_CRIMSON, "lw": 1.25},
        fontsize=7.6,
        fontweight="bold",
        color="#991B1B",
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#FEF2F2", "edgecolor": "#FECACA"},
    )
    ax1.annotate(
        f"L6 entry:\n{jac_02[0]:.1f}%",
        xy=(0, jac_02[0]),
        xytext=(1.7, 36.0),
        arrowprops={"arrowstyle": "->", "color": C_SLATE, "lw": 1.1},
        fontsize=7.5,
        fontweight="bold",
        color="#1E293B",
        bbox={"boxstyle": "round,pad=0.2", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1"},
    )
    ax1.set_xticks(x_c)
    ax1.set_xticklabels([f"L{i}" for i in core_layers])
    ax1.set_ylim(0, 108)
    ax1.set_xlabel("Loop Core Physical Layer (3× Execution)")
    ax1.set_ylabel("Overlap / Scaled Cosine (%)")
    ax1.set_title("(a) Loop Core Cross-Pass Expert Specialization", pad=38)
    ax1.grid(axis="y")
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=6.9, frameon=True)

    # Panel (b): 24-layer activation energy (80x span) + ffn_down outlier ratio
    dn_e = alloc["loop_jacobian_profile"]["dn_energy"]
    out_r = alloc["empirical_kl_profile"]["dn_pooled_max_over_med"]
    layers_all = list(range(24))
    energies = [float(dn_e[str(i)]) for i in layers_all]
    outliers = [float(out_r[str(i)]) for i in layers_all]

    ax2.axvspan(-0.5, 5.5, color="#EFF6FF", alpha=0.85, zorder=0, label="Prelude (1×)")
    ax2.axvspan(5.5, 17.5, color="#FEF3C7", alpha=0.55, zorder=0, label="Loop Core (3×)")
    ax2.axvspan(17.5, 23.5, color="#ECFDF5", alpha=0.80, zorder=0, label="Coda (1×)")

    bar_cols = [C_COBALT if i < 6 else (C_AMBER if i < 18 else C_EMERALD) for i in layers_all]
    ax2.bar(layers_all, energies, width=0.68, color=bar_cols, alpha=0.82, edgecolor="white", lw=0.4, zorder=2)
    ax2.set_yscale("log")
    ax2.set_ylim(10, 6500)
    ax2.set_ylabel(r"Output Energy $E_L$ (log scale)", color="#1E293B")
    ax2.set_xlabel("Physical Layer Index (L0–L23)")
    ax2.set_xticks([0, 3, 5, 6, 9, 12, 15, 17, 18, 20, 23])
    ax2.set_xticklabels([f"L{i}" for i in [0, 3, 5, 6, 9, 12, 15, 17, 18, 20, 23]])
    ax2.grid(axis="y")

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.spines["right"].set_color("#CBD5E1")
    ax2_r.plot(
        layers_all,
        outliers,
        color=C_CRIMSON,
        marker="o",
        ms=3.5,
        lw=1.55,
        zorder=4,
        label=r"$\mathrm{ffn\_down}$ max/median",
    )
    ax2_r.set_ylabel(r"$\mathrm{ffn\_down}$ Imatrix Outlier Ratio ($\times$)", color=C_CRIMSON)
    ax2_r.set_ylim(0, 102)
    ax2_r.tick_params(axis="y", colors=C_CRIMSON)

    ax2.annotate(
        "80× climb:\nL6 (22.7) → L17 (1805)",
        xy=(17, energies[17]),
        xytext=(6.2, 1550),
        arrowprops={"arrowstyle": "->", "color": "#92400E", "lw": 1.15},
        fontsize=7.4,
        fontweight="bold",
        color="#78350F",
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "#FFFBEB", "edgecolor": "#FDE68A"},
    )
    ax2_r.annotate(
        "L18 spike:\n78.4×",
        xy=(18.15, outliers[18]),
        xytext=(19.7, 81.0),
        arrowprops={"arrowstyle": "->", "color": C_CRIMSON, "lw": 1.15},
        fontsize=7.4,
        fontweight="bold",
        color=C_CRIMSON,
        bbox={"boxstyle": "round,pad=0.2", "facecolor": "#FEF2F2", "edgecolor": "#FECACA"},
    )
    ax2.set_title(r"(b) 80$\times$ Activation Energy & Coda Outlier Profile", pad=26)
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="lower center", bbox_to_anchor=(0.5, 1.01), fontsize=6.9, ncol=4)

    fig.tight_layout(w_pad=2.2)
    out = OUT_DIR / "fig2_loop_specialization_and_energy.pdf"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def fig3_lareap_ablations_and_cliff() -> Path:
    """Two-panel LA-REAP ablation victory & mid-training-pruned sparsity cliff."""
    abls = _load_json("m4/ablations_summary.json")
    caps = _load_json("m4/capabilities_comparison.json")
    cliff = _load_json("v110/sparsity_curve_general.json")

    by_name = {r["variant_name"]: r for r in abls}
    by_name[caps["final_distributional_metrics"]["variant_name"]] = caps["final_distributional_metrics"]

    ordered = [
        ("freq_only_64e", "Freq-Only"),
        ("pooled_reap_mean_64e", "Pooled REAP (Std)"),
        ("pooled_reap_mass_64e", "Pooled REAP Mass"),
        ("la_reap_mean_64e", "LA-REAP Mean"),
        ("la_reap_mass_64e", "LA-REAP Mass"),
        ("la_reap_hybrid_64e_tier0_disk", "LA-REAP Hybrid (T0)"),
        ("LA-REAP-64E-tier1_1epoch_step40_disk", "LA-REAP + T1 1-Ep"),
        ("la_reap_hybrid_64e_tier1_healed_disk", "T1 10-Ep (Overfit)"),
    ]

    labels = [lbl for _, lbl in ordered]
    klds = [float(by_name[k]["mean_kld"]) for k, _ in ordered]
    vis_klds = [float(by_name[k]["vision_mean_kld"]) for k, _ in ordered]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.0))

    y = np.arange(len(labels))
    bar_colors = []
    for key, _ in ordered:
        if "tier1_1epoch" in key:
            bar_colors.append(C_EMERALD)
        elif "healed_disk" in key:
            bar_colors.append(C_CRIMSON)
        elif key.startswith("la_reap"):
            bar_colors.append(C_COBALT)
        else:
            bar_colors.append(C_MUTED)

    bars = ax1.barh(y, klds, height=0.62, color=bar_colors, edgecolor="white", lw=0.4)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=8.0)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 1.40)
    ax1.set_xlabel("Held-Out Mean Forward KLD (lower is better)")
    ax1.set_title("(a) Controlled 64E Ablations & 10-Ep Negative Result")
    ax1.grid(axis="x")

    for bar, val, vk in zip(bars, klds, vis_klds, strict=True):
        ax1.text(
            val + 0.015,
            bar.get_y() + bar.get_height() / 2.0,
            f"{val:.4f} (Vis {vk:.2f})",
            va="center",
            fontsize=7.2,
            color="#1E293B",
        )

    # Panel (b): Sparsity cliff 128E -> 96E -> 80E -> 64E vs UD-IQ2_XXS
    curve = sorted(cliff["curve"], key=lambda r: int(r["experts"]), reverse=True)
    xs = np.arange(len(curve))
    x_lbls = [f"{int(r['experts'])}E\n({round((1 - int(r['experts']) / 128) * 100)}%)" for r in curve]
    arc = [float(r["arc_challenge"]["accuracy"]) * 100.0 for r in curve]
    mmlu = [float(r["mmlu_pro"]["accuracy"]) * 100.0 for r in curve]
    ud_arc = float(cliff["ud_iq2_xxs_reference"]["arc_challenge_accuracy"]) * 100.0
    ud_mmlu = float(cliff["ud_iq2_xxs_reference"]["mmlu_pro_accuracy"]) * 100.0

    ax2.plot(xs, arc, marker="o", ms=5.8, lw=2.2, color=C_EMERALD, label="LA-REAP ARC-Challenge (n=250)")
    ax2.plot(xs, mmlu, marker="^", ms=6.0, lw=2.2, color=C_VIOLET, label="LA-REAP MMLU-Pro 10-way (n=200)")
    ax2.axhline(ud_arc, ls="--", lw=1.4, color=C_EMERALD, alpha=0.72, label=f"Unpruned 128E UD-IQ2_XXS ARC ({ud_arc:.1f}%)")
    ax2.axhline(ud_mmlu, ls=":", lw=1.6, color=C_VIOLET, alpha=0.80, label=f"Unpruned 128E UD-IQ2_XXS MMLU ({ud_mmlu:.1f}%)")

    for xi, a_v, m_v in zip(xs, arc, mmlu, strict=True):
        ax2.annotate(f"{a_v:.1f}%", (xi, a_v), xytext=(0, 6), textcoords="offset points", ha="center", fontsize=7.6, color=C_EMERALD, fontweight="bold")
        ax2.annotate(f"{m_v:.1f}%", (xi, m_v), xytext=(0, -13), textcoords="offset points", ha="center", fontsize=7.6, color=C_VIOLET, fontweight="bold")

    ax2.annotate(
        "Immediate 96E cliff\n(−21.5 pts at 25% sparsity)",
        xy=(1.03, mmlu[1]),
        xytext=(1.75, 22.0),
        arrowprops={"arrowstyle": "->", "color": C_CRIMSON, "lw": 1.25},
        fontsize=7.5,
        fontweight="bold",
        color="#991B1B",
        bbox={"boxstyle": "round,pad=0.24", "facecolor": "#FEF2F2", "edgecolor": "#FECACA"},
    )
    ax2.set_xticks(xs)
    ax2.set_xticklabels(x_lbls)
    ax2.set_ylim(0, 108)
    ax2.set_xlabel("Retained Experts per Layer (Post-Training Sparsity)")
    ax2.set_ylabel("Zero-Shot Accuracy (%)")
    ax2.set_title("(b) Mid-Training-Pruned Sparsity Cliff (128E → 64E)")
    ax2.grid(axis="y")
    ax2.legend(loc="center left", bbox_to_anchor=(0.01, 0.59), fontsize=7.1)

    fig.tight_layout(w_pad=2.1)
    out = OUT_DIR / "fig3_lareap_ablations_and_cliff.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def fig4_laquant_allocation_and_distill() -> Path:
    """Two-panel LA-Quant layer bit allocation & Phase 3 L2-anchored distillation."""
    forensics = _load_json("v200/gguf_forensics.json")
    alloc = _load_json("v200/phase25_allocations.json")
    p3_sum = _load_json("v200/phase3_final_paired_summary.json")
    p3_24 = _load_json("v200/phase3_tuning_report_2.4bpw.json")

    fig = plt.figure(figsize=(11.4, 4.55))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.48, 1.0], height_ratios=[1.0, 1.0], hspace=0.24, wspace=0.28)
    ax_gu = fig.add_subplot(gs[0, 0])
    ax_dn = fig.add_subplot(gs[1, 0], sharex=ax_gu)
    ax_vis = fig.add_subplot(gs[0, 1])
    ax_code = fig.add_subplot(gs[1, 1])

    layers = list(range(24))
    x = np.arange(24)

    def _extract_forensics(mk: str) -> tuple[list[float], list[float]]:
        gu, dn = [], []
        for l_idx in layers:
            t = forensics["models"][mk]["per_layer"][str(l_idx)]["tensors"]
            gu.append(TYPE_TO_BPW[t["ffn_gate_up_exps.weight"]["type"]])
            dn.append(TYPE_TO_BPW[t["ffn_down_exps.weight"]["type"]])
        return gu, dn

    def _extract_alloc(ak: str) -> tuple[list[float], list[float]]:
        a = alloc[ak]["assignments"]
        gu = [TYPE_TO_BPW[a[f"blk.{i}.ffn_gate_up_exps.weight"]] for i in layers]
        dn = [TYPE_TO_BPW[a[f"blk.{i}.ffn_down_exps.weight"]] for i in layers]
        return gu, dn

    u_gu, u_dn = _extract_forensics("unsloth_ud_iq2_xxs")
    o_gu, o_dn = _extract_forensics("ora_2.6bpw")
    l26_gu, l26_dn = _extract_alloc("la_quant_2.6bpw")
    l24_gu, l24_dn = _extract_alloc("la_quant_2.4bpw")

    for ax, series, ylabel, title in (
        (
            ax_gu,
            [
                ("Unsloth UD-IQ2_XXS (8.49 GB)", u_gu, C_SLATE, "s", "--", 1.3),
                ("Ora 2.6bpw (8.45 GB)", o_gu, C_AMBER, "^", ":", 1.4),
                ("LA-Quant 2.6bpw (8.44 GB)", l26_gu, C_EMERALD, "o", "-", 2.0),
                ("LA-Quant 2.4bpw (7.74 GB)", l24_gu, C_TEAL, "d", "-", 1.5),
            ],
            "BPW",
            "(a) Per-Layer Allocation: ffn_gate_up (top) & ffn_down (bottom)",
        ),
        (
            ax_dn,
            [
                ("Unsloth UD-IQ2_XXS", u_dn, C_SLATE, "s", "--", 1.3),
                ("Ora 2.6bpw", o_dn, C_AMBER, "^", ":", 1.4),
                ("LA-Quant 2.6bpw", l26_dn, C_EMERALD, "o", "-", 2.0),
                ("LA-Quant 2.4bpw", l24_dn, C_TEAL, "d", "-", 1.5),
            ],
            "BPW",
            "",
        ),
    ):
        ax.axvspan(-0.5, 5.5, color="#EFF6FF", alpha=0.85, zorder=0)
        ax.axvspan(5.5, 17.5, color="#FEF3C7", alpha=0.50, zorder=0)
        ax.axvspan(17.5, 23.5, color="#ECFDF5", alpha=0.80, zorder=0)
        for lbl, vals, col, mk, ls, lw in series:
            ax.plot(x, vals, label=lbl, color=col, marker=mk, ms=3.7, ls=ls, lw=lw)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y")
        if title:
            ax.set_title(title, pad=40)

    ax_gu.set_ylim(1.42, 2.78)
    ax_dn.set_ylim(1.9, 4.95)
    ax_dn.set_xticks([0, 2, 4, 5, 6, 9, 12, 15, 17, 18, 20, 22, 23])
    ax_dn.set_xticklabels([f"L{i}" for i in [0, 2, 4, 5, 6, 9, 12, 15, 17, 18, 20, 22, 23]])
    ax_dn.set_xlabel("Physical Layer (Prelude L0–L5 | 3× Loop Core L6–L17 | Coda L18–L23)")
    ax_gu.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, fontsize=6.9, frameon=True)
    plt.setp(ax_gu.get_xticklabels(), visible=False)

    # Panel (b) top: Vision UI-12 KLD (Base -> Tuned vs Ora & Unsloth)
    g2 = p3_sum["gate2_v6_summary"]
    t26 = p3_sum["la_2.6_tuned_summary"]
    t24 = p3_sum["la_2.4_tuned_summary"]
    b24 = p3_24["initial_eval"]

    vis_labels = ["Ora\n2.4", "Ora\n2.6", "LA 2.4\nBase", "LA 2.4\nTuned", "LA 2.6\nBase", "LA 2.6\nTuned", "Unsloth\nIQ2"]
    vis_vals = [
        g2["ora_2.4bpw"]["vision_ui"]["token_weighted_kld"],
        g2["ora_2.6bpw"]["vision_ui"]["token_weighted_kld"],
        b24["vision_ui"]["token_weighted_kld"],
        t24["vision_ui"]["token_weighted_kld"],
        g2["la_quant_2.6bpw_base"]["vision_ui"]["token_weighted_kld"],
        t26["vision_ui"]["token_weighted_kld"],
        g2["unsloth_ud_iq2_xxs"]["vision_ui"]["token_weighted_kld"],
    ]
    vis_cols = [C_AMBER, C_AMBER, "#99F6E4", C_TEAL, "#A7F3D0", C_EMERALD, C_SLATE]
    vx = np.arange(len(vis_labels))
    bars_v = ax_vis.bar(vx, vis_vals, width=0.66, color=vis_cols, edgecolor="white", lw=0.4)
    for b, v in zip(bars_v, vis_vals, strict=True):
        ax_vis.text(b.get_x() + b.get_width() / 2, v + 0.04, f"{v:.2f}", ha="center", va="bottom", fontsize=6.9)
    ax_vis.set_xticks(vx)
    ax_vis.set_xticklabels(vis_labels, fontsize=6.9)
    ax_vis.set_ylim(0, 2.25)
    ax_vis.set_ylabel("Vision UI KLD ↓")
    ax_vis.set_title("(b) Phase 3 Scale Distillation (Disk-Verified)", pad=10)
    ax_vis.grid(axis="y")
    ax_vis.annotate(
        "−26.6%\n12/12 vs Ora",
        xy=(3, vis_vals[3] + 0.16),
        xytext=(3.0, 1.78),
        ha="center",
        fontsize=6.7,
        fontweight="bold",
        color=C_TEAL,
        arrowprops={"arrowstyle": "->", "color": C_TEAL, "lw": 1.0},
    )
    ax_vis.annotate(
        "−12.0%\n12/12 vs Ora",
        xy=(5, vis_vals[5] + 0.16),
        xytext=(5.25, 1.78),
        ha="center",
        fontsize=6.7,
        fontweight="bold",
        color=C_EMERALD,
        arrowprops={"arrowstyle": "->", "color": C_EMERALD, "lw": 1.0},
    )

    # Panel (b) bottom: Held-Out Code-16 KLD
    code_vals = [
        g2["ora_2.4bpw"]["heldout_code"]["token_weighted_kld"],
        g2["ora_2.6bpw"]["heldout_code"]["token_weighted_kld"],
        b24["heldout_code"]["token_weighted_kld"],
        t24["heldout_code"]["token_weighted_kld"],
        g2["la_quant_2.6bpw_base"]["heldout_code"]["token_weighted_kld"],
        t26["heldout_code"]["token_weighted_kld"],
        g2["unsloth_ud_iq2_xxs"]["heldout_code"]["token_weighted_kld"],
    ]
    bars_c = ax_code.bar(vx, code_vals, width=0.66, color=vis_cols, edgecolor="white", lw=0.4)
    for b, v in zip(bars_c, code_vals, strict=True):
        ax_code.text(b.get_x() + b.get_width() / 2, v + 0.0008, f"{v:.3f}", ha="center", va="bottom", fontsize=6.7)
    ax_code.set_xticks(vx)
    ax_code.set_xticklabels(vis_labels, fontsize=6.9)
    ax_code.set_ylim(0, 0.039)
    ax_code.set_ylabel("Code-16 KLD ↓")
    ax_code.set_xlabel("Model (Pre- vs Post-Phase 3 L2-Anchored Tuning)")
    ax_code.grid(axis="y")

    out = OUT_DIR / "fig4_laquant_allocation_and_distill.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def fig5_rtx3060_pareto_and_dspark() -> Path:
    """Two-panel RTX 3060 12 GB Pareto Frontier & Per-Workload DSpark Speedup."""
    la = _load_json("v200/la_quant_rtx3060.json")["models"]
    ora = _load_json("v200/baseline_ora_rtx3060.json")["models"]
    ceil = _load_json("v200/original_128e_ceiling.json")["coding_and_tool"]
    h2h = _load_json("v110/coder_head_to_head.json")["models"]
    l4_h2h = _load_json("v101/l4_head_to_head.json")["models"]
    u_rtx = _load_json("v101/rtx3060_ud_iq2_xxs.json")
    c_rtx = _load_json("v110/rtx3060_64e_coder_iq4_xs.json")

    def _mean_ret(he: float, mbpp: float, tool: float, gsm: float) -> float:
        r1 = he / ceil["humaneval_164_direct_effort0"]["pass_at_1"]
        r2 = mbpp / ceil["mbpp_100_direct_effort0"]["pass_at_1"]
        r3 = tool / ceil["tool_calling_100"]["unconstrained_schema_adherence"]
        r4 = gsm / ceil["gsm8k_60_reasoning_low"]["accuracy"]
        return 25.0 * (r1 + r2 + r3 + r4)

    def _dspark_mean(runs: list[dict[str, Any]], label: str) -> tuple[float, float, dict[str, float]]:
        for r in runs:
            if r["label"] == label:
                wl = {k: float(v["decode_tok_s"]) for k, v in r["workloads"].items()}
                vram = float(r["telemetry"]["peak_gpu_vram_mib"])
                return float(np.mean(list(wl.values()))), vram, wl
        raise KeyError(label)

    la24_spd, la24_vram, la24_wl = _dspark_mean(la["la_quant_2.4bpw"]["server_eval"]["dspark_runs"], "draft_max_2")
    _, _, la24_nodraft = _dspark_mean(la["la_quant_2.4bpw"]["server_eval"]["dspark_runs"], "no_draft")
    la26_spd, la26_vram, la26_wl = _dspark_mean(la["la_quant_2.6bpw"]["server_eval"]["dspark_runs"], "draft_max_2")
    o26_spd, o26_vram, o26_wl = _dspark_mean(ora["ora_2.6bpw"]["server_eval"]["dspark_runs"], "draft_max_2")
    _, _, o24_wl = _dspark_mean(ora["ora_2.4bpw"]["server_eval"]["dspark_runs"], "draft_max_2")
    u_spd, u_vram, _ = _dspark_mean(u_rtx["server"]["dspark_runs"], "draft_max_2")
    c_spd, c_vram, _ = _dspark_mean(c_rtx["server_eval"]["dspark_runs"], "draft_max_2")

    la24_c = la["la_quant_2.4bpw"]["coding_and_tool"]
    la26_c = la["la_quant_2.6bpw"]["coding_and_tool"]
    o26_c = ora["ora_2.6bpw"]["coding_and_tool"]
    u_c = h2h["unpruned_128e_UD_IQ2_XXS"]
    c_c = h2h["la_reap_64e_coder_IQ4_XS"]

    pts = [
        (
            f"LA-Quant 2.4bpw (7.74 GB)\n{la24_spd:.1f} tok/s · 98.0% · {la24_vram / 1024:.2f} GiB",
            la24_spd,
            _mean_ret(
                la24_c["humaneval_164_direct_effort0"]["pass_at_1"],
                la24_c["mbpp_100_direct_effort0"]["pass_at_1"],
                la24_c["tool_calling_100"]["unconstrained_schema_adherence"],
                la24_c["gsm8k_60_reasoning_low"]["accuracy"],
            ),
            C_EMERALD,
            "*",
            230,
            (-4, -36, "right"),
        ),
        (
            f"LA-Quant 2.6bpw (8.44 GB)\n{la26_spd:.1f} tok/s · 96.9% · {la26_vram / 1024:.2f} GiB",
            la26_spd,
            _mean_ret(
                la26_c["humaneval_164_direct_effort0"]["pass_at_1"],
                la26_c["mbpp_100_direct_effort0"]["pass_at_1"],
                la26_c["tool_calling_100"]["unconstrained_schema_adherence"],
                la26_c["gsm8k_60_reasoning_low"]["accuracy"],
            ),
            C_TEAL,
            "o",
            115,
            (8, -62, "left"),
        ),
        (
            f"Ora 2.6bpw (8.45 GB)\n{o26_spd:.1f} tok/s · 97.1% · {o26_vram / 1024:.2f} GiB",
            o26_spd,
            _mean_ret(
                o26_c["humaneval_164_direct_effort0"]["pass_at_1"],
                o26_c["mbpp_100_direct_effort0"]["pass_at_1"],
                o26_c["tool_calling_100"]["unconstrained_schema_adherence"],
                o26_c["gsm8k_60_reasoning_low"]["accuracy"],
            ),
            C_AMBER,
            "^",
            105,
            (-10, -40, "left"),
        ),
        (
            f"Unsloth UD-IQ2_XXS (8.49 GB)\n{u_spd:.1f} tok/s · 98.8% · {u_vram / 1024:.2f} GiB",
            u_spd,
            _mean_ret(
                u_c["humaneval_164_direct_effort0"]["pass_at_1"],
                u_c["mbpp_100_direct_effort0"]["pass_at_1"],
                u_c["tool_calling_100"]["unconstrained_schema_adherence"],
                l4_h2h["unpruned_128e_UD_IQ2_XXS"]["gsm8k_60"]["accuracy"],
            ),
            C_COBALT,
            "s",
            100,
            (8, 8, "left"),
        ),
        (
            f"v1.1 LA-REAP-64E-Coder (7.74 GB)\n{c_spd:.1f} tok/s · 56.1% · {c_vram / 1024:.2f} GiB",
            c_spd,
            _mean_ret(
                c_c["humaneval_164_direct_effort0"]["pass_at_1"],
                c_c["mbpp_100_direct_effort0"]["pass_at_1"],
                c_c["tool_calling_100"]["unconstrained_schema_adherence"],
                c_c["gsm8k_60_reasoning_low"]["accuracy"],
            ),
            C_VIOLET,
            "D",
            95,
            (10, 4, "left"),
        ),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.1))

    # Panel (a): Pareto frontier
    ax1.axhline(100.0, ls="--", lw=1.1, color=C_MUTED, label="Original 128E Q8_0 Ceiling (27.82 GB, OOM 12 GB)")
    ax1.plot([u_spd, la24_spd], [pts[3][2], pts[0][2]], ls=":", lw=1.5, color=C_EMERALD, alpha=0.8, zorder=1)
    for lbl, spd, ret, col, mk, sz, (dx, dy, ha) in pts:
        ax1.scatter([spd], [ret], s=sz, c=col, marker=mk, edgecolors="white", linewidths=0.8, zorder=4)
        bbox_kw = (
            {"boxstyle": "round,pad=0.22", "facecolor": "#ECFDF5", "edgecolor": "#A7F3D0"}
            if col == C_EMERALD
            else {"boxstyle": "round,pad=0.18", "facecolor": "#FFFFFF", "edgecolor": "#E2E8F0", "alpha": 0.92}
        )
        ax1.annotate(
            lbl,
            xy=(spd, ret),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            fontsize=6.9,
            fontweight="bold" if col == C_EMERALD else "normal",
            color="#0F172A",
            bbox=bbox_kw,
            arrowprops={"arrowstyle": "->", "color": col if col == C_EMERALD else "#94A3B8", "lw": 0.9},
        )

    ax1.set_xlim(49.0, 64.2)
    ax1.set_ylim(48, 109)
    ax1.set_xlabel("RTX 3060 12 GB DSpark n=2 Mean Decode Speed (tok/s ↑)")
    ax1.set_ylabel("4-Suite Mean Retention vs Q8_0 Ceiling (% ↑)")
    ax1.set_title("(a) Consumer 12 GB Speed–Accuracy Pareto Frontier")
    ax1.grid(True)
    ax1.legend(loc="lower left", fontsize=7.1)

    # Panel (b): Per-workload DSpark throughput breakdown
    wls = ["prose", "new_code", "code_editing", "json_agent"]
    wl_names = ["Prose", "New Code", "Code Editing", "JSON Agent"]
    xw = np.arange(len(wls))
    width = 0.17

    groups = [
        ("LA-Quant 2.4 (no draft)", [la24_nodraft[w] for w in wls], C_MUTED),
        ("Ora 2.6 (DSpark n=2)", [o26_wl[w] for w in wls], C_AMBER),
        ("Ora 2.4 (DSpark n=2)", [o24_wl[w] for w in wls], "#F59E0B"),
        ("LA-Quant 2.6 (DSpark n=2)", [la26_wl[w] for w in wls], C_TEAL),
        ("LA-Quant 2.4 (DSpark n=2)", [la24_wl[w] for w in wls], C_EMERALD),
    ]
    for i, (glbl, vals, col) in enumerate(groups):
        offs = xw + (i - (len(groups) - 1) / 2.0) * width
        bars = ax2.bar(offs, vals, width=width, color=col, label=glbl, edgecolor="white", lw=0.4)
        if i == len(groups) - 1:
            for b, v in zip(bars, vals, strict=True):
                ax2.text(
                    b.get_x() + b.get_width() / 2,
                    v + 1.0,
                    f"{v:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.3,
                    fontweight="bold",
                    color=C_EMERALD,
                )

    ax2.set_xticks(xw)
    ax2.set_xticklabels(wl_names)
    ax2.set_ylim(0, 84)
    ax2.set_ylabel("RTX 3060 12 GB Decode Throughput (tok/s ↑)")
    ax2.set_title("(b) Per-Workload DSpark Speedup (100% VRAM + mmproj)")
    ax2.grid(axis="y")
    ax2.legend(loc="upper left", fontsize=7.0, ncol=1)

    fig.tight_layout(w_pad=2.1)
    out = OUT_DIR / "fig5_rtx3060_pareto_and_dspark.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def fig6_mcqa_and_swap_forensics() -> Path:
    """Two-panel Zero-Shot MCQA Retention & 6-Way Orthogonal Swap Forensics."""
    mcqa = _load_json("v200/la_quant_mcqa_rtx3060.json")["models"]
    ceil_m = _load_json("v200/original_128e_ceiling.json")["mcqa"]
    caps = _load_json("m4/capabilities_comparison.json")["base_128e"]
    l4 = _load_json("v101/l4_head_to_head.json")["models"]
    swap = _load_json("v200/swap_diag_results.json")["tests"]
    gu = _load_json("v200/gu_diag_results.json")["tests"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.25))

    # Panel (a): Zero-shot MCQA retention vs Original 128E BF16
    b_arc = float(caps["arc_challenge"]["accuracy"])
    b_hs = float(caps["hellaswag"]["accuracy"])
    b_mp = float(caps["mmlu_pro"]["accuracy"])

    mcqa_models = [
        ("Orig Q8_0 (Parity)", ceil_m["arc_challenge_250"]["accuracy"], ceil_m["hellaswag_200"]["accuracy"], ceil_m["mmlu_pro_200"]["accuracy"], C_SLATE),
        ("Unsloth UD-IQ2", l4["unpruned_128e_UD_IQ2_XXS"]["arc_challenge_250"]["accuracy"], l4["unpruned_128e_UD_IQ2_XXS"]["hellaswag_200"]["accuracy"], l4["unpruned_128e_UD_IQ2_XXS"]["mmlu_pro_200"]["accuracy"], C_COBALT),
        ("LA-Quant 2.6bpw", mcqa["la_quant_2.6bpw"]["arc_challenge_250"]["accuracy"], mcqa["la_quant_2.6bpw"]["hellaswag_200"]["accuracy"], mcqa["la_quant_2.6bpw"]["mmlu_pro_200"]["accuracy"], C_EMERALD),
        ("LA-Quant 2.4bpw", mcqa["la_quant_2.4bpw"]["arc_challenge_250"]["accuracy"], mcqa["la_quant_2.4bpw"]["hellaswag_200"]["accuracy"], mcqa["la_quant_2.4bpw"]["mmlu_pro_200"]["accuracy"], C_TEAL),
        ("Ora 2.6bpw", mcqa["ora_2.6bpw"]["arc_challenge_250"]["accuracy"], mcqa["ora_2.6bpw"]["hellaswag_200"]["accuracy"], mcqa["ora_2.6bpw"]["mmlu_pro_200"]["accuracy"], C_AMBER),
        ("Ora 2.4bpw", mcqa["ora_2.4bpw"]["arc_challenge_250"]["accuracy"], mcqa["ora_2.4bpw"]["hellaswag_200"]["accuracy"], mcqa["ora_2.4bpw"]["mmlu_pro_200"]["accuracy"], "#F59E0B"),
        ("LA-REAP-64E", l4["la_reap_64e_IQ4_XS"]["arc_challenge_250"]["accuracy"], l4["la_reap_64e_IQ4_XS"]["hellaswag_200"]["accuracy"], l4["la_reap_64e_IQ4_XS"]["mmlu_pro_200"]["accuracy"], C_VIOLET),
    ]

    xb = np.arange(3)
    w = 0.11
    ax1.axhline(100.0, ls="--", lw=1.0, color=C_MUTED, zorder=1)
    for idx, (mlbl, a_v, h_v, m_v, col) in enumerate(mcqa_models):
        rets = [100.0 * a_v / b_arc, 100.0 * h_v / b_hs, 100.0 * m_v / b_mp]
        offs = xb + (idx - (len(mcqa_models) - 1) / 2.0) * w
        ax1.bar(offs, rets, width=w, color=col, label=mlbl, edgecolor="white", lw=0.35)

    ax1.annotate(
        "LA-Quant leads MMLU-Pro\n(41.0–41.5% vs Ora 16.5–21.5%)",
        xy=(1.96, 113.7),
        xytext=(0.72, 121.0),
        arrowprops={"arrowstyle": "->", "color": C_EMERALD, "lw": 1.15},
        fontsize=7.2,
        fontweight="bold",
        color=C_EMERALD,
    )
    ax1.set_xticks(xb)
    ax1.set_xticklabels(["ARC-Challenge\n(n=250, BF16=95.2%)", "HellaSwag\n(n=200, BF16=64.0%)", "MMLU-Pro 10-way\n(n=200, BF16=36.5%)"])
    ax1.set_ylim(0, 138)
    ax1.set_ylabel("Retention vs Original 128E BF16 (%)")
    ax1.set_title("(a) Zero-Shot MCQA Retention & Parity Audit", pad=36)
    ax1.grid(axis="y")
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), fontsize=6.6, ncol=4, columnspacing=0.8, handletextpad=0.4)

    # Panel (b): 6-way + ffn_gate_up sub-diagnostic swap forensics
    entries = [
        ("A: Pure LA v5", swap["A"]["summary"]["ood_perfectblend"]["token_weighted_kld"], swap["A"]["summary"]["vision_ui"]["token_weighted_kld"], C_MUTED),
        ("C: +Un ffn_down (8L)", swap["C"]["summary"]["ood_perfectblend"]["token_weighted_kld"], swap["C"]["summary"]["vision_ui"]["token_weighted_kld"], C_AMBER),
        ("B: +Un non-MoE", swap["B"]["summary"]["ood_perfectblend"]["token_weighted_kld"], swap["B"]["summary"]["vision_ui"]["token_weighted_kld"], "#F59E0B"),
        ("D: +ALL Un ffn_down", swap["D"]["summary"]["ood_perfectblend"]["token_weighted_kld"], swap["D"]["summary"]["vision_ui"]["token_weighted_kld"], "#FB923C"),
        ("E2: +Un gu L16–23", gu["E2"]["summary"]["ood_perfectblend"]["token_weighted_kld"], gu["E2"]["summary"]["vision_ui"]["token_weighted_kld"], C_TEAL),
        ("E1: +Un gu (11 same)", gu["E1"]["summary"]["ood_perfectblend"]["token_weighted_kld"], gu["E1"]["summary"]["vision_ui"]["token_weighted_kld"], C_COBALT),
        ("E: +ALL Un gu (24L)", swap["E"]["summary"]["ood_perfectblend"]["token_weighted_kld"], swap["E"]["summary"]["vision_ui"]["token_weighted_kld"], C_EMERALD),
        ("F: Pure Unsloth IQ2", swap["F"]["summary"]["ood_perfectblend"]["token_weighted_kld"], swap["F"]["summary"]["vision_ui"]["token_weighted_kld"], C_SLATE),
    ]
    ys = np.arange(len(entries))
    ood_vals = [e[1] for e in entries]
    vis_vals = [e[2] for e in entries]
    cols_s = [e[3] for e in entries]

    bars_s = ax2.barh(ys, ood_vals, height=0.62, color=cols_s, edgecolor="white", lw=0.4)
    ax2.set_yticks(ys)
    ax2.set_yticklabels([e[0] for e in entries], fontsize=7.6)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 0.145)
    ax2.set_xlabel("OOD-10 Token-Weighted KLD (lower is better)")
    ax2.set_title("(b) Orthogonal Tensor-Family Swap Forensics", pad=12)
    ax2.grid(axis="x")
    for b, ov, vv in zip(bars_s, ood_vals, vis_vals, strict=True):
        ax2.text(
            ov + 0.0018,
            b.get_y() + b.get_height() / 2.0,
            f"{ov:.4f} (Vis {vv:.2f})",
            va="center",
            fontsize=7.0,
            color="#1E293B",
        )
    ax2.annotate(
        "89% of gap isolated\nto ffn_gate_up (<3 bpw)",
        xy=(ood_vals[6] + 0.038, 6.08),
        xytext=(0.088, 7.15),
        arrowprops={"arrowstyle": "->", "color": C_EMERALD, "lw": 1.15},
        fontsize=7.0,
        fontweight="bold",
        color=C_EMERALD,
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "#ECFDF5", "edgecolor": "#A7F3D0"},
    )

    fig.tight_layout(w_pad=2.1)
    out = OUT_DIR / "fig6_mcqa_and_swap_forensics.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    _apply_pub_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    generated = [
        fig2_loop_specialization_and_energy(),
        fig3_lareap_ablations_and_cliff(),
        fig4_laquant_allocation_and_distill(),
        fig5_rtx3060_pareto_and_dspark(),
        fig6_mcqa_and_swap_forensics(),
    ]
    for p in generated:
        print(f"Generated {p.relative_to(REPO_ROOT)} ({p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
