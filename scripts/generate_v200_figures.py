"""Publication-quality figure generator for `v2.0.0` (`LA-Quant`) in `docs/figures/`.

Generates three figures strictly from verified raw JSON artifacts under `results/`:
1. `docs/figures/v200_layer_allocation_map.png` — Per-layer (`blk.0..23`) bit-width allocation map
   comparing Unsloth `UD-IQ2_XXS`, Ora `2.6bpw`, and `LA-Quant-2.6bpw` across Prelude / Loop Core / Coda.
2. `docs/figures/v200_paired_ood_kld.png` — Paired per-reply OOD KLD scatter plot (`LA-Quant-2.6bpw`
   vs Unsloth `UD-IQ2_XXS` and Ora `2.6bpw`) plus Phase 3 block-scale distillation trajectory.
3. `docs/figures/v200_unified_pareto.png` — Unified `v1.x` LA-REAP Pruning vs `v2.0` LA-Quant
   Quantization Pareto frontier on RTX 3060 12 GB (HumanEval-164 & MBPP-100 vs GGUF size & DSpark tok/s).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results"
V200_DIR = RESULTS_DIR / "v200"
FIGURES_DIR = REPO_ROOT / "docs" / "figures"

TYPE_TO_BPW: dict[str, float] = {
    "IQ1_S": 1.56,
    "IQ1_M": 1.75,
    "IQ2_XXS": 2.06,
    "Q2_0": 2.25,
    "IQ2_XS": 2.31,
    "IQ2_S": 2.56,
    "IQ3_XXS": 3.06,
    "IQ3_S": 3.44,
    "IQ4_XS": 4.25,
    "IQ4_NL": 4.50,
    "NVFP4": 4.50,
}


def plot_layer_allocation_map(
    forensics_json: Path,
    alloc_json: Path,
    out_png: Path,
) -> Path:
    """Plot side-by-side per-layer (blk.0..23) BPW allocation for Unsloth, Ora 2.6, and LA-Quant 2.6."""
    forensics = json.loads(forensics_json.read_text(encoding="utf-8"))
    alloc = json.loads(alloc_json.read_text(encoding="utf-8"))

    layers = list(range(24))
    models_data: list[tuple[str, list[float], list[str], list[float], list[str]]] = []

    for label, mk in (("Unsloth UD-IQ2_XXS (8.49 GB)", "unsloth_ud_iq2_xxs"), ("Ora 2.6bpw (8.45 GB)", "ora_2.6bpw")):
        gu_bpw, gu_lbl, dn_bpw, dn_lbl = [], [], [], []
        for l_idx in layers:
            t = forensics["models"][mk]["per_layer"][str(l_idx)]["tensors"]
            gt = t["ffn_gate_up_exps.weight"]["type"]
            dt = t["ffn_down_exps.weight"]["type"]
            gu_lbl.append(gt)
            dn_lbl.append(dt)
            gu_bpw.append(TYPE_TO_BPW.get(gt, 2.0))
            dn_bpw.append(TYPE_TO_BPW.get(dt, 2.25))
        models_data.append((label, gu_bpw, gu_lbl, dn_bpw, dn_lbl))

    a26 = alloc["la_quant_2.6bpw"]["assignments"]
    sz26 = alloc["la_quant_2.6bpw"].get("total_bytes", 8_440_000_000) / 1e9
    gu_bpw_la, gu_lbl_la, dn_bpw_la, dn_lbl_la = [], [], [], []
    for l_idx in layers:
        gt = a26[f"blk.{l_idx}.ffn_gate_up_exps.weight"]
        dt = a26[f"blk.{l_idx}.ffn_down_exps.weight"]
        gu_lbl_la.append(gt)
        dn_lbl_la.append(dt)
        gu_bpw_la.append(TYPE_TO_BPW.get(gt, 2.0))
        dn_bpw_la.append(TYPE_TO_BPW.get(dt, 2.25))
    models_data.append((f"LA-Quant 2.6bpw ({sz26:.2f} GB)", gu_bpw_la, gu_lbl_la, dn_bpw_la, dn_lbl_la))

    fig, axes = plt.subplots(2, 1, figsize=(13.6, 6.8), dpi=180, sharex=True)
    x = np.arange(24)
    colors = ["#64748b", "#d97706", "#059669"]
    markers = ["s", "^", "o"]

    for ax_idx, (title, slot_idx) in enumerate((("ffn_gate_up_exps (16.3B params)", 1), ("ffn_down_exps (8.2B params)", 3))):
        ax = axes[ax_idx]
        ax.axvspan(-0.5, 5.5, color="#eff6ff", alpha=0.85, label="Prelude (blk.0-5)" if ax_idx == 0 else None)
        ax.axvspan(5.5, 17.5, color="#fef3c7", alpha=0.55, label="3x Loop Core (blk.6-17)" if ax_idx == 0 else None)
        ax.axvspan(17.5, 23.5, color="#f0fdf4", alpha=0.85, label="Coda (blk.18-23)" if ax_idx == 0 else None)
        for m_i, entry in enumerate(models_data):
            ax.plot(
                x,
                entry[slot_idx],
                marker=markers[m_i],
                linewidth=2.2 if m_i == 2 else 1.6,
                markersize=6 if m_i == 2 else 5,
                color=colors[m_i],
                label=entry[0] if ax_idx == 0 else None,
            )
        ax.set_ylabel("Effective BPW")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.grid(axis="y", alpha=0.3)

    axes[1].set_xticks(x)
    axes[1].set_xticklabels([f"L{i}" for i in layers], fontsize=9)
    axes[1].set_xlabel("Physical Layer Index (Inkling-2-Mini 24-Layer Looped MoE)")
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, 1.32), ncol=3, frameon=True, fontsize=8.8)

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_png), bbox_inches="tight")
    plt.close(fig)
    return out_png


def plot_paired_ood_kld(
    p25_report_json: Path,
    p3_report_json: Path | None,
    alloc_json: Path | None,
    out_png: Path,
) -> Path:
    """Plot paired per-reply OOD KLD scatter (LA-Quant-2.6 vs Unsloth & Ora) + Loop-Jacobian or Phase 3 trajectory."""
    p25 = json.loads(p25_report_json.read_text(encoding="utf-8"))
    has_p3 = bool(p3_report_json is not None and p3_report_json.exists())
    p3 = json.loads(p3_report_json.read_text(encoding="utf-8")) if (has_p3 and p3_report_json is not None) else None

    if p3 is not None:
        la_items = p3["disk_verified_per_item"]
        la_label = "LA-Quant-2.6bpw (Tuned)"
    else:
        la_items = p25["per_model_results"]["la_quant_2.6bpw_base"]["per_item"]
        la_label = "LA-Quant-2.6bpw-base (Pre-Tuning)"
    u_items = p25["per_model_results"]["unsloth_ud_iq2_xxs"]["per_item"]
    o_items = p25["per_model_results"]["ora_2.6bpw"]["per_item"]

    ood_ids = sorted(k for k, v in la_items.items() if v["domain"] == "ood_perfectblend" and v["n_tokens"] >= 8)
    la_v = np.array([la_items[k]["kld"] for k in ood_ids])
    u_v = np.array([u_items[k]["kld"] for k in ood_ids])
    o_v = np.array([o_items[k]["kld"] for k in ood_ids])

    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.7), dpi=180)

    for ax, ref_v, ref_name, col in (
        (axes[0], u_v, "Unsloth UD-IQ2_XXS", "#2563eb"),
        (axes[1], o_v, "Ora 2.6bpw", "#d97706"),
    ):
        hi = float(max(np.percentile(ref_v, 98), np.percentile(la_v, 98))) * 1.15
        ax.plot([0, hi], [0, hi], linestyle="--", color="#94a3b8", linewidth=1.2, label="Parity (y = x)")
        ax.scatter(ref_v, la_v, alpha=0.78, s=34, color=col, edgecolors="white", linewidth=0.5)
        wins = int(np.sum(la_v < ref_v))
        ax.set_xlim(0, hi)
        ax.set_ylim(0, hi)
        ax.set_xlabel(f"{ref_name} Per-Reply KLD (↓)")
        ax.set_ylabel(f"{la_label} KLD (↓)")
        ax.set_title(f"OOD-64 vs {ref_name} ({wins}/{len(ood_ids)} closer)", fontsize=10, fontweight="bold")
        ax.grid(alpha=0.28)
        ax.legend(loc="upper left", fontsize=8.5)

    if p3 is not None:
        hist = p3.get("eval_history", [])
        steps = [h["step"] for h in hist]
        ood_tw = [h.get("ood_tw_kld", h.get("ood_kld", 0.0)) for h in hist]
        axes[2].plot(steps, ood_tw, marker="o", linewidth=2.2, color="#059669", label="LA-Quant-2.6bpw OOD KLD")
        u_tw = p25["summary_by_model"]["unsloth_ud_iq2_xxs"]["ood_perfectblend"].get("token_weighted_kld")
        o_tw = p25["summary_by_model"]["ora_2.6bpw"]["ood_perfectblend"].get("token_weighted_kld")
        if u_tw is not None:
            axes[2].axhline(u_tw, linestyle="--", color="#2563eb", linewidth=1.3, label=f"Unsloth ({u_tw:.4f})")
        if o_tw is not None:
            axes[2].axhline(o_tw, linestyle=":", color="#d97706", linewidth=1.5, label=f"Ora 2.6 ({o_tw:.4f})")
        axes[2].set_xlabel("Phase 3 Distillation Step")
        axes[2].set_ylabel("Held-Out OOD Token-Weighted KLD (↓)")
        axes[2].set_title("Block-Scale KL Distillation Trajectory", fontsize=10, fontweight="bold")
        axes[2].grid(alpha=0.28)
        axes[2].legend(loc="upper right", fontsize=8.2)
    elif alloc_json is not None and alloc_json.exists():
        alloc = json.loads(alloc_json.read_text(encoding="utf-8"))
        jp = alloc.get("loop_jacobian_profile", {})
        g2 = jp.get("grad2_sum", {})
        de = jp.get("dn_energy", {})
        xs = np.arange(24)
        vals = [float(g2.get(str(i), g2.get(i, 0.0))) * float(de.get(str(i), de.get(i, 0.0))) * 1e4 for i in range(24)]
        bar_cols = ["#93c5fd" if i < 6 else ("#f59e0b" if i < 18 else "#10b981") for i in range(24)]
        axes[2].bar(xs, vals, color=bar_cols, edgecolor="white", linewidth=0.5)
        axes[2].set_xticks([0, 5, 6, 11, 16, 17, 18, 22, 23])
        axes[2].set_xticklabels(["L0", "L5", "L6", "L11", "L16", "L17", "L18", "L22", "L23"], fontsize=8.5)
        axes[2].set_xlabel("Physical Layer (Prelude / 3x Loop / Coda)")
        axes[2].set_ylabel("Autograd Loop-Jacobian Sensitivity (x1e-4)")
        axes[2].set_title("Exact Autograd Loop-Jacobian J_L · E_L", fontsize=10, fontweight="bold")
        axes[2].grid(axis="y", alpha=0.28)

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_png), bbox_inches="tight")
    plt.close(fig)
    return out_png


def plot_unified_pareto(
    v110_h2h_json: Path,
    ora_rtx_json: Path,
    la_rtx_json: Path,
    out_png: Path,
) -> Path:
    """Plot unified v1.x Pruning vs v2.0 Quantization Pareto frontier on RTX 3060 12 GB."""
    h2h = json.loads(v110_h2h_json.read_text(encoding="utf-8"))["models"]
    ora = json.loads(ora_rtx_json.read_text(encoding="utf-8"))["models"]
    la = json.loads(la_rtx_json.read_text(encoding="utf-8"))["models"]

    pts: list[dict[str, Any]] = []
    # v1.1.0 baselines
    for key, lbl, col in (
        ("unpruned_128e_UD_Q4_K_XL", "128E UD-Q4_K_XL\n(17.63 GB, ref)", "#64748b"),
        ("unpruned_128e_UD_IQ2_XXS", "Unsloth UD-IQ2_XXS\n(8.49 GB)", "#2563eb"),
        ("la_reap_64e_coder_IQ4_XS", "v1.1 LA-REAP-64E-Coder\n(IQ4_XS, 8.21 GB)", "#7c3aed"),
        ("la_reap_64e_general_IQ4_XS", "v1.0 LA-REAP-64E\n(IQ4_XS, 8.21 GB)", "#94a3b8"),
    ):
        if key in h2h:
            m = h2h[key]
            pts.append(
                {
                    "label": lbl,
                    "size_gb": float(m["size_gb"]),
                    "he": float(m["humaneval_164_direct_effort0"]["pass_at_1"]) * 100.0
                    if "humaneval_164_direct_effort0" in m
                    else None,
                    "mbpp": float(m["mbpp_100_direct_effort0"]["pass_at_1"]) * 100.0
                    if "mbpp_100_direct_effort0" in m
                    else None,
                    "color": col,
                }
            )

    if "ora_2.6bpw" in ora:
        oc = ora["ora_2.6bpw"].get("coding_eval") or ora["ora_2.6bpw"].get("coding_and_tool")
        if oc:
            pts.append(
                {
                    "label": "Ora 2.6bpw\n(8.45 GB)",
                    "size_gb": float(ora["ora_2.6bpw"]["size_gb"]),
                    "he": float(oc["humaneval_164_direct_effort0"]["pass_at_1"]) * 100.0,
                    "mbpp": float(oc["mbpp_100_direct_effort0"]["pass_at_1"]) * 100.0,
                    "color": "#d97706",
                }
            )

    for la_key, la_lbl, la_col in (
        ("la_quant_2.6bpw", "LA-Quant 2.6bpw (v2.0)", "#059669"),
        ("la_quant_2.4bpw", "LA-Quant 2.4bpw (v2.0)", "#0d9488"),
    ):
        if la_key in la and ("coding_eval" in la[la_key] or "coding_and_tool" in la[la_key]):
            lc = la[la_key].get("coding_eval") or la[la_key].get("coding_and_tool")
            pts.append(
                {
                    "label": f"{la_lbl}\n({la[la_key]['size_gb']:.2f} GB)",
                    "size_gb": float(la[la_key]["size_gb"]),
                    "he": float(lc["humaneval_164_direct_effort0"]["pass_at_1"]) * 100.0,
                    "mbpp": float(lc["mbpp_100_direct_effort0"]["pass_at_1"]) * 100.0,
                    "color": la_col,
                    "star": True,
                }
            )

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=180)
    for ax, metric_key, title in (
        (axes[0], "he", "HumanEval-164 Direct (effort=0) vs GGUF Size"),
        (axes[1], "mbpp", "MBPP-100 Direct (effort=0) vs GGUF Size"),
    ):
        ax.axvline(8.5, linestyle="--", color="#ef4444", alpha=0.55, linewidth=1.2, label="RTX 3060 12 GB + mmproj + DSpark ceiling (~8.5 GB)")
        for p in pts:
            if p.get(metric_key) is None:
                continue
            is_star = p.get("star", False)
            ax.scatter(
                p["size_gb"],
                p[metric_key],
                s=190 if is_star else 85,
                marker="*" if is_star else "o",
                color=p["color"],
                edgecolors="black" if is_star else "white",
                linewidth=0.8,
                zorder=5 if is_star else 3,
            )
            ax.annotate(
                f"{p['label']}\n({p[metric_key]:.1f}%)",
                (p["size_gb"], p[metric_key]),
                textcoords="offset points",
                xytext=(8, -6 if not is_star else 10),
                fontsize=7.8,
                fontweight="bold" if is_star else "normal",
            )
        ax.set_xlabel("GGUF Size on Disk (GB, decimal)")
        ax.set_ylabel("Pass@1 (%)")
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.grid(alpha=0.28)
        ax.legend(loc="lower right", fontsize=8.0)

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_png), bbox_inches="tight")
    plt.close(fig)
    return out_png


def main() -> None:
    forensics = V200_DIR / "gguf_forensics.json"
    alloc = V200_DIR / "phase25_allocations.json"
    p25 = V200_DIR / "phase25_ood_kld_report.json"
    p3 = V200_DIR / "phase3_tuning_report_2.6bpw.json"
    ora = V200_DIR / "baseline_ora_rtx3060.json"
    la = V200_DIR / "la_quant_rtx3060.json"
    v110 = RESULTS_DIR / "v110" / "coder_head_to_head.json"

    if forensics.exists() and alloc.exists():
        out1 = plot_layer_allocation_map(forensics, alloc, FIGURES_DIR / "v200_layer_allocation_map.png")
        print(f"Generated {out1}")
    if p25.exists():
        out2 = plot_paired_ood_kld(p25, p3 if p3.exists() else None, alloc if alloc.exists() else None, FIGURES_DIR / "v200_paired_ood_kld.png")
        print(f"Generated {out2}")
    if v110.exists() and ora.exists() and la.exists():
        out3 = plot_unified_pareto(v110, ora, la, FIGURES_DIR / "v200_unified_pareto.png")
        print(f"Generated {out3}")


if __name__ == "__main__":
    main()
