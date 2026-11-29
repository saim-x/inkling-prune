"""Publication-quality matplotlib figure generators for `docs/figures/`."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def plot_ablation_bar(ablation_json: Path, output_png: Path) -> Path:
    """Plot Mean KLD and Top-1 Agreement across Freq-Only, Pooled REAP, and LA-REAP variants."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows: list[dict[str, Any]] = json.loads(ablation_json.read_text(encoding="utf-8"))
    names = [str(r["variant_name"]) for r in rows]
    klds = [float(r["mean_kld"]) for r in rows]
    top1 = [float(r["top1_agreement"]) * 100.0 for r in rows]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), dpi=180)
    colors = ["#94a3b8" if "la_reap" not in n.lower() else "#2563eb" for n in names]

    axes[0].barh(names, klds, color=colors)
    axes[0].set_xlabel("Mean Forward KL-Divergence (lower is better)")
    axes[0].set_title("Distributional Fidelity (KLD ↓)")
    axes[0].invert_yaxis()
    axes[0].grid(axis="x", alpha=0.3)

    axes[1].barh(names, top1, color=colors)
    axes[1].set_xlabel("Top-1 Token Agreement vs Unpruned (%)")
    axes[1].set_title("Top-1 Token Agreement (↑)")
    axes[1].invert_yaxis()
    axes[1].grid(axis="x", alpha=0.3)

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
    parser.add_argument("--dspark", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("docs/figures"))
    args = parser.parse_args()
    if args.ablations is not None and args.ablations.exists():
        print("Saved:", plot_ablation_bar(args.ablations, args.out_dir / "ablation_kld_top1.png"))
    if args.dspark is not None and args.dspark.exists():
        print("Saved:", plot_dspark_speedup(args.dspark, args.out_dir / "dspark_speedup.png"))


if __name__ == "__main__":
    main()
