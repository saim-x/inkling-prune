"""Auto-render verified Markdown leaderboard tables from raw JSON logs in `results/`."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def load_json_if_exists(path: Path) -> Any:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def render_ablation_table(ablation_rows: list[dict[str, Any]]) -> str:
    lines = [
        "| Variant | Mean KLD ↓ | Top-1 Agreement ↑ | Student PPL ↓ | Δ PPL |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in ablation_rows:
        lines.append(
            f"| {row['variant_name']} | {row['mean_kld']:.4f} | "
            f"{row['top1_agreement'] * 100:.2f}% | {row['student_perplexity']:.3f} | "
            f"{row['perplexity_delta']:+.3f} |"
        )
    return "\n".join(lines)


def render_hardware_table(hw_rows: list[dict[str, Any]]) -> str:
    lines = [
        "| Config | Context | Peak VRAM (MiB) | Peak Host RAM (MiB) | Prefill (tok/s) | Decode (tok/s) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in hw_rows:
        lines.append(
            f"| {row['config']} | {row['context']} | {row['peak_vram_mib']:.0f} | "
            f"{row['peak_ram_mib']:.0f} | {row['pp_tok_s']:.1f} | {row['tg_tok_s']:.1f} |"
        )
    return "\n".join(lines)


def summarize_results_dir(results_dir: Path, output_md: Path) -> str:
    """Aggregate all verified JSON logs in `results_dir` into a Markdown summary."""
    parts: list[str] = ["# Verified Evaluation & Telemetry Summary\n"]

    ablations = load_json_if_exists(results_dir / "ablations_summary.json")
    if isinstance(ablations, list) and ablations:
        parts.append("## Pillar 1 — Distributional Fidelity & Ablations\n")
        parts.append(render_ablation_table(ablations))
        parts.append("")

    hw = load_json_if_exists(results_dir / "bench_12gb_summary.json")
    if isinstance(hw, list) and hw:
        parts.append("## Pillar 4 — RTX 3060 12 GB + 16 GB RAM Telemetry\n")
        parts.append(render_hardware_table(hw))
        parts.append("")

    rendered = "\n".join(parts).strip() + "\n"
    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_md.write_text(rendered, encoding="utf-8")
    return rendered


def main() -> None:
    parser = argparse.ArgumentParser(description="Render verified Markdown tables from results/")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path, default=Path("results/SUMMARY_TABLES.md"))
    args = parser.parse_args()
    print(summarize_results_dir(args.results_dir, args.output))


if __name__ == "__main__":
    main()
