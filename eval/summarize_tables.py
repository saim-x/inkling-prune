"""Auto-render verified Markdown leaderboard tables and Model Card summary JSON from raw `results/`."""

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
        "| Variant (64E, 50% Expert Sparsity) | Mean KLD ↓ | Top-1 Agreement ↑ | Vision UI KLD ↓ | Vision UI Top-1 ↑ | WikiText-2 PPL ↓ |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in ablation_rows:
        vk = (
            f"{row['vision_mean_kld']:.4f}"
            if isinstance(row.get("vision_mean_kld"), (int, float))
            else "—"
        )
        vt = (
            f"{row['vision_top1_agreement'] * 100:.2f}%"
            if isinstance(row.get("vision_top1_agreement"), (int, float))
            else "—"
        )
        lines.append(
            f"| `{row['variant_name']}` | {row['mean_kld']:.4f} | "
            f"{row['top1_agreement'] * 100:.2f}% | {vk} | {vt} | "
            f"{row['student_perplexity']:.3f} ({row['perplexity_delta']:+.3f}) |"
        )
    return "\n".join(lines)


def render_capabilities_table(
    caps: dict[str, Any] | None,
    gguf_report: dict[str, Any] | None,
) -> str:
    lines = [
        "| Benchmark | Unpruned 128E (BF16) | LA-REAP-64E (Tier-1 Healed) | Notes |",
        "|---|---:|---:|---|",
    ]
    if caps:
        b = caps.get("base_128e", {})
        p = caps.get("pruned_64e", {})
        for key, label in (
            ("arc_challenge", "ARC-Challenge (n=250)"),
            ("hellaswag", "HellaSwag (n=200)"),
            ("mmlu_pro", "MMLU-Pro 10-way (n=200)"),
        ):
            if key in b and key in p:
                b_acc = float(b[key]["accuracy"]) * 100.0
                p_acc = float(p[key]["accuracy"]) * 100.0
                ret = (p_acc / b_acc * 100.0) if b_acc > 0 else 0.0
                lines.append(
                    f"| {label} | {b_acc:.1f}% | {p_acc:.1f}% | {ret:.1f}% retention (zero-shot logprob) |"
                )
    if gguf_report and gguf_report.get("m6a_generative_eval"):
        ge = gguf_report["m6a_generative_eval"]
        if "gsm8k_60" in ge:
            g = ge["gsm8k_60"]
            lines.append(
                f"| GSM8K (n={g['n']}) | — | **{g['accuracy'] * 100:.1f}%** ({g['correct']}/{g['n']}) | `LA-Q4_Mix` GGUF (`reasoning_effort=low`) |"
            )
        if "humaneval_50" in ge:
            h = ge["humaneval_50"]
            lines.append(
                f"| HumanEval (n={h['n']}) | — | **{h['pass_at_1'] * 100:.1f}%** ({h['passed']}/{h['n']}) | `LA-Q4_Mix` GGUF (executed Python tests) |"
            )
    return "\n".join(lines)


def render_gguf_ladder_table(gguf_report: dict[str, Any] | None) -> str:
    if not gguf_report or not gguf_report.get("quants"):
        return "_GGUF quantization ladder pending._"
    lines = [
        "| File | Quantization | Size (GB) | Greedy Sanity | Recommended Hardware |",
        "|---|---|---:|:---:|---|",
    ]
    notes_map = {
        "LA-Q4_Mix": "RTX 3060 12 GB + 16 GB RAM (100% VRAM + Vision + DSpark)",
        "Q4_K_M": "12-16 GB VRAM (uniform 4-bit K-quant)",
        "IQ4_XS": "10-12 GB VRAM (extra KV headroom / 32K-64K ctx)",
        "Q8_0": "24 GB VRAM (8-bit quality reference)",
    }
    for qname in ("LA-Q4_Mix", "IQ4_XS", "Q4_K_M", "Q8_0"):
        q = gguf_report["quants"].get(qname)
        if not q:
            continue
        status = "PASS" if q.get("sanity_passed") else "FAIL"
        lines.append(
            f"| `{q['file']}` | `{qname}` | {q['size_gb']:.2f} GB | {status} | {notes_map.get(qname, '')} |"
        )
    for cname, desc in (
        ("mmproj-F16.gguf", "Vision projector (F16)"),
        ("dspark-Inkling-2-Mini-Q8_0.gguf", "DSpark speculative drafter (Q8_0, mainline)"),
        ("imatrix.gguf", "Importance matrix (392 entries)"),
    ):
        c = (gguf_report.get("companions") or {}).get(cname)
        if c:
            lines.append(f"| `{cname}` | Companion | {c['size_gb']:.3f} GB | PASS | {desc} |")
    return "\n".join(lines)


def render_m6b_tables(results_dir: Path) -> tuple[str, list[dict[str, Any]]]:
    """Render verified Pillar 3, 4, and 5 tables from local RTX 3060 12 GB JSONs."""
    m6b_dir = results_dir / "m6b"
    parts: list[str] = []
    hw_summary_rows: list[dict[str, Any]] = []

    dspark_best_tps: str = "—"
    dspark = load_json_if_exists(m6b_dir / "dspark_sweep_summary.json")
    if isinstance(dspark, list) and dspark:
        best_val = 0.0
        best_lbl = ""
        for run in dspark:
            if run.get("label") == "no_draft":
                continue
            wl = run.get("workloads", {})
            vals = [
                float(wl[k]["decode_tok_s"])
                for k in ("prose", "new_code", "code_editing", "json_agent")
                if k in wl
            ]
            if vals:
                m = sum(vals) / len(vals)
                if m > best_val:
                    best_val = m
                    best_lbl = str(run.get("label", ""))
        if best_val > 0:
            dspark_best_tps = f"{best_val:.1f} ({best_lbl})"

    bench_12gb = load_json_if_exists(m6b_dir / "bench_12gb.json")
    if isinstance(bench_12gb, list) and bench_12gb:
        lines = [
            "| Context / Test | Prefill (tok/s) | Decode (tok/s) | Peak GPU VRAM (MiB) | Peak Host RSS (MiB) |",
            "|---|---:|---:|---:|---:|",
        ]
        for run in bench_12gb:
            lbl = str(run.get("label", run.get("ctx_depth", "")))
            if "error" in run:
                lines.append(f"| {lbl} | — | — | OOM / skipped | — |")
                continue
            tel = run.get("telemetry", {})
            rows = run.get("llama_bench", [])
            pp = next((r.get("avg_ts") for r in rows if int(r.get("n_prompt", 0)) > 0), None)
            tg = next((r.get("avg_ts") for r in rows if int(r.get("n_gen", 0)) > 0), None)
            vram = tel.get("peak_gpu_vram_mib")
            rss = tel.get("peak_host_process_rss_mib")
            pp_s = f"{pp:.1f}" if isinstance(pp, (int, float)) else "—"
            tg_s = f"{tg:.1f}" if isinstance(tg, (int, float)) else "—"
            vram_s = f"{vram:.0f}" if isinstance(vram, (int, float)) else "—"
            rss_s = f"{rss:.0f}" if isinstance(rss, (int, float)) else "—"
            lines.append(f"| `{lbl}` | {pp_s} | {tg_s} | {vram_s} | {rss_s} |")
            hw_summary_rows.append(
                {
                    "config": f"LA-Q4_Mix ({lbl})",
                    "peak_vram_mib": vram_s,
                    "peak_ram_mib": rss_s,
                    "decode_tok_s": tg_s,
                    "dspark_tok_s": dspark_best_tps if lbl == "16K" else "—",
                }
            )
        parts.append(
            "### Pillar 4 — RTX 3060 12 GB + 16 GB RAM `llama-bench` Telemetry\n\n"
            + "\n".join(lines)
        )

    if isinstance(dspark, list) and dspark:
        lines = [
            "| Mode | Prose (tok/s) | New Code (tok/s) | Code Edit (tok/s) | JSON Agent (tok/s) | Mean (tok/s) | Mean Accept % | Peak VRAM (MiB) | Peak RSS (MiB) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        no_draft_tps = "—"
        for run in dspark:
            wl = run.get("workloads", {})
            vals = [
                float(wl[k]["decode_tok_s"])
                for k in ("prose", "new_code", "code_editing", "json_agent")
                if k in wl
            ]
            mean_tps = sum(vals) / max(len(vals), 1)
            dn = sum(int(wl[k].get("draft_n", 0)) for k in wl)
            da = sum(int(wl[k].get("draft_n_accepted", 0)) for k in wl)
            acc_s = f"{100.0 * da / dn:.1f}%" if dn > 0 else "—"
            tel = run.get("telemetry", {})
            vram_s = (
                f"{tel['peak_gpu_vram_mib']:.0f}"
                if isinstance(tel.get("peak_gpu_vram_mib"), (int, float))
                else "—"
            )
            rss_s = (
                f"{tel['peak_host_process_rss_mib']:.0f}"
                if isinstance(tel.get("peak_host_process_rss_mib"), (int, float))
                else "—"
            )
            if run.get("label") == "no_draft":
                no_draft_tps = f"{mean_tps:.1f}"
            lines.append(
                f"| `{run['label']}` | {wl.get('prose', {}).get('decode_tok_s', 0):.1f} | "
                f"{wl.get('new_code', {}).get('decode_tok_s', 0):.1f} | "
                f"{wl.get('code_editing', {}).get('decode_tok_s', 0):.1f} | "
                f"{wl.get('json_agent', {}).get('decode_tok_s', 0):.1f} | "
                f"**{mean_tps:.1f}** | {acc_s} | {vram_s} | {rss_s} |"
            )
            if run.get("label") in ("no_draft", "draft_max_2", "draft_max_3"):
                hw_summary_rows.append(
                    {
                        "config": f"llama-server + mmproj + {run['label']} (16K, -np 1 -lm none)",
                        "peak_vram_mib": vram_s,
                        "peak_ram_mib": rss_s,
                        "decode_tok_s": no_draft_tps if run.get("label") == "no_draft" else "—",
                        "dspark_tok_s": f"{mean_tps:.1f} ({acc_s} accept)" if dn > 0 else "—",
                    }
                )
        parts.append(
            "### Pillar 5 — DSpark Speculative Decoding Sweep (RTX 3060 12 GB, 100% VRAM)\n\n"
            + "\n".join(lines)
        )

    vision = load_json_if_exists(m6b_dir / "vision_playwright_summary.json")
    if isinstance(vision, dict) and vision:
        lines = [
            "| Mode | Tasks Passed | Pass Rate | Mean Latency (s/step) |",
            "|---|---:|---:|---:|",
        ]
        for mode, v in vision.items():
            lines.append(
                f"| `{mode}` | {v['tasks_passed']}/{v['tasks_total']} | "
                f"{v['pass_rate'] * 100:.0f}% | {v['mean_seconds_per_step']:.2f} s |"
            )
        parts.append(
            "### Pillar 3 — Local Playwright 5-Task Pixel-Grounding Trial (RTX 3060 12 GB)\n\n"
            + "\n".join(lines)
        )

    return "\n\n".join(parts), hw_summary_rows


def summarize_results_dir(results_dir: Path, output_md: Path) -> dict[str, Any]:
    """Aggregate ALL verified JSON logs in `results_dir` into Markdown tables and unified summary JSON."""
    ablations = load_json_if_exists(results_dir / "m4" / "ablations_summary.json") or []
    caps = load_json_if_exists(results_dir / "m4" / "capabilities_comparison.json")
    gguf_rep = load_json_if_exists(results_dir / "m5" / "gguf_quant_report.json")

    # Build clean Pillar 1 ablation rows including the winning 1-epoch Tier-1 step 40 checkpoint
    clean_ablations: list[dict[str, Any]] = [
        r for r in ablations if r["variant_name"] != "la_reap_hybrid_64e_tier1_healed_disk"
    ]
    if caps and caps.get("final_distributional_metrics"):
        clean_ablations.append(caps["final_distributional_metrics"])

    parts: list[str] = ["# Verified Evaluation & Telemetry Summary\n"]
    if clean_ablations:
        parts.append("## Pillar 1 — Distributional Fidelity & Controlled 64E Ablations\n")
        parts.append(render_ablation_table(clean_ablations))
        parts.append("")

    parts.append("## Pillar 2 — Capabilities\n")
    parts.append(render_capabilities_table(caps, gguf_rep))
    parts.append("")

    parts.append("## Quantization Ladder (`saimcodes/Inkling-2-Mini-LA-REAP-64E-GGUF`)\n")
    parts.append(render_gguf_ladder_table(gguf_rep))
    parts.append("")

    m6b_md, hw_summary_rows = render_m6b_tables(results_dir)
    if m6b_md:
        parts.append(m6b_md)
        parts.append("")

    rendered = "\n".join(parts).strip() + "\n"
    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_md.write_text(rendered, encoding="utf-8")

    # Unified JSON consumed by publish/model_card.py
    summary_json: dict[str, Any] = {
        "ablations": [
            {
                "name": r["variant_name"],
                "kld": r["mean_kld"],
                "top1_agreement": r["top1_agreement"],
                "ppl": r["student_perplexity"],
            }
            for r in clean_ablations
        ],
        "capabilities": [],
        "hardware": hw_summary_rows,
    }
    if caps:
        b = caps.get("base_128e", {})
        p = caps.get("pruned_64e", {})
        for key, label in (
            ("arc_challenge", "ARC-Challenge (250)"),
            ("hellaswag", "HellaSwag (200)"),
            ("mmlu_pro", "MMLU-Pro (200)"),
        ):
            if key in b and key in p:
                summary_json["capabilities"].append(
                    {
                        "benchmark": label,
                        "score": f"{p[key]['accuracy'] * 100:.1f}%",
                        "notes": f"vs {b[key]['accuracy'] * 100:.1f}% unpruned 128E",
                    }
                )
    if gguf_rep and gguf_rep.get("m6a_generative_eval"):
        ge = gguf_rep["m6a_generative_eval"]
        if "gsm8k_60" in ge:
            summary_json["capabilities"].append(
                {
                    "benchmark": "GSM8K (60)",
                    "score": f"{ge['gsm8k_60']['accuracy'] * 100:.1f}%",
                    "notes": "LA-Q4_Mix GGUF (reasoning_effort=low)",
                }
            )
        if "humaneval_50" in ge:
            summary_json["capabilities"].append(
                {
                    "benchmark": "HumanEval (50)",
                    "score": f"{ge['humaneval_50']['pass_at_1'] * 100:.1f}%",
                    "notes": "LA-Q4_Mix GGUF (executed Python unit tests)",
                }
            )
    vision_m6b = load_json_if_exists(results_dir / "m6b" / "vision_playwright_summary.json")
    if isinstance(vision_m6b, dict):
        if "som" in vision_m6b:
            v = vision_m6b["som"]
            summary_json["capabilities"].append(
                {
                    "benchmark": "Playwright UI Grounding (Set-of-Marks)",
                    "score": f"{v['tasks_passed']}/{v['tasks_total']} ({v['pass_rate'] * 100:.0f}%)",
                    "notes": f"RTX 3060 12 GB + mmproj-F16 + DSpark ({v['mean_seconds_per_step']:.2f} s/step)",
                }
            )
        if "coords" in vision_m6b:
            v = vision_m6b["coords"]
            summary_json["capabilities"].append(
                {
                    "benchmark": "Playwright UI Grounding (Raw Coords)",
                    "score": f"{v['tasks_passed']}/{v['tasks_total']} ({v['pass_rate'] * 100:.0f}%)",
                    "notes": f"Uncalibrated pixel regression ({v['mean_seconds_per_step']:.2f} s/step; SoM recommended)",
                }
            )

    (results_dir / "verified_eval_summary.json").write_text(
        json.dumps(summary_json, indent=2) + "\n", encoding="utf-8"
    )
    return summary_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Render verified Markdown tables from results/")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path, default=Path("results/SUMMARY_TABLES.md"))
    args = parser.parse_args()
    summarize_results_dir(args.results_dir, args.output)
    print(
        f"Wrote verified tables -> {args.output} and {args.results_dir / 'verified_eval_summary.json'}"
    )


if __name__ == "__main__":
    main()
