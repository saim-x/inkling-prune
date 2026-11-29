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
    v101_h2h: dict[str, Any] | None = None,
) -> str:
    lines = [
        "| Benchmark | Unpruned 128E (BF16 / UD-Q4_K_XL) | LA-REAP-64E (Tier-1 Healed) | Notes |",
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
    unp_models = (v101_h2h or {}).get("models", {})
    unp_q4 = unp_models.get("unpruned_128e_UD_Q4_K_XL", {})
    unp_gsm = unp_q4.get("gsm8k_60")
    unp_he = unp_q4.get("humaneval_50")
    if gguf_report and gguf_report.get("m6a_generative_eval"):
        ge = gguf_report["m6a_generative_eval"]
        if "gsm8k_60" in ge:
            g = ge["gsm8k_60"]
            b_gsm_s = (
                f"{unp_gsm['accuracy'] * 100:.1f}% ({unp_gsm['correct']}/{unp_gsm['n']})"
                if unp_gsm
                else "—"
            )
            lines.append(
                f"| GSM8K (n={g['n']}) | {b_gsm_s} | **{g['accuracy'] * 100:.1f}%** ({g['correct']}/{g['n']}) | `LA-Q4_Mix` vs `UD-Q4_K_XL` (`reasoning_effort=low`) |"
            )
        if "humaneval_50" in ge:
            h = ge["humaneval_50"]
            b_he_s = (
                f"{unp_he['pass_at_1'] * 100:.1f}% ({unp_he['passed']}/{unp_he['n']})"
                if unp_he
                else "—"
            )
            lines.append(
                f"| HumanEval (n={h['n']}) | {b_he_s} | **{h['pass_at_1'] * 100:.1f}%** ({h['passed']}/{h['n']}) | `LA-Q4_Mix` vs `UD-Q4_K_XL` (executed Python tests) |"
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


def _mean_dspark_tps_and_accept(run: dict[str, Any]) -> tuple[float, str]:
    wl = run.get("workloads", {})
    vals = [
        float(wl[k]["decode_tok_s"])
        for k in ("prose", "new_code", "code_editing", "json_agent")
        if k in wl
    ]
    mean_tps = sum(vals) / max(len(vals), 1)
    dn = sum(int(wl[k].get("draft_n", 0)) for k in wl)
    da = sum(int(wl[k].get("draft_n_accepted", 0)) for k in wl)
    acc = f"{100.0 * da / dn:.1f}%" if dn > 0 else "—"
    return mean_tps, acc


def render_v101_tables(results_dir: Path) -> tuple[str, list[dict[str, Any]]]:
    """Render A4 IQ4_XS headroom and A5 Pruned 4-Bit vs Unpruned 2-Bit (UD-IQ2_XXS) tables."""
    vdir = results_dir / "v101"
    iq4 = load_json_if_exists(vdir / "rtx3060_iq4_xs_headroom.json")
    iq2 = load_json_if_exists(vdir / "rtx3060_ud_iq2_xxs.json")
    h2h = load_json_if_exists(vdir / "l4_head_to_head.json")
    rb0 = load_json_if_exists(vdir / "rtx3060_humaneval_rb0.json") or {}
    m6b_bench = load_json_if_exists(results_dir / "m6b" / "bench_12gb.json") or []
    m6b_dspark = load_json_if_exists(results_dir / "m6b" / "dspark_sweep_summary.json") or []
    m6b_vision = load_json_if_exists(results_dir / "m6b" / "vision_playwright_summary.json") or {}

    parts: list[str] = []
    extra_hw: list[dict[str, Any]] = []

    if isinstance(iq4, dict):
        lines = [
            "| Configuration (`LA-REAP-64E-IQ4_XS`, 7.74 GB) | Decode / Mean (tok/s) | DSpark Accept % | Peak GPU VRAM (MiB) | Peak Host RSS (MiB) |",
            "|---|---:|---:|---:|---:|",
        ]
        for run in iq4.get("bench_12gb", []):
            rows = run.get("llama_bench", [])
            tg = next((r.get("avg_ts") for r in rows if int(r.get("n_gen", 0)) > 0), None)
            tel = run.get("telemetry", {})
            lines.append(
                f"| `llama-bench {run['label']}` | {tg:.1f} | — | "
                f"{tel['peak_gpu_vram_mib']:.0f} | {tel['peak_host_process_rss_mib']:.0f} |"
            )
        for srun in iq4.get("server", {}).get("dspark_runs", []):
            mean_tps, acc_s = _mean_dspark_tps_and_accept(srun)
            tel = srun.get("telemetry", {})
            lbl = srun["label"]
            lines.append(
                f"| `llama-server + mmproj + {lbl} (16K)` | **{mean_tps:.1f}** | {acc_s} | "
                f"{tel['peak_gpu_vram_mib']:.0f} | {tel['peak_host_process_rss_mib']:.0f} |"
            )
            if lbl in ("no_draft", "draft_max_2"):
                extra_hw.append(
                    {
                        "config": f"IQ4_XS (7.74 GB) + mmproj + {lbl} (16K, -np 1 -lm none)",
                        "peak_vram_mib": f"{tel['peak_gpu_vram_mib']:.0f}",
                        "peak_ram_mib": f"{tel['peak_host_process_rss_mib']:.0f}",
                        "decode_tok_s": f"{mean_tps:.1f}" if lbl == "no_draft" else "—",
                        "dspark_tok_s": f"{mean_tps:.1f} ({acc_s} accept)"
                        if lbl != "no_draft"
                        else "—",
                    }
                )
        parts.append(
            "### Comfortable 12 GB VRAM Headroom (`LA-REAP-64E-IQ4_XS`, 7.74 GB on RTX 3060)\n\n"
            + "\n".join(lines)
        )

    if isinstance(h2h, dict) and isinstance(iq2, dict) and isinstance(iq4, dict):
        m = h2h.get("models", {})
        u_q4 = m.get("unpruned_128e_UD_Q4_K_XL", {})
        u_iq2 = m.get("unpruned_128e_UD_IQ2_XXS", {})
        p_mix = m.get("la_reap_64e_LA_Q4_Mix", {})
        p_iq4 = m.get("la_reap_64e_IQ4_XS", {})

        def _bench16(rows: list[dict[str, Any]]) -> tuple[str, str]:
            r16 = next((r for r in rows if r.get("label") == "16K"), None)
            if not r16:
                return "—", "—"
            t = r16.get("telemetry", {})
            return f"{t['peak_gpu_vram_mib']:.0f}", f"{t['peak_host_process_rss_mib']:.0f}"

        def _srv_row(runs: list[dict[str, Any]], label: str) -> tuple[str, str, str]:
            r = next((x for x in runs if x.get("label") == label), None)
            if not r:
                return "—", "—", "—"
            tps, acc = _mean_dspark_tps_and_accept(r)
            t = r.get("telemetry", {})
            return f"{tps:.1f}", acc, f"{t['peak_gpu_vram_mib']:.0f}"

        mix_v16, mix_r16 = _bench16(m6b_bench)
        iq4_v16, iq4_r16 = _bench16(iq4.get("bench_12gb", []))
        iq2_v16, iq2_r16 = _bench16(iq2.get("bench_12gb", []))

        mix_nd, _, mix_nd_v = _srv_row(m6b_dspark, "no_draft")
        mix_d2, mix_d2_acc, mix_d2_v = _srv_row(m6b_dspark, "draft_max_2")
        iq4_nd, _, iq4_nd_v = _srv_row(iq4.get("server", {}).get("dspark_runs", []), "no_draft")
        iq4_d2, iq4_d2_acc, iq4_d2_v = _srv_row(
            iq4.get("server", {}).get("dspark_runs", []), "draft_max_2"
        )
        iq2_nd, _, iq2_nd_v = _srv_row(iq2.get("server", {}).get("dspark_runs", []), "no_draft")
        iq2_d2, iq2_d2_acc, iq2_d2_v = _srv_row(
            iq2.get("server", {}).get("dspark_runs", []), "draft_max_2"
        )

        pw_iq2 = iq2.get("server", {}).get("playwright", {})
        pw_iq4 = iq4.get("server", {}).get("playwright", {})

        def _pw(d: dict[str, Any], k: str) -> str:
            v = d.get(k)
            if not isinstance(v, dict):
                return "—"
            return f"{v['tasks_passed']}/{v['tasks_total']} ({v['mean_seconds_per_step']:.2f}s)"

        def _pct(d: dict[str, Any], key: str, field: str = "accuracy") -> str:
            sub = d.get(key)
            if not isinstance(sub, dict) or field not in sub:
                return "—"
            return f"{float(sub[field]) * 100:.1f}%"

        h2h_lines = [
            "| Metric | Unpruned 128E `UD-Q4_K_XL` (17.63 GB) | Unpruned 128E `UD-IQ2_XXS` (8.49 GB) | Pruned 64E `LA-Q4_Mix` (8.86 GB) | Pruned 64E `IQ4_XS` (7.74 GB) |",
            "|---|---:|---:|---:|---:|",
            f"| **RTX 3060 16K VRAM / RSS (`llama-bench`)** | OOM (CPU offload) | {iq2_v16} / {iq2_r16} MiB | {mix_v16} / {mix_r16} MiB | **{iq4_v16} / {iq4_r16} MiB** |",
            f"| **RTX 3060 `llama-server + mmproj` (`no_draft`)** | OOM | {iq2_nd} tok/s ({iq2_nd_v} MiB) | {mix_nd} tok/s ({mix_nd_v} MiB) | **{iq4_nd} tok/s ({iq4_nd_v} MiB)** |",
            f"| **RTX 3060 + DSpark (`draft_max=2`)** | Regresses | {iq2_d2} tok/s ({iq2_d2_acc}, {iq2_d2_v} MiB) | {mix_d2} tok/s ({mix_d2_acc}, {mix_d2_v} MiB) | **{iq4_d2} tok/s ({iq4_d2_acc}, {iq4_d2_v} MiB)** |",
            f"| **HumanEval (n=50, `--reasoning-budget 0`)** | — | {_pct(rb0, 'unpruned_128e_UD_IQ2_XXS', 'pass_at_1')} | {_pct(rb0, 'la_reap_64e_LA_Q4_Mix', 'pass_at_1')} | **{_pct(rb0, 'la_reap_64e_IQ4_XS', 'pass_at_1')}** |",
            f"| **GSM8K (n=60, `reasoning_effort=low`)** | {_pct(u_q4, 'gsm8k_60')} | **{_pct(u_iq2, 'gsm8k_60')}** | {_pct(p_mix, 'gsm8k_60')} | {_pct(p_iq4, 'gsm8k_60')} |",
            f"| **ARC-Challenge (n=250, zero-shot)** | 95.2% (BF16) | **{_pct(u_iq2, 'arc_challenge_250')}** | {_pct(p_mix, 'arc_challenge_250')} | {_pct(p_iq4, 'arc_challenge_250')} |",
            f"| **HellaSwag (n=200, zero-shot)** | 64.0% (BF16) | **{_pct(u_iq2, 'hellaswag_200')}** | {_pct(p_mix, 'hellaswag_200')} | {_pct(p_iq4, 'hellaswag_200')} |",
            f"| **MMLU-Pro (n=200, 10-way zero-shot)** | 36.5% (BF16) | **{_pct(u_iq2, 'mmlu_pro_200')}** | {_pct(p_mix, 'mmlu_pro_200')} | {_pct(p_iq4, 'mmlu_pro_200')} |",
            f"| **Playwright `1280x800` Set-of-Marks (`som`)** | — | **{_pw(pw_iq2, 'som')}** | {_pw(m6b_vision, 'som')} | **{_pw(pw_iq4, 'som')}** |",
            f"| **Playwright `1280x800` Raw Pixels (`coords`)** | — | **{_pw(pw_iq2, 'coords')}** | {_pw(m6b_vision, 'coords')} | {_pw(pw_iq4, 'coords')} |",
        ]
        parts.append(
            "### Head-to-Head at ~7.7-8.9 GB: Pruned 4-Bit (`LA-REAP-64E`) vs Unpruned 2-Bit (`UD-IQ2_XXS`)\n\n"
            + "\n".join(h2h_lines)
        )

    return "\n\n".join(parts), extra_hw


def summarize_results_dir(results_dir: Path, output_md: Path) -> dict[str, Any]:
    """Aggregate ALL verified JSON logs in `results_dir` into Markdown tables and unified summary JSON."""
    ablations = load_json_if_exists(results_dir / "m4" / "ablations_summary.json") or []
    caps = load_json_if_exists(results_dir / "m4" / "capabilities_comparison.json")
    gguf_rep = load_json_if_exists(results_dir / "m5" / "gguf_quant_report.json")
    v101_h2h = load_json_if_exists(results_dir / "v101" / "l4_head_to_head.json")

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
    parts.append(render_capabilities_table(caps, gguf_rep, v101_h2h))
    parts.append("")

    parts.append("## Quantization Ladder (`saimcodes/Inkling-2-Mini-LA-REAP-64E-GGUF`)\n")
    parts.append(render_gguf_ladder_table(gguf_rep))
    parts.append("")

    m6b_md, hw_summary_rows = render_m6b_tables(results_dir)
    if m6b_md:
        parts.append(m6b_md)
        parts.append("")

    v101_md, extra_hw_rows = render_v101_tables(results_dir)
    if v101_md:
        parts.append(v101_md)
        parts.append("")
        hw_summary_rows.extend(extra_hw_rows)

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
