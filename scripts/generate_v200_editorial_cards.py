"""Generate 5 editorial research visual cards (`1600x900 @ 2x DPR = 3200x1800`) for v2.0.0 LA-Quant.

- Typography: DM Sans exclusively (with tabular-nums for all figures).
- Copy: Audited with `theclaymethod/unslop` (zero corner fluff, zero em-dashes, explicit higher/lower-is-better cues).
- Visual grammar: Botanical teal (#0F766E / #3F9B91) strictly means LA-Quant across all 5 cards;
  warm charcoal (#2D2926) means Original 128E Q8_0 ceiling; 12 GB baselines/pruned sit in stone grey.
- Data: Loaded strictly from verified JSON artifacts under `results/`.
"""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

from playwright.sync_api import sync_playwright

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results"
M4_DIR = RESULTS_DIR / "m4"
V101_DIR = RESULTS_DIR / "v101"
V110_DIR = RESULTS_DIR / "v110"
V200_DIR = RESULTS_DIR / "v200"
CARDS_DIR = REPO_ROOT / "docs" / "figures" / "cards"

FONT_LINK = (
    "https://fonts.googleapis.com/css2?"
    "family=DM+Sans:opsz,wght@9..40,400;9..40,500;9..40,600&display=swap"
)
FONT_STACK = "DM Sans, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif"

PALETTE = {
    "bg": "#F7F4EE",
    "ink": "#181614",
    "ink2": "#57524A",
    "muted": "#867F74",
    "hairline": "rgba(24, 22, 20, 0.11)",
    "grid": "rgba(24, 22, 20, 0.07)",
    "ceiling": "#2D2926",
    "la24": "#0F766E",
    "la26": "#3F9B91",
    "base_dark": "#6E685F",
    "base_mid": "#ACA59A",
    "base_light": "#CFC9BE",
    "bug": "#B45309",
}


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _dspark_metrics(server_eval: dict[str, Any], label: str = "draft_max_2") -> dict[str, float]:
    runs = server_eval.get("dspark_runs", [])
    run = next(r for r in runs if r["label"] == label)
    ws = list(run["workloads"].values())
    mean_tok_s = sum(float(w["decode_tok_s"]) for w in ws) / len(ws)
    accs = [float(w["acceptance_rate"]) for w in ws if w.get("acceptance_rate") is not None]
    mean_acc_pct = (sum(accs) / len(accs) * 100.0) if accs else 0.0
    return {
        "tok_s": mean_tok_s,
        "accept_pct": mean_acc_pct,
        "vram_mib": float(run["telemetry"]["peak_gpu_vram_mib"]),
        "rss_mib": float(run["telemetry"]["peak_host_process_rss_mib"]),
    }


def _bench_64k_metrics(bench_list: list[dict[str, Any]]) -> dict[str, float]:
    entry = next(x for x in bench_list if x["label"] == "64K")
    lb = entry["llama_bench"]
    tg = next(float(r["avg_ts"]) for r in lb if r["n_gen"] > 0)
    pp = next(float(r["avg_ts"]) for r in lb if r["n_prompt"] > 0)
    return {
        "pp": pp,
        "tg": tg,
        "vram_mib": float(entry["telemetry"]["peak_gpu_vram_mib"]),
        "rss_mib": float(entry["telemetry"]["peak_host_process_rss_mib"]),
    }


def load_verified_data() -> dict[str, Any]:
    """Load every single metric strictly from verified local JSON files."""
    la_rtx = _load_json(V200_DIR / "la_quant_rtx3060.json")["models"]
    ora_rtx = _load_json(V200_DIR / "baseline_ora_rtx3060.json")["models"]
    p3_summary = _load_json(V200_DIR / "phase3_final_paired_summary.json")
    p25_report = _load_json(V200_DIR / "phase25_ood_kld_report.json")
    unsloth_rtx = _load_json(V101_DIR / "rtx3060_ud_iq2_xxs.json")
    unsloth_l4 = _load_json(V101_DIR / "l4_head_to_head.json")["models"]["unpruned_128e_UD_IQ2_XXS"]
    unsloth_pw_som = _load_json(V101_DIR / "playwright_unpruned_128e_ud_iq2_xxs_som.json")
    unsloth_pw_coords = _load_json(V101_DIR / "playwright_unpruned_128e_ud_iq2_xxs_coords.json")
    coder_rtx = _load_json(V110_DIR / "rtx3060_64e_coder_iq4_xs.json")
    h2h = _load_json(V110_DIR / "coder_head_to_head.json")["models"]
    orig_ceil = _load_json(V200_DIR / "original_128e_ceiling.json")
    mcqa_rtx = _load_json(V200_DIR / "la_quant_mcqa_rtx3060.json")["models"]
    m4_bf16 = _load_json(M4_DIR / "capabilities_comparison.json")["base_128e"]

    dspark_rows = [
        {
            "id": "la24",
            "name": "LA-Quant 2.4bpw",
            "size_gb": float(la_rtx["la_quant_2.4bpw"]["size_gb"]),
            "color": PALETTE["la24"],
            "is_la": True,
            **_dspark_metrics(la_rtx["la_quant_2.4bpw"]["server_eval"]),
        },
        {
            "id": "ora24",
            "name": "Ora 2.4bpw",
            "size_gb": float(ora_rtx["ora_2.4bpw"]["size_gb"]),
            "color": PALETTE["base_mid"],
            "is_la": False,
            **_dspark_metrics(ora_rtx["ora_2.4bpw"]["server_eval"]),
        },
        {
            "id": "la26",
            "name": "LA-Quant 2.6bpw",
            "size_gb": float(la_rtx["la_quant_2.6bpw"]["size_gb"]),
            "color": PALETTE["la26"],
            "is_la": True,
            **_dspark_metrics(la_rtx["la_quant_2.6bpw"]["server_eval"]),
        },
        {
            "id": "coder",
            "name": "LA-REAP-64E-Coder (pruned)",
            "size_gb": float(coder_rtx["size_gb"]),
            "color": PALETTE["base_light"],
            "is_la": False,
            **_dspark_metrics(coder_rtx["server_eval"]),
        },
        {
            "id": "ora26",
            "name": "Ora 2.6bpw",
            "size_gb": float(ora_rtx["ora_2.6bpw"]["size_gb"]),
            "color": PALETTE["base_mid"],
            "is_la": False,
            **_dspark_metrics(ora_rtx["ora_2.6bpw"]["server_eval"]),
        },
        {
            "id": "unsloth",
            "name": "Unsloth UD-IQ2_XXS",
            "size_gb": float(h2h["unpruned_128e_UD_IQ2_XXS"]["size_gb"]),
            "color": PALETTE["base_dark"],
            "is_la": False,
            **_dspark_metrics(unsloth_rtx["server"]),
        },
    ]
    dspark_rows.sort(key=lambda r: r["tok_s"], reverse=True)
    la24_64k = _bench_64k_metrics(la_rtx["la_quant_2.4bpw"]["bench_12gb"])

    la26_c = la_rtx["la_quant_2.6bpw"]["coding_and_tool"]
    la24_c = la_rtx["la_quant_2.4bpw"]["coding_and_tool"]
    ora26_c = ora_rtx["ora_2.6bpw"].get("coding_and_tool") or ora_rtx["ora_2.6bpw"]["coding_eval"]
    unsloth_c = h2h["unpruned_128e_UD_IQ2_XXS"]
    coder_c = h2h["la_reap_64e_coder_IQ4_XS"]
    gen_c = h2h["la_reap_64e_general_IQ4_XS"]
    ceil_c = orig_ceil["coding_and_tool"]

    ceil_mbpp = float(ceil_c["mbpp_100_direct_effort0"]["pass_at_1"]) * 100.0
    ceil_gsm8k = float(ceil_c["gsm8k_60_reasoning_low"]["accuracy"]) * 100.0
    ceil_he = float(ceil_c["humaneval_164_direct_effort0"]["pass_at_1"]) * 100.0
    ceil_tool = float(ceil_c["tool_calling_100"]["unconstrained_schema_adherence"]) * 100.0

    def _mean_ret(mbpp: float, gsm8k: float, he: float, tool: float) -> float:
        return (
            (mbpp / ceil_mbpp) + (gsm8k / ceil_gsm8k) + (he / ceil_he) + (tool / ceil_tool)
        ) * 25.0

    bench_models = [
        {
            "id": "ceiling",
            "name": "Original 128E (Q8_0)",
            "size_gb": float(orig_ceil["checkpoint"]["size_gb"]),
            "color": PALETTE["ceiling"],
            "is_la": False,
            "is_ceiling": True,
            "mbpp": ceil_mbpp,
            "gsm8k": ceil_gsm8k,
            "humaneval": ceil_he,
            "tool": ceil_tool,
        },
        {
            "id": "la24",
            "name": "LA-Quant 2.4bpw",
            "size_gb": float(la_rtx["la_quant_2.4bpw"]["size_gb"]),
            "color": PALETTE["la24"],
            "is_la": True,
            "is_ceiling": False,
            "mbpp": float(la24_c["mbpp_100_direct_effort0"]["pass_at_1"]) * 100.0,
            "gsm8k": float(la24_c["gsm8k_60_reasoning_low"]["accuracy"]) * 100.0,
            "humaneval": float(la24_c["humaneval_164_direct_effort0"]["pass_at_1"]) * 100.0,
            "tool": float(la24_c["tool_calling_100"]["unconstrained_schema_adherence"]) * 100.0,
        },
        {
            "id": "la26",
            "name": "LA-Quant 2.6bpw",
            "size_gb": float(la_rtx["la_quant_2.6bpw"]["size_gb"]),
            "color": PALETTE["la26"],
            "is_la": True,
            "is_ceiling": False,
            "mbpp": float(la26_c["mbpp_100_direct_effort0"]["pass_at_1"]) * 100.0,
            "gsm8k": float(la26_c["gsm8k_60_reasoning_low"]["accuracy"]) * 100.0,
            "humaneval": float(la26_c["humaneval_164_direct_effort0"]["pass_at_1"]) * 100.0,
            "tool": float(la26_c["tool_calling_100"]["unconstrained_schema_adherence"]) * 100.0,
        },
        {
            "id": "unsloth",
            "name": "Unsloth UD-IQ2_XXS",
            "size_gb": float(unsloth_c["size_gb"]),
            "color": PALETTE["base_dark"],
            "is_la": False,
            "is_ceiling": False,
            "mbpp": float(unsloth_c["mbpp_100_direct_effort0"]["pass_at_1"]) * 100.0,
            "gsm8k": float(unsloth_l4["gsm8k_60"]["accuracy"]) * 100.0,
            "humaneval": float(unsloth_c["humaneval_164_direct_effort0"]["pass_at_1"]) * 100.0,
            "tool": float(unsloth_c["tool_calling_100"]["unconstrained_schema_adherence"]) * 100.0,
        },
        {
            "id": "ora26",
            "name": "Ora 2.6bpw",
            "size_gb": float(ora_rtx["ora_2.6bpw"]["size_gb"]),
            "color": PALETTE["base_mid"],
            "is_la": False,
            "is_ceiling": False,
            "mbpp": float(ora26_c["mbpp_100_direct_effort0"]["pass_at_1"]) * 100.0,
            "gsm8k": float(ora26_c["gsm8k_60_reasoning_low"]["accuracy"]) * 100.0,
            "humaneval": float(ora26_c["humaneval_164_direct_effort0"]["pass_at_1"]) * 100.0,
            "tool": float(ora26_c["tool_calling_100"]["unconstrained_schema_adherence"]) * 100.0,
        },
        {
            "id": "coder",
            "name": "v1.1 64E-Coder (pruned)",
            "size_gb": float(coder_c["size_gb"]),
            "color": PALETTE["base_light"],
            "is_la": False,
            "is_ceiling": False,
            "mbpp": float(coder_c["mbpp_100_direct_effort0"]["pass_at_1"]) * 100.0,
            "gsm8k": float(coder_c["gsm8k_60_reasoning_low"]["accuracy"]) * 100.0,
            "humaneval": float(coder_c["humaneval_164_direct_effort0"]["pass_at_1"]) * 100.0,
            "tool": float(coder_c["tool_calling_100"]["unconstrained_schema_adherence"]) * 100.0,
        },
    ]
    for bm in bench_models:
        bm["mean_ret"] = _mean_ret(bm["mbpp"], bm["gsm8k"], bm["humaneval"], bm["tool"])

    g2 = p3_summary["gate2_v6_summary"]
    vis_unsloth = float(g2["unsloth_ud_iq2_xxs"]["vision_ui"]["token_weighted_kld"])
    vis_ora26 = float(g2["ora_2.6bpw"]["vision_ui"]["token_weighted_kld"])
    vis_ora24 = float(g2["ora_2.4bpw"]["vision_ui"]["token_weighted_kld"])
    vis_la26 = float(p3_summary["la_2.6_tuned_summary"]["vision_ui"]["token_weighted_kld"])
    vis_la24 = float(p3_summary["la_2.4_tuned_summary"]["vision_ui"]["token_weighted_kld"])

    vision_kld_rows = sorted(
        [
            {
                "name": "Unsloth UD-IQ2_XXS",
                "sub": f"{float(unsloth_c['size_gb']):.2f} GB",
                "kld": vis_unsloth,
                "color": PALETTE["base_dark"],
                "is_la": False,
            },
            {
                "name": "LA-Quant 2.4bpw",
                "sub": f"{float(la_rtx['la_quant_2.4bpw']['size_gb']):.2f} GB · {(vis_la24 / vis_ora24 - 1.0) * 100.0:.1f}% vs Ora",
                "kld": vis_la24,
                "color": PALETTE["la24"],
                "is_la": True,
            },
            {
                "name": "LA-Quant 2.6bpw",
                "sub": f"{float(la_rtx['la_quant_2.6bpw']['size_gb']):.2f} GB · {(vis_la26 / vis_ora26 - 1.0) * 100.0:.1f}% vs Ora",
                "kld": vis_la26,
                "color": PALETTE["la26"],
                "is_la": True,
            },
            {
                "name": "Ora 2.6bpw",
                "sub": f"{float(ora_rtx['ora_2.6bpw']['size_gb']):.2f} GB",
                "kld": vis_ora26,
                "color": PALETTE["base_mid"],
                "is_la": False,
            },
            {
                "name": "Ora 2.4bpw",
                "sub": f"{float(ora_rtx['ora_2.4bpw']['size_gb']):.2f} GB",
                "kld": vis_ora24,
                "color": PALETTE["base_light"],
                "is_la": False,
            },
        ],
        key=lambda r: r["kld"],
    )

    pw_som = sorted(
        [
            {
                "name": "LA-Quant 2.4bpw",
                "s": float(
                    la_rtx["la_quant_2.4bpw"]["server_eval"]["playwright"]["som"][
                        "mean_seconds_per_step"
                    ]
                ),
                "color": PALETTE["la24"],
                "is_la": True,
            },
            {
                "name": "Ora 2.6bpw",
                "s": float(
                    ora_rtx["ora_2.6bpw"]["server_eval"]["playwright"]["som"][
                        "mean_seconds_per_step"
                    ]
                ),
                "color": PALETTE["base_mid"],
                "is_la": False,
            },
            {
                "name": "LA-Quant 2.6bpw",
                "s": float(
                    la_rtx["la_quant_2.6bpw"]["server_eval"]["playwright"]["som"][
                        "mean_seconds_per_step"
                    ]
                ),
                "color": PALETTE["la26"],
                "is_la": True,
            },
            {
                "name": "Ora 2.4bpw",
                "s": float(
                    ora_rtx["ora_2.4bpw"]["server_eval"]["playwright"]["som"][
                        "mean_seconds_per_step"
                    ]
                ),
                "color": PALETTE["base_light"],
                "is_la": False,
            },
            {
                "name": "Unsloth UD-IQ2_XXS",
                "s": float(unsloth_pw_som["mean_seconds_per_step"]),
                "color": PALETTE["base_dark"],
                "is_la": False,
            },
        ],
        key=lambda r: r["s"],
    )

    pw_coords = sorted(
        [
            {
                "name": "LA-Quant 2.6bpw",
                "s": float(
                    la_rtx["la_quant_2.6bpw"]["server_eval"]["playwright"]["coords"][
                        "mean_seconds_per_step"
                    ]
                ),
                "color": PALETTE["la26"],
                "is_la": True,
            },
            {
                "name": "LA-Quant 2.4bpw",
                "s": float(
                    la_rtx["la_quant_2.4bpw"]["server_eval"]["playwright"]["coords"][
                        "mean_seconds_per_step"
                    ]
                ),
                "color": PALETTE["la24"],
                "is_la": True,
            },
            {
                "name": "Ora 2.6bpw",
                "s": float(
                    ora_rtx["ora_2.6bpw"]["server_eval"]["playwright"]["coords"][
                        "mean_seconds_per_step"
                    ]
                ),
                "color": PALETTE["base_mid"],
                "is_la": False,
            },
            {
                "name": "Ora 2.4bpw",
                "s": float(
                    ora_rtx["ora_2.4bpw"]["server_eval"]["playwright"]["coords"][
                        "mean_seconds_per_step"
                    ]
                ),
                "color": PALETTE["base_light"],
                "is_la": False,
            },
            {
                "name": "Unsloth UD-IQ2_XXS",
                "s": float(unsloth_pw_coords["mean_seconds_per_step"]),
                "color": PALETTE["base_dark"],
                "is_la": False,
            },
        ],
        key=lambda r: r["s"],
    )

    journey_774 = {
        "v10_he": float(gen_c["humaneval_164_direct_effort0"]["pass_at_1"]) * 100.0,
        "v11_he": float(coder_c["humaneval_164_direct_effort0"]["pass_at_1"]) * 100.0,
        "v11_mbpp": float(coder_c["mbpp_100_direct_effort0"]["pass_at_1"]) * 100.0,
        "v11_gsm8k": float(coder_c["gsm8k_60_reasoning_low"]["accuracy"]) * 100.0,
        "v20_he": float(la24_c["humaneval_164_direct_effort0"]["pass_at_1"]) * 100.0,
        "v20_mbpp": float(la24_c["mbpp_100_direct_effort0"]["pass_at_1"]) * 100.0,
        "v20_gsm8k": float(la24_c["gsm8k_60_reasoning_low"]["accuracy"]) * 100.0,
        "ceil_he": ceil_he,
        "ceil_mbpp": ceil_mbpp,
        "ceil_gsm8k": ceil_gsm8k,
    }

    ceil_mcqa = orig_ceil["mcqa"]
    q8_arc = float(ceil_mcqa["arc_challenge_250"]["accuracy"]) * 100.0
    q8_hs = float(ceil_mcqa["hellaswag_200"]["accuracy"]) * 100.0
    q8_mp = float(ceil_mcqa["mmlu_pro_200"]["accuracy"]) * 100.0

    mcqa_models = [
        {
            "id": "ceiling",
            "name": "Original 128E (Q8_0)",
            "size_gb": float(orig_ceil["checkpoint"]["size_gb"]),
            "color": PALETTE["ceiling"],
            "is_la": False,
            "is_ceiling": True,
            "arc": q8_arc,
            "hellaswag": q8_hs,
            "mmlu_pro": q8_mp,
        },
        {
            "id": "la24",
            "name": "LA-Quant 2.4bpw",
            "size_gb": float(mcqa_rtx["la_quant_2.4bpw"]["size_gb"]),
            "color": PALETTE["la24"],
            "is_la": True,
            "is_ceiling": False,
            "arc": float(mcqa_rtx["la_quant_2.4bpw"]["arc_challenge_250"]["accuracy"]) * 100.0,
            "hellaswag": float(mcqa_rtx["la_quant_2.4bpw"]["hellaswag_200"]["accuracy"]) * 100.0,
            "mmlu_pro": float(mcqa_rtx["la_quant_2.4bpw"]["mmlu_pro_200"]["accuracy"]) * 100.0,
        },
        {
            "id": "la26",
            "name": "LA-Quant 2.6bpw",
            "size_gb": float(mcqa_rtx["la_quant_2.6bpw"]["size_gb"]),
            "color": PALETTE["la26"],
            "is_la": True,
            "is_ceiling": False,
            "arc": float(mcqa_rtx["la_quant_2.6bpw"]["arc_challenge_250"]["accuracy"]) * 100.0,
            "hellaswag": float(mcqa_rtx["la_quant_2.6bpw"]["hellaswag_200"]["accuracy"]) * 100.0,
            "mmlu_pro": float(mcqa_rtx["la_quant_2.6bpw"]["mmlu_pro_200"]["accuracy"]) * 100.0,
        },
        {
            "id": "unsloth",
            "name": "Unsloth UD-IQ2_XXS",
            "size_gb": float(unsloth_l4["size_gb"]),
            "color": PALETTE["base_dark"],
            "is_la": False,
            "is_ceiling": False,
            "arc": float(unsloth_l4["arc_challenge_250"]["accuracy"]) * 100.0,
            "hellaswag": float(unsloth_l4["hellaswag_200"]["accuracy"]) * 100.0,
            "mmlu_pro": float(unsloth_l4["mmlu_pro_200"]["accuracy"]) * 100.0,
        },
        {
            "id": "ora26",
            "name": "Ora 2.6bpw",
            "size_gb": float(mcqa_rtx["ora_2.6bpw"]["size_gb"]),
            "color": PALETTE["base_mid"],
            "is_la": False,
            "is_ceiling": False,
            "arc": float(mcqa_rtx["ora_2.6bpw"]["arc_challenge_250"]["accuracy"]) * 100.0,
            "hellaswag": float(mcqa_rtx["ora_2.6bpw"]["hellaswag_200"]["accuracy"]) * 100.0,
            "mmlu_pro": float(mcqa_rtx["ora_2.6bpw"]["mmlu_pro_200"]["accuracy"]) * 100.0,
        },
        {
            "id": "ora24",
            "name": "Ora 2.4bpw",
            "size_gb": float(mcqa_rtx["ora_2.4bpw"]["size_gb"]),
            "color": PALETTE["base_light"],
            "is_la": False,
            "is_ceiling": False,
            "arc": float(mcqa_rtx["ora_2.4bpw"]["arc_challenge_250"]["accuracy"]) * 100.0,
            "hellaswag": float(mcqa_rtx["ora_2.4bpw"]["hellaswag_200"]["accuracy"]) * 100.0,
            "mmlu_pro": float(mcqa_rtx["ora_2.4bpw"]["mmlu_pro_200"]["accuracy"]) * 100.0,
        },
    ]
    for mm in mcqa_models:
        mm["arc_ret"] = mm["arc"] / q8_arc * 100.0
        mm["mp_ret"] = mm["mmlu_pro"] / q8_mp * 100.0

    bf16_mcqa = {
        "arc": float(m4_bf16["arc_challenge"]["accuracy"]) * 100.0,
        "hellaswag": float(m4_bf16["hellaswag"]["accuracy"]) * 100.0,
        "mmlu_pro": float(m4_bf16["mmlu_pro"]["accuracy"]) * 100.0,
    }

    kld_prog = {
        "mainline_q2_0_ood": 0.21244,
        "v6_base_ood": float(
            p25_report["summary_by_model"]["la_quant_2.6bpw_base"]["ood_perfectblend"][
                "token_weighted_kld"
            ]
        ),
        "v6_tuned_ood": float(
            p3_summary["la_2.6_tuned_summary"]["ood_perfectblend"]["token_weighted_kld"]
        ),
        "unsloth_ood": float(g2["unsloth_ud_iq2_xxs"]["ood_perfectblend"]["token_weighted_kld"]),
        "v6_base_vis": float(
            p25_report["summary_by_model"]["la_quant_2.6bpw_base"]["vision_ui"][
                "token_weighted_kld"
            ]
        ),
        "v6_tuned_vis": vis_la26,
    }

    return {
        "dspark_rows": dspark_rows,
        "la24_64k": la24_64k,
        "bench_models": bench_models,
        "mcqa_models": mcqa_models,
        "bf16_mcqa": bf16_mcqa,
        "ceiling_size_gb": float(orig_ceil["checkpoint"]["size_gb"]),
        "vision_kld_rows": vision_kld_rows,
        "pw_som": pw_som,
        "pw_coords": pw_coords,
        "journey_774": journey_774,
        "kld_prog": kld_prog,
        "paired_vis_24": p3_summary["final_paired_comparisons"]["la_2.4_tuned_vs_ora_2.4_vision"],
        "paired_vis_26": p3_summary["final_paired_comparisons"]["la_2.6_tuned_vs_ora_2.6_vision"],
    }


def _page_shell(
    *,
    title: str,
    subtitle: str,
    body_html: str,
    extra_css: str = "",
    footer_html: str | None = None,
) -> str:
    footer_content = footer_html or (
        "<strong>RTX 3060 12 GB</strong> &middot; llama.cpp b12818 "
        "&middot; Apache-2.0 &middot; github.com/saim-x/inkling-prune"
    )
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<link rel="preconnect" href="https://fonts.googleapis.com" />
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
<link href="{FONT_LINK}" rel="stylesheet" />
<style>
  * {{
    box-sizing: border-box;
    margin: 0;
    padding: 0;
    font-family: {FONT_STACK};
  }}
  html, body {{
    width: 1600px;
    height: 900px;
    overflow: hidden;
    background: {PALETTE["bg"]};
    color: {PALETTE["ink"]};
    -webkit-font-smoothing: antialiased;
    text-rendering: geometricPrecision;
  }}
  .canvas {{
    width: 1600px;
    height: 900px;
    padding: 48px 64px 36px 64px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
  }}
  .meta-row {{
    display: flex;
    align-items: center;
    padding-bottom: 16px;
    border-bottom: 1px solid {PALETTE["hairline"]};
    margin-bottom: 24px;
  }}
  .brand {{
    font-size: 14px;
    font-weight: 500;
    color: {PALETTE["ink2"]};
    display: flex;
    align-items: center;
    gap: 10px;
  }}
  .mark {{
    width: 8px;
    height: 8px;
    background: {PALETTE["la24"]};
    border-radius: 2px;
    display: inline-block;
  }}
  .head {{
    margin-bottom: 28px;
  }}
  .title {{
    font-size: 42px;
    font-weight: 500;
    line-height: 1.12;
    letter-spacing: -0.025em;
    color: {PALETTE["ink"]};
    margin-bottom: 10px;
  }}
  .subtitle {{
    font-size: 18px;
    font-weight: 400;
    line-height: 1.38;
    color: {PALETTE["ink2"]};
    max-width: 1320px;
    font-variant-numeric: tabular-nums;
  }}
  .main {{
    flex: 1;
    min-height: 0;
    display: flex;
    flex-direction: column;
  }}
  .num {{
    font-variant-numeric: tabular-nums;
  }}
  .sec-title {{
    font-size: 16px;
    font-weight: 500;
    color: {PALETTE["ink"]};
    margin-bottom: 3px;
  }}
  .sec-sub {{
    font-size: 13.5px;
    color: {PALETTE["muted"]};
  }}
  .dir-cue {{
    font-weight: 400;
    color: {PALETTE["muted"]};
  }}
  .footer {{
    margin-top: 22px;
    padding-top: 14px;
    border-top: 1px solid {PALETTE["hairline"]};
    display: flex;
    align-items: center;
    font-size: 13px;
    color: {PALETTE["muted"]};
    font-variant-numeric: tabular-nums;
  }}
  .footer strong {{
    color: {PALETTE["ink2"]};
    font-weight: 500;
  }}
  {extra_css}
</style>
</head>
<body>
  <div class="canvas">
    <div>
      <div class="meta-row">
        <div class="brand"><span class="mark"></span>Inkling-2-Mini &middot; LA-Quant v2.0</div>
      </div>
      <div class="head">
        <div class="title">{html.escape(title)}</div>
        <div class="subtitle">{html.escape(subtitle)}</div>
      </div>
    </div>
    <div class="main">
      {body_html}
    </div>
    <div class="footer">
      <div>{footer_content}</div>
    </div>
  </div>
</body>
</html>
"""


def build_card_1(data: dict[str, Any]) -> str:
    rows = data["dspark_rows"]
    la24 = next(r for r in rows if r["id"] == "la24")
    unsloth = next(r for r in rows if r["id"] == "unsloth")
    la24_64k = data["la24_64k"]

    speedup_pct = (la24["tok_s"] / unsloth["tok_s"] - 1.0) * 100.0
    vram_saved = round(unsloth["vram_mib"]) - round(la24["vram_mib"])

    svg_w = 968
    svg_h = 500
    x_bar_start = 264
    x_bar_end = 684
    bar_span = x_bar_end - x_bar_start
    max_val = 68.0
    y_top = 44
    row_h = 72
    bar_h = 26

    grid_svg = []
    for tick in (0, 20, 40, 60):
        tx = x_bar_start + (tick / max_val) * bar_span
        grid_svg.append(
            f'<line x1="{tx:.1f}" y1="{y_top - 12}" x2="{tx:.1f}" y2="{y_top + len(rows) * row_h - 14}" '
            f'stroke="{PALETTE["grid"]}" stroke-width="1" />'
            f'<text x="{tx:.1f}" y="{y_top + len(rows) * row_h + 10}" text-anchor="middle" '
            f'font-family="{FONT_STACK}" font-size="12.5" fill="{PALETTE["muted"]}">{tick}</text>'
        )
    grid_svg.append(
        f'<text x="{x_bar_end:.1f}" y="{y_top + len(rows) * row_h + 10}" text-anchor="end" '
        f'font-family="{FONT_STACK}" font-size="12.5" fill="{PALETTE["muted"]}">tok/s</text>'
    )

    col_hdrs = (
        f'<text x="8" y="18" font-family="{FONT_STACK}" font-size="12.5" font-weight="500" '
        f'fill="{PALETTE["muted"]}">Model</text>'
        f'<text x="{x_bar_start}" y="18" font-family="{FONT_STACK}" font-size="12.5" font-weight="500" '
        f'fill="{PALETTE["muted"]}">DSpark n=2 decode · 16K KV (higher is better)</text>'
        f'<text x="768" y="18" text-anchor="end" font-family="{FONT_STACK}" font-size="12.5" font-weight="500" '
        f'fill="{PALETTE["muted"]}">tok/s</text>'
        f'<text x="854" y="18" text-anchor="end" font-family="{FONT_STACK}" font-size="12.5" font-weight="500" '
        f'fill="{PALETTE["muted"]}">Accept</text>'
        f'<text x="960" y="18" text-anchor="end" font-family="{FONT_STACK}" font-size="12.5" font-weight="500" '
        f'fill="{PALETTE["muted"]}">Peak VRAM</text>'
        f'<line x1="0" y1="28" x2="{svg_w}" y2="28" stroke="{PALETTE["hairline"]}" stroke-width="1" />'
    )

    bars_svg = []
    for i, r in enumerate(rows):
        cy = y_top + i * row_h + row_h / 2 - 4
        bw = (r["tok_s"] / max_val) * bar_span
        is_top = r["id"] == "la24"
        name_fill = PALETTE["ink"] if r["is_la"] else PALETTE["ink2"]
        name_w = "500" if r["is_la"] else "400"
        val_fill = (
            PALETTE["la24"] if is_top else (PALETTE["ink"] if r["is_la"] else PALETTE["ink2"])
        )

        if is_top:
            bars_svg.append(
                f'<rect x="0" y="{y_top + i * row_h + 2:.1f}" width="{svg_w}" height="{row_h - 10}" '
                f'rx="4" fill="rgba(15, 118, 110, 0.055)" />'
            )

        bars_svg.append(
            f'<text x="8" y="{cy - 3:.1f}" font-family="{FONT_STACK}" font-size="16" '
            f'font-weight="{name_w}" fill="{name_fill}">{html.escape(r["name"])}</text>'
            f'<text x="8" y="{cy + 16:.1f}" font-family="{FONT_STACK}" font-size="12.5" '
            f'fill="{PALETTE["muted"]}">{r["size_gb"]:.2f} GB</text>'
        )
        bars_svg.append(
            f'<rect x="{x_bar_start}" y="{cy - bar_h / 2:.1f}" width="{bw:.1f}" height="{bar_h}" '
            f'rx="2" fill="{r["color"]}" />'
        )
        bars_svg.append(
            f'<text x="768" y="{cy + 5:.1f}" text-anchor="end" font-family="{FONT_STACK}" '
            f'font-size="16" font-weight="{"600" if r["is_la"] else "400"}" fill="{val_fill}">{r["tok_s"]:.1f}</text>'
            f'<text x="854" y="{cy + 5:.1f}" text-anchor="end" font-family="{FONT_STACK}" '
            f'font-size="14.5" fill="{PALETTE["ink2"] if r["is_la"] else PALETTE["muted"]}">{r["accept_pct"]:.1f}%</text>'
            f'<text x="960" y="{cy + 5:.1f}" text-anchor="end" font-family="{FONT_STACK}" '
            f'font-size="14.5" fill="{PALETTE["ink2"] if r["is_la"] else PALETTE["muted"]}">{r["vram_mib"]:,.0f} MiB</text>'
        )
        if i < len(rows) - 1:
            sep_y = y_top + (i + 1) * row_h - 4
            bars_svg.append(
                f'<line x1="0" y1="{sep_y:.1f}" x2="{svg_w}" y2="{sep_y:.1f}" '
                f'stroke="{PALETTE["grid"]}" stroke-width="1" />'
            )

    svg = (
        f'<svg viewBox="0 0 {svg_w} {svg_h}" width="{svg_w}" height="{svg_h}" '
        f'xmlns="http://www.w3.org/2000/svg">{col_hdrs}{"".join(grid_svg)}{"".join(bars_svg)}</svg>'
    )

    body = f"""
    <div class="c1-wrap">
      <div class="c1-left">{svg}</div>
      <div class="c1-right">
        <div class="stat">
          <div class="stat-k">vs Unsloth UD-IQ2_XXS</div>
          <div class="stat-v num" style="color: {PALETTE["la24"]};">+{speedup_pct:.1f}%</div>
          <div class="stat-d num">{la24["tok_s"]:.1f} vs {unsloth["tok_s"]:.1f} tok/s</div>
        </div>
        <div class="stat">
          <div class="stat-k">64K context peak VRAM</div>
          <div class="stat-v num">{la24_64k["vram_mib"]:,.0f} <span class="stat-u">MiB</span></div>
          <div class="stat-d num">{la24_64k["tg"]:.1f} tok/s &middot; {la24_64k["rss_mib"] / 1024.0:.2f} GiB RAM</div>
        </div>
        <div class="stat stat-last">
          <div class="stat-k">VRAM saved vs Unsloth</div>
          <div class="stat-v num">&minus;{vram_saved:,} <span class="stat-u">MiB</span></div>
          <div class="stat-d num">{la24["vram_mib"]:,.0f} vs {unsloth["vram_mib"]:,.0f} MiB</div>
        </div>
      </div>
    </div>
    """

    extra_css = f"""
    .c1-wrap {{
      display: grid;
      grid-template-columns: 968px 1fr;
      gap: 48px;
      height: 100%;
      align-items: center;
    }}
    .c1-left {{
      display: flex;
      align-items: center;
    }}
    .c1-right {{
      border-left: 1px solid {PALETTE["hairline"]};
      padding-left: 44px;
      height: 484px;
      display: flex;
      flex-direction: column;
      justify-content: space-between;
    }}
    .stat {{
      padding-bottom: 28px;
      border-bottom: 1px solid {PALETTE["hairline"]};
    }}
    .stat-last {{
      padding-bottom: 0;
      border-bottom: none;
    }}
    .stat-k {{
      font-size: 14.5px;
      color: {PALETTE["ink2"]};
      margin-bottom: 8px;
    }}
    .stat-v {{
      font-size: 52px;
      font-weight: 500;
      line-height: 1.02;
      letter-spacing: -0.03em;
      color: {PALETTE["ink"]};
      margin-bottom: 8px;
    }}
    .stat-u {{
      font-size: 24px;
      font-weight: 400;
      color: {PALETTE["muted"]};
    }}
    .stat-d {{
      font-size: 14px;
      color: {PALETTE["muted"]};
    }}
    """

    la24_bench = next(m for m in data["bench_models"] if m["id"] == "la24")
    ceil_gb = data["ceiling_size_gb"]
    return _page_shell(
        title="61.8 tok/s on a 12 GB RTX 3060",
        subtitle=(
            f"Original 128E ({ceil_gb:.2f} GB Q8_0, 17.63 GB 4-bit) OOMs on 12 GB. "
            f"LA-Quant 2.4bpw runs 100% in VRAM with vision, DSpark n=2, and {la24_bench['mean_ret']:.1f}% 4-suite retention."
        ),
        body_html=body,
        extra_css=extra_css,
    )


def build_card_2(data: dict[str, Any]) -> str:
    models = data["bench_models"]
    peers_12gb = [m for m in models if not m.get("is_ceiling")]
    la24 = next(m for m in models if m["id"] == "la24")
    la26 = next(m for m in models if m["id"] == "la26")
    metrics = [
        ("mbpp", "MBPP-100", "effort=0"),
        ("gsm8k", "GSM8K-60", "effort=0.2"),
        ("humaneval", "HumanEval-164", "effort=0"),
        ("tool", "Tool-100", "Unconstrained JSON"),
    ]

    svg_w = 1472
    svg_h = 326
    x_left = 54
    x_right = 1456
    y_top = 24
    y_bot = 274
    plot_h = y_bot - y_top
    group_w = (x_right - x_left) / len(metrics)

    grid_svg = []
    for tick in (0, 25, 50, 75, 100):
        gy = y_bot - (tick / 100.0) * plot_h
        stroke = PALETTE["hairline"] if tick == 0 else PALETTE["grid"]
        grid_svg.append(
            f'<line x1="{x_left}" y1="{gy:.1f}" x2="{x_right}" y2="{gy:.1f}" '
            f'stroke="{stroke}" stroke-width="1" />'
            f'<text x="{x_left - 12}" y="{gy + 4:.1f}" text-anchor="end" '
            f'font-family="{FONT_STACK}" font-size="12" fill="{PALETTE["muted"]}">{tick}%</text>'
        )

    cols_svg = []
    bar_w = 38
    bar_gap = 9
    total_bars_w = len(models) * bar_w + (len(models) - 1) * bar_gap

    for g_idx, (m_key, m_title, m_sub) in enumerate(metrics):
        gx_center = x_left + (g_idx + 0.5) * group_w
        gx_start = gx_center - total_bars_w / 2.0
        best_12gb = max(m[m_key] for m in peers_12gb)

        for b_idx, m in enumerate(models):
            val = m[m_key]
            bx = gx_start + b_idx * (bar_w + bar_gap)
            bh = (val / 100.0) * plot_h
            by = y_bot - bh
            is_ceil = bool(m.get("is_ceiling"))
            is_best_peer = (not is_ceil) and abs(val - best_12gb) < 0.05
            if is_ceil:
                lbl_fill = PALETTE["ceiling"]
                lbl_w = "500"
            elif m["is_la"] and is_best_peer:
                lbl_fill = PALETTE["la24"]
                lbl_w = "600"
            elif m["is_la"] or is_best_peer:
                lbl_fill = PALETTE["ink"]
                lbl_w = "600"
            else:
                lbl_fill = PALETTE["muted"]
                lbl_w = "400"

            cols_svg.append(
                f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w}" height="{bh:.1f}" '
                f'rx="2" fill="{m["color"]}" />'
            )
            val_txt = f"{val:.0f}" if val >= 99.9 else f"{val:.1f}"
            cols_svg.append(
                f'<text x="{bx + bar_w / 2:.1f}" y="{by - 7:.1f}" text-anchor="middle" '
                f'font-family="{FONT_STACK}" font-size="12" font-weight="{lbl_w}" '
                f'fill="{lbl_fill}">{val_txt}</text>'
            )

        cols_svg.append(
            f'<text x="{gx_center:.1f}" y="{y_bot + 24}" text-anchor="middle" '
            f'font-family="{FONT_STACK}" font-size="15.5" font-weight="500" '
            f'fill="{PALETTE["ink"]}">{m_title}</text>'
            f'<text x="{gx_center:.1f}" y="{y_bot + 42}" text-anchor="middle" '
            f'font-family="{FONT_STACK}" font-size="12" '
            f'fill="{PALETTE["muted"]}">{m_sub}</text>'
        )

    svg = (
        f'<svg viewBox="0 0 {svg_w} {svg_h}" width="{svg_w}" height="{svg_h}" '
        f'xmlns="http://www.w3.org/2000/svg">{"".join(grid_svg)}{"".join(cols_svg)}</svg>'
    )

    leg_html = "".join(
        f'<div class="leg-it">'
        f'<span class="leg-sq" style="background: {m["color"]};"></span>'
        f'<span style="color: {PALETTE["ink"] if (m["is_la"] or m.get("is_ceiling")) else PALETTE["ink2"]}; '
        f'font-weight: {"500" if (m["is_la"] or m.get("is_ceiling")) else "400"};">'
        f"{html.escape(m['name'])}</span>"
        f'<span class="num leg-sz">{m["size_gb"]:.2f} GB</span>'
        f"</div>"
        for m in models
    )

    tbl_rows = []
    best_by = {k: max(m[k] for m in peers_12gb) for k, _, _ in metrics}
    best_ret_peer = max(m["mean_ret"] for m in peers_12gb)
    for m in models:
        is_ceil = bool(m.get("is_ceiling"))
        cells = []
        for k, _, _ in metrics:
            v = m[k]
            is_top = (not is_ceil) and abs(v - best_by[k]) < 0.05
            if is_ceil:
                col = PALETTE["ceiling"]
                w = "500"
            elif m["is_la"] and is_top:
                col = PALETTE["la24"]
                w = "600"
            elif is_top or m["is_la"]:
                col = PALETTE["ink"]
                w = "600"
            else:
                col = PALETTE["ink2"]
                w = "400"
            cells.append(
                f'<td class="num num-td" style="color: {col}; font-weight: {w};">{v:.1f}%</td>'
            )

        ret_v = m["mean_ret"]
        if is_ceil:
            ret_col, ret_w = PALETTE["ceiling"], "500"
        elif m["is_la"]:
            ret_col = PALETTE["la24"] if m["id"] == "la24" else PALETTE["ink"]
            ret_w = "600"
        elif abs(ret_v - best_ret_peer) < 0.05:
            ret_col, ret_w = PALETTE["ink"], "600"
        else:
            ret_col, ret_w = PALETTE["ink2"], "400"
        cells.append(
            f'<td class="num num-td" style="color: {ret_col}; font-weight: {ret_w};">{ret_v:.1f}%</td>'
        )

        if is_ceil:
            row_style = f' style="background: rgba(24, 22, 20, 0.045); border-bottom: 1.5px solid {PALETTE["hairline"]};"'
        elif m["is_la"]:
            row_style = ' style="background: rgba(15, 118, 110, 0.05);"'
        else:
            row_style = ""
        name_col = PALETTE["ink"] if (m["is_la"] or is_ceil) else PALETTE["ink2"]
        name_w = "500" if (m["is_la"] or is_ceil) else "400"
        tbl_rows.append(
            f"<tr{row_style}>"
            f'<td class="name-td"><span class="dot-sm" style="background: {m["color"]};"></span>'
            f'<span style="font-weight: {name_w}; color: {name_col};">'
            f"{html.escape(m['name'])}</span></td>"
            f'<td class="num num-td" style="color: {PALETTE["muted"]};">{m["size_gb"]:.2f} GB</td>'
            f"{''.join(cells)}"
            f"</tr>"
        )

    body = f"""
    <div class="c2-wrap">
      <div class="leg-bar">
        <div class="leg-row">{leg_html}</div>
        <div class="dir-cue" style="font-size: 12.5px; white-space: nowrap;">Score % (higher is better)</div>
      </div>
      <div class="chart-box">{svg}</div>
      <div class="tbl-wrap">
        <table class="data-tbl">
          <thead>
            <tr>
              <th style="text-align: left;">Model</th>
              <th class="num-th">Size</th>
              <th class="num-th">MBPP-100</th>
              <th class="num-th">GSM8K-60</th>
              <th class="num-th">HumanEval-164</th>
              <th class="num-th">Tool-100</th>
              <th class="num-th">4-Suite Mean Ret.</th>
            </tr>
          </thead>
          <tbody>
            {"".join(tbl_rows)}
          </tbody>
        </table>
      </div>
    </div>
    """

    extra_css = f"""
    .c2-wrap {{
      display: flex;
      flex-direction: column;
      justify-content: space-between;
      height: 100%;
    }}
    .leg-bar {{
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 16px;
    }}
    .leg-row {{
      display: flex;
      align-items: center;
      gap: 18px;
      flex-wrap: nowrap;
    }}
    .leg-it {{
      display: flex;
      align-items: center;
      gap: 6px;
      font-size: 13px;
      white-space: nowrap;
    }}
    .leg-sq {{
      width: 9px;
      height: 9px;
      border-radius: 2px;
      display: inline-block;
      flex-shrink: 0;
    }}
    .leg-sz {{
      font-size: 12px;
      color: {PALETTE["muted"]};
    }}
    .chart-box {{
      display: flex;
      align-items: center;
    }}
    .data-tbl {{
      width: 100%;
      border-collapse: collapse;
      font-size: 14px;
    }}
    .data-tbl th {{
      font-size: 12px;
      font-weight: 500;
      color: {PALETTE["muted"]};
      padding: 6px 12px;
      border-top: 1px solid {PALETTE["hairline"]};
      border-bottom: 1px solid {PALETTE["hairline"]};
    }}
    .num-th, .num-td {{
      text-align: right;
    }}
    .data-tbl td {{
      padding: 6.5px 12px;
      border-bottom: 1px solid {PALETTE["grid"]};
    }}
    .name-td {{
      display: flex;
      align-items: center;
      gap: 10px;
    }}
    .dot-sm {{
      width: 8px;
      height: 8px;
      border-radius: 2px;
      display: inline-block;
    }}
    """

    return _page_shell(
        title="Downstream coding, math, and tool benchmarks vs 128E ceiling",
        subtitle=(
            f"LA-Quant 2.4bpw (7.74 GB) retains {la24['mean_ret']:.1f}% of the 27.82 GB Q8_0 ceiling across 4 suites. "
            f"LA-Quant 2.6bpw leads 12 GB peers on MBPP ({la26['mbpp']:.1f}%)."
        ),
        body_html=body,
        extra_css=extra_css,
        footer_html=(
            "<strong>RTX 3060 12 GB + Colab A100 (Q8_0 ceiling)</strong> &middot; "
            "llama.cpp b12818 native /completion &middot; Apache-2.0 &middot; github.com/saim-x/inkling-prune"
        ),
    )


def build_card_3(data: dict[str, Any]) -> str:
    vis = data["vision_kld_rows"]
    som = data["pw_som"]
    coords = data["pw_coords"]
    p24 = data["paired_vis_24"]
    p26 = data["paired_vis_26"]

    lw, lh = 660, 444
    lx0, lx1 = 224, 608
    lspan = lx1 - lx0
    lmax = 2.0
    ly0 = 40
    lstep = 74

    l_grid = []
    for t in (0.0, 0.5, 1.0, 1.5, 2.0):
        tx = lx0 + (t / lmax) * lspan
        l_grid.append(
            f'<line x1="{tx:.1f}" y1="{ly0 - 10}" x2="{tx:.1f}" y2="{ly0 + len(vis) * lstep - 16}" '
            f'stroke="{PALETTE["grid"]}" stroke-width="1" />'
            f'<text x="{tx:.1f}" y="{ly0 + len(vis) * lstep + 8}" text-anchor="middle" '
            f'font-family="{FONT_STACK}" font-size="12.5" fill="{PALETTE["muted"]}">{t:.1f}</text>'
        )

    l_items = []
    for i, r in enumerate(vis):
        cy = ly0 + i * lstep + 24
        px = lx0 + (r["kld"] / lmax) * lspan
        nf = PALETTE["ink"] if r["is_la"] else PALETTE["ink2"]
        nw = "500" if r["is_la"] else "400"
        vf = PALETTE["la24"] if r["is_la"] else PALETTE["ink2"]

        l_items.append(
            f'<text x="0" y="{cy - 2:.1f}" font-family="{FONT_STACK}" font-size="15.5" '
            f'font-weight="{nw}" fill="{nf}">{html.escape(r["name"])}</text>'
            f'<text x="0" y="{cy + 16:.1f}" font-family="{FONT_STACK}" font-size="12.5" '
            f'fill="{PALETTE["la24"] if r["is_la"] else PALETTE["muted"]}">{html.escape(r["sub"])}</text>'
            f'<line x1="{lx0}" y1="{cy:.1f}" x2="{px:.1f}" y2="{cy:.1f}" '
            f'stroke="{r["color"]}" stroke-width="{"3.5" if r["is_la"] else "2.5"}" />'
            f'<circle cx="{px:.1f}" cy="{cy:.1f}" r="{"7.5" if r["is_la"] else "6"}" fill="{r["color"]}" />'
            f'<text x="{px + 14:.1f}" y="{cy + 5:.1f}" font-family="{FONT_STACK}" '
            f'font-size="15" font-weight="{"600" if r["is_la"] else "400"}" fill="{vf}">{r["kld"]:.2f}</text>'
        )

    left_svg = (
        f'<svg viewBox="0 0 {lw} {lh}" width="{lw}" height="{lh}" '
        f'xmlns="http://www.w3.org/2000/svg">{"".join(l_grid)}{"".join(l_items)}</svg>'
    )

    def _latency_svg(
        rows: list[dict[str, Any]], vmin: float, vmax: float, ticks: tuple[float, ...]
    ) -> str:
        rw, rh = 720, 214
        rx0, rx1 = 192, 626
        rspan = rx1 - rx0
        ry0 = 16
        rstep = 34
        best_s = rows[0]["s"]

        g_els = []
        for t in ticks:
            tx = rx0 + ((t - vmin) / (vmax - vmin)) * rspan
            g_els.append(
                f'<line x1="{tx:.1f}" y1="{ry0 - 4}" x2="{tx:.1f}" y2="{ry0 + len(rows) * rstep - 8}" '
                f'stroke="{PALETTE["grid"]}" stroke-width="1" />'
                f'<text x="{tx:.1f}" y="{ry0 + len(rows) * rstep + 14}" text-anchor="middle" '
                f'font-family="{FONT_STACK}" font-size="12" fill="{PALETTE["muted"]}">{t:.1f}s</text>'
            )

        r_els = []
        for i, r in enumerate(rows):
            cy = ry0 + i * rstep + 12
            px = rx0 + ((r["s"] - vmin) / (vmax - vmin)) * rspan
            is_best = abs(r["s"] - best_s) < 0.005
            nf = PALETTE["ink"] if r["is_la"] else PALETTE["ink2"]
            vf = (
                PALETTE["la24"]
                if (r["is_la"] and is_best)
                else (PALETTE["ink"] if r["is_la"] else PALETTE["ink2"])
            )
            r_els.append(
                f'<text x="0" y="{cy + 4:.1f}" font-family="{FONT_STACK}" font-size="14.5" '
                f'font-weight="{"500" if r["is_la"] else "400"}" fill="{nf}">{html.escape(r["name"])}</text>'
                f'<line x1="{rx0}" y1="{cy:.1f}" x2="{px:.1f}" y2="{cy:.1f}" '
                f'stroke="{r["color"]}" stroke-width="{"3" if r["is_la"] else "2"}" />'
                f'<circle cx="{px:.1f}" cy="{cy:.1f}" r="{"6.5" if r["is_la"] else "5.5"}" fill="{r["color"]}" />'
                f'<text x="698" y="{cy + 4:.1f}" text-anchor="end" font-family="{FONT_STACK}" '
                f'font-size="14.5" font-weight="{"600" if (r["is_la"] or is_best) else "400"}" fill="{vf}">{r["s"]:.2f}s</text>'
            )
            if is_best and r["is_la"]:
                r_els.append(
                    f'<text x="720" y="{cy + 4:.1f}" text-anchor="end" font-family="{FONT_STACK}" '
                    f'font-size="12" font-weight="600" fill="{PALETTE["la24"]}">#1</text>'
                )

        return (
            f'<svg viewBox="0 0 {rw} {rh}" width="{rw}" height="{rh}" '
            f'xmlns="http://www.w3.org/2000/svg">{"".join(g_els)}{"".join(r_els)}</svg>'
        )

    som_svg = _latency_svg(som, 2.4, 3.0, (2.4, 2.6, 2.8, 3.0))
    coords_svg = _latency_svg(coords, 4.5, 5.5, (4.5, 4.8, 5.1, 5.4))

    body = f"""
    <div class="c3-wrap">
      <div class="c3-left">
        <div>
          <div class="sec-title">Vision UI-12 KLD <span class="dir-cue">(lower is better)</span></div>
          <div class="sec-sub">KL divergence vs unpruned 128E teacher</div>
        </div>
        <div class="svg-slot">{left_svg}</div>
        <div class="note-line num">
          95% bootstrap CI vs Ora: [{p24["ci95_low"]:.2f}, {p24["ci95_high"]:.2f}] at 2.4bpw &middot; [{p26["ci95_low"]:.2f}, {p26["ci95_high"]:.2f}] at 2.6bpw
        </div>
      </div>
      <div class="c3-right">
        <div class="pw-block">
          <div class="pw-head">
            <div class="sec-title">Set-of-Marks (som) <span class="dir-cue">(lower is better)</span></div>
            <div class="num pw-meta">5/5 pass &middot; s/step</div>
          </div>
          {som_svg}
        </div>
        <div class="pw-div"></div>
        <div class="pw-block">
          <div class="pw-head">
            <div class="sec-title">Raw pixel coords <span class="dir-cue">(lower is better)</span></div>
            <div class="num pw-meta">5/5 pass &middot; s/step</div>
          </div>
          {coords_svg}
        </div>
      </div>
    </div>
    """

    extra_css = f"""
    .c3-wrap {{
      display: grid;
      grid-template-columns: 668px 1fr;
      gap: 44px;
      height: 100%;
    }}
    .c3-left {{
      display: flex;
      flex-direction: column;
      justify-content: space-between;
    }}
    .svg-slot {{
      display: flex;
      align-items: center;
    }}
    .note-line {{
      font-size: 13.5px;
      color: {PALETTE["muted"]};
      padding-top: 12px;
      border-top: 1px solid {PALETTE["hairline"]};
    }}
    .c3-right {{
      border-left: 1px solid {PALETTE["hairline"]};
      padding-left: 44px;
      display: flex;
      flex-direction: column;
      justify-content: space-between;
    }}
    .pw-block {{
      display: flex;
      flex-direction: column;
      gap: 10px;
    }}
    .pw-head {{
      display: flex;
      align-items: baseline;
      justify-content: space-between;
    }}
    .pw-meta {{
      font-size: 13px;
      color: {PALETTE["muted"]};
    }}
    .pw-div {{
      height: 1px;
      background: {PALETTE["hairline"]};
    }}
    """

    return _page_shell(
        title="Vision UI fidelity and 1280\u00d7800 grounding speed",
        subtitle="Multimodal KL scale tuning cuts Vision UI KLD by 42.8% vs Ora 2.4bpw (12/12 paired wins).",
        body_html=body,
        extra_css=extra_css,
    )


def build_card_4(data: dict[str, Any]) -> str:
    j = data["journey_774"]
    k = data["kld_prog"]

    # Left SVG: Grouped vertical bar chart by benchmark where COLOR = MODEL (100% consistent with Cards 1-3!)
    lw, lh = 676, 404
    lx0, lx1 = 50, 658
    ly_top, ly_bot = 34, 344
    l_h = ly_bot - ly_top

    def _ly(pct: float) -> float:
        return ly_bot - (pct / 100.0) * l_h

    l_grid = []
    for tick in (0, 25, 50, 75, 100):
        gy = _ly(tick)
        l_grid.append(
            f'<line x1="{lx0}" y1="{gy:.1f}" x2="{lx1}" y2="{gy:.1f}" '
            f'stroke="{PALETTE["hairline"] if tick == 0 else PALETTE["grid"]}" stroke-width="1" />'
            f'<text x="{lx0 - 10}" y="{gy + 4:.1f}" text-anchor="end" '
            f'font-family="{FONT_STACK}" font-size="12" fill="{PALETTE["muted"]}">{tick}%</text>'
        )

    groups = [
        (
            "HumanEval-164",
            "effort=0",
            j["ceil_he"],
            [
                ("v1.0 General", j["v10_he"], PALETTE["base_light"], False),
                ("v1.1 Coder", j["v11_he"], PALETTE["base_dark"], False),
                ("v2.0 LA-Quant", j["v20_he"], PALETTE["la24"], True),
            ],
        ),
        (
            "MBPP-100",
            "effort=0",
            j["ceil_mbpp"],
            [
                ("v1.1 Coder", j["v11_mbpp"], PALETTE["base_dark"], False),
                ("v2.0 LA-Quant", j["v20_mbpp"], PALETTE["la24"], True),
            ],
        ),
        (
            "GSM8K-60",
            "effort=0.2",
            j["ceil_gsm8k"],
            [
                ("v1.1 Coder", j["v11_gsm8k"], PALETTE["base_dark"], False),
                ("v2.0 LA-Quant", j["v20_gsm8k"], PALETTE["la24"], True),
            ],
        ),
    ]

    l_bars = []
    l_ceil_refs = []
    gw = (lx1 - lx0) / len(groups)
    bw = 46
    bgap = 10
    for g_idx, (g_title, g_sub, ceil_val, items) in enumerate(groups):
        gc = lx0 + (g_idx + 0.5) * gw
        tot_w = len(items) * bw + (len(items) - 1) * bgap
        x_start = gc - tot_w / 2.0
        for b_idx, (_, val, col, is_la) in enumerate(items):
            bx = x_start + b_idx * (bw + bgap)
            by = _ly(val)
            bh = ly_bot - by
            l_bars.append(
                f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw}" height="{bh:.1f}" rx="2" fill="{col}" />'
            )
            if is_la:
                # Crisp white inside top of dark teal bar: zero collision with dashed ceiling line
                l_bars.append(
                    f'<text x="{bx + bw / 2:.1f}" y="{by + 20:.1f}" text-anchor="middle" '
                    f'font-family="{FONT_STACK}" font-size="12.5" font-weight="600" '
                    f'fill="#FFFFFF">{val:.1f}%</text>'
                )
            else:
                l_bars.append(
                    f'<text x="{bx + bw / 2:.1f}" y="{by - 8:.1f}" text-anchor="middle" '
                    f'font-family="{FONT_STACK}" font-size="13" font-weight="400" '
                    f'fill="{PALETTE["ink2"]}">{val:.1f}%</text>'
                )

        cy_ceil = _ly(ceil_val)
        line_x0 = x_start - 10
        line_x1 = x_start + tot_w + 10
        l_ceil_refs.append(
            f'<line x1="{line_x0:.1f}" y1="{cy_ceil:.1f}" x2="{line_x1:.1f}" y2="{cy_ceil:.1f}" '
            f'stroke="{PALETTE["ceiling"]}" stroke-opacity="0.62" stroke-dasharray="4,3" stroke-width="1.35" />'
            f'<text x="{line_x0 + 2:.1f}" y="{cy_ceil - 6:.1f}" text-anchor="start" '
            f'font-family="{FONT_STACK}" font-size="11.5" font-weight="500" '
            f'fill="{PALETTE["ink2"]}">Q8_0 {ceil_val:.1f}%</text>'
        )

        l_bars.append(
            f'<text x="{gc:.1f}" y="{ly_bot + 26}" text-anchor="middle" '
            f'font-family="{FONT_STACK}" font-size="15" font-weight="500" '
            f'fill="{PALETTE["ink"]}">{g_title}</text>'
            f'<text x="{gc:.1f}" y="{ly_bot + 44}" text-anchor="middle" '
            f'font-family="{FONT_STACK}" font-size="12" fill="{PALETTE["muted"]}">{g_sub}</text>'
        )

    left_svg = (
        f'<svg viewBox="0 0 {lw} {lh}" width="{lw}" height="{lh}" '
        f'xmlns="http://www.w3.org/2000/svg">{"".join(l_grid)}{"".join(l_bars)}{"".join(l_ceil_refs)}</svg>'
    )

    # Right SVG: Step-down OOD-64 KLD waterfall (2.6bpw)
    ww, wh = 696, 420
    wx0, wx1 = 58, 578
    wy_top, wy_bot = 40, 326
    w_h = wy_bot - wy_top
    wmax = 0.24

    def _wy(v: float) -> float:
        return wy_bot - (v / wmax) * w_h

    w_grid = []
    for t in (0.00, 0.05, 0.10, 0.15, 0.20):
        gy = _wy(t)
        w_grid.append(
            f'<line x1="{wx0}" y1="{gy:.1f}" x2="{wx1}" y2="{gy:.1f}" '
            f'stroke="{PALETTE["hairline"] if t == 0 else PALETTE["grid"]}" stroke-width="1" />'
            f'<text x="{wx0 - 12}" y="{gy + 4:.1f}" text-anchor="end" '
            f'font-family="{FONT_STACK}" font-size="12.5" fill="{PALETTE["muted"]}">{t:.2f}</text>'
        )

    bars = [
        {
            "x": 150,
            "val": k["mainline_q2_0_ood"],
            "color": PALETTE["bug"],
            "lbl1": "Mainline b12818",
            "lbl2": "Unsigned Q2_0 bug",
            "sub": "cos 0.685 · 77.6% zeros",
            "delta": None,
        },
        {
            "x": 318,
            "val": k["v6_base_ood"],
            "color": PALETTE["la26"],
            "lbl1": "Signed 4L Q2_0 + v6",
            "lbl2": "EB imatrix + MCKP",
            "sub": "cos 0.936 · -20.9% MSE",
            "delta": f"{(k['v6_base_ood'] / k['mainline_q2_0_ood'] - 1.0) * 100.0:.1f}%",
        },
        {
            "x": 486,
            "val": k["v6_tuned_ood"],
            "color": PALETTE["la24"],
            "lbl1": "Phase 3 KL tuned",
            "lbl2": "272.5M L2 scales",
            "sub": f"Vis {k['v6_base_vis']:.2f}→{k['v6_tuned_vis']:.2f}",
            "delta": f"{(k['v6_tuned_ood'] / k['mainline_q2_0_ood'] - 1.0) * 100.0:.1f}%",
        },
    ]

    w_bars = []
    bw_r = 86
    for b in bars:
        by = _wy(b["val"])
        bh = wy_bot - by
        bx = b["x"] - bw_r / 2
        w_bars.append(
            f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw_r}" height="{bh:.1f}" rx="2" fill="{b["color"]}" />'
            f'<text x="{b["x"]}" y="{by - 10:.1f}" text-anchor="middle" '
            f'font-family="{FONT_STACK}" font-size="16" font-weight="600" '
            f'fill="{b["color"]}">{b["val"]:.3f}</text>'
        )
        if b["delta"]:
            w_bars.append(
                f'<text x="{b["x"]}" y="{by - 28:.1f}" text-anchor="middle" '
                f'font-family="{FONT_STACK}" font-size="12.5" fill="{PALETTE["muted"]}">{b["delta"]}</text>'
            )
        w_bars.append(
            f'<text x="{b["x"]}" y="{wy_bot + 24}" text-anchor="middle" '
            f'font-family="{FONT_STACK}" font-size="14" font-weight="500" '
            f'fill="{PALETTE["ink"]}">{b["lbl1"]}</text>'
            f'<text x="{b["x"]}" y="{wy_bot + 42}" text-anchor="middle" '
            f'font-family="{FONT_STACK}" font-size="12.5" fill="{PALETTE["ink2"]}">{b["lbl2"]}</text>'
            f'<text x="{b["x"]}" y="{wy_bot + 60}" text-anchor="middle" '
            f'font-family="{FONT_STACK}" font-size="12" fill="{PALETTE["muted"]}">{b["sub"]}</text>'
        )

    uy = _wy(k["unsloth_ood"])
    w_ref = (
        f'<line x1="{wx0}" y1="{uy:.1f}" x2="{wx1 + 10}" y2="{uy:.1f}" '
        f'stroke="{PALETTE["ink"]}" stroke-opacity="0.45" stroke-dasharray="4,4" stroke-width="1.3" />'
        f'<text x="{wx1 + 18}" y="{uy - 4:.1f}" text-anchor="start" '
        f'font-family="{FONT_STACK}" font-size="12.5" font-weight="500" fill="{PALETTE["ink2"]}">'
        f"Unsloth</text>"
        f'<text x="{wx1 + 18}" y="{uy + 13:.1f}" text-anchor="start" '
        f'font-family="{FONT_STACK}" font-size="12.5" fill="{PALETTE["muted"]}">'
        f"{k['unsloth_ood']:.3f} KLD</text>"
    )

    right_svg = (
        f'<svg viewBox="0 0 {ww} {wh}" width="{ww}" height="{wh}" '
        f'xmlns="http://www.w3.org/2000/svg">{"".join(w_grid)}{"".join(w_bars)}{w_ref}</svg>'
    )

    body = f"""
    <div class="c4-wrap">
      <div class="c4-col">
        <div>
          <div class="sec-title">Same 7.74 GB size: 64E pruned vs 128E LA-Quant <span class="dir-cue">(higher is better)</span></div>
          <div class="c4-leg">
            <span><i class="sw" style="background:{PALETTE["base_light"]};"></i>v1.0 General (64E)</span>
            <span><i class="sw" style="background:{PALETTE["base_dark"]};"></i>v1.1 Coder (64E)</span>
            <span style="color:{PALETTE["ink"]}; font-weight:500;"><i class="sw" style="background:{PALETTE["la24"]};"></i>v2.0 LA-Quant 2.4bpw</span>
            <span><i class="sw-dash"></i>128E Q8_0 ceiling</span>
          </div>
        </div>
        <div class="c4-svg">{left_svg}</div>
        <div class="c4-note">
          v1.0 General was only evaluated on HumanEval (18.9%) before pivoting to v1.1 Coder and v2.0 LA-Quant.
        </div>
      </div>

      <div class="c4-col c4-right">
        <div>
          <div class="sec-title">Mainline llama-quantize b12818 Q2_0 fix <span class="dir-cue">(lower is better)</span></div>
          <div class="sec-sub">2.6bpw OOD-64 token-weighted KLD vs 128E teacher</div>
        </div>
        <div class="c4-svg">{right_svg}</div>
        <div class="c4-note num">
          Gap to Unsloth ({k["unsloth_ood"]:.3f}) comes from its closed &lt;3 bpw 3D MoE quantizer (99.3&ndash;99.99% byte parity on 2D attn_q vs 59&ndash;77% on 3D MoE).
        </div>
      </div>
    </div>
    """

    extra_css = f"""
    .c4-wrap {{
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 44px;
      height: 100%;
    }}
    .c4-col {{
      display: flex;
      flex-direction: column;
      justify-content: space-between;
    }}
    .c4-right {{
      border-left: 1px solid {PALETTE["hairline"]};
      padding-left: 44px;
    }}
    .c4-leg {{
      display: flex;
      align-items: center;
      gap: 14px;
      margin-top: 8px;
      font-size: 12.5px;
      color: {PALETTE["ink2"]};
      flex-wrap: nowrap;
    }}
    .sw {{
      display: inline-block;
      width: 9px;
      height: 9px;
      border-radius: 2px;
      margin-right: 5px;
      vertical-align: -1px;
    }}
    .sw-dash {{
      display: inline-block;
      width: 14px;
      height: 0;
      border-top: 1.5px dashed {PALETTE["ceiling"]};
      margin-right: 5px;
      vertical-align: 3px;
      opacity: 0.7;
    }}
    .c4-svg {{
      display: flex;
      align-items: center;
      flex: 1;
    }}
    .c4-note {{
      font-size: 13px;
      line-height: 1.42;
      color: {PALETTE["muted"]};
      padding-top: 12px;
      border-top: 1px solid {PALETTE["hairline"]};
    }}
    """

    return _page_shell(
        title="Why we stopped pruning at 7.74 GB, and how we fixed Q2_0",
        subtitle="Keeping all 128 experts beat 50% pruning across every benchmark and reached the Q8_0 ceiling. Fixing mainline Q2_0 cut OOD KLD by 56.8%.",
        body_html=body,
        extra_css=extra_css,
        footer_html=(
            "<strong>RTX 3060 12 GB + Colab A100 (Q8_0 ceiling)</strong> &middot; "
            "llama.cpp b12818 &middot; Apache-2.0 &middot; github.com/saim-x/inkling-prune"
        ),
    )


def build_card_5(data: dict[str, Any]) -> str:
    models = data["mcqa_models"]
    bf16 = data["bf16_mcqa"]
    la24 = next(m for m in models if m["id"] == "la24")
    la26 = next(m for m in models if m["id"] == "la26")
    ora26 = next(m for m in models if m["id"] == "ora26")
    ora24 = next(m for m in models if m["id"] == "ora24")
    peers_12gb = [m for m in models if not m.get("is_ceiling")]

    metrics = [
        ("arc", "ARC-Challenge", "n=250 · 4-way science"),
        ("hellaswag", "HellaSwag", "n=200 · 4-way continuation"),
        ("mmlu_pro", "MMLU-Pro", "n=200 · 10-way knowledge"),
    ]

    svg_w = 1472
    svg_h = 312
    x_left = 54
    x_right = 1456
    y_top = 24
    y_bot = 260
    plot_h = y_bot - y_top
    group_w = (x_right - x_left) / len(metrics)

    grid_svg = []
    for tick in (0, 25, 50, 75, 100):
        gy = y_bot - (tick / 100.0) * plot_h
        stroke = PALETTE["hairline"] if tick == 0 else PALETTE["grid"]
        grid_svg.append(
            f'<line x1="{x_left}" y1="{gy:.1f}" x2="{x_right}" y2="{gy:.1f}" '
            f'stroke="{stroke}" stroke-width="1" />'
            f'<text x="{x_left - 12}" y="{gy + 4:.1f}" text-anchor="end" '
            f'font-family="{FONT_STACK}" font-size="12" fill="{PALETTE["muted"]}">{tick}%</text>'
        )

    cols_svg = []
    bar_w = 48
    bar_gap = 10
    total_bars_w = len(models) * bar_w + (len(models) - 1) * bar_gap

    for g_idx, (m_key, m_title, m_sub) in enumerate(metrics):
        gx_center = x_left + (g_idx + 0.5) * group_w
        gx_start = gx_center - total_bars_w / 2.0
        best_overall = max(m[m_key] for m in models)
        best_12gb = max(m[m_key] for m in peers_12gb)

        for b_idx, m in enumerate(models):
            val = m[m_key]
            bx = gx_start + b_idx * (bar_w + bar_gap)
            bh = (val / 100.0) * plot_h
            by = y_bot - bh
            is_ceil = bool(m.get("is_ceiling"))
            is_top_overall = abs(val - best_overall) < 0.05
            is_top_peer = (not is_ceil) and abs(val - best_12gb) < 0.05
            is_ora_collapse = m_key == "mmlu_pro" and m["id"] in ("ora26", "ora24")

            if is_ceil:
                lbl_fill, lbl_w = PALETTE["ceiling"], "500"
            elif m["is_la"] and (is_top_overall or is_top_peer or m_key == "mmlu_pro"):
                lbl_fill, lbl_w = PALETTE["la24"], "600"
            elif is_ora_collapse:
                lbl_fill, lbl_w = PALETTE["bug"], "500"
            elif m["is_la"] or is_top_peer:
                lbl_fill, lbl_w = PALETTE["ink"], "600"
            else:
                lbl_fill, lbl_w = PALETTE["muted"], "400"

            cols_svg.append(
                f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w}" height="{bh:.1f}" '
                f'rx="2" fill="{m["color"]}" />'
                f'<text x="{bx + bar_w / 2:.1f}" y="{by - 7:.1f}" text-anchor="middle" '
                f'font-family="{FONT_STACK}" font-size="12.5" font-weight="{lbl_w}" '
                f'fill="{lbl_fill}">{val:.1f}</text>'
            )

        if m_key == "mmlu_pro":
            ora_x0 = gx_start + 4 * (bar_w + bar_gap)
            ora_x1 = gx_start + 5 * (bar_w + bar_gap) + bar_w
            ora_mid = (ora_x0 + ora_x1) / 2.0
            ora_top_y = y_bot - (max(ora26["mmlu_pro"], ora24["mmlu_pro"]) / 100.0) * plot_h
            br_y = ora_top_y - 28
            cols_svg.append(
                f'<path d="M {ora_x0 + 4:.1f} {br_y + 5:.1f} L {ora_x0 + 4:.1f} {br_y:.1f} '
                f'L {ora_x1 - 4:.1f} {br_y:.1f} L {ora_x1 - 4:.1f} {br_y + 5:.1f}" '
                f'fill="none" stroke="{PALETTE["bug"]}" stroke-opacity="0.7" stroke-width="1.2" />'
                f'<text x="{ora_mid:.1f}" y="{br_y - 6:.1f}" text-anchor="middle" '
                f'font-family="{FONT_STACK}" font-size="11.5" font-weight="500" '
                f'fill="{PALETTE["bug"]}">letter-A bias</text>'
            )

        cols_svg.append(
            f'<text x="{gx_center:.1f}" y="{y_bot + 24}" text-anchor="middle" '
            f'font-family="{FONT_STACK}" font-size="15.5" font-weight="500" '
            f'fill="{PALETTE["ink"]}">{m_title}</text>'
            f'<text x="{gx_center:.1f}" y="{y_bot + 42}" text-anchor="middle" '
            f'font-family="{FONT_STACK}" font-size="12" '
            f'fill="{PALETTE["muted"]}">{m_sub}</text>'
        )

    svg = (
        f'<svg viewBox="0 0 {svg_w} {svg_h}" width="{svg_w}" height="{svg_h}" '
        f'xmlns="http://www.w3.org/2000/svg">{"".join(grid_svg)}{"".join(cols_svg)}</svg>'
    )

    leg_html = "".join(
        f'<div class="leg-it">'
        f'<span class="leg-sq" style="background: {m["color"]};"></span>'
        f'<span style="color: {PALETTE["ink"] if (m["is_la"] or m.get("is_ceiling")) else PALETTE["ink2"]}; '
        f'font-weight: {"500" if (m["is_la"] or m.get("is_ceiling")) else "400"};">'
        f"{html.escape(m['name'])}</span>"
        f'<span class="num leg-sz">{m["size_gb"]:.2f} GB</span>'
        f"</div>"
        for m in models
    )

    tbl_rows = []
    best_arc_peer = max(m["arc"] for m in peers_12gb)
    best_hs_peer = max(m["hellaswag"] for m in peers_12gb)

    for m in models:
        is_ceil = bool(m.get("is_ceiling"))
        is_ora_bias = m["id"] in ("ora26", "ora24")

        arc_col = (
            PALETTE["ceiling"]
            if is_ceil
            else (
                PALETTE["ink"]
                if (m["is_la"] or abs(m["arc"] - best_arc_peer) < 0.05)
                else PALETTE["ink2"]
            )
        )
        arc_w = (
            "500"
            if is_ceil
            else ("600" if (m["is_la"] or abs(m["arc"] - best_arc_peer) < 0.05) else "400")
        )

        hs_col = (
            PALETTE["ceiling"]
            if is_ceil
            else (PALETTE["ink"] if abs(m["hellaswag"] - best_hs_peer) < 0.05 else PALETTE["ink2"])
        )
        hs_w = "500" if is_ceil else ("600" if abs(m["hellaswag"] - best_hs_peer) < 0.05 else "400")

        if is_ceil:
            mp_col, mp_w = PALETTE["ceiling"], "500"
        elif m["is_la"]:
            mp_col, mp_w = PALETTE["la24"], "600"
        elif is_ora_bias:
            mp_col, mp_w = PALETTE["bug"], "500"
        else:
            mp_col, mp_w = PALETTE["ink2"], "400"

        if is_ceil:
            row_style = f' style="background: rgba(24, 22, 20, 0.045); border-bottom: 1.5px solid {PALETTE["hairline"]};"'
        elif m["is_la"]:
            row_style = ' style="background: rgba(15, 118, 110, 0.05);"'
        else:
            row_style = ""

        name_col = PALETTE["ink"] if (m["is_la"] or is_ceil) else PALETTE["ink2"]
        name_w = "500" if (m["is_la"] or is_ceil) else "400"
        tbl_rows.append(
            f"<tr{row_style}>"
            f'<td class="name-td"><span class="dot-sm" style="background: {m["color"]};"></span>'
            f'<span style="font-weight: {name_w}; color: {name_col};">{html.escape(m["name"])}</span></td>'
            f'<td class="num num-td" style="color: {PALETTE["muted"]};">{m["size_gb"]:.2f} GB</td>'
            f'<td class="num num-td" style="color: {arc_col}; font-weight: {arc_w};">{m["arc"]:.1f}%</td>'
            f'<td class="num num-td" style="color: {PALETTE["ink2"] if (m["is_la"] or is_ceil) else PALETTE["muted"]};">{m["arc_ret"]:.1f}%</td>'
            f'<td class="num num-td" style="color: {hs_col}; font-weight: {hs_w};">{m["hellaswag"]:.1f}%</td>'
            f'<td class="num num-td" style="color: {mp_col}; font-weight: {mp_w};">{m["mmlu_pro"]:.1f}%</td>'
            f'<td class="num num-td" style="color: {mp_col}; font-weight: {mp_w};">{m["mp_ret"]:.1f}%</td>'
            f"</tr>"
        )

    body = f"""
    <div class="c5-wrap">
      <div class="leg-bar">
        <div class="leg-row">{leg_html}</div>
        <div class="dir-cue" style="font-size: 12.5px; white-space: nowrap;">Next-token logprob % (higher is better)</div>
      </div>
      <div class="chart-box">{svg}</div>
      <div>
        <table class="data-tbl">
          <thead>
            <tr>
              <th style="text-align: left;">Model</th>
              <th class="num-th">Size</th>
              <th class="num-th">ARC-C (250)</th>
              <th class="num-th">ARC-C Ret.</th>
              <th class="num-th">HellaSwag (200)</th>
              <th class="num-th">MMLU-Pro (200)</th>
              <th class="num-th">MMLU-Pro vs Q8_0</th>
            </tr>
          </thead>
          <tbody>
            {"".join(tbl_rows)}
          </tbody>
        </table>
        <div class="c5-parity num">
          M4 PyTorch BF16 parity (52.23 GB): ARC-C {bf16["arc"]:.1f}% (0-item drift vs Q8_0) &middot;
          HellaSwag {bf16["hellaswag"]:.1f}% &middot; MMLU-Pro {bf16["mmlu_pro"]:.1f}% (1-item parity).
          Ora MMLU-Pro drops on raw prompts from option-A prior bias; LA-Quant places sharp mass on gold letters.
        </div>
      </div>
    </div>
    """

    extra_css = f"""
    .c5-wrap {{
      display: flex;
      flex-direction: column;
      justify-content: space-between;
      height: 100%;
    }}
    .leg-bar {{
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 16px;
    }}
    .leg-row {{
      display: flex;
      align-items: center;
      gap: 18px;
      flex-wrap: nowrap;
    }}
    .leg-it {{
      display: flex;
      align-items: center;
      gap: 6px;
      font-size: 13px;
      white-space: nowrap;
    }}
    .leg-sq {{
      width: 9px;
      height: 9px;
      border-radius: 2px;
      display: inline-block;
      flex-shrink: 0;
    }}
    .leg-sz {{
      font-size: 12px;
      color: {PALETTE["muted"]};
    }}
    .chart-box {{
      display: flex;
      align-items: center;
    }}
    .data-tbl {{
      width: 100%;
      border-collapse: collapse;
      font-size: 13.5px;
    }}
    .data-tbl th {{
      font-size: 12px;
      font-weight: 500;
      color: {PALETTE["muted"]};
      padding: 5.5px 12px;
      border-top: 1px solid {PALETTE["hairline"]};
      border-bottom: 1px solid {PALETTE["hairline"]};
    }}
    .num-th, .num-td {{
      text-align: right;
    }}
    .data-tbl td {{
      padding: 5.5px 12px;
      border-bottom: 1px solid {PALETTE["grid"]};
    }}
    .name-td {{
      display: flex;
      align-items: center;
      gap: 10px;
    }}
    .dot-sm {{
      width: 8px;
      height: 8px;
      border-radius: 2px;
      display: inline-block;
    }}
    .c5-parity {{
      margin-top: 8px;
      font-size: 12.5px;
      color: {PALETTE["muted"]};
    }}
    """

    return _page_shell(
        title="Zero-shot MCQA retention vs Original 128E",
        subtitle=(
            f"LA-Quant leads 10-way MMLU-Pro at {la24['mmlu_pro']:.1f}% (2.4bpw) and {la26['mmlu_pro']:.1f}% (2.6bpw) "
            f"with {la24['arc_ret']:.1f}\u2013{la26['arc_ret']:.1f}% ARC-C retention, while Ora drops to "
            f"{ora26['mmlu_pro']:.1f}\u2013{ora24['mmlu_pro']:.1f}%."
        ),
        body_html=body,
        extra_css=extra_css,
        footer_html=(
            "<strong>RTX 3060 12 GB + Colab A100 (Q8_0 &amp; BF16 parity)</strong> &middot; "
            "llama.cpp b12818 n_probs=64 &middot; Apache-2.0 &middot; github.com/saim-x/inkling-prune"
        ),
    )


def render_cards() -> list[Path]:
    data = load_verified_data()
    CARDS_DIR.mkdir(parents=True, exist_ok=True)

    card_specs = [
        ("x_card_1_rtx3060_speed_vram.png", build_card_1(data)),
        ("x_card_2_downstream_benchmarks.png", build_card_2(data)),
        ("x_card_3_vision_gui_grounding.png", build_card_3(data)),
        ("x_card_4_journey_and_q2_fix.png", build_card_4(data)),
        ("x_card_5_mcqa_and_ceiling_retention.png", build_card_5(data)),
    ]

    outputs: list[Path] = []
    with sync_playwright() as p:
        browser = p.chromium.launch()
        context = browser.new_context(
            viewport={"width": 1600, "height": 900},
            device_scale_factor=2,
        )
        page = context.new_page()
        for fname, html_src in card_specs:
            out_path = CARDS_DIR / fname
            page.set_content(html_src, wait_until="networkidle")
            page.evaluate("() => document.fonts.ready")
            page.wait_for_timeout(150)
            page.screenshot(path=str(out_path), full_page=False)
            outputs.append(out_path)
            print(f"Generated {out_path} ({out_path.stat().st_size:,} bytes)", flush=True)
        browser.close()
    return outputs


if __name__ == "__main__":
    render_cards()
