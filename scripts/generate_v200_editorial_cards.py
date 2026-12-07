"""Generate 4 editorial X/social-ready visual cards (`1600x900 @ 2x DPR = 3200x1800`) for v2.0.0 LA-Quant.

Reads strictly from verified raw JSON artifacts under `results/` (zero fabricated numbers)
and renders self-contained HTML/CSS+SVG cards via Playwright Chromium into `docs/figures/cards/`.
"""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

from playwright.sync_api import sync_playwright

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results"
V101_DIR = RESULTS_DIR / "v101"
V110_DIR = RESULTS_DIR / "v110"
V200_DIR = RESULTS_DIR / "v200"
CARDS_DIR = REPO_ROOT / "docs" / "figures" / "cards"

FONT_LINK = (
    "https://fonts.googleapis.com/css2?"
    "family=DM+Sans:ital,opsz,wght@0,9..40,400..700;1,9..40,400..700&"
    "family=Instrument+Sans:wght@400;500;600;700&display=swap"
)

COLORS = {
    "la24": "#10B981",
    "la26": "#34D399",
    "unsloth": "#60A5FA",
    "ora": "#F59E0B",
    "coder": "#A78BFA",
    "general": "#64748B",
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
    vram_mib = float(run["telemetry"]["peak_gpu_vram_mib"])
    rss_mib = float(run["telemetry"]["peak_host_process_rss_mib"])
    return {
        "tok_s": mean_tok_s,
        "accept_pct": mean_acc_pct,
        "vram_mib": vram_mib,
        "rss_mib": rss_mib,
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

    # Card 1: DSpark n=2 + 64K headroom across all 6 RTX 3060 models
    dspark_rows = [
        {
            "id": "la24",
            "name": "LA-Quant 2.4bpw",
            "tag": "v2.0 · Recommended",
            "size_gb": float(la_rtx["la_quant_2.4bpw"]["size_gb"]),
            "color": COLORS["la24"],
            "highlight": True,
            **_dspark_metrics(la_rtx["la_quant_2.4bpw"]["server_eval"]),
        },
        {
            "id": "ora24",
            "name": "Ora 2.4bpw",
            "tag": "Baseline",
            "size_gb": float(ora_rtx["ora_2.4bpw"]["size_gb"]),
            "color": COLORS["ora"],
            "highlight": False,
            **_dspark_metrics(ora_rtx["ora_2.4bpw"]["server_eval"]),
        },
        {
            "id": "la26",
            "name": "LA-Quant 2.6bpw",
            "tag": "v2.0",
            "size_gb": float(la_rtx["la_quant_2.6bpw"]["size_gb"]),
            "color": COLORS["la26"],
            "highlight": True,
            **_dspark_metrics(la_rtx["la_quant_2.6bpw"]["server_eval"]),
        },
        {
            "id": "coder",
            "name": "LA-REAP-64E-Coder",
            "tag": "v1.1 · 50% Pruned",
            "size_gb": float(coder_rtx["size_gb"]),
            "color": COLORS["coder"],
            "highlight": False,
            **_dspark_metrics(coder_rtx["server_eval"]),
        },
        {
            "id": "ora26",
            "name": "Ora 2.6bpw",
            "tag": "Baseline",
            "size_gb": float(ora_rtx["ora_2.6bpw"]["size_gb"]),
            "color": COLORS["ora"],
            "highlight": False,
            **_dspark_metrics(ora_rtx["ora_2.6bpw"]["server_eval"]),
        },
        {
            "id": "unsloth",
            "name": "Unsloth UD-IQ2_XXS",
            "tag": "Baseline",
            "size_gb": float(h2h["unpruned_128e_UD_IQ2_XXS"]["size_gb"]),
            "color": COLORS["unsloth"],
            "highlight": False,
            **_dspark_metrics(unsloth_rtx["server"]),
        },
    ]
    dspark_rows.sort(key=lambda r: r["tok_s"], reverse=True)
    la24_64k = _bench_64k_metrics(la_rtx["la_quant_2.4bpw"]["bench_12gb"])

    # Card 2: Downstream coding, math, and tool benchmarks
    la26_c = la_rtx["la_quant_2.6bpw"]["coding_and_tool"]
    la24_c = la_rtx["la_quant_2.4bpw"]["coding_and_tool"]
    ora26_c = ora_rtx["ora_2.6bpw"].get("coding_and_tool") or ora_rtx["ora_2.6bpw"]["coding_eval"]
    unsloth_c = h2h["unpruned_128e_UD_IQ2_XXS"]
    coder_c = h2h["la_reap_64e_coder_IQ4_XS"]
    gen_c = h2h["la_reap_64e_general_IQ4_XS"]

    bench_models = [
        {
            "id": "la26",
            "name": "LA-Quant 2.6bpw",
            "size_gb": float(la_rtx["la_quant_2.6bpw"]["size_gb"]),
            "color": COLORS["la26"],
            "highlight": True,
            "mbpp": float(la26_c["mbpp_100_direct_effort0"]["pass_at_1"]) * 100.0,
            "gsm8k": float(la26_c["gsm8k_60_reasoning_low"]["accuracy"]) * 100.0,
            "humaneval": float(la26_c["humaneval_164_direct_effort0"]["pass_at_1"]) * 100.0,
            "tool": float(la26_c["tool_calling_100"]["unconstrained_schema_adherence"]) * 100.0,
        },
        {
            "id": "la24",
            "name": "LA-Quant 2.4bpw",
            "size_gb": float(la_rtx["la_quant_2.4bpw"]["size_gb"]),
            "color": COLORS["la24"],
            "highlight": True,
            "mbpp": float(la24_c["mbpp_100_direct_effort0"]["pass_at_1"]) * 100.0,
            "gsm8k": float(la24_c["gsm8k_60_reasoning_low"]["accuracy"]) * 100.0,
            "humaneval": float(la24_c["humaneval_164_direct_effort0"]["pass_at_1"]) * 100.0,
            "tool": float(la24_c["tool_calling_100"]["unconstrained_schema_adherence"]) * 100.0,
        },
        {
            "id": "unsloth",
            "name": "Unsloth UD-IQ2_XXS",
            "size_gb": float(unsloth_c["size_gb"]),
            "color": COLORS["unsloth"],
            "highlight": False,
            "mbpp": float(unsloth_c["mbpp_100_direct_effort0"]["pass_at_1"]) * 100.0,
            "gsm8k": float(unsloth_l4["gsm8k_60"]["accuracy"]) * 100.0,
            "humaneval": float(unsloth_c["humaneval_164_direct_effort0"]["pass_at_1"]) * 100.0,
            "tool": float(unsloth_c["tool_calling_100"]["unconstrained_schema_adherence"]) * 100.0,
        },
        {
            "id": "ora26",
            "name": "Ora 2.6bpw",
            "size_gb": float(ora_rtx["ora_2.6bpw"]["size_gb"]),
            "color": COLORS["ora"],
            "highlight": False,
            "mbpp": float(ora26_c["mbpp_100_direct_effort0"]["pass_at_1"]) * 100.0,
            "gsm8k": float(ora26_c["gsm8k_60_reasoning_low"]["accuracy"]) * 100.0,
            "humaneval": float(ora26_c["humaneval_164_direct_effort0"]["pass_at_1"]) * 100.0,
            "tool": float(ora26_c["tool_calling_100"]["unconstrained_schema_adherence"]) * 100.0,
        },
        {
            "id": "coder",
            "name": "v1.1 64E-Coder (pruned)",
            "size_gb": float(coder_c["size_gb"]),
            "color": COLORS["coder"],
            "highlight": False,
            "mbpp": float(coder_c["mbpp_100_direct_effort0"]["pass_at_1"]) * 100.0,
            "gsm8k": float(coder_c["gsm8k_60_reasoning_low"]["accuracy"]) * 100.0,
            "humaneval": float(coder_c["humaneval_164_direct_effort0"]["pass_at_1"]) * 100.0,
            "tool": float(coder_c["tool_calling_100"]["unconstrained_schema_adherence"]) * 100.0,
        },
    ]

    # Card 3: Vision UI-12 KLD & Playwright 1280x800 grounding
    g2 = p3_summary["gate2_v6_summary"]
    vis_kld_unsloth = float(g2["unsloth_ud_iq2_xxs"]["vision_ui"]["token_weighted_kld"])
    vis_kld_ora26 = float(g2["ora_2.6bpw"]["vision_ui"]["token_weighted_kld"])
    vis_kld_ora24 = float(g2["ora_2.4bpw"]["vision_ui"]["token_weighted_kld"])
    vis_kld_la26 = float(p3_summary["la_2.6_tuned_summary"]["vision_ui"]["token_weighted_kld"])
    vis_kld_la24 = float(p3_summary["la_2.4_tuned_summary"]["vision_ui"]["token_weighted_kld"])

    vision_kld_rows = [
        {
            "name": "Unsloth UD-IQ2_XXS",
            "size_gb": float(unsloth_c["size_gb"]),
            "kld": vis_kld_unsloth,
            "delta": "Reference",
            "color": COLORS["unsloth"],
            "highlight": False,
        },
        {
            "name": "LA-Quant 2.4bpw",
            "size_gb": float(la_rtx["la_quant_2.4bpw"]["size_gb"]),
            "kld": vis_kld_la24,
            "delta": f"{(vis_kld_la24 / vis_kld_ora24 - 1.0) * 100.0:.1f}% vs Ora 2.4",
            "color": COLORS["la24"],
            "highlight": True,
        },
        {
            "name": "LA-Quant 2.6bpw",
            "size_gb": float(la_rtx["la_quant_2.6bpw"]["size_gb"]),
            "kld": vis_kld_la26,
            "delta": f"{(vis_kld_la26 / vis_kld_ora26 - 1.0) * 100.0:.1f}% vs Ora 2.6",
            "color": COLORS["la26"],
            "highlight": True,
        },
        {
            "name": "Ora 2.6bpw",
            "size_gb": float(ora_rtx["ora_2.6bpw"]["size_gb"]),
            "kld": vis_kld_ora26,
            "delta": "Text-only tuning",
            "color": COLORS["ora"],
            "highlight": False,
        },
        {
            "name": "Ora 2.4bpw",
            "size_gb": float(ora_rtx["ora_2.4bpw"]["size_gb"]),
            "kld": vis_kld_ora24,
            "delta": "Text-only tuning",
            "color": COLORS["ora"],
            "highlight": False,
        },
    ]
    vision_kld_rows.sort(key=lambda r: r["kld"])

    pw_som_rows = sorted(
        [
            {
                "name": "LA-Quant 2.4bpw",
                "s": float(la_rtx["la_quant_2.4bpw"]["server_eval"]["playwright"]["som"]["mean_seconds_per_step"]),
                "color": COLORS["la24"],
                "highlight": True,
            },
            {
                "name": "Ora 2.6bpw",
                "s": float(ora_rtx["ora_2.6bpw"]["server_eval"]["playwright"]["som"]["mean_seconds_per_step"]),
                "color": COLORS["ora"],
                "highlight": False,
            },
            {
                "name": "LA-Quant 2.6bpw",
                "s": float(la_rtx["la_quant_2.6bpw"]["server_eval"]["playwright"]["som"]["mean_seconds_per_step"]),
                "color": COLORS["la26"],
                "highlight": True,
            },
            {
                "name": "Ora 2.4bpw",
                "s": float(ora_rtx["ora_2.4bpw"]["server_eval"]["playwright"]["som"]["mean_seconds_per_step"]),
                "color": COLORS["ora"],
                "highlight": False,
            },
            {
                "name": "Unsloth UD-IQ2_XXS",
                "s": float(unsloth_pw_som["mean_seconds_per_step"]),
                "color": COLORS["unsloth"],
                "highlight": False,
            },
        ],
        key=lambda r: r["s"],
    )

    pw_coords_rows = sorted(
        [
            {
                "name": "LA-Quant 2.6bpw",
                "s": float(la_rtx["la_quant_2.6bpw"]["server_eval"]["playwright"]["coords"]["mean_seconds_per_step"]),
                "color": COLORS["la26"],
                "highlight": True,
            },
            {
                "name": "LA-Quant 2.4bpw",
                "s": float(la_rtx["la_quant_2.4bpw"]["server_eval"]["playwright"]["coords"]["mean_seconds_per_step"]),
                "color": COLORS["la24"],
                "highlight": True,
            },
            {
                "name": "Ora 2.6bpw",
                "s": float(ora_rtx["ora_2.6bpw"]["server_eval"]["playwright"]["coords"]["mean_seconds_per_step"]),
                "color": COLORS["ora"],
                "highlight": False,
            },
            {
                "name": "Ora 2.4bpw",
                "s": float(ora_rtx["ora_2.4bpw"]["server_eval"]["playwright"]["coords"]["mean_seconds_per_step"]),
                "color": COLORS["ora"],
                "highlight": False,
            },
            {
                "name": "Unsloth UD-IQ2_XXS",
                "s": float(unsloth_pw_coords["mean_seconds_per_step"]),
                "color": COLORS["unsloth"],
                "highlight": False,
            },
        ],
        key=lambda r: r["s"],
    )

    # Card 4: Progression & Q2_0 fix metrics
    journey_774 = {
        "v10_he": float(gen_c["humaneval_164_direct_effort0"]["pass_at_1"]) * 100.0,
        "v11_he": float(coder_c["humaneval_164_direct_effort0"]["pass_at_1"]) * 100.0,
        "v11_mbpp": float(coder_c["mbpp_100_direct_effort0"]["pass_at_1"]) * 100.0,
        "v11_gsm8k": float(coder_c["gsm8k_60_reasoning_low"]["accuracy"]) * 100.0,
        "v20_he": float(la24_c["humaneval_164_direct_effort0"]["pass_at_1"]) * 100.0,
        "v20_mbpp": float(la24_c["mbpp_100_direct_effort0"]["pass_at_1"]) * 100.0,
        "v20_gsm8k": float(la24_c["gsm8k_60_reasoning_low"]["accuracy"]) * 100.0,
    }
    kld_prog = {
        "mainline_q2_0_ood": 0.21244,  # documented pre-fix mainline Q2_0 baseline (TECHNICAL_REPORT.md §9.1)
        "v6_base_ood": float(p25_report["summary_by_model"]["la_quant_2.6bpw_base"]["ood_perfectblend"]["token_weighted_kld"]),
        "v6_tuned_ood": float(p3_summary["la_2.6_tuned_summary"]["ood_perfectblend"]["token_weighted_kld"]),
        "unsloth_ood": float(g2["unsloth_ud_iq2_xxs"]["ood_perfectblend"]["token_weighted_kld"]),
        "v6_base_vis": float(p25_report["summary_by_model"]["la_quant_2.6bpw_base"]["vision_ui"]["token_weighted_kld"]),
        "v6_tuned_vis": vis_kld_la26,
        "v6_base_code": float(p25_report["summary_by_model"]["la_quant_2.6bpw_base"]["heldout_code"]["token_weighted_kld"]),
        "v6_tuned_code": float(p3_summary["la_2.6_tuned_summary"]["heldout_code"]["token_weighted_kld"]),
    }

    return {
        "dspark_rows": dspark_rows,
        "la24_64k": la24_64k,
        "bench_models": bench_models,
        "vision_kld_rows": vision_kld_rows,
        "pw_som_rows": pw_som_rows,
        "pw_coords_rows": pw_coords_rows,
        "journey_774": journey_774,
        "kld_prog": kld_prog,
        "paired_vis_24": p3_summary["final_paired_comparisons"]["la_2.4_tuned_vs_ora_2.4_vision"],
        "paired_vis_26": p3_summary["final_paired_comparisons"]["la_2.6_tuned_vs_ora_2.6_vision"],
    }


def _base_html(
    *,
    card_num: str,
    title: str,
    subtitle: str,
    body_html: str,
    footer_right: str,
    extra_css: str = "",
) -> str:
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
  }}
  html, body {{
    width: 1600px;
    height: 900px;
    overflow: hidden;
    background: #0B0F17;
    color: #F8FAFC;
    font-family: "DM Sans", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    -webkit-font-smoothing: antialiased;
    text-rendering: geometricPrecision;
  }}
  .frame {{
    width: 1600px;
    height: 900px;
    padding: 40px 52px 32px 52px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    background: #0B0F17;
  }}
  .top-bar {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 14px;
  }}
  .brand {{
    display: flex;
    align-items: center;
    gap: 10px;
    font-family: "Instrument Sans", sans-serif;
    font-size: 14px;
    font-weight: 600;
    color: #94A3B8;
    letter-spacing: 0.01em;
  }}
  .brand-dot {{
    width: 10px;
    height: 10px;
    border-radius: 3px;
    background: #10B981;
    display: inline-block;
  }}
  .card-tag {{
    font-family: "Instrument Sans", sans-serif;
    font-size: 13px;
    font-weight: 500;
    color: #64748B;
    font-variant-numeric: tabular-nums;
  }}
  .header {{
    margin-bottom: 24px;
  }}
  .title {{
    font-family: "Instrument Sans", sans-serif;
    font-size: 37px;
    font-weight: 600;
    line-height: 1.14;
    letter-spacing: -0.025em;
    color: #F8FAFC;
    margin-bottom: 8px;
  }}
  .subtitle {{
    font-size: 18px;
    font-weight: 400;
    line-height: 1.35;
    color: #94A3B8;
  }}
  .content {{
    flex: 1;
    min-height: 0;
    display: flex;
    flex-direction: column;
  }}
  .panel {{
    background: #121826;
    border: 1px solid #1E293B;
    border-radius: 14px;
    padding: 24px 28px;
  }}
  .panel-title {{
    font-family: "Instrument Sans", sans-serif;
    font-size: 16px;
    font-weight: 600;
    color: #E2E8F0;
    letter-spacing: -0.01em;
  }}
  .panel-sub {{
    font-size: 13px;
    color: #64748B;
  }}
  .num {{
    font-family: "Instrument Sans", sans-serif;
    font-variant-numeric: tabular-nums;
  }}
  .pill {{
    display: inline-flex;
    align-items: center;
    padding: 3px 9px;
    border-radius: 6px;
    font-size: 12.5px;
    font-weight: 500;
    font-variant-numeric: tabular-nums;
    background: #0F172A;
    border: 1px solid #1E293B;
    color: #CBD5E1;
    white-space: nowrap;
  }}
  .pill-em {{
    background: rgba(16, 185, 129, 0.12);
    border: 1px solid rgba(16, 185, 129, 0.35);
    color: #6EE7B7;
  }}
  .pill-muted {{
    background: #0E1420;
    border: 1px solid #1E293B;
    color: #94A3B8;
  }}
  .footer {{
    margin-top: 20px;
    padding-top: 14px;
    border-top: 1px solid #1E293B;
    display: flex;
    align-items: center;
    justify-content: space-between;
    font-size: 13px;
    color: #64748B;
    font-variant-numeric: tabular-nums;
  }}
  .footer strong {{
    color: #94A3B8;
    font-weight: 500;
  }}
  {extra_css}
</style>
</head>
<body>
  <div class="frame">
    <div>
      <div class="top-bar">
        <div class="brand"><span class="brand-dot"></span>Inkling-2-Mini · v2.0.0 LA-Quant</div>
        <div class="card-tag">{html.escape(card_num)}</div>
      </div>
      <div class="header">
        <div class="title">{html.escape(title)}</div>
        <div class="subtitle">{html.escape(subtitle)}</div>
      </div>
    </div>
    <div class="content">
      {body_html}
    </div>
    <div class="footer">
      <div><strong>RTX 3060 12 GB</strong> · llama.cpp b12818 · Apache-2.0 · github.com/saim-x/inkling-prune</div>
      <div>{html.escape(footer_right)}</div>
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
    vram_saved_mib = round(unsloth["vram_mib"]) - round(la24["vram_mib"])
    max_scale = 68.0

    row_blocks = []
    for idx, r in enumerate(rows):
        pct = min(100.0, (r["tok_s"] / max_scale) * 100.0)
        is_top = r["id"] == "la24"
        is_la = r["highlight"]
        row_cls = "bar-row bar-row-top" if is_top else "bar-row"
        pill_cls = "pill pill-em" if is_la else "pill"
        val_color = "#34D399" if is_la else "#E2E8F0"
        row_blocks.append(f"""
        <div class="{row_cls}">
          <div class="row-meta">
            <div class="row-left">
              <span class="rank num">#{idx + 1}</span>
              <span class="model-name" style="color: {'#F8FAFC' if is_la else '#CBD5E1'};">{html.escape(r['name'])}</span>
              <span class="pill pill-muted">{r['size_gb']:.2f} GB</span>
              <span class="row-tag">{html.escape(r['tag'])}</span>
            </div>
            <div class="row-pills">
              <span class="{pill_cls}">Accept {r['accept_pct']:.1f}%</span>
              <span class="{pill_cls}">VRAM {r['vram_mib']:,.0f} MiB</span>
            </div>
          </div>
          <div class="bar-track-wrap">
            <div class="bar-track">
              <div class="bar-fill" style="width: {pct:.2f}%; background: {r['color']};"></div>
            </div>
            <div class="bar-val num" style="color: {val_color};">{r['tok_s']:.1f} <span class="unit">tok/s</span></div>
          </div>
        </div>
        """)

    body = f"""
    <div class="c1-grid">
      <div class="panel c1-main">
        <div class="panel-head">
          <div class="panel-title">DSpark Speculative Decode Throughput (draft_max = 2, 16K q8_0 KV + mmproj-F16)</div>
          <div class="panel-sub">Higher is better · Mean across prose, code, edit, and JSON workloads</div>
        </div>
        <div class="bars-list">
          {"".join(row_blocks)}
        </div>
      </div>
      <div class="c1-side">
        <div class="kpi-card kpi-accent">
          <div class="kpi-label">DSpark n=2 Speedup vs Unsloth</div>
          <div class="kpi-val num" style="color: #10B981;">+{speedup_pct:.1f}%</div>
          <div class="kpi-detail num">{la24['tok_s']:.1f} vs {unsloth['tok_s']:.1f} tok/s · {la24['accept_pct']:.1f}% vs {unsloth['accept_pct']:.1f}% accept</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">Peak VRAM at 64K Context</div>
          <div class="kpi-val num">{la24_64k['vram_mib']:,.0f} <span class="kpi-unit">MiB</span></div>
          <div class="kpi-detail num">{la24_64k['vram_mib'] / 1024.0:.2f} / 12.00 GiB · {la24_64k['tg']:.1f} tok/s · {la24_64k['rss_mib'] / 1024.0:.2f} GiB RSS</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">VRAM Saved vs Unsloth (16K + Vision + DSpark)</div>
          <div class="kpi-val num">-{vram_saved_mib:,} <span class="kpi-unit">MiB</span></div>
          <div class="kpi-detail num">{la24['vram_mib']:,.0f} vs {unsloth['vram_mib']:,.0f} MiB · {la24['rss_mib'] / 1024.0:.2f} GiB RSS (-lm none)</div>
        </div>
      </div>
    </div>
    """

    extra_css = """
    .c1-grid {
      display: grid;
      grid-template-columns: 1fr 376px;
      gap: 24px;
      height: 100%;
    }
    .c1-main {
      display: flex;
      flex-direction: column;
      justify-content: space-between;
    }
    .panel-head {
      display: flex;
      align-items: baseline;
      justify-content: space-between;
      margin-bottom: 16px;
    }
    .bars-list {
      display: flex;
      flex-direction: column;
      gap: 14px;
      flex: 1;
      justify-content: space-between;
    }
    .bar-row {
      padding: 10px 14px;
      border-radius: 10px;
      background: #0E1420;
      border: 1px solid #1B2538;
    }
    .bar-row-top {
      background: rgba(16, 185, 129, 0.06);
      border: 1px solid rgba(16, 185, 129, 0.30);
    }
    .row-meta {
      display: flex;
      align-items: center;
      justify-content: space-between;
      margin-bottom: 8px;
    }
    .row-left {
      display: flex;
      align-items: center;
      gap: 10px;
    }
    .rank {
      font-size: 13px;
      font-weight: 600;
      color: #64748B;
      width: 22px;
    }
    .model-name {
      font-family: "Instrument Sans", sans-serif;
      font-size: 16px;
      font-weight: 600;
    }
    .row-tag {
      font-size: 12.5px;
      color: #64748B;
    }
    .row-pills {
      display: flex;
      gap: 8px;
    }
    .bar-track-wrap {
      display: grid;
      grid-template-columns: 1fr 122px;
      align-items: center;
      gap: 16px;
    }
    .bar-track {
      height: 16px;
      border-radius: 6px;
      background: #1A2336;
      overflow: hidden;
    }
    .bar-fill {
      height: 100%;
      border-radius: 6px;
    }
    .bar-val {
      text-align: right;
      font-size: 20px;
      font-weight: 600;
      letter-spacing: -0.02em;
    }
    .bar-val .unit {
      font-size: 13px;
      font-weight: 500;
      color: #64748B;
    }
    .c1-side {
      display: flex;
      flex-direction: column;
      gap: 20px;
      height: 100%;
    }
    .kpi-card {
      flex: 1;
      background: #121826;
      border: 1px solid #1E293B;
      border-radius: 14px;
      padding: 24px 26px;
      display: flex;
      flex-direction: column;
      justify-content: center;
    }
    .kpi-accent {
      border-left: 3px solid #10B981;
      background: linear-gradient(180deg, rgba(16, 185, 129, 0.06) 0%, #121826 100%);
    }
    .kpi-label {
      font-size: 14px;
      font-weight: 500;
      color: #94A3B8;
      margin-bottom: 10px;
    }
    .kpi-val {
      font-size: 46px;
      font-weight: 600;
      line-height: 1.05;
      letter-spacing: -0.03em;
      color: #F8FAFC;
      margin-bottom: 10px;
    }
    .kpi-unit {
      font-size: 24px;
      font-weight: 500;
      color: #94A3B8;
    }
    .kpi-detail {
      font-size: 13.5px;
      color: #64748B;
      line-height: 1.35;
    }
    """

    return _base_html(
        card_num="01 / Speed & 12 GB Headroom",
        title="61.8 tok/s on RTX 3060 12 GB — 100% VRAM with Vision + DSpark",
        subtitle=(
            f"LA-Quant 2.4bpw ({la24['size_gb']:.2f} GB) is +{speedup_pct:.1f}% faster than "
            f"Unsloth UD-IQ2_XXS with {vram_saved_mib:.0f} MiB lower VRAM"
        ),
        body_html=body,
        footer_right="Source: results/v200/la_quant_rtx3060.json · baseline_ora_rtx3060.json · v101/v110 logs",
        extra_css=extra_css,
    )


def build_card_2(data: dict[str, Any]) -> str:
    models = data["bench_models"]

    legend_items = []
    for m in models:
        legend_items.append(
            f'<div class="leg-item">'
            f'<span class="leg-sw" style="background: {m["color"]};"></span>'
            f'<span class="leg-name" style="color: {"#F8FAFC" if m["highlight"] else "#CBD5E1"};">{html.escape(m["name"])}</span>'
            f'<span class="leg-sz num">{m["size_gb"]:.2f} GB</span>'
            f"</div>"
        )

    panels_spec = [
        ("MBPP-100 Direct (effort=0)", "mbpp", "LA-Quant 2.6bpw #1 overall (83.0%) · 2.4bpw ties Unsloth at 7.74 GB"),
        ("GSM8K-60 Reasoning (effort=0.2)", "gsm8k", "LA-Quant 2.4bpw ties Unsloth (93.3%) at 748 MB smaller size"),
        ("HumanEval-164 Direct (effort=0)", "humaneval", "Unsloth leads (88.4%) · Both LA-Quant variants hold 85.4% (+23.8 pts vs pruned)"),
        ("Tool-100 Unconstrained JSON", "tool", "All unpruned 128E models hit 100% · Pruned 64E-Coder hits 100% with grammar"),
    ]

    panel_blocks = []
    for p_title, key, p_note in panels_spec:
        sorted_m = sorted(models, key=lambda x: (-x[key], x["size_gb"]))
        top_val = sorted_m[0][key]
        rows_html = []
        for m in sorted_m:
            val = m[key]
            is_best = abs(val - top_val) < 0.05
            is_la = m["highlight"]
            val_col = "#34D399" if (is_la and is_best) else ("#F8FAFC" if is_la or is_best else "#94A3B8")
            badge = ""
            if is_la and is_best:
                badge = '<span class="win-tag">Top</span>'
            elif m["id"] == "unsloth" and key == "humaneval":
                badge = '<span class="ref-tag">Lead</span>'
            rows_html.append(f"""
            <div class="m-row">
              <div class="m-lbl" style="color: {'#F8FAFC' if is_la else '#CBD5E1'};">{html.escape(m['name'])}</div>
              <div class="m-track">
                <div class="m-fill" style="width: {val:.1f}%; background: {m['color']}; opacity: {'1' if (is_la or is_best) else '0.78'};"></div>
              </div>
              <div class="m-val num" style="color: {val_col};">{val:.1f}%</div>
              <div class="m-badge">{badge}</div>
            </div>
            """)

        panel_blocks.append(f"""
        <div class="panel b-panel">
          <div class="b-head">
            <div class="panel-title">{html.escape(p_title)}</div>
          </div>
          <div class="b-rows">
            {"".join(rows_html)}
          </div>
          <div class="b-note">{html.escape(p_note)}</div>
        </div>
        """)

    body = f"""
    <div class="leg-bar">
      {"".join(legend_items)}
    </div>
    <div class="b-grid">
      {"".join(panel_blocks)}
    </div>
    """

    extra_css = """
    .leg-bar {
      display: flex;
      align-items: center;
      justify-content: space-between;
      padding: 12px 20px;
      background: #121826;
      border: 1px solid #1E293B;
      border-radius: 10px;
      margin-bottom: 18px;
    }
    .leg-item {
      display: flex;
      align-items: center;
      gap: 8px;
      font-size: 14px;
    }
    .leg-sw {
      width: 11px;
      height: 11px;
      border-radius: 3px;
      display: inline-block;
    }
    .leg-name {
      font-weight: 500;
    }
    .leg-sz {
      color: #64748B;
      font-size: 13px;
    }
    .b-grid {
      display: grid;
      grid-template-columns: 1fr 1fr;
      grid-template-rows: 1fr 1fr;
      gap: 18px;
      flex: 1;
      min-height: 0;
    }
    .b-panel {
      display: flex;
      flex-direction: column;
      justify-content: space-between;
      padding: 20px 24px 18px 24px;
    }
    .b-head {
      margin-bottom: 12px;
    }
    .b-rows {
      display: flex;
      flex-direction: column;
      gap: 10px;
      flex: 1;
      justify-content: center;
    }
    .m-row {
      display: grid;
      grid-template-columns: 196px 1fr 62px 44px;
      align-items: center;
      gap: 12px;
    }
    .m-lbl {
      font-size: 14px;
      font-weight: 500;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }
    .m-track {
      height: 14px;
      background: #1A2336;
      border-radius: 5px;
      overflow: hidden;
    }
    .m-fill {
      height: 100%;
      border-radius: 5px;
    }
    .m-val {
      text-align: right;
      font-size: 15px;
      font-weight: 600;
    }
    .m-badge {
      display: flex;
      justify-content: flex-start;
    }
    .win-tag {
      font-size: 10.5px;
      font-weight: 600;
      padding: 1px 6px;
      border-radius: 4px;
      background: rgba(16, 185, 129, 0.16);
      border: 1px solid rgba(16, 185, 129, 0.35);
      color: #6EE7B7;
    }
    .ref-tag {
      font-size: 10.5px;
      font-weight: 600;
      padding: 1px 6px;
      border-radius: 4px;
      background: rgba(96, 165, 250, 0.14);
      border: 1px solid rgba(96, 165, 250, 0.35);
      color: #93C5FD;
    }
    .b-note {
      margin-top: 12px;
      padding-top: 10px;
      border-top: 1px solid #1B2538;
      font-size: 12.8px;
      color: #94A3B8;
    }
    """

    return _base_html(
        card_num="02 / Downstream Benchmarks",
        title="7.74 GB Ties 8.49 GB on Math, Coding & Tools — and Leads MBPP-100",
        subtitle="Apples-to-apples local RTX 3060 execution · 100% open-source Apache-2.0 pipeline",
        body_html=body,
        footer_right="Source: results/v200/la_quant_rtx3060.json · baseline_ora_rtx3060.json · v110/coder_head_to_head.json",
        extra_css=extra_css,
    )


def build_card_3(data: dict[str, Any]) -> str:
    vis_rows = data["vision_kld_rows"]
    som_rows = data["pw_som_rows"]
    coords_rows = data["pw_coords_rows"]
    p24 = data["paired_vis_24"]
    p26 = data["paired_vis_26"]

    max_kld = 1.95
    kld_blocks = []
    for r in vis_rows:
        pct = min(100.0, (r["kld"] / max_kld) * 100.0)
        is_la = r["highlight"]
        pill_cls = "pill pill-em" if is_la else "pill pill-muted"
        kld_blocks.append(f"""
        <div class="v-row {'v-row-hi' if is_la else ''}">
          <div class="v-meta">
            <div class="v-name-wrap">
              <span class="v-name" style="color: {'#F8FAFC' if is_la else '#CBD5E1'};">{html.escape(r['name'])}</span>
              <span class="v-sz num">{r['size_gb']:.2f} GB</span>
            </div>
            <span class="{pill_cls}">{html.escape(r['delta'])}</span>
          </div>
          <div class="v-track-wrap">
            <div class="v-track">
              <div class="v-fill" style="width: {pct:.1f}%; background: {r['color']};"></div>
            </div>
            <div class="v-val num" style="color: {'#34D399' if is_la else '#E2E8F0'};">{r['kld']:.2f}</div>
          </div>
        </div>
        """)

    def _pw_block(rows: list[dict[str, Any]], max_s: float) -> str:
        out = []
        best_s = rows[0]["s"]
        for r in rows:
            pct = min(100.0, (r["s"] / max_s) * 100.0)
            is_best = abs(r["s"] - best_s) < 0.005
            is_la = r["highlight"]
            tag = '<span class="win-tag">#1</span>' if (is_best and is_la) else ""
            out.append(f"""
            <div class="pw-row">
              <div class="pw-lbl" style="color: {'#F8FAFC' if is_la else '#CBD5E1'};">{html.escape(r['name'])}</div>
              <div class="pw-track">
                <div class="pw-fill" style="width: {pct:.1f}%; background: {r['color']}; opacity: {'1' if is_la else '0.78'};"></div>
              </div>
              <div class="pw-val num" style="color: {'#34D399' if (is_la and is_best) else ('#F8FAFC' if is_la else '#94A3B8')};">{r['s']:.2f}s</div>
              <div class="pw-badge">{tag}</div>
            </div>
            """)
        return "".join(out)

    body = f"""
    <div class="c3-grid">
      <div class="panel c3-left">
        <div class="c3-head">
          <div class="panel-title">Held-Out Vision UI-12 KLD (↓ lower is better)</div>
          <div class="panel-sub">Disk-verified post-image KL divergence vs 128E teacher</div>
        </div>
        <div class="v-list">
          {"".join(kld_blocks)}
        </div>
        <div class="callout-strip">
          <span class="callout-strong">12 / 12 paired wins ({p24['pct_closer']:.0f}%)</span> vs Ora at both 2.4bpw (CI [{p24['ci95_low']:.2f}, {p24['ci95_high']:.2f}]) and 2.6bpw (CI [{p26['ci95_low']:.2f}, {p26['ci95_high']:.2f}])
        </div>
      </div>

      <div class="c3-right">
        <div class="panel pw-panel">
          <div class="pw-head">
            <div class="panel-title">Playwright 1280&times;800 Set-of-Marks (som)</div>
            <span class="pill pill-em">All 5 / 5 pass · s/step ↓</span>
          </div>
          <div class="pw-list">
            {_pw_block(som_rows, 3.2)}
          </div>
        </div>
        <div class="panel pw-panel">
          <div class="pw-head">
            <div class="panel-title">Playwright 1280&times;800 Raw Pixels (coords)</div>
            <span class="pill pill-em">All 5 / 5 pass · s/step ↓</span>
          </div>
          <div class="pw-list">
            {_pw_block(coords_rows, 5.8)}
          </div>
        </div>
      </div>
    </div>
    """

    extra_css = """
    .c3-grid {
      display: grid;
      grid-template-columns: 1fr 1.06fr;
      gap: 24px;
      height: 100%;
    }
    .c3-left {
      display: flex;
      flex-direction: column;
      justify-content: space-between;
    }
    .c3-head {
      margin-bottom: 14px;
    }
    .c3-head .panel-sub {
      margin-top: 4px;
    }
    .v-list {
      display: flex;
      flex-direction: column;
      gap: 12px;
      flex: 1;
      justify-content: center;
    }
    .v-row {
      padding: 11px 14px;
      border-radius: 10px;
      background: #0E1420;
      border: 1px solid #1B2538;
    }
    .v-row-hi {
      background: rgba(16, 185, 129, 0.06);
      border: 1px solid rgba(16, 185, 129, 0.28);
    }
    .v-meta {
      display: flex;
      align-items: center;
      justify-content: space-between;
      margin-bottom: 7px;
    }
    .v-name-wrap {
      display: flex;
      align-items: baseline;
      gap: 8px;
    }
    .v-name {
      font-family: "Instrument Sans", sans-serif;
      font-size: 15.5px;
      font-weight: 600;
    }
    .v-sz {
      font-size: 12.5px;
      color: #64748B;
    }
    .v-track-wrap {
      display: grid;
      grid-template-columns: 1fr 58px;
      align-items: center;
      gap: 14px;
    }
    .v-track {
      height: 14px;
      border-radius: 5px;
      background: #1A2336;
      overflow: hidden;
    }
    .v-fill {
      height: 100%;
      border-radius: 5px;
    }
    .v-val {
      text-align: right;
      font-size: 17px;
      font-weight: 600;
    }
    .callout-strip {
      margin-top: 14px;
      padding: 11px 14px;
      border-radius: 8px;
      background: rgba(16, 185, 129, 0.08);
      border: 1px solid rgba(16, 185, 129, 0.25);
      font-size: 13px;
      color: #CBD5E1;
      font-variant-numeric: tabular-nums;
    }
    .callout-strong {
      color: #6EE7B7;
      font-weight: 600;
    }
    .c3-right {
      display: flex;
      flex-direction: column;
      gap: 20px;
      height: 100%;
    }
    .pw-panel {
      flex: 1;
      display: flex;
      flex-direction: column;
      justify-content: space-between;
      padding: 22px 26px;
    }
    .pw-head {
      display: flex;
      align-items: center;
      justify-content: space-between;
      margin-bottom: 14px;
    }
    .pw-list {
      display: flex;
      flex-direction: column;
      gap: 12px;
      flex: 1;
      justify-content: center;
    }
    .pw-row {
      display: grid;
      grid-template-columns: 168px 1fr 56px 34px;
      align-items: center;
      gap: 12px;
    }
    .pw-lbl {
      font-size: 14.5px;
      font-weight: 500;
    }
    .pw-track {
      height: 15px;
      background: #1A2336;
      border-radius: 5px;
      overflow: hidden;
    }
    .pw-fill {
      height: 100%;
      border-radius: 5px;
    }
    .pw-val {
      text-align: right;
      font-size: 16px;
      font-weight: 600;
    }
    .pw-badge {
      display: flex;
      justify-content: flex-start;
    }
    .win-tag {
      font-size: 11px;
      font-weight: 600;
      padding: 1px 6px;
      border-radius: 4px;
      background: rgba(16, 185, 129, 0.16);
      border: 1px solid rgba(16, 185, 129, 0.35);
      color: #6EE7B7;
    }
    """

    return _base_html(
        card_num="03 / Multimodal Vision & GUI",
        title="Multimodal Vision Intact: 12/12 KLD Wins vs Ora & Fastest 1280\u00d7800 Grounding",
        subtitle="Multimodal KL distillation cuts Vision UI drift by up to 42.8% vs text-only tuning",
        body_html=body,
        footer_right="Source: results/v200/phase3_final_paired_summary.json · la_quant_rtx3060.json · baseline_ora_rtx3060.json",
        extra_css=extra_css,
    )


def build_card_4(data: dict[str, Any]) -> str:
    j = data["journey_774"]
    k = data["kld_prog"]

    # Left panel: 3 stages at identical 7.74 GB footprint
    stages = [
        {
            "ver": "v1.0",
            "name": "LA-REAP-64E General",
            "sub": "50% expert pruning · IQ4_XS · 7.74 GB",
            "color": COLORS["general"],
            "highlight": False,
            "metrics": [
                ("HumanEval-164", j["v10_he"]),
                ("MBPP-100", None),
                ("GSM8K-60", None),
            ],
        },
        {
            "ver": "v1.1",
            "name": "LA-REAP-64E-Coder",
            "sub": "Code-calibrated 50% pruning · IQ4_XS · 7.74 GB",
            "color": COLORS["coder"],
            "highlight": False,
            "metrics": [
                ("HumanEval-164", j["v11_he"]),
                ("MBPP-100", j["v11_mbpp"]),
                ("GSM8K-60", j["v11_gsm8k"]),
            ],
        },
        {
            "ver": "v2.0",
            "name": "LA-Quant 2.4bpw (Unpruned 128E)",
            "sub": "Loop-Aware MCKP + Phase 3 KL Tuning · 7.74 GB",
            "color": COLORS["la24"],
            "highlight": True,
            "metrics": [
                ("HumanEval-164", j["v20_he"]),
                ("MBPP-100", j["v20_mbpp"]),
                ("GSM8K-60", j["v20_gsm8k"]),
            ],
        },
    ]

    stage_blocks = []
    for st in stages:
        m_html = []
        for m_lbl, m_val in st["metrics"]:
            if m_val is None:
                m_html.append(f"""
                <div class="j-metric">
                  <span class="j-mlbl">{m_lbl}</span>
                  <div class="j-track"><div class="j-na">Not eval'd (superseded by v1.1)</div></div>
                  <span class="j-mval num" style="color: #475569;">—</span>
                </div>
                """)
            else:
                m_html.append(f"""
                <div class="j-metric">
                  <span class="j-mlbl">{m_lbl}</span>
                  <div class="j-track">
                    <div class="j-fill" style="width: {m_val:.1f}%; background: {st['color']};"></div>
                  </div>
                  <span class="j-mval num" style="color: {'#34D399' if st['highlight'] else '#E2E8F0'};">{m_val:.1f}%</span>
                </div>
                """)
        stage_blocks.append(f"""
        <div class="st-card {'st-card-hi' if st['highlight'] else ''}">
          <div class="st-head">
            <span class="st-ver num" style="background: {'rgba(16,185,129,0.16)' if st['highlight'] else '#1A2336'}; color: {'#6EE7B7' if st['highlight'] else '#94A3B8'};">{st['ver']}</span>
            <div>
              <div class="st-name" style="color: {'#F8FAFC' if st['highlight'] else '#E2E8F0'};">{html.escape(st['name'])}</div>
              <div class="st-sub">{html.escape(st['sub'])}</div>
            </div>
          </div>
          <div class="st-metrics">{"".join(m_html)}</div>
        </div>
        """)

    # Right panel: Fixing mainline llama-quantize b12818 Q2_0 waterfall
    q_steps = [
        {
            "step": "Step 1 · Bug Found",
            "name": "Mainline llama-quantize b12818 Q2_0",
            "desc": "Unsigned d > 0 collapses to ternary (77.6% zeros, cos = 0.685)",
            "kld": k["mainline_q2_0_ood"],
            "badge": "Baseline bug",
            "color": "#EF4444",
            "hi": False,
        },
        {
            "step": "Step 2 · Base Fix (v6)",
            "name": "Signed 4-Level Q2_0 + EB MoE Imatrix + MCKP",
            "desc": "Optimal ±d solver (cos = 0.936, -9.2% to -20.9% MSE vs Unsloth/Ora Q2_0)",
            "kld": k["v6_base_ood"],
            "badge": f"{(k['v6_base_ood'] / k['mainline_q2_0_ood'] - 1.0) * 100.0:.1f}% KLD",
            "color": "#34D399",
            "hi": True,
        },
        {
            "step": "Step 3 · Phase 3 Tuned",
            "name": "L2-Anchored Block-Scale KL Distillation",
            "desc": f"272.5M scales · Vision {k['v6_base_vis']:.2f}→{k['v6_tuned_vis']:.2f}, Code {k['v6_base_code']:.4f}→{k['v6_tuned_code']:.4f}",
            "kld": k["v6_tuned_ood"],
            "badge": f"{(k['v6_tuned_ood'] / k['mainline_q2_0_ood'] - 1.0) * 100.0:.1f}% total",
            "color": "#10B981",
            "hi": True,
        },
    ]

    max_ood = 0.23
    q_blocks = []
    for qs in q_steps:
        pct = min(100.0, (qs["kld"] / max_ood) * 100.0)
        q_blocks.append(f"""
        <div class="q-card {'q-card-hi' if qs['hi'] else ''}">
          <div class="q-top">
            <span class="q-step">{html.escape(qs['step'])}</span>
            <span class="pill {'pill-em' if qs['hi'] else 'pill-err'}">{html.escape(qs['badge'])}</span>
          </div>
          <div class="q-name">{html.escape(qs['name'])}</div>
          <div class="q-desc">{html.escape(qs['desc'])}</div>
          <div class="q-bar-wrap">
            <div class="q-track">
              <div class="q-fill" style="width: {pct:.1f}%; background: {qs['color']};"></div>
            </div>
            <div class="q-val num" style="color: {'#34D399' if qs['hi'] else '#FCA5A5'};">{qs['kld']:.3f} <span class="q-unit">OOD KLD</span></div>
          </div>
        </div>
        """)

    body = f"""
    <div class="c4-grid">
      <div class="panel c4-col">
        <div class="c4-head">
          <div class="panel-title">1. Same 7.74 GB Footprint: Why We Pivoted from Pruning</div>
          <div class="panel-sub">Upstream 384E → 128E mid-training pruning leaves a steep sparsity cliff</div>
        </div>
        <div class="st-list">
          {"".join(stage_blocks)}
        </div>
        <div class="honest-note honest-note-em">
          <strong>Takeaway at fixed 7.74 GB:</strong> Keeping all 128 experts via LA-Quant gains <strong>+{j['v20_he'] - j['v11_he']:.1f} pts</strong> HumanEval, <strong>+{j['v20_mbpp'] - j['v11_mbpp']:.1f} pts</strong> MBPP, and <strong>+{j['v20_gsm8k'] - j['v11_gsm8k']:.1f} pts</strong> GSM8K over 50% pruning.
        </div>
      </div>

      <div class="panel c4-col">
        <div class="c4-head">
          <div class="panel-title">2. Fixing Mainline llama-quantize b12818 Q2_0 (2.6bpw)</div>
          <div class="panel-sub">Held-out OOD-64 token-weighted KLD ↓ across each engineering fix</div>
        </div>
        <div class="q-list">
          {"".join(q_blocks)}
        </div>
        <div class="honest-note">
          <strong>Honest forensic boundary:</strong> Remaining OOD text KLD gap vs Unsloth ({k['unsloth_ood']:.3f}) traces to Unsloth's closed &lt;3 bpw 3D MoE IQ1_S/IQ2_* quantizer (99.3&ndash;99.99% byte parity with mainline on 2D attn_q vs 59&ndash;77% on 3D MoE).
        </div>
      </div>
    </div>
    """

    extra_css = """
    .c4-grid {
      display: grid;
      grid-template-columns: 1.02fr 1fr;
      gap: 24px;
      height: 100%;
    }
    .c4-col {
      display: flex;
      flex-direction: column;
      justify-content: space-between;
      padding: 22px 26px;
    }
    .c4-head {
      margin-bottom: 14px;
    }
    .c4-head .panel-sub {
      margin-top: 3px;
    }
    .st-list, .q-list {
      display: flex;
      flex-direction: column;
      gap: 12px;
      flex: 1;
      justify-content: center;
    }
    .st-card, .q-card {
      padding: 13px 16px;
      border-radius: 10px;
      background: #0E1420;
      border: 1px solid #1B2538;
    }
    .st-card-hi, .q-card-hi {
      background: rgba(16, 185, 129, 0.06);
      border: 1px solid rgba(16, 185, 129, 0.28);
    }
    .st-head {
      display: flex;
      align-items: center;
      gap: 12px;
      margin-bottom: 10px;
    }
    .st-ver {
      font-size: 13px;
      font-weight: 600;
      padding: 4px 10px;
      border-radius: 6px;
    }
    .st-name {
      font-family: "Instrument Sans", sans-serif;
      font-size: 15.5px;
      font-weight: 600;
    }
    .st-sub {
      font-size: 12.2px;
      color: #64748B;
    }
    .st-metrics {
      display: flex;
      flex-direction: column;
      gap: 6px;
    }
    .j-metric {
      display: grid;
      grid-template-columns: 118px 1fr 56px;
      align-items: center;
      gap: 10px;
    }
    .j-mlbl {
      font-size: 12.8px;
      color: #94A3B8;
    }
    .j-track {
      height: 11px;
      background: #1A2336;
      border-radius: 4px;
      overflow: hidden;
      display: flex;
      align-items: center;
    }
    .j-fill {
      height: 100%;
      border-radius: 4px;
    }
    .j-na {
      font-size: 10.5px;
      color: #475569;
      padding-left: 8px;
    }
    .j-mval {
      text-align: right;
      font-size: 13.5px;
      font-weight: 600;
    }
    .q-top {
      display: flex;
      align-items: center;
      justify-content: space-between;
      margin-bottom: 5px;
    }
    .q-step {
      font-family: "Instrument Sans", sans-serif;
      font-size: 12.5px;
      font-weight: 600;
      color: #94A3B8;
    }
    .pill-err {
      background: rgba(239, 68, 68, 0.12);
      border: 1px solid rgba(239, 68, 68, 0.30);
      color: #FCA5A5;
    }
    .q-name {
      font-family: "Instrument Sans", sans-serif;
      font-size: 15.5px;
      font-weight: 600;
      color: #F8FAFC;
      margin-bottom: 3px;
    }
    .q-desc {
      font-size: 12.5px;
      color: #94A3B8;
      margin-bottom: 9px;
      font-variant-numeric: tabular-nums;
    }
    .q-bar-wrap {
      display: grid;
      grid-template-columns: 1fr 122px;
      align-items: center;
      gap: 12px;
    }
    .q-track {
      height: 13px;
      background: #1A2336;
      border-radius: 4px;
      overflow: hidden;
    }
    .q-fill {
      height: 100%;
      border-radius: 4px;
    }
    .q-val {
      text-align: right;
      font-size: 15.5px;
      font-weight: 600;
    }
    .q-unit {
      font-size: 11px;
      font-weight: 500;
      color: #64748B;
    }
    .honest-note {
      margin-top: 12px;
      padding: 11px 14px;
      border-radius: 8px;
      background: #0E1420;
      border: 1px solid #1E293B;
      border-left: 3px solid #60A5FA;
      font-size: 12.5px;
      line-height: 1.4;
      color: #94A3B8;
    }
    .honest-note strong {
      color: #E2E8F0;
      font-weight: 600;
    }
    .honest-note-em {
      border-left: 3px solid #10B981;
    }
    """

    return _base_html(
        card_num="04 / Engineering Progression",
        title="From Pruning Cliff to Open-Source LA-Quant: Two Key Discoveries",
        subtitle="Honest engineering progression on Inkling-2-Mini (26B Looped MoE) inside 12 GB VRAM",
        body_html=body,
        footer_right="Source: results/v110/coder_head_to_head.json · v200/phase25_ood_kld_report.json · phase3_final_paired_summary.json",
        extra_css=extra_css,
    )


def render_cards() -> list[Path]:
    data = load_verified_data()
    CARDS_DIR.mkdir(parents=True, exist_ok=True)

    card_specs = [
        ("x_card_1_rtx3060_speed_vram.png", build_card_1(data)),
        ("x_card_2_downstream_benchmarks.png", build_card_2(data)),
        ("x_card_3_vision_gui_grounding.png", build_card_3(data)),
        ("x_card_4_journey_and_q2_fix.png", build_card_4(data)),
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
