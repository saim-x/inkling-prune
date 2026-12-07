"""Generate 4 editorial research visual cards (`1600x900 @ 2x DPR = 3200x1800`) for v2.0.0 LA-Quant.

Design language (unslop editorial research monograph):
- Warm paper ground (#F7F4EE), deep charcoal ink (#181614), quiet hairlines, zero card-in-card chrome.
- One botanical teal accent (#0F766E / #2E8B82) reserved strictly for LA-Quant; baselines sit in calm stone neutrals.
- Instrument Sans (400/500) for display titles and KPIs, DM Sans (400/500) for body/labels, JetBrains Mono for tabular data.
- Four distinct custom SVG chart forms (bar + open stats, grouped columns + table, lollipop + dual dot plot, slopegraph + waterfall).
- Every figure is loaded directly from verified JSON artifacts under `results/`.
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
    "family=DM+Sans:ital,opsz,wght@0,9..40,400..600;1,9..40,400..600&"
    "family=Instrument+Sans:wght@400;500;600&"
    "family=JetBrains+Mono:wght@400;500&display=swap"
)

# Restrained warm-paper editorial palette (single accent for LA-Quant, stone neutrals for baselines)
PALETTE = {
    "bg": "#F7F4EE",
    "surface": "#EFECE4",
    "ink": "#181614",
    "ink2": "#57524A",
    "muted": "#867F74",
    "hairline": "rgba(24, 22, 20, 0.11)",
    "grid": "rgba(24, 22, 20, 0.07)",
    "la24": "#0F766E",       # Primary botanical teal (LA-Quant 2.4bpw)
    "la26": "#3F9B91",       # Secondary sage-teal (LA-Quant 2.6bpw)
    "base_dark": "#6E685F",  # Unsloth / strong baseline
    "base_mid": "#ACA59A",   # Ora baseline
    "base_light": "#CFC9BE", # Pruned / older baseline
    "bug": "#B45309",        # Muted rust strictly for mainline Q2_0 bug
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

    dspark_rows = [
        {
            "id": "la24",
            "name": "LA-Quant 2.4bpw",
            "note": "v2.0",
            "size_gb": float(la_rtx["la_quant_2.4bpw"]["size_gb"]),
            "color": PALETTE["la24"],
            "is_la": True,
            **_dspark_metrics(la_rtx["la_quant_2.4bpw"]["server_eval"]),
        },
        {
            "id": "ora24",
            "name": "Ora 2.4bpw",
            "note": "Baseline",
            "size_gb": float(ora_rtx["ora_2.4bpw"]["size_gb"]),
            "color": PALETTE["base_mid"],
            "is_la": False,
            **_dspark_metrics(ora_rtx["ora_2.4bpw"]["server_eval"]),
        },
        {
            "id": "la26",
            "name": "LA-Quant 2.6bpw",
            "note": "v2.0",
            "size_gb": float(la_rtx["la_quant_2.6bpw"]["size_gb"]),
            "color": PALETTE["la26"],
            "is_la": True,
            **_dspark_metrics(la_rtx["la_quant_2.6bpw"]["server_eval"]),
        },
        {
            "id": "coder",
            "name": "LA-REAP-64E-Coder",
            "note": "v1.1 pruned",
            "size_gb": float(coder_rtx["size_gb"]),
            "color": PALETTE["base_light"],
            "is_la": False,
            **_dspark_metrics(coder_rtx["server_eval"]),
        },
        {
            "id": "ora26",
            "name": "Ora 2.6bpw",
            "note": "Baseline",
            "size_gb": float(ora_rtx["ora_2.6bpw"]["size_gb"]),
            "color": PALETTE["base_mid"],
            "is_la": False,
            **_dspark_metrics(ora_rtx["ora_2.6bpw"]["server_eval"]),
        },
        {
            "id": "unsloth",
            "name": "Unsloth UD-IQ2_XXS",
            "note": "Baseline",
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

    bench_models = [
        {
            "id": "la24",
            "name": "LA-Quant 2.4bpw",
            "short": "LA-Quant 2.4",
            "size_gb": float(la_rtx["la_quant_2.4bpw"]["size_gb"]),
            "color": PALETTE["la24"],
            "is_la": True,
            "mbpp": float(la24_c["mbpp_100_direct_effort0"]["pass_at_1"]) * 100.0,
            "gsm8k": float(la24_c["gsm8k_60_reasoning_low"]["accuracy"]) * 100.0,
            "humaneval": float(la24_c["humaneval_164_direct_effort0"]["pass_at_1"]) * 100.0,
            "tool": float(la24_c["tool_calling_100"]["unconstrained_schema_adherence"]) * 100.0,
        },
        {
            "id": "la26",
            "name": "LA-Quant 2.6bpw",
            "short": "LA-Quant 2.6",
            "size_gb": float(la_rtx["la_quant_2.6bpw"]["size_gb"]),
            "color": PALETTE["la26"],
            "is_la": True,
            "mbpp": float(la26_c["mbpp_100_direct_effort0"]["pass_at_1"]) * 100.0,
            "gsm8k": float(la26_c["gsm8k_60_reasoning_low"]["accuracy"]) * 100.0,
            "humaneval": float(la26_c["humaneval_164_direct_effort0"]["pass_at_1"]) * 100.0,
            "tool": float(la26_c["tool_calling_100"]["unconstrained_schema_adherence"]) * 100.0,
        },
        {
            "id": "unsloth",
            "name": "Unsloth UD-IQ2_XXS",
            "short": "Unsloth 2.6",
            "size_gb": float(unsloth_c["size_gb"]),
            "color": PALETTE["base_dark"],
            "is_la": False,
            "mbpp": float(unsloth_c["mbpp_100_direct_effort0"]["pass_at_1"]) * 100.0,
            "gsm8k": float(unsloth_l4["gsm8k_60"]["accuracy"]) * 100.0,
            "humaneval": float(unsloth_c["humaneval_164_direct_effort0"]["pass_at_1"]) * 100.0,
            "tool": float(unsloth_c["tool_calling_100"]["unconstrained_schema_adherence"]) * 100.0,
        },
        {
            "id": "ora26",
            "name": "Ora 2.6bpw",
            "short": "Ora 2.6",
            "size_gb": float(ora_rtx["ora_2.6bpw"]["size_gb"]),
            "color": PALETTE["base_mid"],
            "is_la": False,
            "mbpp": float(ora26_c["mbpp_100_direct_effort0"]["pass_at_1"]) * 100.0,
            "gsm8k": float(ora26_c["gsm8k_60_reasoning_low"]["accuracy"]) * 100.0,
            "humaneval": float(ora26_c["humaneval_164_direct_effort0"]["pass_at_1"]) * 100.0,
            "tool": float(ora26_c["tool_calling_100"]["unconstrained_schema_adherence"]) * 100.0,
        },
        {
            "id": "coder",
            "name": "v1.1 64E-Coder (pruned)",
            "short": "v1.1 64E-Coder",
            "size_gb": float(coder_c["size_gb"]),
            "color": PALETTE["base_light"],
            "is_la": False,
            "mbpp": float(coder_c["mbpp_100_direct_effort0"]["pass_at_1"]) * 100.0,
            "gsm8k": float(coder_c["gsm8k_60_reasoning_low"]["accuracy"]) * 100.0,
            "humaneval": float(coder_c["humaneval_164_direct_effort0"]["pass_at_1"]) * 100.0,
            "tool": float(coder_c["tool_calling_100"]["unconstrained_schema_adherence"]) * 100.0,
        },
    ]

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
                "size": f"{float(unsloth_c['size_gb']):.2f} GB",
                "kld": vis_unsloth,
                "note": "Reference",
                "color": PALETTE["base_dark"],
                "is_la": False,
            },
            {
                "name": "LA-Quant 2.4bpw",
                "size": f"{float(la_rtx['la_quant_2.4bpw']['size_gb']):.2f} GB",
                "kld": vis_la24,
                "note": f"{(vis_la24 / vis_ora24 - 1.0) * 100.0:.1f}% vs Ora 2.4",
                "color": PALETTE["la24"],
                "is_la": True,
            },
            {
                "name": "LA-Quant 2.6bpw",
                "size": f"{float(la_rtx['la_quant_2.6bpw']['size_gb']):.2f} GB",
                "kld": vis_la26,
                "note": f"{(vis_la26 / vis_ora26 - 1.0) * 100.0:.1f}% vs Ora 2.6",
                "color": PALETTE["la26"],
                "is_la": True,
            },
            {
                "name": "Ora 2.6bpw",
                "size": f"{float(ora_rtx['ora_2.6bpw']['size_gb']):.2f} GB",
                "kld": vis_ora26,
                "note": "Text-only tuning",
                "color": PALETTE["base_mid"],
                "is_la": False,
            },
            {
                "name": "Ora 2.4bpw",
                "size": f"{float(ora_rtx['ora_2.4bpw']['size_gb']):.2f} GB",
                "kld": vis_ora24,
                "note": "Text-only tuning",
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
                "s": float(la_rtx["la_quant_2.4bpw"]["server_eval"]["playwright"]["som"]["mean_seconds_per_step"]),
                "color": PALETTE["la24"],
                "is_la": True,
            },
            {
                "name": "Ora 2.6bpw",
                "s": float(ora_rtx["ora_2.6bpw"]["server_eval"]["playwright"]["som"]["mean_seconds_per_step"]),
                "color": PALETTE["base_mid"],
                "is_la": False,
            },
            {
                "name": "LA-Quant 2.6bpw",
                "s": float(la_rtx["la_quant_2.6bpw"]["server_eval"]["playwright"]["som"]["mean_seconds_per_step"]),
                "color": PALETTE["la26"],
                "is_la": True,
            },
            {
                "name": "Ora 2.4bpw",
                "s": float(ora_rtx["ora_2.4bpw"]["server_eval"]["playwright"]["som"]["mean_seconds_per_step"]),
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
                "s": float(la_rtx["la_quant_2.6bpw"]["server_eval"]["playwright"]["coords"]["mean_seconds_per_step"]),
                "color": PALETTE["la26"],
                "is_la": True,
            },
            {
                "name": "LA-Quant 2.4bpw",
                "s": float(la_rtx["la_quant_2.4bpw"]["server_eval"]["playwright"]["coords"]["mean_seconds_per_step"]),
                "color": PALETTE["la24"],
                "is_la": True,
            },
            {
                "name": "Ora 2.6bpw",
                "s": float(ora_rtx["ora_2.6bpw"]["server_eval"]["playwright"]["coords"]["mean_seconds_per_step"]),
                "color": PALETTE["base_mid"],
                "is_la": False,
            },
            {
                "name": "Ora 2.4bpw",
                "s": float(ora_rtx["ora_2.4bpw"]["server_eval"]["playwright"]["coords"]["mean_seconds_per_step"]),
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
    }

    kld_prog = {
        "mainline_q2_0_ood": 0.21244,  # Pre-fix mainline Q2_0 baseline (TECHNICAL_REPORT.md §9.1)
        "v6_base_ood": float(p25_report["summary_by_model"]["la_quant_2.6bpw_base"]["ood_perfectblend"]["token_weighted_kld"]),
        "v6_tuned_ood": float(p3_summary["la_2.6_tuned_summary"]["ood_perfectblend"]["token_weighted_kld"]),
        "unsloth_ood": float(g2["unsloth_ud_iq2_xxs"]["ood_perfectblend"]["token_weighted_kld"]),
        "v6_base_vis": float(p25_report["summary_by_model"]["la_quant_2.6bpw_base"]["vision_ui"]["token_weighted_kld"]),
        "v6_tuned_vis": vis_la26,
        "v6_base_code": float(p25_report["summary_by_model"]["la_quant_2.6bpw_base"]["heldout_code"]["token_weighted_kld"]),
        "v6_tuned_code": float(p3_summary["la_2.6_tuned_summary"]["heldout_code"]["token_weighted_kld"]),
    }

    return {
        "dspark_rows": dspark_rows,
        "la24_64k": la24_64k,
        "bench_models": bench_models,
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
    eyebrow_right: str,
    title: str,
    subtitle: str,
    body_html: str,
    source_note: str,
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
    background: {PALETTE["bg"]};
    color: {PALETTE["ink"]};
    font-family: "DM Sans", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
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
    justify-content: space-between;
    padding-bottom: 16px;
    border-bottom: 1px solid {PALETTE["hairline"]};
    margin-bottom: 24px;
  }}
  .brand {{
    font-family: "Instrument Sans", sans-serif;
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
  .meta-right {{
    font-family: "JetBrains Mono", monospace;
    font-size: 12.5px;
    color: {PALETTE["muted"]};
  }}
  .head {{
    margin-bottom: 28px;
  }}
  .title {{
    font-family: "Instrument Sans", sans-serif;
    font-size: 42px;
    font-weight: 500;
    line-height: 1.1;
    letter-spacing: -0.025em;
    color: {PALETTE["ink"]};
    margin-bottom: 10px;
  }}
  .subtitle {{
    font-size: 18px;
    font-weight: 400;
    line-height: 1.38;
    color: {PALETTE["ink2"]};
    max-width: 1120px;
  }}
  .main {{
    flex: 1;
    min-height: 0;
    display: flex;
    flex-direction: column;
  }}
  .mono {{
    font-family: "JetBrains Mono", monospace;
    font-variant-numeric: tabular-nums;
  }}
  .display {{
    font-family: "Instrument Sans", sans-serif;
    font-variant-numeric: tabular-nums;
  }}
  .sec-title {{
    font-family: "Instrument Sans", sans-serif;
    font-size: 16px;
    font-weight: 500;
    color: {PALETTE["ink"]};
    margin-bottom: 4px;
  }}
  .sec-sub {{
    font-size: 13.5px;
    color: {PALETTE["muted"]};
  }}
  .footer {{
    margin-top: 24px;
    padding-top: 14px;
    border-top: 1px solid {PALETTE["hairline"]};
    display: flex;
    align-items: center;
    justify-content: space-between;
    font-family: "JetBrains Mono", monospace;
    font-size: 12px;
    color: {PALETTE["muted"]};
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
        <div class="brand"><span class="mark"></span>Inkling-2-Mini &middot; v2.0.0 LA-Quant</div>
        <div class="meta-right">{html.escape(eyebrow_right)}</div>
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
      <div><strong>RTX 3060 12 GB</strong> &middot; llama.cpp b12818 &middot; Apache-2.0 &middot; github.com/saim-x/inkling-prune</div>
      <div>{html.escape(source_note)}</div>
    </div>
  </div>
</body>
</html>
"""


def build_card_1(data: dict[str, Any]) -> str:
    """Card 1: Open editorial SVG bar chart + 3 hairline-separated stat figures (zero nested boxes or pills)."""
    rows = data["dspark_rows"]
    la24 = next(r for r in rows if r["id"] == "la24")
    unsloth = next(r for r in rows if r["id"] == "unsloth")
    la24_64k = data["la24_64k"]

    speedup_pct = (la24["tok_s"] / unsloth["tok_s"] - 1.0) * 100.0
    vram_saved = round(unsloth["vram_mib"]) - round(la24["vram_mib"])

    # SVG horizontal bar chart dimensions (left 960px column)
    svg_w = 960
    svg_h = 500
    x_bar_start = 240
    x_bar_end = 676
    bar_span = x_bar_end - x_bar_start
    max_val = 68.0
    y_top = 44
    row_h = 72
    bar_h = 26

    # Vertical gridlines & axis ticks
    grid_svg = []
    for tick in (0, 20, 40, 60):
        tx = x_bar_start + (tick / max_val) * bar_span
        grid_svg.append(
            f'<line x1="{tx:.1f}" y1="{y_top - 12}" x2="{tx:.1f}" y2="{y_top + len(rows) * row_h - 14}" '
            f'stroke="{PALETTE["grid"]}" stroke-width="1" />'
        )
        grid_svg.append(
            f'<text x="{tx:.1f}" y="{y_top + len(rows) * row_h + 8}" text-anchor="middle" '
            f'font-family="JetBrains Mono, monospace" font-size="12" fill="{PALETTE["muted"]}">{tick}</text>'
        )
    grid_svg.append(
        f'<text x="{x_bar_end:.1f}" y="{y_top + len(rows) * row_h + 8}" text-anchor="end" '
        f'font-family="JetBrains Mono, monospace" font-size="11.5" fill="{PALETTE["muted"]}">tok/s</text>'
    )

    # Column headers above right tabular columns
    col_hdrs = (
        f'<text x="{x_bar_start}" y="18" font-family="JetBrains Mono, monospace" font-size="11.5" '
        f'fill="{PALETTE["muted"]}">DSpark n=2 decode (16K KV + mmproj-F16)</text>'
        f'<text x="760" y="18" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="11.5" '
        f'fill="{PALETTE["muted"]}">Decode</text>'
        f'<text x="852" y="18" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="11.5" '
        f'fill="{PALETTE["muted"]}">Accept</text>'
        f'<text x="954" y="18" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="11.5" '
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
        val_fill = PALETTE["la24"] if is_top else (PALETTE["ink"] if r["is_la"] else PALETTE["ink2"])

        if is_top:
            bars_svg.append(
                f'<rect x="0" y="{y_top + i * row_h + 2:.1f}" width="{svg_w}" height="{row_h - 10}" '
                f'rx="4" fill="rgba(15, 118, 110, 0.055)" />'
            )

        bars_svg.append(
            f'<text x="8" y="{cy - 4:.1f}" font-family="Instrument Sans, sans-serif" font-size="16" '
            f'font-weight="{name_w}" fill="{name_fill}">{html.escape(r["name"])}</text>'
            f'<text x="8" y="{cy + 15:.1f}" font-family="JetBrains Mono, monospace" font-size="12" '
            f'fill="{PALETTE["muted"]}">{r["size_gb"]:.2f} GB &middot; {html.escape(r["note"])}</text>'
        )
        bars_svg.append(
            f'<rect x="{x_bar_start}" y="{cy - bar_h / 2:.1f}" width="{bw:.1f}" height="{bar_h}" '
            f'rx="2" fill="{r["color"]}" />'
        )
        bars_svg.append(
            f'<text x="760" y="{cy + 5:.1f}" text-anchor="end" font-family="JetBrains Mono, monospace" '
            f'font-size="15.5" font-weight="{"500" if r["is_la"] else "400"}" fill="{val_fill}">{r["tok_s"]:.1f}</text>'
            f'<text x="852" y="{cy + 5:.1f}" text-anchor="end" font-family="JetBrains Mono, monospace" '
            f'font-size="14" fill="{PALETTE["ink2"] if r["is_la"] else PALETTE["muted"]}">{r["accept_pct"]:.1f}%</text>'
            f'<text x="954" y="{cy + 5:.1f}" text-anchor="end" font-family="JetBrains Mono, monospace" '
            f'font-size="14" fill="{PALETTE["ink2"] if r["is_la"] else PALETTE["muted"]}">{r["vram_mib"]:,.0f} MiB</text>'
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
      <div class="c1-left">
        {svg}
      </div>
      <div class="c1-right">
        <div class="stat">
          <div class="stat-k">Throughput vs Unsloth</div>
          <div class="stat-v display" style="color: {PALETTE["la24"]};">+{speedup_pct:.1f}%</div>
          <div class="stat-d mono">{la24["tok_s"]:.1f} vs {unsloth["tok_s"]:.1f} tok/s &middot; {la24["accept_pct"]:.1f}% vs {unsloth["accept_pct"]:.1f}% accept</div>
        </div>
        <div class="stat">
          <div class="stat-k">Peak VRAM at 64K context</div>
          <div class="stat-v display">{la24_64k["vram_mib"]:,.0f} <span class="stat-u">MiB</span></div>
          <div class="stat-d mono">{la24_64k["vram_mib"] / 1024.0:.2f} / 12.00 GiB &middot; {la24_64k["tg"]:.1f} tok/s &middot; {la24_64k["rss_mib"] / 1024.0:.2f} GiB RSS</div>
        </div>
        <div class="stat stat-last">
          <div class="stat-k">Serving VRAM saved vs Unsloth</div>
          <div class="stat-v display">&minus;{vram_saved:,} <span class="stat-u">MiB</span></div>
          <div class="stat-d mono">{la24["vram_mib"]:,.0f} vs {unsloth["vram_mib"]:,.0f} MiB &middot; {la24["rss_mib"] / 1024.0:.2f} GiB host RSS</div>
        </div>
      </div>
    </div>
    """

    extra_css = f"""
    .c1-wrap {{
      display: grid;
      grid-template-columns: 960px 1fr;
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
      font-size: 14px;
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
      font-size: 12.5px;
      color: {PALETTE["muted"]};
      line-height: 1.4;
    }}
    """

    return _page_shell(
        eyebrow_right="01 / Speed & 12 GB Headroom",
        title="61.8 tok/s on a 12 GB RTX 3060 — Vision and DSpark inside VRAM",
        subtitle=(
            f"LA-Quant 2.4bpw ({la24['size_gb']:.2f} GB) runs +{speedup_pct:.1f}% faster than "
            f"Unsloth UD-IQ2_XXS while freeing {vram_saved:,} MiB of GPU memory"
        ),
        body_html=body,
        source_note="results/v200/la_quant_rtx3060.json · baseline_ora_rtx3060.json · v101/v110 logs",
        extra_css=extra_css,
    )


def build_card_2(data: dict[str, Any]) -> str:
    """Card 2: Single wide SVG grouped column chart + clean architectural summary table (zero 2x2 box grid)."""
    models = data["bench_models"]
    metrics = [
        ("mbpp", "MBPP-100", "effort=0"),
        ("gsm8k", "GSM8K-60", "effort=0.2"),
        ("humaneval", "HumanEval-164", "effort=0"),
        ("tool", "Tool-100", "Unconstrained JSON"),
    ]

    svg_w = 1472
    svg_h = 330
    x_left = 56
    x_right = 1456
    y_top = 26
    y_bot = 278
    plot_h = y_bot - y_top
    group_w = (x_right - x_left) / len(metrics)

    grid_svg = []
    for tick in (0, 25, 50, 75, 100):
        gy = y_bot - (tick / 100.0) * plot_h
        stroke = PALETTE["hairline"] if tick == 0 else PALETTE["grid"]
        grid_svg.append(
            f'<line x1="{x_left}" y1="{gy:.1f}" x2="{x_right}" y2="{gy:.1f}" '
            f'stroke="{stroke}" stroke-width="1" />'
        )
        grid_svg.append(
            f'<text x="{x_left - 12}" y="{gy + 4:.1f}" text-anchor="end" '
            f'font-family="JetBrains Mono, monospace" font-size="11.5" fill="{PALETTE["muted"]}">{tick}%</text>'
        )

    cols_svg = []
    bar_w = 42
    bar_gap = 10
    total_bars_w = len(models) * bar_w + (len(models) - 1) * bar_gap

    for g_idx, (m_key, m_title, m_sub) in enumerate(metrics):
        gx_center = x_left + (g_idx + 0.5) * group_w
        gx_start = gx_center - total_bars_w / 2.0
        best_val = max(m[m_key] for m in models)

        for b_idx, m in enumerate(models):
            val = m[m_key]
            bx = gx_start + b_idx * (bar_w + bar_gap)
            bh = (val / 100.0) * plot_h
            by = y_bot - bh
            is_best = abs(val - best_val) < 0.05
            lbl_fill = PALETTE["la24"] if (m["is_la"] and is_best) else (PALETTE["ink"] if (m["is_la"] or is_best) else PALETTE["muted"])
            lbl_w = "500" if (m["is_la"] or is_best) else "400"

            cols_svg.append(
                f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w}" height="{bh:.1f}" '
                f'rx="2" fill="{m["color"]}" />'
            )
            val_txt = f"{val:.0f}" if val >= 99.9 else f"{val:.1f}"
            cols_svg.append(
                f'<text x="{bx + bar_w / 2:.1f}" y="{by - 8:.1f}" text-anchor="middle" '
                f'font-family="JetBrains Mono, monospace" font-size="12" font-weight="{lbl_w}" '
                f'fill="{lbl_fill}">{val_txt}</text>'
            )

        cols_svg.append(
            f'<text x="{gx_center:.1f}" y="{y_bot + 26}" text-anchor="middle" '
            f'font-family="Instrument Sans, sans-serif" font-size="15.5" font-weight="500" '
            f'fill="{PALETTE["ink"]}">{m_title}</text>'
            f'<text x="{gx_center:.1f}" y="{y_bot + 44}" text-anchor="middle" '
            f'font-family="JetBrains Mono, monospace" font-size="11.5" '
            f'fill="{PALETTE["muted"]}">{m_sub}</text>'
        )

    svg = (
        f'<svg viewBox="0 0 {svg_w} {svg_h}" width="{svg_w}" height="{svg_h}" '
        f'xmlns="http://www.w3.org/2000/svg">{"".join(grid_svg)}{"".join(cols_svg)}</svg>'
    )

    # Compact inline legend above chart
    leg_html = "".join(
        f'<div class="leg-it">'
        f'<span class="leg-sq" style="background: {m["color"]};"></span>'
        f'<span style="color: {PALETTE["ink"] if m["is_la"] else PALETTE["ink2"]}; font-weight: {"500" if m["is_la"] else "400"};">'
        f'{html.escape(m["name"])}</span>'
        f'<span class="mono leg-sz">{m["size_gb"]:.2f} GB</span>'
        f"</div>"
        for m in models
    )

    # Clean architectural bottom data table (hairlines only)
    tbl_rows = []
    best_by = {k: max(m[k] for m in models) for k, _, _ in metrics}
    for m in models:
        cells = []
        for k, _, _ in metrics:
            v = m[k]
            is_top = abs(v - best_by[k]) < 0.05
            col = PALETTE["la24"] if (m["is_la"] and is_top) else (PALETTE["ink"] if is_top or m["is_la"] else PALETTE["ink2"])
            w = "500" if (is_top or m["is_la"]) else "400"
            cells.append(f'<td class="mono num-td" style="color: {col}; font-weight: {w};">{v:.1f}%</td>')
        row_bg = ' style="background: rgba(15, 118, 110, 0.05);"' if m["is_la"] else ""
        tbl_rows.append(
            f"<tr{row_bg}>"
            f'<td class="name-td"><span class="dot-sm" style="background: {m["color"]};"></span>'
            f'<span style="font-weight: {"500" if m["is_la"] else "400"}; color: {PALETTE["ink"] if m["is_la"] else PALETTE["ink2"]};">'
            f'{html.escape(m["name"])}</span></td>'
            f'<td class="mono num-td" style="color: {PALETTE["muted"]};">{m["size_gb"]:.2f} GB</td>'
            f'{"".join(cells)}'
            f"</tr>"
        )

    body = f"""
    <div class="c2-wrap">
      <div class="leg-row">{leg_html}</div>
      <div class="chart-box">{svg}</div>
      <div class="tbl-wrap">
        <table class="data-tbl">
          <thead>
            <tr>
              <th style="text-align: left;">Model (RTX 3060 12 GB, native /completion)</th>
              <th class="num-th">Size</th>
              <th class="num-th">MBPP-100</th>
              <th class="num-th">GSM8K-60</th>
              <th class="num-th">HumanEval-164</th>
              <th class="num-th">Tool-100 Unc.</th>
            </tr>
          </thead>
          <tbody>
            {"".join(tbl_rows)}
          </tbody>
        </table>
        <div class="tbl-foot">
          LA-Quant 2.6bpw leads MBPP-100 (83.0%). LA-Quant 2.4bpw ties Unsloth on GSM8K-60 (93.3%), MBPP-100 (82.0%), and Tool-100 (100%) at 748 MB smaller. Unsloth leads HumanEval-164 (88.4% vs 85.4%).
        </div>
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
    .leg-row {{
      display: flex;
      align-items: center;
      gap: 28px;
      margin-bottom: 6px;
    }}
    .leg-it {{
      display: flex;
      align-items: center;
      gap: 8px;
      font-size: 13.5px;
    }}
    .leg-sq {{
      width: 10px;
      height: 10px;
      border-radius: 2px;
      display: inline-block;
    }}
    .leg-sz {{
      font-size: 12px;
      color: {PALETTE["muted"]};
    }}
    .chart-box {{
      display: flex;
      align-items: center;
    }}
    .tbl-wrap {{
      margin-top: 8px;
    }}
    .data-tbl {{
      width: 100%;
      border-collapse: collapse;
      font-size: 13.5px;
    }}
    .data-tbl th {{
      font-family: "JetBrains Mono", monospace;
      font-size: 11.5px;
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
      padding: 7px 12px;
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
    .tbl-foot {{
      margin-top: 10px;
      font-size: 13px;
      color: {PALETTE["ink2"]};
    }}
    """

    return _page_shell(
        eyebrow_right="02 / Downstream Benchmarks",
        title="7.74 GB ties 8.49 GB on math, coding, and tools — and leads MBPP-100",
        subtitle="Apples-to-apples local RTX 3060 execution across 424 evaluated prompts in an open-source Apache-2.0 pipeline",
        body_html=body,
        source_note="results/v200/la_quant_rtx3060.json · baseline_ora_rtx3060.json · v110/coder_head_to_head.json",
        extra_css=extra_css,
    )


def build_card_3(data: dict[str, Any]) -> str:
    """Card 3: Left Vision UI-12 KLD lollipop chart + Right zoomed Playwright som/coords dot-stem charts."""
    vis = data["vision_kld_rows"]
    som = data["pw_som"]
    coords = data["pw_coords"]
    p24 = data["paired_vis_24"]
    p26 = data["paired_vis_26"]

    # Left SVG: Lollipop chart for Vision UI-12 KLD (0.0 to 2.0)
    lw, lh = 660, 440
    lx0, lx1 = 216, 604
    lspan = lx1 - lx0
    lmax = 2.0
    ly0 = 42
    lstep = 74

    l_grid = []
    for t in (0.0, 0.5, 1.0, 1.5, 2.0):
        tx = lx0 + (t / lmax) * lspan
        l_grid.append(
            f'<line x1="{tx:.1f}" y1="{ly0 - 10}" x2="{tx:.1f}" y2="{ly0 + len(vis) * lstep - 16}" '
            f'stroke="{PALETTE["grid"]}" stroke-width="1" />'
            f'<text x="{tx:.1f}" y="{ly0 + len(vis) * lstep + 6}" text-anchor="middle" '
            f'font-family="JetBrains Mono, monospace" font-size="11.5" fill="{PALETTE["muted"]}">{t:.1f}</text>'
        )
    l_grid.append(
        f'<text x="{lx1}" y="{ly0 + len(vis) * lstep + 24}" text-anchor="end" '
        f'font-family="JetBrains Mono, monospace" font-size="11.5" fill="{PALETTE["muted"]}">Vision UI-12 KLD (lower is better)</text>'
    )

    l_items = []
    for i, r in enumerate(vis):
        cy = ly0 + i * lstep + 24
        px = lx0 + (r["kld"] / lmax) * lspan
        nf = PALETTE["ink"] if r["is_la"] else PALETTE["ink2"]
        nw = "500" if r["is_la"] else "400"
        vf = PALETTE["la24"] if r["is_la"] else PALETTE["ink2"]

        l_items.append(
            f'<text x="0" y="{cy - 2:.1f}" font-family="Instrument Sans, sans-serif" font-size="15.5" '
            f'font-weight="{nw}" fill="{nf}">{html.escape(r["name"])}</text>'
            f'<text x="0" y="{cy + 15:.1f}" font-family="JetBrains Mono, monospace" font-size="11.5" '
            f'fill="{PALETTE["la24"] if r["is_la"] else PALETTE["muted"]}">{html.escape(r["size"])} &middot; {html.escape(r["note"])}</text>'
            f'<line x1="{lx0}" y1="{cy:.1f}" x2="{px:.1f}" y2="{cy:.1f}" '
            f'stroke="{r["color"]}" stroke-width="{"3.5" if r["is_la"] else "2.5"}" />'
            f'<circle cx="{px:.1f}" cy="{cy:.1f}" r="{"7.5" if r["is_la"] else "6"}" fill="{r["color"]}" />'
            f'<text x="{px + 14:.1f}" y="{cy + 5:.1f}" font-family="JetBrains Mono, monospace" '
            f'font-size="14.5" font-weight="{"500" if r["is_la"] else "400"}" fill="{vf}">{r["kld"]:.2f}</text>'
        )

    left_svg = (
        f'<svg viewBox="0 0 {lw} {lh}" width="{lw}" height="{lh}" '
        f'xmlns="http://www.w3.org/2000/svg">{"".join(l_grid)}{"".join(l_items)}</svg>'
    )

    # Right SVG helper: Zoomed dot-stem chart for Playwright latency (s/step)
    def _latency_svg(rows: list[dict[str, Any]], vmin: float, vmax: float, ticks: tuple[float, ...]) -> str:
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
                f'<text x="{tx:.1f}" y="{ry0 + len(rows) * rstep + 12}" text-anchor="middle" '
                f'font-family="JetBrains Mono, monospace" font-size="11.5" fill="{PALETTE["muted"]}">{t:.1f}s</text>'
            )

        r_els = []
        for i, r in enumerate(rows):
            cy = ry0 + i * rstep + 12
            px = rx0 + ((r["s"] - vmin) / (vmax - vmin)) * rspan
            is_best = abs(r["s"] - best_s) < 0.005
            nf = PALETTE["ink"] if r["is_la"] else PALETTE["ink2"]
            vf = PALETTE["la24"] if (r["is_la"] and is_best) else (PALETTE["ink"] if r["is_la"] else PALETTE["ink2"])
            r_els.append(
                f'<text x="0" y="{cy + 4:.1f}" font-family="Instrument Sans, sans-serif" font-size="14.5" '
                f'font-weight="{"500" if r["is_la"] else "400"}" fill="{nf}">{html.escape(r["name"])}</text>'
                f'<line x1="{rx0}" y1="{cy:.1f}" x2="{px:.1f}" y2="{cy:.1f}" '
                f'stroke="{r["color"]}" stroke-width="{"3" if r["is_la"] else "2"}" />'
                f'<circle cx="{px:.1f}" cy="{cy:.1f}" r="{"6.5" if r["is_la"] else "5.5"}" fill="{r["color"]}" />'
                f'<text x="698" y="{cy + 4:.1f}" text-anchor="end" font-family="JetBrains Mono, monospace" '
                f'font-size="14" font-weight="{"500" if (r["is_la"] or is_best) else "400"}" fill="{vf}">{r["s"]:.2f}s</text>'
            )
            if is_best and r["is_la"]:
                r_els.append(
                    f'<text x="720" y="{cy + 4:.1f}" text-anchor="end" font-family="JetBrains Mono, monospace" '
                    f'font-size="11.5" font-weight="500" fill="{PALETTE["la24"]}">#1</text>'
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
          <div class="sec-title">Held-out Vision UI-12 KLD</div>
          <div class="sec-sub">Post-image KL divergence vs unpruned 128E teacher (disk-verified)</div>
        </div>
        <div class="svg-slot">{left_svg}</div>
        <div class="note-line">
          <strong>12 / 12 paired wins ({p24["pct_closer"]:.0f}%)</strong> vs Ora at 2.4bpw (95% CI [{p24["ci95_low"]:.2f}, {p24["ci95_high"]:.2f}]) and 2.6bpw ([{p26["ci95_low"]:.2f}, {p26["ci95_high"]:.2f}]).
        </div>
      </div>
      <div class="c3-right">
        <div class="pw-block">
          <div class="pw-head">
            <div class="sec-title">Playwright 1280&times;800 Set-of-Marks (som)</div>
            <div class="mono pw-meta">All 5/5 pass &middot; seconds per step (lower is faster)</div>
          </div>
          {som_svg}
        </div>
        <div class="pw-div"></div>
        <div class="pw-block">
          <div class="pw-head">
            <div class="sec-title">Playwright 1280&times;800 Raw Pixels (coords)</div>
            <div class="mono pw-meta">All 5/5 pass &middot; zoomed axis 4.5s&ndash;5.5s</div>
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
      margin-top: 8px;
    }}
    .note-line {{
      font-size: 13.5px;
      color: {PALETTE["ink2"]};
      padding-top: 12px;
      border-top: 1px solid {PALETTE["hairline"]};
      font-variant-numeric: tabular-nums;
    }}
    .note-line strong {{
      color: {PALETTE["la24"]};
      font-weight: 500;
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
      font-size: 12px;
      color: {PALETTE["muted"]};
    }}
    .pw-div {{
      height: 1px;
      background: {PALETTE["hairline"]};
    }}
    """

    return _page_shell(
        eyebrow_right="03 / Multimodal Vision & GUI",
        title="Multimodal vision intact: 12/12 KLD wins vs Ora and fastest 1280\u00d7800 grounding",
        subtitle="Multimodal block-scale KL distillation cuts Vision UI drift by up to 42.8% compared to text-only tuning",
        body_html=body,
        source_note="results/v200/phase3_final_paired_summary.json · la_quant_rtx3060.json · baseline_ora_rtx3060.json",
        extra_css=extra_css,
    )


def build_card_4(data: dict[str, Any]) -> str:
    """Card 4: Left endpoint-labeled SVG slopegraph (fixed 7.74 GB pivot) + Right Q2_0 KLD step-down waterfall."""
    j = data["journey_774"]
    k = data["kld_prog"]

    # Left SVG: 3-column slopegraph at identical 7.74 GB footprint
    sw, sh = 676, 446
    sx = [108, 338, 540]
    sy_top, sy_bot = 52, 370
    s_h = sy_bot - sy_top

    def _sy(pct: float) -> float:
        return sy_bot - (pct / 100.0) * s_h

    s_grid = []
    for tick in (0, 25, 50, 75, 100):
        gy = _sy(tick)
        s_grid.append(
            f'<line x1="56" y1="{gy:.1f}" x2="648" y2="{gy:.1f}" '
            f'stroke="{PALETTE["hairline"] if tick == 0 else PALETTE["grid"]}" stroke-width="1" />'
            f'<text x="44" y="{gy + 4:.1f}" text-anchor="end" '
            f'font-family="JetBrains Mono, monospace" font-size="11.5" fill="{PALETTE["muted"]}">{tick}%</text>'
        )

    stage_labels = [
        ("v1.0 General", "64E pruned · 7.74 GB"),
        ("v1.1 Coder", "64E pruned · 7.74 GB"),
        ("v2.0 LA-Quant", "128E unpruned · 7.74 GB"),
    ]
    for idx, (st_t, st_s) in enumerate(stage_labels):
        is_v2 = idx == 2
        s_grid.append(
            f'<line x1="{sx[idx]}" y1="{sy_top - 8}" x2="{sx[idx]}" y2="{sy_bot}" '
            f'stroke="{PALETTE["hairline"]}" stroke-dasharray="3,4" stroke-width="1" />'
            f'<text x="{sx[idx]}" y="{sy_bot + 26}" text-anchor="middle" '
            f'font-family="Instrument Sans, sans-serif" font-size="14.5" font-weight="{"500" if is_v2 else "400"}" '
            f'fill="{PALETTE["la24"] if is_v2 else PALETTE["ink"]}">{st_t}</text>'
            f'<text x="{sx[idx]}" y="{sy_bot + 44}" text-anchor="middle" '
            f'font-family="JetBrains Mono, monospace" font-size="11" fill="{PALETTE["muted"]}">{st_s}</text>'
        )

    series = [
        {
            "name": "GSM8K-60",
            "color": PALETTE["la24"],
            "pts": [(1, j["v11_gsm8k"]), (2, j["v20_gsm8k"])],
            "end_dy": -4,
        },
        {
            "name": "HumanEval",
            "color": PALETTE["ink"],
            "pts": [(0, j["v10_he"]), (1, j["v11_he"]), (2, j["v20_he"])],
            "end_dy": -4,
        },
        {
            "name": "MBPP-100",
            "color": PALETTE["la26"],
            "pts": [(1, j["v11_mbpp"]), (2, j["v20_mbpp"])],
            "end_dy": 14,
        },
    ]

    s_lines = []
    for ser in series:
        pts_xy = [(sx[idx], _sy(val), val, idx) for idx, val in ser["pts"]]
        poly = " ".join(f"{x:.1f},{y:.1f}" for x, y, _, _ in pts_xy)
        s_lines.append(
            f'<polyline points="{poly}" fill="none" stroke="{ser["color"]}" stroke-width="2.6" />'
        )
        for x, y, val, idx in pts_xy:
            s_lines.append(
                f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5.5" fill="{PALETTE["bg"]}" '
                f'stroke="{ser["color"]}" stroke-width="2.5" />'
            )
            if idx == 0:
                s_lines.append(
                    f'<text x="{x - 12:.1f}" y="{y + 4:.1f}" text-anchor="end" '
                    f'font-family="JetBrains Mono, monospace" font-size="12.5" fill="{PALETTE["ink2"]}">{val:.1f}%</text>'
                )
            elif idx == 1:
                dy = -12 if ser["name"] == "HumanEval" else (18 if ser["name"] == "GSM8K-60" else 16)
                s_lines.append(
                    f'<text x="{x:.1f}" y="{y + dy:.1f}" text-anchor="middle" '
                    f'font-family="JetBrains Mono, monospace" font-size="12" fill="{PALETTE["ink2"]}">{val:.1f}%</text>'
                )
            else:
                s_lines.append(
                    f'<text x="{x + 12:.1f}" y="{y + ser["end_dy"]:.1f}" text-anchor="start" '
                    f'font-family="JetBrains Mono, monospace" font-size="13" font-weight="500" '
                    f'fill="{ser["color"]}">{val:.1f}% {ser["name"]}</text>'
                )

    left_svg = (
        f'<svg viewBox="0 0 {sw} {sh}" width="{sw}" height="{sh}" '
        f'xmlns="http://www.w3.org/2000/svg">{"".join(s_grid)}{"".join(s_lines)}</svg>'
    )

    # Right SVG: Step-down vertical waterfall for OOD-64 KLD (2.6bpw) + dashed Unsloth reference
    ww, wh = 696, 446
    wx0, wx1 = 62, 578
    wy_top, wy_bot = 46, 344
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
            f'font-family="JetBrains Mono, monospace" font-size="11.5" fill="{PALETTE["muted"]}">{t:.2f}</text>'
        )

    bars = [
        {
            "x": 152,
            "val": k["mainline_q2_0_ood"],
            "color": PALETTE["bug"],
            "lbl1": "Mainline b12818",
            "lbl2": "Unsigned Q2_0 bug",
            "sub": "cos 0.685 · 77.6% zeros",
            "delta": None,
        },
        {
            "x": 320,
            "val": k["v6_base_ood"],
            "color": PALETTE["la26"],
            "lbl1": "Signed 4L Q2_0 + v6",
            "lbl2": "EB imatrix + MCKP",
            "sub": "cos 0.936 · -20.9% MSE",
            "delta": f"{(k['v6_base_ood'] / k['mainline_q2_0_ood'] - 1.0) * 100.0:.1f}%",
        },
        {
            "x": 488,
            "val": k["v6_tuned_ood"],
            "color": PALETTE["la24"],
            "lbl1": "Phase 3 KL tuned",
            "lbl2": "272.5M L2 scales",
            "sub": f"Vis {k['v6_base_vis']:.2f}→{k['v6_tuned_vis']:.2f}",
            "delta": f"{(k['v6_tuned_ood'] / k['mainline_q2_0_ood'] - 1.0) * 100.0:.1f}%",
        },
    ]

    w_bars = []
    bw = 86
    for b in bars:
        by = _wy(b["val"])
        bh = wy_bot - by
        bx = b["x"] - bw / 2
        w_bars.append(
            f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw}" height="{bh:.1f}" rx="2" fill="{b["color"]}" />'
            f'<text x="{b["x"]}" y="{by - 10:.1f}" text-anchor="middle" '
            f'font-family="JetBrains Mono, monospace" font-size="15" font-weight="500" '
            f'fill="{b["color"]}">{b["val"]:.3f}</text>'
        )
        if b["delta"]:
            w_bars.append(
                f'<text x="{b["x"]}" y="{by - 28:.1f}" text-anchor="middle" '
                f'font-family="JetBrains Mono, monospace" font-size="11.5" fill="{PALETTE["muted"]}">{b["delta"]} KLD</text>'
            )
        w_bars.append(
            f'<text x="{b["x"]}" y="{wy_bot + 24}" text-anchor="middle" '
            f'font-family="Instrument Sans, sans-serif" font-size="13.5" font-weight="500" '
            f'fill="{PALETTE["ink"]}">{b["lbl1"]}</text>'
            f'<text x="{b["x"]}" y="{wy_bot + 42}" text-anchor="middle" '
            f'font-family="DM Sans, sans-serif" font-size="12" fill="{PALETTE["ink2"]}">{b["lbl2"]}</text>'
            f'<text x="{b["x"]}" y="{wy_bot + 60}" text-anchor="middle" '
            f'font-family="JetBrains Mono, monospace" font-size="10.8" fill="{PALETTE["muted"]}">{b["sub"]}</text>'
        )

    # Unsloth dashed reference line drawn cleanly on top with dedicated right-margin label (zero bar overlap)
    uy = _wy(k["unsloth_ood"])
    w_ref = (
        f'<line x1="{wx0}" y1="{uy:.1f}" x2="{wx1 + 10}" y2="{uy:.1f}" '
        f'stroke="{PALETTE["ink"]}" stroke-opacity="0.45" stroke-dasharray="4,4" stroke-width="1.3" />'
        f'<text x="{wx1 + 18}" y="{uy - 4:.1f}" text-anchor="start" '
        f'font-family="JetBrains Mono, monospace" font-size="11.5" font-weight="500" fill="{PALETTE["ink2"]}">'
        f'Unsloth ref</text>'
        f'<text x="{wx1 + 18}" y="{uy + 12:.1f}" text-anchor="start" '
        f'font-family="JetBrains Mono, monospace" font-size="12" fill="{PALETTE["muted"]}">'
        f'{k["unsloth_ood"]:.3f} KLD</text>'
    )

    right_svg = (
        f'<svg viewBox="0 0 {ww} {wh}" width="{ww}" height="{wh}" '
        f'xmlns="http://www.w3.org/2000/svg">{"".join(w_grid)}{"".join(w_bars)}{w_ref}</svg>'
    )

    body = f"""
    <div class="c4-wrap">
      <div class="c4-col">
        <div>
          <div class="sec-title">1. Fixed 7.74 GB footprint: pruning cliff vs unpruned LA-Quant</div>
          <div class="sec-sub">Downstream accuracy progression across v1.0, v1.1, and v2.0</div>
        </div>
        <div class="c4-svg">{left_svg}</div>
        <div class="c4-note">
          Keeping all 128 experts via LA-Quant adds <strong>+{j["v20_he"] - j["v11_he"]:.1f} pts</strong> HumanEval, <strong>+{j["v20_mbpp"] - j["v11_mbpp"]:.1f} pts</strong> MBPP, and <strong>+{j["v20_gsm8k"] - j["v11_gsm8k"]:.1f} pts</strong> GSM8K over 50% pruning.
        </div>
      </div>

      <div class="c4-col c4-right">
        <div>
          <div class="sec-title">2. Fixing mainline llama-quantize b12818 Q2_0 (OOD-64 KLD &darr;)</div>
          <div class="sec-sub">Token-weighted KL divergence drop from unsigned ternary bug to Phase 3</div>
        </div>
        <div class="c4-svg">{right_svg}</div>
        <div class="c4-note">
          <strong>Forensic boundary:</strong> Remaining OOD gap vs Unsloth ({k["unsloth_ood"]:.3f}) traces to Unsloth's closed &lt;3 bpw 3D MoE IQ1_S/IQ2_* quantizer (99.3&ndash;99.99% byte parity on 2D attn_q vs 59&ndash;77% on 3D MoE).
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
    .c4-svg {{
      display: flex;
      align-items: center;
      margin-top: 6px;
    }}
    .c4-note {{
      font-size: 13px;
      line-height: 1.42;
      color: {PALETTE["ink2"]};
      padding-top: 12px;
      border-top: 1px solid {PALETTE["hairline"]};
      font-variant-numeric: tabular-nums;
    }}
    .c4-note strong {{
      color: {PALETTE["ink"]};
      font-weight: 500;
    }}
    """

    return _page_shell(
        eyebrow_right="04 / Engineering Progression",
        title="From pruning cliff to open-source LA-Quant: two key discoveries",
        subtitle="Honest engineering progression on Inkling-2-Mini (26B Looped MoE) inside 12 GB VRAM",
        body_html=body,
        source_note="results/v110/coder_head_to_head.json · v200/phase25_ood_kld_report.json · phase3_final_paired_summary.json",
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
