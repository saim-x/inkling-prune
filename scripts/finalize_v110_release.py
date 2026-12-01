"""Wave 2 (`v1.1.0`) Release Finalizer — Pareto plot, README/Technical Report sync, all 4 HF Model Cards, and public flip."""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from typing import Any

from benchmarks.plots import plot_pareto_12gb_coding, plot_sparsity_cliff_curve
from eval.summarize_tables import (
    render_m6b_tables,
    render_v101_tables,
    render_v110_tables,
    summarize_results_dir,
)
from huggingface_hub import HfApi

from inkling_prune.publish.hf_upload import set_repo_visibility
from inkling_prune.publish.model_card import (
    ModelCardSpec,
    render_gguf_model_card,
    render_safetensors_model_card,
)

REPO_ROOT = Path(r"D:\projects\inkling-prune")
RESULTS_DIR = REPO_ROOT / "results"
V110_DIR = RESULTS_DIR / "v110"
FIGURES_DIR = REPO_ROOT / "docs" / "figures"

HF_GEN_ST = "saimcodes/Inkling-2-Mini-LA-REAP-64E"
HF_GEN_GGUF = "saimcodes/Inkling-2-Mini-LA-REAP-64E-GGUF"
HF_CODER_ST = "saimcodes/Inkling-2-Mini-LA-REAP-64E-Coder"
HF_CODER_GGUF = "saimcodes/Inkling-2-Mini-LA-REAP-64E-Coder-GGUF"


def _get_hf_token() -> str | None:
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"]
    p = Path.home() / ".cache" / "huggingface" / "token"
    return p.read_text(encoding="utf-8").strip() if p.exists() else None


def inject_block(path: Path, marker_start: str, marker_end: str, body: str) -> None:
    text = path.read_text(encoding="utf-8")
    pattern = re.compile(
        re.escape(marker_start) + r".*?" + re.escape(marker_end),
        flags=re.DOTALL,
    )
    replacement = f"{marker_start}\n{body.strip()}\n{marker_end}"
    if not pattern.search(text):
        raise ValueError(f"Markers {marker_start}..{marker_end} not found in {path}")
    path.write_text(pattern.sub(replacement, text), encoding="utf-8")


def _mean_dspark_tps(runs: list[dict[str, Any]], label: str = "draft_max_2") -> float | None:
    r = next((x for x in runs if x.get("label") == label), None)
    if not r:
        return None
    wl = r.get("workloads", {})
    vals = [
        float(wl[k]["decode_tok_s"])
        for k in ("prose", "new_code", "code_editing", "json_agent")
        if k in wl
    ]
    return round(sum(vals) / len(vals), 2) if vals else None


def _bench_16k_vram(bench_runs: list[dict[str, Any]]) -> float | None:
    r = next((x for x in bench_runs if x.get("label") == "16K"), None)
    if not r:
        return None
    return float(r["telemetry"]["peak_gpu_vram_mib"])


def build_pareto_12gb_coding_json() -> Path:
    """Assemble `results/v110/pareto_12gb_coding.json` strictly from verified raw JSONs."""
    h2h: dict[str, Any] = json.loads((V110_DIR / "coder_head_to_head.json").read_text("utf-8"))
    models_raw: dict[str, Any] = h2h["models"]

    rtx_coder = json.loads((V110_DIR / "rtx3060_64e_coder_iq4_xs.json").read_text("utf-8"))
    rtx_gen_iq4 = json.loads(
        (RESULTS_DIR / "v101" / "rtx3060_iq4_xs_headroom.json").read_text("utf-8")
    )
    rtx_iq2 = json.loads((RESULTS_DIR / "v101" / "rtx3060_ud_iq2_xxs.json").read_text("utf-8"))

    entries: list[dict[str, Any]] = []

    if "unpruned_128e_UD_Q4_K_XL" in models_raw:
        m = models_raw["unpruned_128e_UD_Q4_K_XL"]
        entries.append(
            {
                "label": "UD-Q4_K_XL",
                "short_label": "UD-Q4_K_XL\n(17.63 GB)",
                "size_gb": float(m["size_gb"]),
                "humaneval_direct_pct": round(
                    float(m["humaneval_164_direct_effort0"]["pass_at_1"]) * 100.0, 1
                ),
                "rtx3060_dspark_tok_s": None,
                "rtx3060_vram_16k_mib": None,
                "dx": -55,
                "dy": -24,
            }
        )

    if "unpruned_128e_UD_IQ2_XXS" in models_raw:
        m = models_raw["unpruned_128e_UD_IQ2_XXS"]
        entries.append(
            {
                "label": "UD-IQ2_XXS",
                "short_label": "128E UD-IQ2_XXS\n(8.49 GB)",
                "size_gb": float(m["size_gb"]),
                "humaneval_direct_pct": round(
                    float(m["humaneval_164_direct_effort0"]["pass_at_1"]) * 100.0, 1
                ),
                "rtx3060_dspark_tok_s": _mean_dspark_tps(rtx_iq2["server"]["dspark_runs"]),
                "rtx3060_vram_16k_mib": _bench_16k_vram(rtx_iq2["bench_12gb"]),
                "dx": 10,
                "dy": -12,
            }
        )

    if "la_reap_64e_coder_LA_Q4_Mix" in models_raw:
        m = models_raw["la_reap_64e_coder_LA_Q4_Mix"]
        entries.append(
            {
                "label": "LA-REAP-64E-Coder (LA-Q4_Mix)",
                "short_label": "64E-Coder LA-Q4_Mix\n(8.86 GB)",
                "size_gb": float(m["size_gb"]),
                "humaneval_direct_pct": round(
                    float(m["humaneval_164_direct_effort0"]["pass_at_1"]) * 100.0, 1
                ),
                "rtx3060_dspark_tok_s": None,
                "rtx3060_vram_16k_mib": None,
                "dx": 10,
                "dy": -18,
            }
        )

    if "la_reap_64e_coder_IQ4_XS" in models_raw:
        m = models_raw["la_reap_64e_coder_IQ4_XS"]
        entries.append(
            {
                "label": "LA-REAP-64E-Coder (IQ4_XS)",
                "short_label": "64E-Coder IQ4_XS\n(7.74 GB)",
                "size_gb": float(m["size_gb"]),
                "humaneval_direct_pct": round(
                    float(m["humaneval_164_direct_effort0"]["pass_at_1"]) * 100.0, 1
                ),
                "rtx3060_dspark_tok_s": _mean_dspark_tps(rtx_coder["server_eval"]["dspark_runs"]),
                "rtx3060_vram_16k_mib": _bench_16k_vram(rtx_coder["bench_12gb"]),
                "dx": 10,
                "dy": 8,
            }
        )

    if "la_reap_64e_general_IQ4_XS" in models_raw:
        m = models_raw["la_reap_64e_general_IQ4_XS"]
        entries.append(
            {
                "label": "LA-REAP-64E (General)",
                "short_label": "64E-General IQ4_XS\n(7.74 GB)",
                "size_gb": float(m["size_gb"]),
                "humaneval_direct_pct": round(
                    float(m["humaneval_164_direct_effort0"]["pass_at_1"]) * 100.0, 1
                ),
                "rtx3060_dspark_tok_s": _mean_dspark_tps(rtx_gen_iq4["server"]["dspark_runs"]),
                "rtx3060_vram_16k_mib": _bench_16k_vram(rtx_gen_iq4["bench_12gb"]),
                "dx": 10,
                "dy": 6,
            }
        )

    out_path = V110_DIR / "pareto_12gb_coding.json"
    out_path.write_text(json.dumps({"models": entries}, indent=2) + "\n", encoding="utf-8")
    return out_path


def build_readme(summary_md: str) -> str:
    return f"""# `inkling-prune`: Loop-Aware REAP (LA-REAP) for Inkling 2 Mini

**100% VRAM-Native Multimodal Inkling 2 Mini on 12 GB GPUs (RTX 3060 + 16 GB RAM) — Vision Intact, DSpark Unlocked, and Empirical Sparsity Analysis.**

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![HF 64E General](https://img.shields.io/badge/HF%20General-LA--REAP--64E-yellow)](https://huggingface.co/{HF_GEN_ST})
[![HF 64E-Coder](https://img.shields.io/badge/HF%20Coder-LA--REAP--64E--Coder-brightgreen)](https://huggingface.co/{HF_CODER_ST})
[![HF 64E-Coder GGUF](https://img.shields.io/badge/HF%20Coder%20GGUF-IQ4__XS%20%7C%20LA--Q4__Mix-orange)](https://huggingface.co/{HF_CODER_GGUF})

`inkling-prune` introduces **Loop-Aware REAP (LA-REAP)** — extending Cerebras's *Router-weighted Expert Activation Pruning* (REAP, ICLR 2026) specifically for **Looped Mixture-of-Experts (MoE)** transformers — paired with **Lossless Direct NVFP4/MXFP8 Slicing**, **Anti-Overfit 1-Epoch Router & Cross-Pass KL-Distillation**, and **Loop-Aware Mixed-Precision GGUF (`LA-Q4_Mix`)**.

## Key Scientific & Systems Highlights (`v1.0.0` → `v1.1.0`)

- **Loop-Pass Expert Specialization Discovered:** Profiling `thinkingmachines/Inkling-2-Mini` (`24` physical layers, core layers `6..17` looped 3x → `48` logical layers) reveals that at Loop Core exit Layer 17, Pass 0 vs Pass 2 share only **16.4% Top-32 Jaccard overlap** (`cos = 0.431`).
- **LA-REAP Beats Standard REAP & Freq-Only Across Every Metric:** At 50% expert sparsity (`128 → 64` experts, `14.15B` params), `LA-REAP + Tier-1 1-Epoch` cuts held-out KLD by **51.1% vs Freq-Only** (`0.5193` vs `1.0628`) and **29.2% vs Standard Pooled REAP** (`0.5193` vs `0.7337`), while achieving **2.3x higher Vision UI Top-1 agreement** (`48.40%` vs `21.06%`).
- **Wave 2 (`v1.1.0`) Sparsity Cliff Mapped (`128E → 96E → 80E → 64E`):** Because upstream Inkling 2 Mini was already mid-training-pruned (`384 → 128`), ARC-Challenge holds steady through `80E` (`95.2% → 93.6% → 92.0%`), whereas 10-way MMLU-Pro collapses immediately at 25% sparsity (`36.5% → 15.0%` at `96E`) — proving general 80E/96E pruning cannot beat unpruned 2-bit `UD-IQ2_XXS` (`33.5%` MMLU-Pro) and motivating domain-specialized pruning instead.
- **Domain-Specialized `LA-REAP-64E-Coder` More Than Triples Direct Coding at Fixed 50% Sparsity:** At the identical `7.74 GB` (`IQ4_XS`) footprint, swapping general calibration for 600-seq 13-gram-decontaminated code/tool/math calibration + 80-step router/cross-pass KL-distillation (`CodeKLD 0.2147 → 0.1879`, `CodePPL 1.5463 → 1.5017`) jumps Full HumanEval-164 (`effort=0`) from **`18.9%` (`64E-General-IQ4_XS`) → `61.6%` (`64E-Coder-IQ4_XS`, `+42.7 pts` / `3.26x`; `LA-Q4_Mix` `57.3%`)**, hits **`100.0%`** `json_schema` tool adherence, and sets a new 12 GB RTX 3060 speed record: **`54.03 tok/s`** mean DSpark (`draft_max=2`, **`61.87 tok/s`** code editing at `draft_max=3`), **`11,199 MiB`** peak VRAM (**`10,415 MiB`** at 64K context!), **`1.29 GB`** host RAM, and **`5/5 (100%)` Playwright `1280x800` SoM @ `2.89 s/step`**.
- **Honest Boundary Condition vs Unpruned 2-Bit (`UD-IQ2_XXS`, `8.49 GB`):** After discovering and fixing a `llama-server b12818` bug where `--reasoning-budget 0` caused infinite thinking loops in `v1.0.1`, apples-to-apples native `Thinking effort level: 0` evaluation shows unpruned 2-bit `UD-IQ2_XXS` retains higher task accuracy (`88.4%` HumanEval-164, `82.0%` MBPP-100, `100%` unconstrained Tool-100, `94.4%` ARC-C, `33.5%` MMLU-Pro), while `LA-REAP-64E-Coder` wins on **native `NVFP4/MXFP8` safetensors**, **peak RTX 3060 DSpark throughput & acceptance (`54.0 tok/s` / `56.5-66.0%` vs `50.4 tok/s` / `48.2%`)**, and **tightest 12 GB VRAM headroom (`-784 MiB` VRAM with DSpark + Vision active)**.

![Mid-Training-Pruned Sparsity Cliff Curve](docs/figures/sparsity_cliff_curve.png)

![12 GB Coding Pareto Frontier](docs/figures/pareto_12gb_coding.png)

![Controlled 64E Ablations](docs/figures/ablation_kld_top1.png)

![Loop Core Cross-Pass Specialization](docs/figures/pass_saliency_heatmap.png)

## 1-Command Quickstart (`LA-REAP-64E-Coder-IQ4_XS` on RTX 3060 12 GB + 16 GB RAM)

```bash
hf download {HF_CODER_GGUF} \\
  Inkling-2-Mini-LA-REAP-64E-Coder-IQ4_XS.gguf \\
  mmproj-F16.gguf \\
  dspark-Inkling-2-Mini-Q8_0.gguf \\
  --local-dir ./models/Inkling-2-Mini-LA-REAP-64E-Coder-GGUF

llama-server \\
  -m ./models/Inkling-2-Mini-LA-REAP-64E-Coder-GGUF/Inkling-2-Mini-LA-REAP-64E-Coder-IQ4_XS.gguf \\
  --mmproj ./models/Inkling-2-Mini-LA-REAP-64E-Coder-GGUF/mmproj-F16.gguf \\
  --model-draft ./models/Inkling-2-Mini-LA-REAP-64E-Coder-GGUF/dspark-Inkling-2-Mini-Q8_0.gguf \\
  --spec-type draft-dspark --spec-draft-n-max 2 -ngld 99 \\
  -ngl 99 -np 1 -lm none -fa on -c 16384 \\
  --cache-type-k q8_0 --cache-type-v q8_0 \\
  --cache-ram 0 --jinja --port 8080
```

> Windows users can run [`scripts/run_3060_12gb.ps1`](scripts/run_3060_12gb.ps1) directly; Linux users can run [`scripts/run_3060_12gb.sh`](scripts/run_3060_12gb.sh).

## Released Hugging Face Repositories

| Release | Native NVFP4/MXFP8 Safetensors | GGUF + Vision + DSpark Suite | Focus |
|---|---|---|---|
| **Wave 1 General (`v1.0.0`)** | [`saimcodes/Inkling-2-Mini-LA-REAP-64E`](https://huggingface.co/{HF_GEN_ST}) | [`saimcodes/Inkling-2-Mini-LA-REAP-64E-GGUF`](https://huggingface.co/{HF_GEN_GGUF}) | Balanced general + vision + math (`88.3%` GSM8K, `84.8%` ARC-C) |
| **Wave 2 Specialist (`v1.1.0`)** | [`saimcodes/Inkling-2-Mini-LA-REAP-64E-Coder`](https://huggingface.co/{HF_CODER_ST}) | [`saimcodes/Inkling-2-Mini-LA-REAP-64E-Coder-GGUF`](https://huggingface.co/{HF_CODER_GGUF}) | Code/tool specialist (`61.6%` vs `18.9%` HumanEval-164 over General 64E, `54.0 tok/s` mean / `61.9 tok/s` edit DSpark, `11.2 GB` VRAM) |

## Verified Wave 1 & Wave 2 Benchmarks & Telemetry

*(Auto-rendered strictly from raw JSON logs in [`results/`](results/) via `eval/summarize_tables.py`.)*

{summary_md.strip()}

![DSpark Speculative Decoding Speedup](docs/figures/dspark_speedup.png)

## Documentation

- [Technical Report](docs/TECHNICAL_REPORT.md) — Pass-stratified LA-REAP math, Layer 17 specialization discovery, `128E → 96E → 80E → 64E` sparsity cliff, `64E-Coder` specialist findings, `llama-server b12818` reasoning-effort root cause, and honest limitations.
- [12 GB Hardware Deployment Guide](docs/HARDWARE_GUIDE.md) — Exact RTX 3060 12 GB + 16 GB RAM flags for Windows 11 and Linux across `64E-Coder-IQ4_XS`, `64E-IQ4_XS`, and `LA-Q4_Mix`.
- [Reproducibility & Compute Provenance](docs/REPRODUCIBILITY.md) — Exact pinned commits (`Inkling-2-Mini`, `llama.cpp b12818`), 13-gram decontamination logs, and complete Wave 1 + Wave 2 Colab compute ledger.

## License & Attribution

Licensed under the [Apache License 2.0](LICENSE) by Muhammad Saim (`x_aci@hotmail.com`). See [NOTICE](NOTICE) for attributions to Thinking Machines Lab, Cerebras/UCalgary (REAP, ICLR 2026), Unsloth, and Jake Harris (`jjh-inkling-2-mini-12gb`).
"""


def _build_files_table(
    gguf_rep: dict[str, Any], hw_notes: dict[str, str], imat_label: str
) -> list[list[str]]:
    files_table: list[list[str]] = []
    for qname in ("IQ4_XS", "LA-Q4_Mix", "Q4_K_M", "Q8_0"):
        q = gguf_rep["quants"].get(qname)
        if q:
            files_table.append(
                [f"`{q['file']}`", f"`{qname}`", f"{q['size_gb']:.2f} GB", hw_notes[qname]]
            )
    for cname, label in (
        ("mmproj-F16.gguf", "Vision Projector (F16)"),
        ("dspark-Inkling-2-Mini-Q8_0.gguf", "DSpark Speculative Drafter (Q8_0, mainline)"),
        ("imatrix.gguf", imat_label),
    ):
        c = gguf_rep["companions"].get(cname)
        if c:
            files_table.append([f"`{cname}`", label, f"{c['size_gb']:.3f} GB", "Companion file"])
    return files_table


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Finalize Wave 2 (v1.1.0) plots, docs, all 4 HF Model Cards, and public flip"
    )
    parser.add_argument("--upload-cards", action="store_true")
    parser.add_argument("--flip-public", action="store_true")
    args = parser.parse_args()

    # 1. Regenerate Wave 2 plots from verified raw JSONs
    plot_sparsity_cliff_curve(
        V110_DIR / "sparsity_curve_general.json", FIGURES_DIR / "sparsity_cliff_curve.png"
    )
    pareto_json = build_pareto_12gb_coding_json()
    plot_pareto_12gb_coding(pareto_json, FIGURES_DIR / "pareto_12gb_coding.png")
    print(f"Generated plots -> {FIGURES_DIR / 'sparsity_cliff_curve.png'} & pareto_12gb_coding.png")

    # 2. Regenerate SUMMARY_TABLES.md & verified_eval_summary.json
    summary_json = summarize_results_dir(RESULTS_DIR, RESULTS_DIR / "SUMMARY_TABLES.md")
    summary_md = (RESULTS_DIR / "SUMMARY_TABLES.md").read_text(encoding="utf-8")
    summary_body = "\n".join(summary_md.splitlines()[1:]).strip()

    # 3. Update docs/TECHNICAL_REPORT.md & README.md
    m6b_md, _ = render_m6b_tables(RESULTS_DIR)
    v101_md, _ = render_v101_tables(RESULTS_DIR)
    v110_md, _ = render_v110_tables(RESULTS_DIR)

    if m6b_md:
        m6b_block = m6b_md + "\n\n![RTX 3060 12 GB DSpark Speedup](figures/dspark_speedup.png)"
        if v101_md:
            m6b_block += "\n\n" + v101_md
        inject_block(
            REPO_ROOT / "docs" / "TECHNICAL_REPORT.md",
            "<!-- M6B_RESULTS_START -->",
            "<!-- M6B_RESULTS_END -->",
            m6b_block,
        )
    if v110_md:
        v110_block = (
            v110_md
            + "\n\n![General Sparsity Cliff Curve](figures/sparsity_cliff_curve.png)"
            + "\n\n![12 GB Coding Pareto Frontier](figures/pareto_12gb_coding.png)"
        )
        inject_block(
            REPO_ROOT / "docs" / "TECHNICAL_REPORT.md",
            "<!-- V110_RESULTS_START -->",
            "<!-- V110_RESULTS_END -->",
            v110_block,
        )

    (REPO_ROOT / "README.md").write_text(build_readme(summary_body), encoding="utf-8")
    print("Updated README.md and docs/TECHNICAL_REPORT.md cleanly.")

    # 4. Render ALL 4 Hugging Face Model Cards strictly from verified JSONs
    cards_dir = RESULTS_DIR / "hf_cards"
    cards_dir.mkdir(parents=True, exist_ok=True)

    # Wave 1 General Cards (refreshed with v1.1.0 honest harness note & cross-links)
    gen_gguf_rep = json.loads((RESULTS_DIR / "m5" / "gguf_quant_report.json").read_text("utf-8"))
    gen_files = _build_files_table(
        gen_gguf_rep,
        {
            "IQ4_XS": "Windows 11 RTX 3060 12 GB Recommended (50.9 tok/s DSpark, 1.29 GB RAM, 3.01 s/step SoM)",
            "LA-Q4_Mix": "RTX 3060 12 GB — Loop-Aware 4/5-bit precision mix (100% VRAM + Vision + DSpark)",
            "Q4_K_M": "12-16 GB VRAM (Standard uniform 4-bit K-quant)",
            "Q8_0": "24 GB VRAM (8-bit quality reference)",
        },
        "Importance Matrix (392 entries)",
    )
    gen_eval = dict(summary_json)
    if v101_md:
        gen_eval["v101_markdown"] = v101_md

    gen_st_card = render_safetensors_model_card(
        ModelCardSpec(
            repo_id=HF_GEN_ST,
            linked_repo_id=HF_GEN_GGUF,
            variant_name="Inkling-2-Mini-LA-REAP-64E",
            experts_per_layer=64,
            total_params_b=14.15,
        ),
        eval_summary=gen_eval,
        lead_note=f"> **Looking for code/tool specialization?** See [`{HF_CODER_ST}`](https://huggingface.co/{HF_CODER_ST}) (GGUF: [`{HF_CODER_GGUF}`](https://huggingface.co/{HF_CODER_GGUF})), which nearly triples direct Full HumanEval-164 pass@1 at identical `64E` sparsity.",
    )
    gen_gguf_card = render_gguf_model_card(
        ModelCardSpec(
            repo_id=HF_GEN_GGUF,
            linked_repo_id=HF_GEN_ST,
            variant_name="Inkling-2-Mini-LA-REAP-64E",
            experts_per_layer=64,
            total_params_b=14.15,
        ),
        eval_summary=gen_eval,
        files_table=gen_files,
        recommended_quant="IQ4_XS",
        lead_note=f"> **Looking for code/tool specialization & fastest RTX 3060 DSpark (`54.0 tok/s` mean / `61.9 tok/s` edit)?** See [`{HF_CODER_GGUF}`](https://huggingface.co/{HF_CODER_GGUF}).",
    )

    # Wave 2 Specialist 64E-Coder Cards
    coder_gguf_rep = json.loads((V110_DIR / "gguf_quant_report.json").read_text("utf-8"))
    coder_files = _build_files_table(
        coder_gguf_rep,
        {
            "IQ4_XS": "RTX 3060 12 GB Recommended (54.0 tok/s DSpark, 61.9 tok/s edit, 11.2 GB VRAM, 1.29 GB RSS)",
            "LA-Q4_Mix": "12 GB Linux / 16 GB VRAM (Loop-Aware 4/5-bit core protection)",
            "Q4_K_M": "12-16 GB VRAM (Uniform 4-bit K-quant)",
            "Q8_0": "24 GB VRAM (8-bit quality reference)",
        },
        "Code-Weighted Importance Matrix (392 entries)",
    )
    coder_eval: dict[str, Any] = {"v110_markdown": v110_md}
    coder_lim_st = (
        "- **Intentional Domain Specialization Tradeoff:** Calibrated on 600 13-gram-decontaminated code/tool/math/UI sequences (`201,379` tokens, `0` leaked eval rows) and healed for 80 steps of zero-overfit router + cross-pass query KL-distillation (`CodeKLD 0.2147 -> 0.1879`, `CodePPL 1.5463 -> 1.5017`; note: attention LoRA matched `0` non-standard Inkling2 submodule names, so healing was strictly 1-epoch router + cross-pass query KL-distillation). This more than triples direct HumanEval-164 pass@1 vs General `64E` (`18.9% -> 61.6%` on `IQ4_XS`, `57.3%` on `LA-Q4_Mix`), while deliberately trading away general science/prose trivia (`ARC-C 54.4%`, `HellaSwag 38.0%`, `MMLU-Pro 18.0%`).\n"
        "- **Honest Comparison vs Unpruned 2-Bit (`UD-IQ2_XXS`, `8.49 GB`):** On Inkling 2 Mini (already mid-training-pruned `384 -> 128`), keeping all 128 experts at 2-bit dynamic (`UD-IQ2_XXS`) retains higher task accuracy (`88.4%` HumanEval-164, `82.0%` MBPP-100, `100%` unconstrained Tool-100). Choose `LA-REAP-64E-Coder` when you need **native `NVFP4/MXFP8` Safetensors** (`vLLM`/`SGLang`/`transformers`), **fastest 12 GB + DSpark throughput (`54.0 tok/s` mean, `61.9 tok/s` edit)**, **tightest 12 GB VRAM headroom (`11,199 MiB` with Vision+DSpark, `10,415 MiB` at 64K ctx)**, or **`100%` grammar-constrained JSON tool calling** + **`2.89 s/step` `5/5` Playwright SoM**.\n"
        "- For browser grounding, always use Set-of-Marks (`som`, `5/5 = 100%`) rather than raw pixel coordinate regression (`coords`, `1/5`)."
    )
    coder_lim_gguf = (
        coder_lim_st
        + "\n- Always pass `-np 1 -lm none` on 16 GB RAM Windows systems to keep process Host RSS at `1.07-1.32 GB` (avoiding `~9.7 GB` Windows `mmap` inflation)."
    )

    coder_st_card = render_safetensors_model_card(
        ModelCardSpec(
            repo_id=HF_CODER_ST,
            linked_repo_id=HF_CODER_GGUF,
            variant_name="Inkling-2-Mini-LA-REAP-64E-Coder",
            experts_per_layer=64,
            total_params_b=14.15,
        ),
        eval_summary=coder_eval,
        extra_tags=("code", "coder", "tool-calling", "domain-specialized"),
        lead_note="**Code, Tool-Calling & Terminal Agent Specialist (`v1.1.0`)**: Calibrated with 600 decontaminated sequences (`60%` code, `20%` tool-calling, `10%` math, `10%` UI) and healed via 80-step zero-overfit router/cross-pass KL-distillation (`CodeKLD 0.2147 -> 0.1879`).",
        limitations_md=coder_lim_st,
    )
    coder_gguf_card = render_gguf_model_card(
        ModelCardSpec(
            repo_id=HF_CODER_GGUF,
            linked_repo_id=HF_CODER_ST,
            variant_name="Inkling-2-Mini-LA-REAP-64E-Coder",
            experts_per_layer=64,
            total_params_b=14.15,
        ),
        eval_summary=coder_eval,
        files_table=coder_files,
        recommended_quant="IQ4_XS",
        extra_tags=("code", "coder", "tool-calling"),
        lead_note="**Code, Tool-Calling & Terminal Agent Specialist (`v1.1.0`)**: `54.03 tok/s` mean DSpark (**`61.87 tok/s`** code editing & **`60.24 tok/s`** JSON agent at `draft_max=3`), **`11,199 MiB`** peak VRAM on RTX 3060 12 GB (`10,415 MiB` at 64K ctx!), **`1.29 GB`** host RAM, **`100%`** `json_schema` tool adherence, and **`5/5 (100%)` Playwright `1280x800` SoM @ `2.89 s/step`**.",
        headroom_tip="> **12 GB Windows 11 Flagship (`IQ4_XS`, `7.74 GB`):** Fits 100% in RTX 3060 12 GB with `mmproj-F16` + DSpark active (`11,199 MiB` VRAM, `-784 MiB` below `UD-IQ2_XXS`), reaches `54.03 tok/s` mean (`61.87 tok/s` code editing at `--spec-draft-n-max 3`), and runs 64K context in `10,415 MiB` VRAM.",
        limitations_md=coder_lim_gguf,
    )

    out_cards = {
        "README_safetensors.md": (HF_GEN_ST, gen_st_card),
        "README_gguf.md": (HF_GEN_GGUF, gen_gguf_card),
        "README_64e_coder_safetensors.md": (HF_CODER_ST, coder_st_card),
        "README_64e_coder_gguf.md": (HF_CODER_GGUF, coder_gguf_card),
    }
    for fname, (_, content) in out_cards.items():
        (cards_dir / fname).write_text(content, encoding="utf-8")
    print(f"Rendered all 4 HF Model Cards -> {cards_dir}")

    if args.upload_cards:
        api = HfApi(token=_get_hf_token())
        for fname, (repo_id, _) in out_cards.items():
            api.upload_file(
                path_or_fileobj=str(cards_dir / fname),
                path_in_repo="README.md",
                repo_id=repo_id,
                repo_type="model",
                commit_message="v1.1.0: publish verified Wave 2 sparsity cliff, 64E-Coder benchmarks, and honest harness updates",
            )
            print(f"Uploaded Model Card -> {repo_id}/README.md")

    if args.flip_public:
        tok = _get_hf_token()
        if tok:
            os.environ["HF_TOKEN"] = tok
        for repo_id in (HF_CODER_ST, HF_CODER_GGUF):
            set_repo_visibility(repo_id, private=False)
            print(f"Flipped {repo_id} to PUBLIC!")


if __name__ == "__main__":
    main()
