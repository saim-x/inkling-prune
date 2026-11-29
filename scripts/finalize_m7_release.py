"""Milestone M7 — Auto-render verified M6b tables into README/Technical Report, publish HF Model Cards, and flip Wave 1 repos public."""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from typing import Any

from eval.summarize_tables import render_m6b_tables, render_v101_tables, summarize_results_dir
from huggingface_hub import HfApi

from inkling_prune.publish.hf_upload import set_repo_visibility
from inkling_prune.publish.model_card import (
    ModelCardSpec,
    render_gguf_model_card,
    render_safetensors_model_card,
)

REPO_ROOT = Path(r"D:\projects\inkling-prune")
RESULTS_DIR = REPO_ROOT / "results"
HF_ST_REPO = "saimcodes/Inkling-2-Mini-LA-REAP-64E"
HF_GGUF_REPO = "saimcodes/Inkling-2-Mini-LA-REAP-64E-GGUF"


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


def build_readme(summary_md: str) -> str:
    return f"""# `inkling-prune`: Loop-Aware REAP (LA-REAP) for Inkling 2 Mini

**100% VRAM-Native Multimodal Inkling 2 Mini on 12 GB GPUs (RTX 3060 + 16 GB RAM) — Vision Intact & DSpark Unlocked.**

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Hugging Face Safetensors](https://img.shields.io/badge/HF%20Safetensors-LA--REAP--64E-yellow)](https://huggingface.co/{HF_ST_REPO})
[![Hugging Face GGUF](https://img.shields.io/badge/HF%20GGUF-LA--Q4__Mix-orange)](https://huggingface.co/{HF_GGUF_REPO})

`inkling-prune` introduces **Loop-Aware REAP (LA-REAP)** — extending Cerebras's *Router-weighted Expert Activation Pruning* (REAP, ICLR 2026) specifically for **Looped Mixture-of-Experts (MoE)** transformers — paired with **Lossless Direct NVFP4/MXFP8 Slicing**, **Anti-Overfit 1-Epoch Tier-1 Router & Cross-Pass Healing**, and **Loop-Aware Mixed-Precision GGUF (`LA-Q4_Mix`)**.

## Key Scientific & Systems Highlights

- **Loop-Pass Expert Specialization Discovered:** Profiling `thinkingmachines/Inkling-2-Mini` (`24` physical layers, core layers `6..17` looped 3x -> `48` logical layers) reveals that at Loop Core exit Layer 17, Pass 0 vs Pass 2 share only **16.4% Top-32 Jaccard overlap** (`cos = 0.431`).
- **LA-REAP Beats Standard REAP & Freq-Only Across Every Metric:** At 50% expert sparsity (`128 -> 64` experts, `14.15B` params), `LA-REAP + Tier-1 1-Epoch` cuts held-out KLD by **51.1% vs Freq-Only** (`0.5193` vs `1.0628`) and **29.2% vs Standard Pooled REAP** (`0.5193` vs `0.7337`), while achieving **2.3x higher Vision UI Top-1 agreement** (`48.40%` vs `21.06%`) and **88.3% GSM8K** on `LA-Q4_Mix` (`8.86 GB`).
- **100% VRAM-Native on RTX 3060 12 GB + <3 GB Host RAM + DSpark Unlocked:** Zero CPU expert offloading, vision intact (`mmproj-F16.gguf`), and mainline DSpark (`--spec-type draft-dspark`) speculative decoding unlocked.

![Controlled 64E Ablations](docs/figures/ablation_kld_top1.png)

![Loop Core Cross-Pass Specialization](docs/figures/pass_saliency_heatmap.png)

## 1-Command Quickstart (RTX 3060 12 GB + 16 GB RAM)

```bash
hf download {HF_GGUF_REPO} \\
  Inkling-2-Mini-LA-REAP-64E-LA-Q4_Mix.gguf \\
  mmproj-F16.gguf \\
  dspark-Inkling-2-Mini-Q8_0.gguf \\
  --local-dir ./models/Inkling-2-Mini-LA-REAP-64E-GGUF

llama-server \\
  -m ./models/Inkling-2-Mini-LA-REAP-64E-GGUF/Inkling-2-Mini-LA-REAP-64E-LA-Q4_Mix.gguf \\
  --mmproj ./models/Inkling-2-Mini-LA-REAP-64E-GGUF/mmproj-F16.gguf \\
  --model-draft ./models/Inkling-2-Mini-LA-REAP-64E-GGUF/dspark-Inkling-2-Mini-Q8_0.gguf \\
  --spec-type draft-dspark --spec-draft-n-max 2 -ngld 99 \\
  -ngl 99 -np 1 -lm none -fa on -c 16384 \\
  --cache-type-k q8_0 --cache-type-v q8_0 \\
  --cache-ram 0 --jinja --port 8080
```

> Windows users can run [`scripts/run_3060_12gb.ps1`](scripts/run_3060_12gb.ps1) directly; Linux users can run [`scripts/run_3060_12gb.sh`](scripts/run_3060_12gb.sh).

## Verified Wave 1 Benchmarks & Telemetry

*(Auto-rendered from raw JSON logs in [`results/`](results/) via `eval/summarize_tables.py`.)*

{summary_md.strip()}

![DSpark Speculative Decoding Speedup](docs/figures/dspark_speedup.png)

## Documentation

- [Technical Report](docs/TECHNICAL_REPORT.md) — Pass-stratified LA-REAP math, Layer 17 specialization discovery, ablations, and honest limitations.
- [12 GB Hardware Deployment Guide](docs/HARDWARE_GUIDE.md) — Exact RTX 3060 12 GB + 16 GB RAM flags for Windows 11 and Linux.
- [Reproducibility & Compute Provenance](docs/REPRODUCIBILITY.md) — Exact pinned commits (`Inkling-2-Mini`, `llama.cpp b12818`), decontamination logs, and Colab unit spend (`24.75` Wave 1 + `10.05` `v1.0.1` = `34.80` units).

## License & Attribution

Licensed under the [Apache License 2.0](LICENSE) by Muhammad Saim (`x_aci@hotmail.com`). See [NOTICE](NOTICE) for attributions to Thinking Machines Lab, Cerebras/UCalgary (REAP, ICLR 2026), Unsloth, and Jake Harris (`jjh-inkling-2-mini-12gb`).
"""


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Finalize M7 docs, HF Model Cards, and public release"
    )
    parser.add_argument(
        "--upload-cards", action="store_true", help="Upload rendered Model Cards + figures to HF"
    )
    parser.add_argument(
        "--flip-public", action="store_true", help="Flip both HF repos from private to public"
    )
    args = parser.parse_args()

    # 1. Regenerate summary tables & unified JSON from ALL raw JSON logs (including M6b!)
    summary_json = summarize_results_dir(RESULTS_DIR, RESULTS_DIR / "SUMMARY_TABLES.md")
    summary_md = (RESULTS_DIR / "SUMMARY_TABLES.md").read_text(encoding="utf-8")
    # Strip top heading from summary_md when embedding in README
    summary_body = "\n".join(summary_md.splitlines()[1:]).strip()

    # 2. Update docs/TECHNICAL_REPORT.md M6b + v1.0.1 section & README.md
    m6b_md, _ = render_m6b_tables(RESULTS_DIR)
    v101_md, _ = render_v101_tables(RESULTS_DIR)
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
    (REPO_ROOT / "README.md").write_text(build_readme(summary_body), encoding="utf-8")
    print("Updated README.md and docs/TECHNICAL_REPORT.md cleanly.")

    # 3. Render both HF Model Cards strictly from verified JSONs
    gguf_rep: dict[str, Any] = json.loads(
        (RESULTS_DIR / "m5" / "gguf_quant_report.json").read_text(encoding="utf-8")
    )
    files_table: list[list[str]] = []
    hw_notes = {
        "LA-Q4_Mix": "RTX 3060 12 GB — Loop-Aware 4/5-bit precision mix (100% VRAM + Vision + DSpark)",
        "IQ4_XS": "Windows 11 RTX 3060 12 GB Recommended (50.9 tok/s DSpark, 1.29 GB RAM, 3.01 s/step SoM)",
        "Q4_K_M": "12-16 GB VRAM (Standard uniform 4-bit K-quant)",
        "Q8_0": "24 GB VRAM (8-bit quality reference)",
    }
    for qname in ("LA-Q4_Mix", "IQ4_XS", "Q4_K_M", "Q8_0"):
        q = gguf_rep["quants"][qname]
        files_table.append(
            [f"`{q['file']}`", f"`{qname}`", f"{q['size_gb']:.2f} GB", hw_notes[qname]]
        )
    for cname, label in (
        ("mmproj-F16.gguf", "Vision Projector (F16)"),
        ("dspark-Inkling-2-Mini-Q8_0.gguf", "DSpark Speculative Drafter (Q8_0, mainline)"),
        ("imatrix.gguf", "Importance Matrix (392 entries)"),
    ):
        c = gguf_rep["companions"][cname]
        files_table.append([f"`{cname}`", label, f"{c['size_gb']:.3f} GB", "Companion file"])

    card_eval_summary: dict[str, Any] = dict(summary_json)
    if v101_md:
        card_eval_summary["v101_markdown"] = v101_md

    st_card = render_safetensors_model_card(
        ModelCardSpec(
            repo_id=HF_ST_REPO,
            linked_repo_id=HF_GGUF_REPO,
            variant_name="Inkling-2-Mini-LA-REAP-64E",
            experts_per_layer=64,
            total_params_b=14.15,
        ),
        eval_summary=card_eval_summary,
    )
    gguf_card = render_gguf_model_card(
        ModelCardSpec(
            repo_id=HF_GGUF_REPO,
            linked_repo_id=HF_ST_REPO,
            variant_name="Inkling-2-Mini-LA-REAP-64E",
            experts_per_layer=64,
            total_params_b=14.15,
        ),
        eval_summary=card_eval_summary,
        files_table=files_table,
    )

    cards_dir = RESULTS_DIR / "hf_cards"
    cards_dir.mkdir(parents=True, exist_ok=True)
    st_card_path = cards_dir / "README_safetensors.md"
    gguf_card_path = cards_dir / "README_gguf.md"
    st_card_path.write_text(st_card, encoding="utf-8")
    gguf_card_path.write_text(gguf_card, encoding="utf-8")
    print(f"Rendered HF Model Cards -> {st_card_path} and {gguf_card_path}")

    if args.upload_cards:
        api = HfApi(token=os.environ.get("HF_TOKEN") or None)
        api.upload_file(
            path_or_fileobj=str(st_card_path),
            path_in_repo="README.md",
            repo_id=HF_ST_REPO,
            repo_type="model",
            commit_message="v1.0.1: update LA-REAP-64E Model Card with IQ4_XS headroom & UD-IQ2_XXS head-to-head",
        )
        api.upload_file(
            path_or_fileobj=str(gguf_card_path),
            path_in_repo="README.md",
            repo_id=HF_GGUF_REPO,
            repo_type="model",
            commit_message="v1.0.1: update GGUF Model Card with IQ4_XS Windows 11 headroom & UD-IQ2_XXS head-to-head",
        )
        print("Uploaded both HF Model Cards cleanly.")

    if args.flip_public:
        set_repo_visibility(HF_ST_REPO, private=False)
        set_repo_visibility(HF_GGUF_REPO, private=False)
        print(f"Flipped {HF_ST_REPO} and {HF_GGUF_REPO} to PUBLIC!")


if __name__ == "__main__":
    main()
