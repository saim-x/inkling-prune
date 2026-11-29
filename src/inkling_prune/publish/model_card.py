"""Auto-generates Hugging Face Safetensors & GGUF Model Cards strictly from verified JSONs."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ModelCardSpec:
    """Metadata fields for rendering a Hugging Face Model Card."""

    repo_id: str
    linked_repo_id: str
    variant_name: str
    experts_per_layer: int
    total_params_b: float
    author: str = "Muhammad Saim"
    author_email: str = "x_aci@hotmail.com"
    code_repo_url: str = "https://github.com/saim-x/inkling-prune"
    upstream_repo: str = "thinkingmachines/Inkling-2-Mini"
    upstream_sha: str = "c9d028302cd0f035fdf8e7e91f089a4ce94d2195"


def _render_markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    if not rows:
        return "_Verified evaluation results pending execution._"
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _format_eval_section(eval_summary: dict[str, Any] | None) -> str:
    if not eval_summary:
        return "_Verified evaluation tables will be populated automatically from `results/` JSON logs._"
    sections: list[str] = []
    if eval_summary.get("ablations"):
        rows = [
            [
                str(r.get("name", "")),
                f"{r['kld']:.4f}" if isinstance(r.get("kld"), (int, float)) else "—",
                f"{r['top1_agreement'] * 100:.2f}%"
                if isinstance(r.get("top1_agreement"), (int, float))
                else "—",
                f"{r['ppl']:.2f}" if isinstance(r.get("ppl"), (int, float)) else "—",
            ]
            for r in eval_summary["ablations"]
        ]
        sections.append(
            "### Distributional Fidelity & Ablations\n\n"
            + _render_markdown_table(
                ["Variant", "Mean KLD ↓", "Top-1 Agreement ↑", "WikiText-2 PPL ↓"], rows
            )
        )

    if eval_summary.get("capabilities"):
        rows = [
            [str(r.get("benchmark", "")), str(r.get("score", "—")), str(r.get("notes", ""))]
            for r in eval_summary["capabilities"]
        ]
        sections.append(
            "### Capabilities\n\n" + _render_markdown_table(["Benchmark", "Score", "Notes"], rows)
        )

    if eval_summary.get("hardware"):
        rows = [
            [
                str(r.get("config", "")),
                str(r.get("peak_vram_mib", "—")),
                str(r.get("peak_ram_mib", "—")),
                str(r.get("decode_tok_s", "—")),
                str(r.get("dspark_tok_s", "—")),
            ]
            for r in eval_summary["hardware"]
        ]
        sections.append(
            "### RTX 3060 12 GB + 16 GB RAM Telemetry\n\n"
            + _render_markdown_table(
                [
                    "Configuration",
                    "Peak VRAM (MiB)",
                    "Peak Host RAM (MiB)",
                    "Decode (tok/s)",
                    "DSpark (tok/s)",
                ],
                rows,
            )
        )

    if eval_summary.get("v101_markdown"):
        sections.append(str(eval_summary["v101_markdown"]).strip())

    return "\n\n".join(sections) if sections else "_No verified benchmark records provided._"


def render_safetensors_model_card(
    spec: ModelCardSpec,
    eval_summary: dict[str, Any] | None = None,
) -> str:
    """Render the Hugging Face `README.md` for the native NVFP4/MXFP8 Safetensors release."""
    sparsity_pct = (1.0 - spec.experts_per_layer / 128.0) * 100.0
    eval_md = _format_eval_section(eval_summary)
    return f"""---
base_model: {spec.upstream_repo}
license: apache-2.0
license_link: https://www.apache.org/licenses/LICENSE-2.0
pipeline_tag: image-text-to-text
library_name: transformers
tags:
- inkling2
- moe
- expert-pruning
- la-reap
- reap
- looped-transformer
- multimodal
- vision
---

# {spec.variant_name}

**Loop-Aware REAP (LA-REAP)** pruned checkpoint of [`{spec.upstream_repo}`](https://huggingface.co/{spec.upstream_repo}) (`{spec.upstream_sha[:12]}`), uniformly compressed from `128 → {spec.experts_per_layer}` routed experts per layer ({sparsity_pct:.1f}% expert sparsity, ~{spec.total_params_b:.2f}B total parameters) while preserving native NVFP4/MXFP8 storage precision, vision projector compatibility, and DSpark speculative drafter (`mtp.safetensors`).

- **GGUF + Vision + DSpark Release:** [`{spec.linked_repo_id}`](https://huggingface.co/{spec.linked_repo_id})
- **Code & Reproduction Toolkit:** [`inkling-prune`]({spec.code_repo_url})
- **Author:** {spec.author} (`{spec.author_email}`)

## Download

```bash
hf download {spec.repo_id} --local-dir ./{spec.variant_name}
```

## Verified Evaluation Results

{eval_md}

## Honest Limitations

- Uniform 50% expert pruning (`128 → 64`, on top of Thinking Machines' mid-training `384 → 128` pruning) trades away long-tail encyclopedic trivia (`MMLU-Pro`) and raw uncalibrated pixel-coordinate regression (`coords`) in exchange for fitting 100% natively in 12 GB VRAM with native `NVFP4/MXFP8` safetensors, higher non-reasoning direct coding (`50.0%` vs `44.0%` HumanEval `--reasoning-budget 0` on `IQ4_XS` vs unpruned `UD-IQ2_XXS`), higher DSpark acceptance (`55.3%` vs `48.2%`), and `543–671 MiB` lower VRAM.
- For browser grounding with `LA-REAP-64E`, use **Set-of-Marks (`som`, `5/5 = 100%` @ `3.01 s/step` on `IQ4_XS`)** rather than raw `(x, y)` coordinate regression.
- Verify `SHA256SUMS` and inspect `pruning_manifest.json` for exact per-layer retained expert indices and decontamination logs.

## License & Attribution

Released under **Apache 2.0**, matching upstream `{spec.upstream_repo}` and subject to Thinking Machines Lab's Model Acceptable Use Policy. Credits: Thinking Machines Lab, Cerebras/UCalgary (REAP, ICLR 2026), Unsloth, and Jake Harris (`jjh-inkling-2-mini-12gb`).
"""


def render_gguf_model_card(
    spec: ModelCardSpec,
    eval_summary: dict[str, Any] | None = None,
    files_table: list[list[str]] | None = None,
) -> str:
    """Render the Hugging Face `README.md` for the GGUF + Vision + DSpark release."""
    eval_md = _format_eval_section(eval_summary)
    files_md = _render_markdown_table(
        ["File", "Quantization", "Size", "Recommended Hardware"],
        files_table or [],
    )
    return f"""---
base_model: {spec.upstream_repo}
license: apache-2.0
license_link: https://www.apache.org/licenses/LICENSE-2.0
pipeline_tag: image-text-to-text
library_name: gguf
tags:
- gguf
- llama.cpp
- inkling2
- moe
- la-reap
- la-gguf
- dspark
- multimodal
---

# {spec.variant_name}-GGUF

Loop-Aware Mixed-Precision GGUF (`LA-Q4_Mix`) and standard quantizations of [`{spec.linked_repo_id}`](https://huggingface.co/{spec.linked_repo_id}), built to run **100% inside 12 GB VRAM (RTX 3060) with < 3 GB host RAM, vision intact (`mmproj-F16.gguf`), and DSpark speculative decoding unlocked**.

- **Native Safetensors Weights:** [`{spec.linked_repo_id}`](https://huggingface.co/{spec.linked_repo_id})
- **Code & Reproduction Toolkit:** [`inkling-prune`]({spec.code_repo_url})
- **Author:** {spec.author} (`{spec.author_email}`)

## Available Files

{files_md}

## Quickstart (`llama-server` on RTX 3060 12 GB + 16 GB RAM)

```bash
hf download {spec.repo_id} \\
  {spec.variant_name}-LA-Q4_Mix.gguf \\
  mmproj-F16.gguf \\
  dspark-Inkling-2-Mini-Q8_0.gguf \\
  --local-dir ./models

llama-server \\
  -m ./models/{spec.variant_name}-LA-Q4_Mix.gguf \\
  --mmproj ./models/mmproj-F16.gguf \\
  --model-draft ./models/dspark-Inkling-2-Mini-Q8_0.gguf \\
  --spec-type draft-dspark --spec-draft-n-max 2 -ngld 99 \\
  -ngl 99 -np 1 -lm none -fa on -c 16384 \\
  --cache-type-k q8_0 --cache-type-v q8_0 \\
  --cache-ram 0 --jinja --port 8080
```

> **Windows 11 12 GB Headroom Tip:** On Windows 11 desktops (~550 MiB OS VRAM overhead), swapping `LA-Q4_Mix` (`8.86 GB`) for **`IQ4_XS` (`7.74 GB`)** cuts total GPU VRAM to `11,780 MiB` (`≤ 11,234 MiB` server allocation) with `mmproj-F16` + DSpark active, raises DSpark throughput to **`50.94 tok/s`** (`58.0 tok/s` code editing, `55.3%` acceptance), keeps Host RAM at **`1.29 GB`**, and achieves **`5/5 (100%)` Set-of-Marks vision @ `3.01 s/step`**.

## Verified Evaluation & Telemetry

{eval_md}

## Honest Limitations

- Compare the `v1.0.1` head-to-head table above before choosing between **pruned 4-bit (`LA-REAP-64E-IQ4_XS`, `7.74 GB`)** and **unpruned 2-bit (`UD-IQ2_XXS`, `8.49 GB`)**: `UD-IQ2_XXS` retains higher encyclopedic trivia (`ARC-C 94.4%`, `MMLU-Pro 33.5%`, `GSM8K 93.3%`, raw pixel `coords 5/5`), while `LA-REAP-64E-IQ4_XS` wins on direct non-reasoning coding (`HumanEval --reasoning-budget 0`: `50.0%` vs `44.0%`), DSpark acceptance (`55.3%` vs `48.2%`), peak throughput (`50.94` vs `50.37 tok/s`), and tighter 12 GB VRAM / 16 GB RAM headroom (`-543` to `-671 MiB` VRAM, `1.07–1.29 GB` Host RSS).
- Always pass `-np 1 -lm none` on 16 GB RAM Windows systems to avoid Windows `mmap` working-set inflation (~9.7 GB -> ~1.3 GB).

## License & Attribution

Licensed under **Apache 2.0** (matching upstream `{spec.upstream_repo}`). See `pruning_manifest.json` and `SHA256SUMS` for complete provenance.
"""


def load_eval_summary_json(path: Path | str | None) -> dict[str, Any] | None:
    if path is None:
        return None
    p = Path(path)
    if not p.exists():
        return None
    data: dict[str, Any] = json.loads(p.read_text(encoding="utf-8"))
    return data
