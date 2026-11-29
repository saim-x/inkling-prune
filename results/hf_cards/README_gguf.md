---
base_model: thinkingmachines/Inkling-2-Mini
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

# Inkling-2-Mini-LA-REAP-64E-GGUF

Loop-Aware Mixed-Precision GGUF (`LA-Q4_Mix`) and standard quantizations of [`saimcodes/Inkling-2-Mini-LA-REAP-64E`](https://huggingface.co/saimcodes/Inkling-2-Mini-LA-REAP-64E), built to run **100% inside 12 GB VRAM (RTX 3060) with < 3 GB host RAM, vision intact (`mmproj-F16.gguf`), and DSpark speculative decoding unlocked**.

- **Native Safetensors Weights:** [`saimcodes/Inkling-2-Mini-LA-REAP-64E`](https://huggingface.co/saimcodes/Inkling-2-Mini-LA-REAP-64E)
- **Code & Reproduction Toolkit:** [`inkling-prune`](https://github.com/saim-x/inkling-prune)
- **Author:** Muhammad Saim (`x_aci@hotmail.com`)

## Available Files

| File | Quantization | Size | Recommended Hardware |
| --- | --- | --- | --- |
| `Inkling-2-Mini-LA-REAP-64E-LA-Q4_Mix.gguf` | `LA-Q4_Mix` | 8.86 GB | RTX 3060 12 GB + 16 GB RAM (Recommended 100% VRAM + Vision + DSpark) |
| `Inkling-2-Mini-LA-REAP-64E-IQ4_XS.gguf` | `IQ4_XS` | 7.74 GB | 10–12 GB VRAM (Compact, extra 32K–64K KV headroom) |
| `Inkling-2-Mini-LA-REAP-64E-Q4_K_M.gguf` | `Q4_K_M` | 9.31 GB | 12–16 GB VRAM (Standard uniform 4-bit K-quant) |
| `Inkling-2-Mini-LA-REAP-64E-Q8_0.gguf` | `Q8_0` | 14.81 GB | 24 GB VRAM (8-bit quality reference) |
| `mmproj-F16.gguf` | Vision Projector (F16) | 0.639 GB | Companion file |
| `dspark-Inkling-2-Mini-Q8_0.gguf` | DSpark Speculative Drafter (Q8_0, mainline) | 0.504 GB | Companion file |
| `imatrix.gguf` | Importance Matrix (392 entries) | 0.048 GB | Companion file |

## Quickstart (`llama-server` on RTX 3060 12 GB + 16 GB RAM)

```bash
hf download saimcodes/Inkling-2-Mini-LA-REAP-64E-GGUF \
  Inkling-2-Mini-LA-REAP-64E-LA-Q4_Mix.gguf \
  mmproj-F16.gguf \
  dspark-Inkling-2-Mini-Q8_0.gguf \
  --local-dir ./models

llama-server \
  -m ./models/Inkling-2-Mini-LA-REAP-64E-LA-Q4_Mix.gguf \
  --mmproj ./models/mmproj-F16.gguf \
  --model-draft ./models/dspark-Inkling-2-Mini-Q8_0.gguf \
  --spec-type draft-dspark --spec-draft-n-max 2 -ngld 99 \
  -ngl 99 -np 1 -lm none -fa on -c 16384 \
  --cache-type-k q8_0 --cache-type-v q8_0 \
  --cache-ram 0 --jinja --port 8080
```

## Verified Evaluation & Telemetry

### Distributional Fidelity & Ablations

| Variant | Mean KLD ↓ | Top-1 Agreement ↑ | WikiText-2 PPL ↓ |
| --- | --- | --- | --- |
| freq_only_64e | 1.0628 | 70.27% | 13.15 |
| pooled_reap_mean_64e | 0.7337 | 66.62% | 14.82 |
| pooled_reap_mass_64e | 0.5793 | 72.47% | 12.94 |
| la_reap_mean_64e | 0.7108 | 67.75% | 14.69 |
| la_reap_mass_64e | 0.5484 | 72.79% | 12.93 |
| la_reap_hybrid_64e | 0.5260 | 73.41% | 12.93 |
| la_reap_max_only_64e | 0.5768 | 72.36% | 13.07 |
| la_reap_hybrid_64e_tier0_disk | 0.5255 | 73.36% | 12.94 |
| LA-REAP-64E-tier1_1epoch_step40_disk | 0.5193 | 73.46% | 12.88 |

### Capabilities

| Benchmark | Score | Notes |
| --- | --- | --- |
| ARC-Challenge (250) | 84.8% | vs 95.2% unpruned 128E |
| HellaSwag (200) | 56.5% | vs 64.0% unpruned 128E |
| MMLU-Pro (200) | 19.0% | vs 36.5% unpruned 128E |
| GSM8K (60) | 88.3% | LA-Q4_Mix GGUF (reasoning_effort=low) |
| HumanEval (50) | 44.0% | LA-Q4_Mix GGUF (executed Python unit tests) |
| Playwright UI Grounding (Set-of-Marks) | 5/5 (100%) | RTX 3060 12 GB + mmproj-F16 + DSpark (2.32 s/step) |
| Playwright UI Grounding (Raw Coords) | 0/5 (0%) | Uncalibrated pixel regression (8.23 s/step; SoM recommended) |

### RTX 3060 12 GB + 16 GB RAM Telemetry

| Configuration | Peak VRAM (MiB) | Peak Host RAM (MiB) | Decode (tok/s) | DSpark (tok/s) |
| --- | --- | --- | --- | --- |
| LA-Q4_Mix (4K) | 9819 | 1164 | 46.4 | — |
| LA-Q4_Mix (16K) | 10175 | 1587 | 42.2 | 46.6 (draft_max_2) |
| LA-Q4_Mix (32K) | 10487 | 1944 | 39.1 | — |
| LA-Q4_Mix (64K) | 11551 | 2653 | 33.3 | — |
| LA-Q4_Mix (pp2048_4K) | 10250 | 1164 | 45.0 | — |
| llama-server + mmproj + no_draft (16K, -np 1 -lm none) | 10673 | 1274 | 42.1 | — |
| llama-server + mmproj + draft_max_2 (16K, -np 1 -lm none) | 12047 | 1503 | — | 46.6 (51.6% accept) |
| llama-server + mmproj + draft_max_3 (16K, -np 1 -lm none) | 12006 | 1507 | — | 45.4 (45.4% accept) |

## License & Attribution

Licensed under **Apache 2.0** (matching upstream `thinkingmachines/Inkling-2-Mini`). See `pruning_manifest.json` and `SHA256SUMS` for complete provenance.
