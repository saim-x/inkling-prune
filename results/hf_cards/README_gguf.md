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

> **Looking for code/tool specialization & fastest RTX 3060 DSpark (`54.0 tok/s` mean / `61.9 tok/s` edit)?** See [`saimcodes/Inkling-2-Mini-LA-REAP-64E-Coder-GGUF`](https://huggingface.co/saimcodes/Inkling-2-Mini-LA-REAP-64E-Coder-GGUF).

- **Native Safetensors Weights:** [`saimcodes/Inkling-2-Mini-LA-REAP-64E`](https://huggingface.co/saimcodes/Inkling-2-Mini-LA-REAP-64E)
- **Code & Reproduction Toolkit:** [`inkling-prune`](https://github.com/saim-x/inkling-prune)
- **Author:** Muhammad Saim (`x_aci@hotmail.com`)

## Available Files

| File | Quantization | Size | Recommended Hardware |
| --- | --- | --- | --- |
| `Inkling-2-Mini-LA-REAP-64E-IQ4_XS.gguf` | `IQ4_XS` | 7.74 GB | Windows 11 RTX 3060 12 GB Recommended (50.9 tok/s DSpark, 1.29 GB RAM, 3.01 s/step SoM) |
| `Inkling-2-Mini-LA-REAP-64E-LA-Q4_Mix.gguf` | `LA-Q4_Mix` | 8.86 GB | RTX 3060 12 GB — Loop-Aware 4/5-bit precision mix (100% VRAM + Vision + DSpark) |
| `Inkling-2-Mini-LA-REAP-64E-Q4_K_M.gguf` | `Q4_K_M` | 9.31 GB | 12-16 GB VRAM (Standard uniform 4-bit K-quant) |
| `Inkling-2-Mini-LA-REAP-64E-Q8_0.gguf` | `Q8_0` | 14.81 GB | 24 GB VRAM (8-bit quality reference) |
| `mmproj-F16.gguf` | Vision Projector (F16) | 0.639 GB | Companion file |
| `dspark-Inkling-2-Mini-Q8_0.gguf` | DSpark Speculative Drafter (Q8_0, mainline) | 0.504 GB | Companion file |
| `imatrix.gguf` | Importance Matrix (392 entries) | 0.048 GB | Companion file |

## Quickstart (`llama-server` on RTX 3060 12 GB + 16 GB RAM)

```bash
hf download saimcodes/Inkling-2-Mini-LA-REAP-64E-GGUF \
  Inkling-2-Mini-LA-REAP-64E-IQ4_XS.gguf \
  mmproj-F16.gguf \
  dspark-Inkling-2-Mini-Q8_0.gguf \
  --local-dir ./models

llama-server \
  -m ./models/Inkling-2-Mini-LA-REAP-64E-IQ4_XS.gguf \
  --mmproj ./models/mmproj-F16.gguf \
  --model-draft ./models/dspark-Inkling-2-Mini-Q8_0.gguf \
  --spec-type draft-dspark --spec-draft-n-max 2 -ngld 99 \
  -ngl 99 -np 1 -lm none -fa on -c 16384 \
  --cache-type-k q8_0 --cache-type-v q8_0 \
  --cache-ram 0 --jinja --port 8080
```

> **Windows 11 12 GB Headroom Tip:** On Windows 11 desktops (~550 MiB OS VRAM overhead), swapping `LA-Q4_Mix` (`8.86 GB`) for **`IQ4_XS` (`7.74 GB`)** cuts total GPU VRAM to `11,780 MiB` (`<= 11,234 MiB` server allocation) with `mmproj-F16` + DSpark active, raises DSpark throughput to **`50.94 tok/s`** (`58.0 tok/s` code editing, `55.3%` acceptance), keeps Host RAM at **`1.29 GB`**, and achieves **`5/5 (100%)` Set-of-Marks vision @ `3.01 s/step`**.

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
| Playwright UI Grounding (Set-of-Marks) | 5/5 (100%) | RTX 3060 12 GB + mmproj-F16 + DSpark (15.48 s/step) |
| Playwright UI Grounding (Raw Coords) | 0/5 (0%) | Uncalibrated pixel regression (20.02 s/step; SoM recommended) |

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
| IQ4_XS (7.74 GB) + mmproj + no_draft (16K, -np 1 -lm none) | 10201 | 1092 | 48.7 | — |
| IQ4_XS (7.74 GB) + mmproj + draft_max_2 (16K, -np 1 -lm none) | 11780 | 1318 | — | 50.9 (55.3% accept) |

### Comfortable 12 GB VRAM Headroom (`LA-REAP-64E-IQ4_XS`, 7.74 GB on RTX 3060)

| Configuration (`LA-REAP-64E-IQ4_XS`, 7.74 GB) | Decode / Mean (tok/s) | DSpark Accept % | Peak GPU VRAM (MiB) | Peak Host RSS (MiB) |
|---|---:|---:|---:|---:|
| `llama-bench 4K` | 48.5 | — | 9529 | 981 |
| `llama-bench 16K` | 43.3 | — | 9931 | 1404 |
| `llama-bench 32K` | 41.1 | — | 10267 | 1730 |
| `llama-server + mmproj + no_draft (16K)` | **48.7** | — | 10201 | 1092 |
| `llama-server + mmproj + draft_max_2 (16K)` | **50.9** | 55.3% | 11780 | 1318 |
| `llama-server + mmproj + draft_max_3 (16K)` | **48.1** | 47.8% | 11679 | 1324 |

### Head-to-Head at ~7.7-8.9 GB: Pruned 4-Bit (`LA-REAP-64E`) vs Unpruned 2-Bit (`UD-IQ2_XXS`)

| Metric | Unpruned 128E `UD-Q4_K_XL` (17.63 GB) | Unpruned 128E `UD-IQ2_XXS` (8.49 GB) | Pruned 64E `LA-Q4_Mix` (8.86 GB) | Pruned 64E `IQ4_XS` (7.74 GB) |
|---|---:|---:|---:|---:|
| **RTX 3060 16K VRAM / RSS (`llama-bench`)** | OOM (CPU offload) | 10602 / 1639 MiB | 10175 / 1587 MiB | **9931 / 1404 MiB** |
| **RTX 3060 `llama-server + mmproj` (`no_draft`)** | OOM | 47.3 tok/s (10744 MiB) | 42.1 tok/s (10673 MiB) | **48.7 tok/s (10201 MiB)** |
| **RTX 3060 + DSpark (`draft_max=2`)** | Regresses | 50.4 tok/s (48.2%, 11983 MiB) | 46.6 tok/s (51.6%, 12047 MiB) | **50.9 tok/s (55.3%, 11780 MiB)** |
| **HumanEval (n=50, `--reasoning-budget 0`)** | — | 44.0% | 46.0% | **50.0%** |
| **GSM8K (n=60, `reasoning_effort=low`)** | 90.0% | **93.3%** | 85.0% | 86.7% |
| **ARC-Challenge (n=250, zero-shot)** | 95.2% (BF16) | **94.4%** | 86.0% | 85.2% |
| **HellaSwag (n=200, zero-shot)** | 64.0% (BF16) | **64.5%** | 54.0% | 48.5% |
| **MMLU-Pro (n=200, 10-way zero-shot)** | 36.5% (BF16) | **33.5%** | 18.5% | 18.0% |
| **Playwright `1280x800` Set-of-Marks (`som`)** | — | **5/5 (2.90s)** | 5/5 (15.48s) | **5/5 (3.01s)** |
| **Playwright `1280x800` Raw Pixels (`coords`)** | — | **5/5 (5.29s)** | 0/5 (20.02s) | 2/5 (14.27s) |

## Honest Limitations

- Compare the verified head-to-head tables above before choosing between **pruned 4-bit (`LA-REAP-64E` / `LA-REAP-64E-Coder`, `7.74-8.86 GB`)** and **unpruned 2-bit (`UD-IQ2_XXS`, `8.49 GB`)**: on this mid-training-pruned MoE (`384 -> 128`), `UD-IQ2_XXS` retains higher accuracy across encyclopedic trivia (`ARC-C 94.4%`, `MMLU-Pro 33.5%`, `GSM8K 93.3%`, raw pixel `coords 5/5`) and native `effort=0` coding (`88.4%` HumanEval-164), while `LA-REAP-64E` / `64E-Coder` wins on DSpark acceptance (`55.3-66.0%` vs `48.2%`), peak RTX 3060 12 GB throughput (`50.9-54.0 tok/s` mean, `61.9 tok/s` code editing), tighter 12 GB VRAM headroom (`-543` to `-784 MiB` lower VRAM, 64K ctx in `10.4 GB`), and native `NVFP4/MXFP8` safetensors serving.
- Always pass `-np 1 -lm none` on 16 GB RAM Windows systems to avoid Windows `mmap` working-set inflation (~9.7 GB -> ~1.3 GB).

## License & Attribution

Licensed under **Apache 2.0** (matching upstream `thinkingmachines/Inkling-2-Mini`). See `pruning_manifest.json` and `SHA256SUMS` for complete provenance.
