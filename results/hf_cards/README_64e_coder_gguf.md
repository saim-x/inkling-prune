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
- code
- coder
- tool-calling
---

# Inkling-2-Mini-LA-REAP-64E-Coder-GGUF

Loop-Aware Mixed-Precision GGUF (`LA-Q4_Mix`) and standard quantizations of [`saimcodes/Inkling-2-Mini-LA-REAP-64E-Coder`](https://huggingface.co/saimcodes/Inkling-2-Mini-LA-REAP-64E-Coder), built to run **100% inside 12 GB VRAM (RTX 3060) with < 3 GB host RAM, vision intact (`mmproj-F16.gguf`), and DSpark speculative decoding unlocked**.

**Code, Tool-Calling & Terminal Agent Specialist (`v1.1.0`)**: `54.03 tok/s` mean DSpark (**`61.87 tok/s`** code editing & **`60.24 tok/s`** JSON agent at `draft_max=3`), **`11,199 MiB`** peak VRAM on RTX 3060 12 GB (`10,415 MiB` at 64K ctx!), **`1.29 GB`** host RAM, **`100%`** `json_schema` tool adherence, and **`5/5 (100%)` Playwright `1280x800` SoM @ `2.89 s/step`**.

- **Native Safetensors Weights:** [`saimcodes/Inkling-2-Mini-LA-REAP-64E-Coder`](https://huggingface.co/saimcodes/Inkling-2-Mini-LA-REAP-64E-Coder)
- **Code & Reproduction Toolkit:** [`inkling-prune`](https://github.com/saim-x/inkling-prune)
- **Author:** Muhammad Saim (`x_aci@hotmail.com`)

## Available Files

| File | Quantization | Size | Recommended Hardware |
| --- | --- | --- | --- |
| `Inkling-2-Mini-LA-REAP-64E-Coder-IQ4_XS.gguf` | `IQ4_XS` | 7.74 GB | RTX 3060 12 GB Recommended (54.0 tok/s DSpark, 61.9 tok/s edit, 11.2 GB VRAM, 1.29 GB RSS) |
| `Inkling-2-Mini-LA-REAP-64E-Coder-LA-Q4_Mix.gguf` | `LA-Q4_Mix` | 8.86 GB | 12 GB Linux / 16 GB VRAM (Loop-Aware 4/5-bit core protection) |
| `Inkling-2-Mini-LA-REAP-64E-Coder-Q4_K_M.gguf` | `Q4_K_M` | 9.31 GB | 12-16 GB VRAM (Uniform 4-bit K-quant) |
| `Inkling-2-Mini-LA-REAP-64E-Coder-Q8_0.gguf` | `Q8_0` | 14.81 GB | 24 GB VRAM (8-bit quality reference) |
| `mmproj-F16.gguf` | Vision Projector (F16) | 0.639 GB | Companion file |
| `dspark-Inkling-2-Mini-Q8_0.gguf` | DSpark Speculative Drafter (Q8_0, mainline) | 0.504 GB | Companion file |
| `imatrix.gguf` | Code-Weighted Importance Matrix (392 entries) | 0.048 GB | Companion file |

## Quickstart (`llama-server` on RTX 3060 12 GB + 16 GB RAM)

```bash
hf download saimcodes/Inkling-2-Mini-LA-REAP-64E-Coder-GGUF \
  Inkling-2-Mini-LA-REAP-64E-Coder-IQ4_XS.gguf \
  mmproj-F16.gguf \
  dspark-Inkling-2-Mini-Q8_0.gguf \
  --local-dir ./models

llama-server \
  -m ./models/Inkling-2-Mini-LA-REAP-64E-Coder-IQ4_XS.gguf \
  --mmproj ./models/mmproj-F16.gguf \
  --model-draft ./models/dspark-Inkling-2-Mini-Q8_0.gguf \
  --spec-type draft-dspark --spec-draft-n-max 2 -ngld 99 \
  -ngl 99 -np 1 -lm none -fa on -c 16384 \
  --cache-type-k q8_0 --cache-type-v q8_0 \
  --cache-ram 0 --jinja --port 8080
```

> **12 GB Windows 11 Flagship (`IQ4_XS`, `7.74 GB`):** Fits 100% in RTX 3060 12 GB with `mmproj-F16` + DSpark active (`11,199 MiB` VRAM, `-784 MiB` below `UD-IQ2_XXS`), reaches `54.03 tok/s` mean (`61.87 tok/s` code editing at `--spec-draft-n-max 3`), and runs 64K context in `10,415 MiB` VRAM.

## Verified Evaluation & Telemetry

### Wave 2 (`v1.1.0`) — General Sparsity Cliff (`128E → 96E → 80E → 64E`, Unhealed Tier-0)

| Experts (Sparsity) | Mean KLD ↓ | Top-1 Agree ↑ | WikiText-2 PPL ↓ | Code KLD ↓ | ARC-Challenge (250) ↑ | MMLU-Pro 10-way (200) ↑ |
|---|---:|---:|---:|---:|---:|---:|
| `128E` (0.0%) | 0.0496 | 98.47% | 9.092 | 0.0034 | 95.2% | 36.5% |
| `96E` (25.0%) | 0.4397 | 83.12% | 10.945 | 0.0760 | 93.6% | 15.0% |
| `80E` (37.5%) | 0.6503 | 78.83% | 12.726 | 0.1682 | 92.0% | 11.5% |
| `64E` (50.0%) | 0.8451 | 74.04% | 15.724 | 0.3189 | 71.6% | 12.5% |
| *Ref: Unpruned `128E UD-IQ2_XXS` (8.49 GB)* | — | — | — | — | **94.4%** | **33.5%** |

### `LA-REAP-64E-Coder` Zero-Overfit Code-Weighted Healing Trajectory (600-Seq Decontaminated Calibration)

| Stage (`LA-REAP-64E-Coder`, Native NVFP4/MXFP8) | Code KLD ↓ | Code PPL ↓ | Code Top-1 ↑ | Mean KLD ↓ | WikiText-2 PPL ↓ |
|---|---:|---:|---:|---:|---:|
| Tier-0 Direct Slice (On-Disk) | 0.2147 | 1.5463 | 91.52% | 1.1081 | 25.001 |
| Tier-1 Router/Cross-Pass KL (Step 50, On-Disk) | 0.1961 | 1.5127 | 92.21% | 1.0917 | 24.656 |
| **Extended Router/Cross-Pass KL (Step 80, Released)** | 0.1879 | 1.5017 | 92.27% | 1.0843 | 24.468 |

### `LA-REAP-64E-Coder` GGUF Quantization Ladder

| File (`saimcodes/Inkling-2-Mini-LA-REAP-64E-Coder-GGUF`) | Quantization | Size (GB) | Greedy Sanity | Recommended Hardware |
|---|---|---:|:---:|---|
| `Inkling-2-Mini-LA-REAP-64E-Coder-IQ4_XS.gguf` | `IQ4_XS` | 7.74 GB | PASS | RTX 3060 12 GB Recommended (54.0 tok/s DSpark, 11.2 GB VRAM, 1.29 GB RSS, 64K ctx) |
| `Inkling-2-Mini-LA-REAP-64E-Coder-LA-Q4_Mix.gguf` | `LA-Q4_Mix` | 8.86 GB | PASS | 12 GB Linux / 16 GB VRAM (Loop-Aware 4/5-bit core protection) |
| `Inkling-2-Mini-LA-REAP-64E-Coder-Q4_K_M.gguf` | `Q4_K_M` | 9.31 GB | PASS | 12-16 GB VRAM (Uniform 4-bit K-quant) |
| `Inkling-2-Mini-LA-REAP-64E-Coder-Q8_0.gguf` | `Q8_0` | 14.81 GB | PASS | 24 GB VRAM (8-bit quality reference) |
| `mmproj-F16.gguf` | Companion | 0.639 GB | PASS | Vision projector (F16) |
| `dspark-Inkling-2-Mini-Q8_0.gguf` | Companion | 0.504 GB | PASS | DSpark speculative drafter (Q8_0, mainline) |
| `imatrix.gguf` | Companion | 0.048 GB | PASS | Code-weighted importance matrix (392 entries) |

### Apples-to-Apples Full Coding & Tool-Calling Suite (Fixed Native `Thinking effort level` Harness)

| Model (Native `/completion`, `llama-server b12818`) | Size | HumanEval-164 (`effort=0`) | MBPP-100 (`effort=0`) | Tool-100 Unconstrained | Tool-100 `json_schema` | HumanEval-164 (`effort=0.2`) | GSM8K-60 (`effort=0.2`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Unpruned 128E `UD-IQ2_XXS` | 8.49 GB | 88.4% | 82.0% | 100.0% | 100.0% | 60.4% | — |
| **`LA-REAP-64E-Coder` (`LA-Q4_Mix`)** | 8.86 GB | 57.3% | 38.0% | 71.0% | 100.0% | 58.5% | 33.3% |
| **`LA-REAP-64E-Coder` (`IQ4_XS`)** | 7.74 GB | 61.6% | 46.0% | 75.0% | 100.0% | 55.5% | 25.0% |
| Wave 1 `LA-REAP-64E` General (`IQ4_XS`) | 7.74 GB | 18.9% | — | — | — | — | — |

### `LA-REAP-64E-Coder-IQ4_XS` Ground-Truth RTX 3060 12 GB + 16 GB RAM Telemetry

| Configuration (`LA-REAP-64E-Coder-IQ4_XS`, 7.74 GB, RTX 3060 12 GB) | Prefill / Mean Decode (tok/s) | DSpark Accept % | Peak VRAM (MiB) | Peak Host RSS (MiB) |
|---|---:|---:|---:|---:|
| `llama-bench 4K` | 1090.1 pp / 52.2 tg | — | 9243 | 982 |
| `llama-bench 16K` | 676.8 pp / 47.1 tg | — | 9599 | 1405 |
| `llama-bench 32K` | 517.5 pp / 43.0 tg | — | 9871 | 1760 |
| `llama-bench 64K` | 352.5 pp / 36.7 tg | — | 10415 | 2415 |
| `llama-server + mmproj + no_draft (16K)` | **51.5** (edit 51.6, json 51.8) | — | 9763 | 1091 |
| `llama-server + mmproj + draft_max_2 (16K)` | **54.0** (edit 55.0, json 56.6) | 56.5% | 11199 | 1319 |
| `llama-server + mmproj + draft_max_3 (16K)` | **52.8** (edit 61.9, json 60.2) | 48.5% | 11203 | 1322 |
| Playwright `1280x800` Set-of-Marks (`som`) | **5/5 (100%)** @ **2.89 s/step** | — | — | — |
| Playwright `1280x800` Raw Pixels (`coords`) | 1/5 (20%) @ 15.58 s/step | — | — | — |

## Honest Limitations

- **Intentional Domain Specialization Tradeoff:** Calibrated on 600 13-gram-decontaminated code/tool/math/UI sequences (`201,379` tokens, `0` leaked eval rows) and healed for 80 steps of zero-overfit router + cross-pass query KL-distillation (`CodeKLD 0.2147 -> 0.1879`, `CodePPL 1.5463 -> 1.5017`; note: attention LoRA matched `0` non-standard Inkling2 submodule names, so healing was strictly 1-epoch router + cross-pass query KL-distillation). This more than triples direct HumanEval-164 pass@1 vs General `64E` (`18.9% -> 61.6%` on `IQ4_XS`, `57.3%` on `LA-Q4_Mix`), while deliberately trading away general science/prose trivia (`ARC-C 54.4%`, `HellaSwag 38.0%`, `MMLU-Pro 18.0%`).
- **Honest Comparison vs Unpruned 2-Bit (`UD-IQ2_XXS`, `8.49 GB`):** On Inkling 2 Mini (already mid-training-pruned `384 -> 128`), keeping all 128 experts at 2-bit dynamic (`UD-IQ2_XXS`) retains higher task accuracy (`88.4%` HumanEval-164, `82.0%` MBPP-100, `100%` unconstrained Tool-100). Choose `LA-REAP-64E-Coder` when you need **native `NVFP4/MXFP8` Safetensors** (`vLLM`/`SGLang`/`transformers`), **fastest 12 GB + DSpark throughput (`54.0 tok/s` mean, `61.9 tok/s` edit)**, **tightest 12 GB VRAM headroom (`11,199 MiB` with Vision+DSpark, `10,415 MiB` at 64K ctx)**, or **`100%` grammar-constrained JSON tool calling** + **`2.89 s/step` `5/5` Playwright SoM**.
- For browser grounding, always use Set-of-Marks (`som`, `5/5 = 100%`) rather than raw pixel coordinate regression (`coords`, `1/5`).
- Always pass `-np 1 -lm none` on 16 GB RAM Windows systems to keep process Host RSS at `1.07-1.32 GB` (avoiding `~9.7 GB` Windows `mmap` inflation).

## License & Attribution

Licensed under **Apache 2.0** (matching upstream `thinkingmachines/Inkling-2-Mini`). See `pruning_manifest.json` and `SHA256SUMS` for complete provenance.
