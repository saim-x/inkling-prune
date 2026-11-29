# `inkling-prune`: Loop-Aware REAP (LA-REAP) for Inkling 2 Mini

**100% VRAM-Native Multimodal Inkling 2 Mini on 12 GB GPUs (RTX 3060 + 16 GB RAM) — Vision Intact & DSpark Unlocked.**

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Hugging Face Safetensors](https://img.shields.io/badge/HF%20Safetensors-LA--REAP--64E-yellow)](https://huggingface.co/saimcodes/Inkling-2-Mini-LA-REAP-64E)
[![Hugging Face GGUF](https://img.shields.io/badge/HF%20GGUF-LA--Q4__Mix-orange)](https://huggingface.co/saimcodes/Inkling-2-Mini-LA-REAP-64E-GGUF)

`inkling-prune` introduces **Loop-Aware REAP (LA-REAP)** — extending Cerebras's *Router-weighted Expert Activation Pruning* (REAP, ICLR 2026) specifically for **Looped Mixture-of-Experts (MoE)** transformers — paired with **Lossless Direct NVFP4/MXFP8 Slicing**, **Anti-Overfit 1-Epoch Tier-1 Router & Cross-Pass Healing**, and **Loop-Aware Mixed-Precision GGUF (`LA-Q4_Mix`)**.

## Key Scientific & Systems Highlights

- **Loop-Pass Expert Specialization Discovered:** Profiling `thinkingmachines/Inkling-2-Mini` (`24` physical layers, core layers `6..17` looped 3x -> `48` logical layers) reveals that at Loop Core exit Layer 17, Pass 0 vs Pass 2 share only **16.4% Top-32 Jaccard overlap** (`cos = 0.431`).
- **LA-REAP Beats Standard REAP & Freq-Only Across Every Metric:** At 50% expert sparsity (`128 -> 64` experts, `14.15B` params), `LA-REAP + Tier-1 1-Epoch` cuts held-out KLD by **51.1% vs Freq-Only** (`0.5193` vs `1.0628`) and **29.2% vs Standard Pooled REAP** (`0.5193` vs `0.7337`), while achieving **2.3x higher Vision UI Top-1 agreement** (`48.40%` vs `21.06%`) and **88.3% GSM8K** on `LA-Q4_Mix` (`8.86 GB`).
- **100% VRAM-Native on RTX 3060 12 GB + <3 GB Host RAM + DSpark Unlocked:** Zero CPU expert offloading, vision intact (`mmproj-F16.gguf`), and mainline DSpark (`--spec-type draft-dspark`) speculative decoding unlocked.

![Controlled 64E Ablations](docs/figures/ablation_kld_top1.png)

![Loop Core Cross-Pass Specialization](docs/figures/pass_saliency_heatmap.png)

## 1-Command Quickstart (RTX 3060 12 GB + 16 GB RAM)

```bash
hf download saimcodes/Inkling-2-Mini-LA-REAP-64E-GGUF \
  Inkling-2-Mini-LA-REAP-64E-LA-Q4_Mix.gguf \
  mmproj-F16.gguf \
  dspark-Inkling-2-Mini-Q8_0.gguf \
  --local-dir ./models/Inkling-2-Mini-LA-REAP-64E-GGUF

llama-server \
  -m ./models/Inkling-2-Mini-LA-REAP-64E-GGUF/Inkling-2-Mini-LA-REAP-64E-LA-Q4_Mix.gguf \
  --mmproj ./models/Inkling-2-Mini-LA-REAP-64E-GGUF/mmproj-F16.gguf \
  --model-draft ./models/Inkling-2-Mini-LA-REAP-64E-GGUF/dspark-Inkling-2-Mini-Q8_0.gguf \
  --spec-type draft-dspark --spec-draft-n-max 2 -ngld 99 \
  -ngl 99 -np 1 -lm none -fa on -c 16384 \
  --cache-type-k q8_0 --cache-type-v q8_0 \
  --cache-ram 0 --jinja --port 8080
```

> Windows users can run [`scripts/run_3060_12gb.ps1`](scripts/run_3060_12gb.ps1) directly; Linux users can run [`scripts/run_3060_12gb.sh`](scripts/run_3060_12gb.sh).

## Verified Wave 1 Benchmarks & Telemetry

*(Auto-rendered from raw JSON logs in [`results/`](results/) via `eval/summarize_tables.py`.)*

## Pillar 1 — Distributional Fidelity & Controlled 64E Ablations

| Variant (64E, 50% Expert Sparsity) | Mean KLD ↓ | Top-1 Agreement ↑ | Vision UI KLD ↓ | Vision UI Top-1 ↑ | WikiText-2 PPL ↓ |
|---|---:|---:|---:|---:|---:|
| `freq_only_64e` | 1.0628 | 70.27% | 6.8688 | 21.06% | 13.154 (+4.061) |
| `pooled_reap_mean_64e` | 0.7337 | 66.62% | 2.2452 | 42.06% | 14.815 (+5.722) |
| `pooled_reap_mass_64e` | 0.5793 | 72.47% | 2.2585 | 36.81% | 12.944 (+3.851) |
| `la_reap_mean_64e` | 0.7108 | 67.75% | 2.0739 | 45.41% | 14.690 (+5.597) |
| `la_reap_mass_64e` | 0.5484 | 72.79% | 1.9404 | 40.09% | 12.929 (+3.836) |
| `la_reap_hybrid_64e` | 0.5260 | 73.41% | 1.6572 | 48.54% | 12.927 (+3.834) |
| `la_reap_max_only_64e` | 0.5768 | 72.36% | 2.0774 | 41.69% | 13.071 (+3.978) |
| `la_reap_hybrid_64e_tier0_disk` | 0.5255 | 73.36% | 1.6471 | 48.18% | 12.944 (+3.851) |
| `LA-REAP-64E-tier1_1epoch_step40_disk` | 0.5193 | 73.46% | 1.6287 | 48.40% | 12.875 (+3.782) |

## Pillar 2 — Capabilities

| Benchmark | Unpruned 128E (BF16 / UD-Q4_K_XL) | LA-REAP-64E (Tier-1 Healed) | Notes |
|---|---:|---:|---|
| ARC-Challenge (n=250) | 95.2% | 84.8% | 89.1% retention (zero-shot logprob) |
| HellaSwag (n=200) | 64.0% | 56.5% | 88.3% retention (zero-shot logprob) |
| MMLU-Pro 10-way (n=200) | 36.5% | 19.0% | 52.1% retention (zero-shot logprob) |
| GSM8K (n=60) | 90.0% (54/60) | **88.3%** (53/60) | `LA-Q4_Mix` vs `UD-Q4_K_XL` (`reasoning_effort=low`) |
| HumanEval (n=50) | 56.0% (28/50) | **44.0%** (22/50) | `LA-Q4_Mix` vs `UD-Q4_K_XL` (executed Python tests) |

## Quantization Ladder (`saimcodes/Inkling-2-Mini-LA-REAP-64E-GGUF`)

| File | Quantization | Size (GB) | Greedy Sanity | Recommended Hardware |
|---|---|---:|:---:|---|
| `Inkling-2-Mini-LA-REAP-64E-LA-Q4_Mix.gguf` | `LA-Q4_Mix` | 8.86 GB | PASS | RTX 3060 12 GB + 16 GB RAM (100% VRAM + Vision + DSpark) |
| `Inkling-2-Mini-LA-REAP-64E-IQ4_XS.gguf` | `IQ4_XS` | 7.74 GB | PASS | 10-12 GB VRAM (extra KV headroom / 32K-64K ctx) |
| `Inkling-2-Mini-LA-REAP-64E-Q4_K_M.gguf` | `Q4_K_M` | 9.31 GB | PASS | 12-16 GB VRAM (uniform 4-bit K-quant) |
| `Inkling-2-Mini-LA-REAP-64E-Q8_0.gguf` | `Q8_0` | 14.81 GB | PASS | 24 GB VRAM (8-bit quality reference) |
| `mmproj-F16.gguf` | Companion | 0.639 GB | PASS | Vision projector (F16) |
| `dspark-Inkling-2-Mini-Q8_0.gguf` | Companion | 0.504 GB | PASS | DSpark speculative drafter (Q8_0, mainline) |
| `imatrix.gguf` | Companion | 0.048 GB | PASS | Importance matrix (392 entries) |

### Pillar 4 — RTX 3060 12 GB + 16 GB RAM `llama-bench` Telemetry

| Context / Test | Prefill (tok/s) | Decode (tok/s) | Peak GPU VRAM (MiB) | Peak Host RSS (MiB) |
|---|---:|---:|---:|---:|
| `4K` | 1065.7 | 46.4 | 9819 | 1164 |
| `16K` | 675.9 | 42.2 | 10175 | 1587 |
| `32K` | 511.3 | 39.1 | 10487 | 1944 |
| `64K` | 348.8 | 33.3 | 11551 | 2653 |
| `pp2048_4K` | 898.5 | 45.0 | 10250 | 1164 |

### Pillar 5 — DSpark Speculative Decoding Sweep (RTX 3060 12 GB, 100% VRAM)

| Mode | Prose (tok/s) | New Code (tok/s) | Code Edit (tok/s) | JSON Agent (tok/s) | Mean (tok/s) | Mean Accept % | Peak VRAM (MiB) | Peak RSS (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `no_draft` | 41.6 | 42.2 | 42.0 | 42.6 | **42.1** | — | 10673 | 1274 |
| `draft_max_2` | 42.7 | 45.1 | 46.4 | 52.4 | **46.6** | 51.6% | 12047 | 1503 |
| `draft_max_3` | 36.9 | 42.9 | 50.7 | 51.2 | **45.4** | 45.4% | 12006 | 1507 |
| `draft_max_4` | 35.2 | 39.4 | 41.6 | 47.4 | **40.9** | 37.2% | 12029 | 1513 |
| `draft_max_5` | 33.7 | 38.7 | 42.6 | 48.5 | **40.9** | 32.4% | 12154 | 1524 |

### Pillar 3 — Local Playwright 5-Task Pixel-Grounding Trial (RTX 3060 12 GB)

| Mode | Tasks Passed | Pass Rate | Mean Latency (s/step) |
|---|---:|---:|---:|
| `coords` | 0/5 | 0% | 20.02 s |
| `coords_norm1000` | 0/5 | 0% | 18.32 s |
| `som` | 5/5 | 100% | 15.48 s |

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

![DSpark Speculative Decoding Speedup](docs/figures/dspark_speedup.png)

## Documentation

- [Technical Report](docs/TECHNICAL_REPORT.md) — Pass-stratified LA-REAP math, Layer 17 specialization discovery, ablations, and honest limitations.
- [12 GB Hardware Deployment Guide](docs/HARDWARE_GUIDE.md) — Exact RTX 3060 12 GB + 16 GB RAM flags for Windows 11 and Linux.
- [Reproducibility & Compute Provenance](docs/REPRODUCIBILITY.md) — Exact pinned commits (`Inkling-2-Mini`, `llama.cpp b12818`), decontamination logs, and Colab unit spend (`24.75` Wave 1 + `10.05` `v1.0.1` = `34.80` units).

## License & Attribution

Licensed under the [Apache License 2.0](LICENSE) by Muhammad Saim (`x_aci@hotmail.com`). See [NOTICE](NOTICE) for attributions to Thinking Machines Lab, Cerebras/UCalgary (REAP, ICLR 2026), Unsloth, and Jake Harris (`jjh-inkling-2-mini-12gb`).
