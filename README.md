# `inkling-prune`: Loop-Aware Compression (`LA-Quant` & `LA-REAP`) for Inkling 2 Mini

**100% VRAM-Native Multimodal Inkling 2 Mini on 12 GB GPUs (RTX 3060 + 16 GB RAM) — Vision Intact, DSpark Unlocked (`61.8 tok/s`), and Open-Source Loop-Aware Quantization & Pruning.**

[![arXiv](https://img.shields.io/badge/arXiv-2612.43567-b31b1b.svg)](https://arxiv.org/abs/2612.43567)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25058774.svg)](https://doi.org/10.5281/zenodo.25058774)
[![Paper PDF](https://img.shields.io/badge/Paper-PDF%20(16%20pp.)-047857)](paper/saim2026_loop_aware_moe_compression.pdf)
[![ORCID](https://img.shields.io/badge/ORCID-0009--0002--0077--6012-A6CE39)](https://orcid.org/0009-0002-0077-6012)
[![HF Collection](https://img.shields.io/badge/HF%20Collection-All%205%20Repos-f59e0b)](https://huggingface.co/collections/saimcodes/inkling-2-mini-loop-aware-compression-la-quant-and-la-reap-6b216e0be882b9463fb23586)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![HF LA-Quant GGUF](https://img.shields.io/badge/HF%20LA--Quant%20GGUF-2.4bpw%20%7C%202.6bpw-10b981)](https://huggingface.co/saimcodes/Inkling-2-Mini-LA-Quant-GGUF)
[![HF 64E-Coder GGUF](https://img.shields.io/badge/HF%20Coder%20GGUF-IQ4__XS%20%7C%20LA--Q4__Mix-orange)](https://huggingface.co/saimcodes/Inkling-2-Mini-LA-REAP-64E-Coder-GGUF)
[![HF 64E-Coder](https://img.shields.io/badge/HF%20Coder-LA--REAP--64E--Coder-brightgreen)](https://huggingface.co/saimcodes/Inkling-2-Mini-LA-REAP-64E-Coder)
[![HF 64E General](https://img.shields.io/badge/HF%20General-LA--REAP--64E-yellow)](https://huggingface.co/saimcodes/Inkling-2-Mini-LA-REAP-64E)

> **arXiv Paper (`cs.LG`, `cs.CL`):** [`arXiv:2612.43567`](https://arxiv.org/abs/2612.43567) ([PDF](https://arxiv.org/pdf/2612.43567) · [AlphaXiv](https://www.alphaxiv.org/abs/2612.43567) · DOI [`10.48550/arXiv.2612.43567`](https://doi.org/10.48550/arXiv.2612.43567) · Earlier Zenodo Preprint [`10.5281/zenodo.25058774`](https://doi.org/10.5281/zenodo.25058774) · Zenodo Software [`10.5281/zenodo.25248028`](https://doi.org/10.5281/zenodo.25248028))

`inkling-prune` is an open-source Apache-2.0 research and systems suite for compressing **Looped Mixture-of-Experts (MoE)** models (`thinkingmachines/Inkling-2-Mini`, 24 physical / 48 virtual layers across a 3x Loop Core) onto consumer 12 GB GPUs:

- **`v2.0.0` — `LA-Quant` (Recommended for 12 GB GGUF Serving):** Unpruned 128-expert **Loop-Aware Mixed-Precision Quantization (`2.4bpw` / `2.6bpw`) + Differentiable GGUF Block-Scale Forward-KL Distillation** for zero-patch mainline `llama.cpp b12818+` — passing **`140/164` (`85.4%`)** HumanEval-164 (vs. `146/164` for `27.82 GB` `Q8_0`), **`82.0–83.0%`** MBPP-100, **`93.3%`** GSM8K-60, **`100%`** Tool-100, **`90.4–92.4%`** ARC-C, and **`50.5–58.5%`** HellaSwag (`200`-item subset vs. `66.5%` `Q8_0`) at **`3.3–3.6×` smaller footprint**, while reaching **`61.8 tok/s`** DSpark `n=2` (`62.2%` acceptance, `11,172 MiB` VRAM) and **`5/5 @ 2.62s`** Playwright SoM on RTX 3060 12 GB.
- **`v1.0.0` → `v1.1.0` — `LA-REAP` (Pass-Stratified `NVFP4/MXFP8` Expert Pruning):** Pass-stratified expert pruning (`128E → 64E`) that uncovered Loop Core cross-pass specialization (`Layer 17` Pass 0 vs Pass 2 share 9/32 top experts, `16.4%` Jaccard overlap).

> **Alignment & Correction Note (`arXiv:2612.43567` vs. earlier `v1.1.0` logs):** Before arXiv publication, an audit of the released calibration arrays identified nonfinite expert saliency contributions in two `v1.1.0` runs (the 180-sequence sparsity-sweep profile and the 600-sequence `LA-REAP-64E-Coder` profile), where the scorer converted nonfinite scores to zero and layers `16–23` of `64E-Coder` retained experts `0–63` by index tie-breaking. Accordingly, **[`arXiv:2612.43567`](https://arxiv.org/abs/2612.43567) (§3.4) excludes** both the `128E→96E→80E→64E` sparsity-cliff claim (`36.5% → 15.0%`) and the `64E-Coder` domain-calibration comparison; those historical logs remain below strictly for provenance and should not be cited as establishing a pruning threshold or domain-calibration effect. For the separate 240-sequence `LA-REAP-64E` run, combined validation KL drops by `10.4%` relative to pooled contribution mass (`0.5793 → 0.5193`, driven by 6 synthetic UI prompts while WikiText-2 KL rises slightly `0.3918 → 0.3954`). The arXiv paper also notes that the `n=200` MMLU-Pro prefix contains business questions only, MBPP prompts expose assertions, Tool-100 repeats 4 templates, Unsloth GSM8K used a 768-token cap vs. 1,536, and the released `LA-Quant` GGUFs store embedding/output tensors in `IQ4_XS` (not `Q6_K`).

## `v2.0.0` Highlights at a Glance

![RTX 3060 12 GB Speed & Headroom](docs/figures/cards/x_card_1_rtx3060_speed_vram.png)

![Downstream Coding, Math & Tool Benchmarks](docs/figures/cards/x_card_2_downstream_benchmarks.png)

![Multimodal Vision & 1280x800 Grounding](docs/figures/cards/x_card_3_vision_gui_grounding.png)

![Why We Stopped Pruning at 7.74 GB & Fixed Q2_0](docs/figures/cards/x_card_4_journey_and_q2_fix.png)

![Zero-Shot MCQA Retention vs Original 128E](docs/figures/cards/x_card_5_mcqa_and_ceiling_retention.png)

## 1-Command Quickstart (`LA-Quant-2.4bpw` — Recommended for RTX 3060 12 GB + 16 GB RAM)

```bash
hf download saimcodes/Inkling-2-Mini-LA-Quant-GGUF \
  Inkling-2-Mini-LA-Quant-2.4bpw.gguf \
  mmproj-F16.gguf \
  dspark-Inkling-2-Mini-Q8_0.gguf \
  --local-dir ./models/Inkling-2-Mini-LA-Quant-GGUF

llama-server \
  -m ./models/Inkling-2-Mini-LA-Quant-GGUF/Inkling-2-Mini-LA-Quant-2.4bpw.gguf \
  --mmproj ./models/Inkling-2-Mini-LA-Quant-GGUF/mmproj-F16.gguf \
  --model-draft ./models/Inkling-2-Mini-LA-Quant-GGUF/dspark-Inkling-2-Mini-Q8_0.gguf \
  --spec-type draft-dspark --spec-draft-n-max 2 -ngld 99 \
  -ngl 99 -np 1 -lm none -fa on -c 16384 \
  --cache-type-k q8_0 --cache-type-v q8_0 \
  --cache-ram 0 --jinja --port 8080
```

> Prefer maximum MBPP-100 (`83.0%`) and fastest raw-pixel `coords` Playwright grounding (`4.78 s/step`)? Swap `2.4bpw.gguf` for `Inkling-2-Mini-LA-Quant-2.6bpw.gguf` (`8.44 GB`, `55.2 tok/s` DSpark, `11,837 MiB` VRAM). Windows users can also use [`scripts/run_3060_12gb.ps1`](scripts/run_3060_12gb.ps1); Linux users can use [`scripts/run_3060_12gb.sh`](scripts/run_3060_12gb.sh).

## Released Hugging Face Repositories

**Full Model Suite Collection:** [`Inkling-2-Mini Loop-Aware Compression (LA-Quant & LA-REAP)`](https://huggingface.co/collections/saimcodes/inkling-2-mini-loop-aware-compression-la-quant-and-la-reap-6b216e0be882b9463fb23586)

| Release | Native NVFP4/MXFP8 Safetensors | GGUF + Vision + DSpark Suite | Focus |
|---|---|---|---|
| **`v2.0.0` `LA-Quant` (Recommended)** | *(Unpruned 128E upstream)* | [`saimcodes/Inkling-2-Mini-LA-Quant-GGUF`](https://huggingface.co/saimcodes/Inkling-2-Mini-LA-Quant-GGUF) | **Best 12 GB accuracy + speed (`2.4bpw` `7.74 GB` & `2.6bpw` `8.44 GB`):** `61.8 tok/s` DSpark `n=2` (`10.91 GiB` VRAM), `10.15 GiB` @ 64K ctx, `85.4%` HumanEval, `82–83%` MBPP, `93.3%` GSM8K, `100%` Tool-100, `5/5` Playwright `som` & `coords` |
| **Wave 2 Specialist (`v1.1.0`)** | [`saimcodes/Inkling-2-Mini-LA-REAP-64E-Coder`](https://huggingface.co/saimcodes/Inkling-2-Mini-LA-REAP-64E-Coder) | [`saimcodes/Inkling-2-Mini-LA-REAP-64E-Coder-GGUF`](https://huggingface.co/saimcodes/Inkling-2-Mini-LA-REAP-64E-Coder-GGUF) | Native `NVFP4/MXFP8` 64E code/tool specialist (`61.6%` vs `18.9%` HumanEval-164 over General 64E, `54.0 tok/s` mean / `61.9 tok/s` edit DSpark, `10.94 GiB` VRAM) |
| **Wave 1 General (`v1.0.0`)** | [`saimcodes/Inkling-2-Mini-LA-REAP-64E`](https://huggingface.co/saimcodes/Inkling-2-Mini-LA-REAP-64E) | [`saimcodes/Inkling-2-Mini-LA-REAP-64E-GGUF`](https://huggingface.co/saimcodes/Inkling-2-Mini-LA-REAP-64E-GGUF) | Balanced general + vision + math 64E pruning baseline (`88.3%` GSM8K, `84.8%` ARC-C) |

## Key Scientific & Systems Progression (`v1.0.0` → `v1.1.0` → `v2.0.0`)

- **`v1.0.0` — Loop-Pass Expert Specialization Discovered:** Profiling `thinkingmachines/Inkling-2-Mini` (`24` physical layers, core layers `6..17` looped 3x → `48` logical layers) reveals that at Loop Core exit Layer 17, Pass 0 vs Pass 2 share only 9 of 32 top experts (**16.4% Top-32 Jaccard overlap**, `cos = 0.431`). At 50% sparsity (`64E`), `LA-REAP + Tier-1 1-Epoch` reduces combined validation KL by **10.4% vs Pooled Contribution Mass** (`0.5793 → 0.5193`; **29.2% vs Pooled Conditional Mean** `0.7337`, **51.1% vs Freq-Only** `1.0628`), driven by the 6 synthetic UI prompts (`2.2585 → 1.6287`, while WikiText-2 KL rises slightly `0.3918 → 0.3954`).
- **`v1.1.0` — `64E-Coder` Archive & Pivot to Unpruned 2-Bit Quantization *(see Alignment Note above)*:** Apples-to-apples native `Thinking effort level: 0` evaluation showed unpruned 128E 2-bit GGUFs (`8.49 GB`) strongly outperform 50%-pruned 4-bit checkpoints on raw accuracy, motivating our `v2.0.0` pivot to open-source loop-aware quantization. *(Note: the earlier `128E→96E→80E→64E` sweep and `64E-Coder` calibration comparisons were later audited to contain nonfinite saliency entries in L6–L23 and are excluded from [`arXiv:2612.43567`](https://arxiv.org/abs/2612.43567) §3.4.)*
- **`v2.0.0` — `LA-Quant` Closes the 12 GB Pareto Frontier:** Keeping all 128 experts intact and applying our **Signed 4-Level Optimal `Q2_0` fix**, **Empirical-Bayes 3D MoE Imatrix**, **Exact Autograd Loop-Jacobian MCKP (`J_L · E_L`)**, and **L2-Anchored Phase 3 Block-Scale KL Distillation** produces `LA-Quant-2.4bpw` (`7.74 GB`, **`61.8 tok/s`** DSpark `n=2`, **`85.4%`** HumanEval, **`82.0%`** MBPP, **`93.3%`** GSM8K, **`5/5 @ 2.62s`** Playwright SoM) and `LA-Quant-2.6bpw` (`8.44 GB`, **`#1` overall `83.0%` MBPP-100**, **`5/5 @ 4.78s`** raw-pixel `coords`).

![Unified v1.x Pruning vs v2.0 LA-Quant 12 GB Pareto Frontier](docs/figures/v200_unified_pareto.png)

![Mid-Training-Pruned Sparsity Cliff Curve](docs/figures/sparsity_cliff_curve.png)

![Controlled 64E Ablations](docs/figures/ablation_kld_top1.png)

![Loop Core Cross-Pass Specialization](docs/figures/pass_saliency_heatmap.png)

## Verified Wave 1 & Wave 2 Benchmarks & Telemetry

*(Auto-rendered strictly from raw JSON logs in [`results/`](results/) via `eval/summarize_tables.py`.)*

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

### Wave 2 (`v1.1.0`) — Historical Sparsity Sweep & `64E-Coder` Archive *(Excluded from `arXiv:2612.43567` §3.4)*

> **Provenance Warning:** Post-release verification found nonfinite weighted norms in L6–L23 of both the 180-sequence sweep profile and the 600-sequence `64E-Coder` profile (causing layers L16–L23 of `64E-Coder` to retain experts `0–63` by index tie-breaking). The tables below are retained strictly for archive reproducibility and are **excluded** from [`arXiv:2612.43567`](https://arxiv.org/abs/2612.43567); do not cite them to establish a 25%-sparsity threshold or domain-specific calibration effect.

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
| `Inkling-2-Mini-LA-REAP-64E-Coder-IQ4_XS.gguf` | `IQ4_XS` | 7.74 GB | PASS | RTX 3060 12 GB Recommended (54.0 tok/s DSpark, 10.94 GiB VRAM, 1.29 GiB RSS, 64K ctx) |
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

![DSpark Speculative Decoding Speedup](docs/figures/dspark_speedup.png)

## `v2.0.0` (`LA-Quant`): Open-Source Loop-Aware Quantization & Differentiable GGUF Block-Scale Tuning

Building on our Wave 2 (`v1.1.0`) finding that unpruned 128E 2.4–2.6 bpw GGUFs preserve maximum raw accuracy inside 12 GB VRAM, `v2.0.0` adds **`LA-Quant`** (`src/inkling_prune/quant/`) — a 100% open-source, reproducible Apache-2.0 mixed-precision GGUF quantizer and block-scale KL-distillation engine for mainline `llama.cpp b12818+`:

- **Bit-Exact Differentiable GGML Engine (`17` Types, `0.000e+00` Parity, `40.7×` Triton Speedup):** Exact PyTorch dequantization and in-place binary scale patching across `Q8_0`, `Q2_K`–`Q6_K`, `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_NL`, `IQ4_XS`, `NVFP4`, and `Q2_0`, verified bit-exact against `ggml-base.dll` (`tests/test_la_quant.py`).
- **Fixed Mainline `llama-quantize b12818` `Q2_0` Bug + Empirical-Bayes 3D MoE Imatrix:** Diagnosed `quantize_row_q2_0`'s unsigned-ternary collapse (`d > 0`, zero `q = 3`, `77.6%` zeros, `cos = 0.685`) and built a GPU **Imatrix-Weighted Signed 4-Level Optimal `Q2_0` solver** (`cos = 0.928–0.936`, **`-9.2%` to `-13.5%` lower weighted MSE than Unsloth `Q2_0`**, **`-20.9%` lower than Ora `Q2_0`**). Combined with Empirical-Bayes 3D MoE imatrix regularization (`regularize_imatrix_gguf`, shrinking rare-expert counts and capping `ffn_down` `78×` outlier spikes), pre-tuning OOD KLD drops from `0.21244 → 0.09375`.
- **Exact Autograd Loop-Jacobian + Coda/Outlier MCKP (`J_L · E_L`):** Uncovered an **80× layer-to-layer activation-energy span** across Inkling-2-Mini's 24 layers and proved via exact 3-pass autograd backward hooks + 6-way orthogonal swap forensics (`results/v200/swap_diag_results.json`, `gu_diag_results.json`) that Loop Core (`L06–L17`), Coda exit (`L18–L23`), and `ffn_gate_up` dominate output KL sensitivity — while proving Unsloth `UD-3.1` runs a custom `<3 bpw` 3D MoE quantizer (`99.3%–99.99%` byte parity with mainline `llama-quantize` on 2D `attn_q`, vs `59%–77%` on 3D MoE `IQ1_S/IQ2_*`).
- **L2-Anchored Phase 3 Block-Scale KL Distillation (Both `2.6bpw` & `2.4bpw` Disk-Verified):** Optimizing `272.5M` (`2.6bpw`) and `208.8M` (`2.4bpw`) FP32 super-block scales (`49/49` quant tensors + `40` FP32 outer `.scale` tensors) with `--scale-anchor-wd 1e-2` improved all three held-out domains on disk — cutting Vision UI KLD by **`-12.0%`** (`2.6bpw`: `1.1641 → 1.0241`, **12/12 wins vs Ora**) and **`-26.6%`** (`2.4bpw`: `1.3513 → 0.9912`, **12/12 wins vs Ora**), and Code-16 KLD by **`-18.8%` / `-19.2%`**.
- **Pareto-Optimal RTX 3060 12 GB Serving (`LA-Quant-2.4bpw` & `LA-Quant-2.6bpw`):**
  - **`LA-Quant-2.4bpw` (`7.74 GB`):** **#1 fastest 12 GB model overall with DSpark `n=2`** (**`61.76 tok/s`**, **`62.2%` acceptance**, `11,172 MiB` VRAM — **`+22.5%` faster than Unsloth `UD-IQ2_XXS` with `-811 MiB` lower VRAM**), **#1 fastest Playwright `1280×800` Set-of-Marks** (`5/5 @ 2.62 s/step`) + `5/5 @ 4.95 s/step` raw-pixel `coords`, while tying Unsloth `UD-IQ2_XXS` (`8.49 GB`) on **MBPP-100 (`82.0%`)**, **GSM8K-60 (`93.3%`)**, and **Tool-100 (`100%/100%`)** at **`748 MB` smaller size**!
  - **`LA-Quant-2.6bpw` (`8.44 GB`):** **#1 overall on MBPP-100 (`83.0%`)**, **#1 fastest `2.6bpw` raw-pixel `coords` Playwright grounding (`5/5 @ 4.78 s/step`)**, and **`55.23 tok/s`** DSpark `n=2` (`+9.6%` faster than Unsloth `50.4 tok/s`, `-146 MiB` lower VRAM).
  - Publicly released with `mmproj-F16.gguf`, `dspark-Inkling-2-Mini-Q8_0.gguf`, `imatrix_rich_v200.gguf`, and verified `SHA256SUMS` at [`saimcodes/Inkling-2-Mini-LA-Quant-GGUF`](https://huggingface.co/saimcodes/Inkling-2-Mini-LA-Quant-GGUF).

### `v2.0.0` Disk-Verified 92-Item Held-Out KLD Summary (`results/v200/phase3_final_paired_summary.json`)

| Model | Size (GB) | OOD-64 tw KLD ↓ | OOD-64 Med KLD ↓ | Vision UI-12 KLD ↓ | Code-16 KLD ↓ | Stage |
|---|---:|---:|---:|---:|---:|---|
| Unsloth `UD-IQ2_XXS` | 8.486 | **0.06712** | **0.04893** | **0.92880** | **0.01530** | Released baseline (`UD-3.1` custom `<3 bpw`) |
| Ora `2.6bpw` (KL-tuned) | 8.449 | 0.07322 | 0.06429 | 1.45852 | 0.01805 | Released baseline |
| **`LA-Quant-2.6bpw`** *(v6 + Phase 3)* | **8.438** | 0.09179 | 0.08240 | **1.02409** *(12/12 vs Ora)* | 0.02045 | Released (`v2.0.0`, disk-verified & sanity PASS) |
| Ora `2.4bpw` (KL-tuned) | 7.764 | 0.08146 | 0.06304 | 1.73393 | 0.02327 | Released baseline |
| **`LA-Quant-2.4bpw`** *(v6 + Phase 3)* | **7.738** | 0.12176 | 0.11389 | **0.99116** *(12/12 vs Ora)* | 0.02541 | Released (`v2.0.0`, disk-verified & sanity PASS) |

### `v2.0.0` Ground-Truth RTX 3060 12 GB + Original 128E Ceiling Benchmark Suite (`results/v200/la_quant_rtx3060.json`, `original_128e_ceiling.json`)

| Model (`llama.cpp b12818`, native `/completion`) | Size | `4K` pp/tg | `64K` pp/tg (VRAM) | DSpark `n=2` (Accept, VRAM) | Playwright `1280x800` `som` / `coords` | HumanEval-164 (`eff=0`) | MBPP-100 (`eff=0`) | Tool-100 Unc. / Gram. | GSM8K-60 (`eff=0.2`) | 4-Suite Mean Ret. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Original 128E Ceiling (`Q8_0`, A100)**\* | 27.82 GB | *(OOM 12 GB)* | *(OOM 12 GB)* | *(OOM 12 GB)* | — | **89.0%** *(100%)* | **87.0%** *(100%)* | **100% / 100%** | **91.7%** *(100%)* | **100.0%** |
| Unsloth `UD-IQ2_XXS` | 8.49 GB | 944.2 / 49.1 | — | 50.4 tok/s (48.7%, 11983 MiB) | 5/5 (2.90s) / 5/5 (5.29s) | **88.4%** *(99.3%)* | 82.0% *(94.3%)* | 100% / 100% | **93.3%** *(101.8%)* | 98.8% |
| Ora `2.6bpw` | 8.45 GB | 937.7 / 47.9 | 336.8 / 34.4 (11461 MiB) | 51.6 tok/s (48.1%, 12031 MiB) | 5/5 (2.70s) / 5/5 (4.96s) | 87.8% *(98.6%)* | 78.0% *(89.7%)* | 100% / 100% | 91.7% *(100.0%)* | 97.1% |
| **`LA-Quant-2.6bpw` (`v2.0.0`)** | **8.44 GB** | 929.6 / 49.2 | 340.2 / 35.3 (11563 MiB) | 55.2 tok/s (52.8%, 11837 MiB) | 5/5 (2.73s) / **5/5 (4.78s)** | 85.4% *(95.9%)* | **83.0%** *(95.4%)* | **100% / 100%** | 88.3% *(96.4%)* | **96.9%** |
| Ora `2.4bpw` | 7.76 GB | 997.7 / 49.8 | 342.2 / 35.4 (10454 MiB) | 55.7 tok/s (52.8%, 11238 MiB) | 5/5 (2.80s) / 5/5 (5.12s) | — | — | — | — | — |
| **`LA-Quant-2.4bpw` (`v2.0.0`)** | **7.74 GB** | 957.5 / 50.9 | 343.2 / 36.1 (**10396 MiB**) | **61.8 tok/s** (**62.2%**, **11172 MiB**) | **5/5 (2.62s)** / 5/5 (4.95s) | 85.4% *(95.9%)* | 82.0% *(94.3%)* | **100% / 100%** | **93.3%** *(101.8%)* | **98.0%** |
| `LA-REAP-64E-Coder IQ4_XS` (`v1.1.0`) | 7.74 GB | **1090.1 / 52.2** | **352.5 / 36.7** (10415 MiB) | 54.0 tok/s (56.8%, 11199 MiB) | 5/5 (2.89s) / 1/5 (15.58s) | 61.6% *(69.2%)* | 46.0% *(52.9%)* | 75% / 100% | 25.0% *(27.3%)* | 56.1% |

*\*Official near-lossless unpruned 128E `ggml-org/Inkling-2-Mini-GGUF@0bdc580634` (`Inkling-2-Mini-Q8_0.gguf`, `27.820 GB`, wikitext-2 KLD `0.0030` vs BF16, SHA-256 verified) evaluated on Colab `A100-SXM4-40GB` using the identical `llama.cpp b12818` native `/completion` harness (`Thinking effort level: 0` / `0.2`). Retention percentages in parentheses are computed directly against this `Q8_0` ceiling (`4-Suite Mean Ret.` = unweighted mean across HumanEval-164, MBPP-100, unconstrained Tool-100, and GSM8K-60). DSpark acceptance is the unweighted mean across all 4 workloads.*

### `v2.0.0` Zero-Shot MCQA & % Retention vs. Original 128E (`results/v200/la_quant_mcqa_rtx3060.json`)

| Model (Zero-Shot Next-Token Logprob) | Size | ARC-Challenge (n=250) | Ret. vs Orig BF16 | HellaSwag (n=200) | Ret. vs Orig BF16 | MMLU-Pro 10-way (n=200) | Ret. vs Orig BF16 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Original 128E BF16** (PyTorch M4) | 52.23 GB | **95.2%** (238/250) | 100.0% | 64.0% (128/200) | 100.0% | 36.5% (73/200) | 100.0% |
| **Original 128E `Q8_0`** (`b12818` A100 parity) | 27.82 GB | **95.2%** (238/250) | 100.0% | 66.5% (133/200) | 103.9% | 36.0% (72/200) | 98.6% |
| Unsloth `UD-IQ2_XXS` (`b12818`) | 8.49 GB | 94.4% (236/250) | 99.2% | 64.5% (129/200) | 100.8% | 33.5% (67/200) | 91.8% |
| **`LA-Quant-2.6bpw` (`v2.0.0`, RTX 3060)** | **8.44 GB** | **92.4%** (231/250) | **97.1%** | **58.5%** (117/200) | **91.4%** | **41.0%** (82/200) | **112.3%** |
| **`LA-Quant-2.4bpw` (`v2.0.0`, RTX 3060)** | **7.74 GB** | **90.4%** (226/250) | **95.0%** | **50.5%** (101/200) | **78.9%** | **41.5%** (83/200) | **113.7%** |
| Ora `2.6bpw` (RTX 3060) | 8.45 GB | 93.2% (233/250) | 97.9% | 65.0% (130/200) | 101.6% | 16.5% (33/200) | 45.2% |
| Ora `2.4bpw` (RTX 3060) | 7.76 GB | 94.8% (237/250) | 99.6% | **67.5%** (135/200) | 105.5% | 21.5% (43/200) | 58.9% |
| `LA-REAP-64E IQ4_XS` (`v1.0.1`) | 7.74 GB | 85.2% (213/250) | 89.5% | 48.5% (97/200) | 75.8% | 18.0% (36/200) | 49.3% |

*(Cross-checking Original 128E `Q8_0` on `llama.cpp b12818` reproduces M4 PyTorch BF16 with **0-item drift on ARC-Challenge** [`238/250` = `95.2%`] and **1-item parity on MMLU-Pro** [`36.0%` vs `36.5%`]. On 10-way MMLU-Pro, `LA-Quant` leads all models [`41.0–41.5%`] with sharp gold-letter logprobs and zero option-`A` bias, whereas Ora `2.6/2.4bpw` drop to `16.5–21.5%` due to a strong letter-`A` prior bias on raw un-templated prompts.)*

![LA-Quant Per-Layer Bit Allocation Map](docs/figures/v200_layer_allocation_map.png)

![LA-Quant Paired OOD KLD and Phase 3 Distillation](docs/figures/v200_paired_ood_kld.png)

![Unified v1.x Pruning vs v2.0 LA-Quant 12 GB Pareto Frontier](docs/figures/v200_unified_pareto.png)

## Documentation & Preprint Paper

- **[arXiv Paper (`arXiv:2612.43567`, 16 pages, `cs.LG` / `cs.CL`)](https://arxiv.org/abs/2612.43567)** · **[arXiv PDF](https://arxiv.org/pdf/2612.43567)** · **[Local PDF](paper/saim2026_loop_aware_moe_compression.pdf)** · **[AlphaXiv](https://www.alphaxiv.org/abs/2612.43567)** · **arXiv DOI: [`10.48550/arXiv.2612.43567`](https://doi.org/10.48550/arXiv.2612.43567)** · **Earlier Zenodo Preprint: [`10.5281/zenodo.25058774`](https://doi.org/10.5281/zenodo.25058774)** · **Zenodo Software: [`10.5281/zenodo.25248028`](https://doi.org/10.5281/zenodo.25248028)** — *"Loop-Aware Compression for Looped Mixture-of-Experts: Pass-Stratified Expert Pruning and L2-Anchored Differentiable GGUF Block-Scale Distillation"* by **Muhammad Saim (`@saimcodes`)**, National University of Computer and Emerging Sciences, ORCID [`0009-0002-0077-6012`](https://orcid.org/0009-0002-0077-6012) ([LaTeX Source](paper/main.tex) · [arXiv Bundle](paper/arxiv_submission.tar.gz) · [Publishing Playbook](paper/PUBLISHING_GUIDE.md)).
- [Technical Report](docs/TECHNICAL_REPORT.md) — Historical `v1.0–v2.0` lab report (see [`arXiv:2612.43567`](https://arxiv.org/abs/2612.43567) for the canonical audited manuscript, exclusions, and protocol qualifications).
- [12 GB Hardware Deployment Guide](docs/HARDWARE_GUIDE.md) — Exact RTX 3060 12 GB + 16 GB RAM flags for Windows 11 and Linux across `64E-Coder-IQ4_XS`, `64E-IQ4_XS`, `LA-Q4_Mix`, `Ora 2.6/2.4bpw`, and `LA-Quant`.
- [Reproducibility & Compute Provenance](docs/REPRODUCIBILITY.md) — Exact pinned commits (`Inkling-2-Mini`, `llama.cpp b12818`), 13-gram decontamination logs, and complete `v1.0.0` – `v2.0.0` Colab compute ledger.

## Citation

If you use **`LA-REAP`**, **`LA-Quant`**, the 17-format differentiable GGML block-scale distillation engine, or the released Inkling 2 Mini checkpoints, please cite:

```bibtex
@misc{saim2026loopaware,
  title         = {Loop-Aware Compression for Looped Mixture-of-Experts: Pass-Stratified Expert Pruning and L2-Anchored Differentiable GGUF Block-Scale Distillation},
  author        = {Saim, Muhammad},
  year          = {2026},
  month         = dec,
  eprint        = {2612.43567},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  doi           = {10.48550/arXiv.2612.43567},
  url           = {https://arxiv.org/abs/2612.43567},
  note          = {Earlier Zenodo preprint: 10.5281/zenodo.25058774; Software: 10.5281/zenodo.25248028. National University of Computer and Emerging Sciences. ORCID: 0009-0002-0077-6012. Code: https://github.com/saim-x/inkling-prune · HF Collection: https://huggingface.co/collections/saimcodes/inkling-2-mini-loop-aware-compression-la-quant-and-la-reap-6b216e0be882b9463fb23586}
}
```

## License & Attribution

Licensed under the [Apache License 2.0](LICENSE) by **Muhammad Saim (`@saimcodes`)**, National University of Computer and Emerging Sciences ([arXiv](https://arxiv.org/abs/2612.43567) · [ORCID](https://orcid.org/0009-0002-0077-6012) · [Zenodo DOI](https://doi.org/10.5281/zenodo.25058774) · [HF Collection](https://huggingface.co/collections/saimcodes/inkling-2-mini-loop-aware-compression-la-quant-and-la-reap-6b216e0be882b9463fb23586) · [X](https://x.com/saimcodes) · `k230708@nu.edu.pk` · `x_aci@hotmail.com`). See [NOTICE](NOTICE) for attributions to Thinking Machines Lab, Cerebras/UCalgary (REAP, ICLR 2026), Unsloth, and Jake Harris (`jjh-inkling-2-mini-12gb`).
