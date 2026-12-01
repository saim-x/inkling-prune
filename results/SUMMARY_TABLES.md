# Verified Evaluation & Telemetry Summary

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
