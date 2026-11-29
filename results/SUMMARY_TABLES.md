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

| Benchmark | Unpruned 128E (BF16) | LA-REAP-64E (Tier-1 Healed) | Notes |
|---|---:|---:|---|
| ARC-Challenge (n=250) | 95.2% | 84.8% | 89.1% retention (zero-shot logprob) |
| HellaSwag (n=200) | 64.0% | 56.5% | 88.3% retention (zero-shot logprob) |
| MMLU-Pro 10-way (n=200) | 36.5% | 19.0% | 52.1% retention (zero-shot logprob) |
| GSM8K (n=60) | — | **88.3%** (53/60) | `LA-Q4_Mix` GGUF (`reasoning_effort=low`) |
| HumanEval (n=50) | — | **44.0%** (22/50) | `LA-Q4_Mix` GGUF (executed Python tests) |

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
| `coords` | 0/5 | 0% | 8.23 s |
| `som` | 5/5 | 100% | 2.32 s |
