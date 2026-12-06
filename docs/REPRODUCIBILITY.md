# Reproducibility & Compute Provenance Log

- **Author / Maintainer:** Muhammad Saim (`x_aci@hotmail.com`)
- **Code Repository:** `https://github.com/saim-x/inkling-prune`
- **Hugging Face Releases:**
  - Wave 1 General Native NVFP4/MXFP8 Safetensors: `https://huggingface.co/saimcodes/Inkling-2-Mini-LA-REAP-64E`
  - Wave 1 General GGUF + Vision + DSpark Suite: `https://huggingface.co/saimcodes/Inkling-2-Mini-LA-REAP-64E-GGUF`
  - Wave 2 Specialist (`v1.1.0`) Native NVFP4/MXFP8 Safetensors: `https://huggingface.co/saimcodes/Inkling-2-Mini-LA-REAP-64E-Coder`
  - Wave 2 Specialist (`v1.1.0`) GGUF + Vision + DSpark Suite: `https://huggingface.co/saimcodes/Inkling-2-Mini-LA-REAP-64E-Coder-GGUF`
- **Upstream Model:** `thinkingmachines/Inkling-2-Mini`
- **Upstream Commit SHA:** `c9d028302cd0f035fdf8e7e91f089a4ce94d2195`
- **Random Seed:** `42`

## Pinned Dependencies & Toolchains

- **Python dependencies:** Locked via `uv.lock` (`pyproject.toml`, Python 3.12).
- **`transformers`:** Git `main` with native `inkling2_loop` (`Inkling2LoopForConditionalGeneration` + `Inkling2LoopDequantizeExperts`).
- **`llama.cpp`:** Pinned to `ggml-org/llama.cpp` commit **`8e23278c7c36f4429fb237467d50e2935a91e655`** (release **`b12818`**) with verified `inkling2-loop.cpp`, `.scale`, vision (`mmproj-F16.gguf`), and mainline DSpark (`--spec-type draft-dspark`) support.

## Calibration & Decontamination Provenance

- **Wave 1 General Calibration (`results/m4/calibration_stats.json`):** 240 sequences (`118,391` tokens total, including `3,456` real visual patch tokens at `image_token_id = 200054` across 24 rendered GUI screenshots) combining `HuggingFaceFW/fineweb-edu`, `nvidia/OpenCodeInstruct`, `nvidia/OpenMathReasoning`, `NousResearch/hermes-function-calling-v1`, and rendered multimodal GUI grounding prompts.
- **Wave 2 `64E-Coder` Calibration (`results/v110/wave2_64e_coder_summary.json`):** 600 sequences (`201,379` tokens total, including `8,640` visual patch tokens across 60 rendered GUI screenshots; exact domain mixture: `360` code (`60%`), `120` tool-calling (`20%`), `60` math (`10%`), `60` UI (`10%`)).
- **13-Gram Decontamination Gate:** Indexed `1,319` GSM8K test questions, `164` HumanEval test prompts, `257` MBPP sanitized test prompts, `1,172` ARC-Challenge test questions, `12,032` MMLU-Pro questions, and all 5 Playwright UI task prompts. Zero leaked samples passed into calibration (`removed = 0`).

## Compute-Unit Accounting (Google Colab Pro + Local RTX 3060 12 GB)

| Milestone | Accelerator | Session Name | Balance Before | Balance After | Units Spent | Artifacts Produced |
|---|---|---|---:|---:|---:|---|
| M0–M3 | Local CPU (i5-10400) | — | 188.53 | 188.53 | **0.00** | Package, synthetic fixtures, unit/E2E CI |
| M4 + Tier-1 Healing + MCQA | Colab `A100-SXM4-80GB` (High-RAM) | `inkling-prune-m4` | 188.53 | 170.57 | **17.96** | Pass-stratified saliency stats, 7 ablations, native NVFP4/MXFP8 64E checkpoint, 1-epoch Tier-1 healing, ARC/HellaSwag/MMLU-Pro comparison, HF Safetensors upload |
| M5 GGUF + M6a Smoke/Evals | Colab `L4` (24 GB) | `inkling-prune-m5-l4` | 170.57 | 163.78 | **6.79** | Pinned `llama.cpp` CUDA build, BF16 GGUF, `imatrix.gguf`, `LA-Q4_Mix` (`8.86 GB`), `Q4_K_M`, `IQ4_XS`, `Q8_0`, M6a Vision+DSpark+GSM8K+HumanEval, `SHA256SUMS`, HF GGUF upload |
| M6b Ground-Truth Telemetry | Local RTX 3060 12 GB + 16 GB RAM | — | 163.78 | 163.78 | **0.00** | `llama-bench` (4K–64K), NVML VRAM & psutil RAM telemetry, DSpark sweep (`n-max=2..5`), 5-task Playwright trial |
| **Total Wave 1 (`v1.0.0`)** | **Colab-First Hybrid** | All sessions stopped | **188.53** | **163.78** | **24.75** | Within 15–25 target budget (40-unit hard ceiling) |
| `v1.0.1` A5 Head-to-Head (`UD-Q4_K_XL` & `UD-IQ2_XXS` vs `64E`) | Colab `L4` (interrupted) + `A100-SXM4-40GB` | `inkling-prune-v101` | 163.78 | 153.73 | **10.05** | `results/v101/l4_head_to_head.json` (4-model apples-to-apples GSM8K, HumanEval, ARC-C, HellaSwag, MMLU-Pro) |
| `v1.0.1` A1–A4 + Local A5 Telemetry | Local RTX 3060 12 GB + 16 GB RAM | — | 153.73 | 153.73 | **0.00** | Regenerated A1 plots, repo-wide CI, `1280×800` vision re-check, `IQ4_XS` headroom, `UD-IQ2_XXS` RTX 3060 telemetry |
| **Wave 2 (`v1.1.0`) Step 1:** `64E-Coder` + Sparsity Cliff (`128E→96E→80E→64E`) | Colab `A100-SXM4-40GB` | `inkling-wave2-coder-a100` | 153.73 | 112.71 | **41.02** | 600-seq decontaminated calibration, 80-step router/cross-pass healing (`CodeKLD 0.2147→0.1879`), `sparsity_curve_general.json`, native NVFP4/MXFP8 `64E-Coder` HF upload (22 files) |
| **Wave 2 (`v1.1.0`) Step 2a:** `64E-Coder` GGUF Suite + Vision/DSpark + `IQ4_XS` L4 Eval | Colab `L4` (24 GB) | `inkling-wave2-coder-l4` | 112.71 | 106.42 | **6.29** | BF16 GGUF, code-weighted `imatrix.gguf`, `IQ4_XS` (`7.74 GB`), `LA-Q4_Mix` (`8.86 GB`), `Q4_K_M`, `Q8_0`, `SHA256SUMS`, Vision+DSpark smoke (`67.9 tok/s`, `71.6%` accept), `IQ4_XS` L4 `HE164-low`/`GSM8K60`, HF GGUF upload |
| **Wave 2 (`v1.1.0`) Step 2b:** `LA-Q4_Mix` L4 Full Coding Suite | Colab `L4` (24 GB) | `inkling-wave2-eval-l4` | 106.42 | 102.87 | **3.55** | Full `HE164-eff0`, `MBPP100-eff0`, `Tool100`, `HE164-low`, `GSM8K60` for `64E-Coder-LA-Q4_Mix` |
| **Wave 2 (`v1.1.0`) Step 3 + Local Coding Suite:** RTX 3060 12 GB + 16 GB RAM | Local RTX 3060 12 GB | — | 102.87 | 102.87 | **0.00** | `64E-Coder-IQ4_XS` `llama-bench` (4K–64K), DSpark (`54.0 tok/s` mean, `61.9 tok/s` edit), Playwright `1280×800` `som`/`coords`, plus local `UD-IQ2_XXS`, `64E-Coder-IQ4_XS`, and `64E-General-IQ4_XS` Full Coding Suite |
| **Cumulative (`v1.0.0` + `v1.0.1` + `v1.1.0`)** | **Colab-First Hybrid** | All sessions stopped (`0` active) | **188.53** | **102.87** | **85.66** | **`102.87` compute units remaining** |
| **`v2.0.0` (`LA-Quant`) Phase 0–1:** Forensics, Ora RTX 3060 Baselines & Differentiable GGML Engine | Local RTX 3060 12 GB + CPU | — | 102.87 | 102.87 | **0.00** | `gguf_forensics.json`, `baseline_ora_rtx3060.json` (`2.6bpw` & `2.4bpw` + Playwright `5/5`), 17-type bit-exact `gguf_blocks.py` (`0.000e+00` vs `ggml-base.dll`, 40.7× Triton), `allocator.py`, `scale_tuner.py`, `inkling2_adapter.py` |
| **`v2.0.0` Phase 2 & 2.5:** Multimodal Imatrix, Teacher Eval Cache, Sensitivity & Loop-Jacobian MCKP, Signed-4L Imatrix-Weighted `Q2_0`, Gate 2 Audit | Colab `A100` (initial) + `L4` (`v200p4`, A100/G4 503 outage) | `v200p4` (stopped) | 102.87 | 42.61 | **60.26** | `imatrix_multimodal_v200.gguf`, `ood_eval_prompts_and_replies.json`, `teacher_eval_cache_v25.pt`, `sensitivity_profile_v25.pt`, `loop_jacobian_profile_v25.pt`, `LA-Quant-2.6bpw-base.gguf` (`8.438 GB`), `LA-Quant-2.4bpw-base.gguf` (`7.738 GB`), `phase25_ood_kld_report.json` (staged privately) |
| **`v2.0.0` Phase 3 (Staging):** Lossless GPU-Resident L4 Teacher Cache & Chunked Checkpointing Verification | Colab `L4` (`v200p3l`, A100/G4 still 503) | `v200p3l` (stopped) | 42.61 | 37.02 | **5.59** | `teacher_train_cache_120000_k64.pt` (`84.84 MB`, 210 13-gram-decontaminated multimodal sequences) permanently staged in private HF; verified `49/49` scale gradients at `18.99 GiB` VRAM; stopped cleanly at `37.02` reserve floor (`0` active sessions) |
| **`v2.0.0` Phase 4:** Local RTX 3060 Verification, Figures & Docs | Local RTX 3060 12 GB + 16 GB RAM | — | 37.02 | 37.02 | **0.00** | `docs/figures/v200_*.png`, updated docs, local RTX 3060 `LA-Quant` telemetry (`results/v200/la_quant_rtx3060.json`) |
| **`v2.0.0` Step C+D (Staging):** Surgical `L00..17` Diagnostics + 618-Chunk Rich Balanced Decontaminated Imatrix | Colab `A100-SXM4-80GB` (`v200a100hm`) + `A100-SXM4-40GB` (`v200a100cd`) | All stopped | 37.02 | 28.85 | **8.17** | 7-way `L00..17` swap diagnostic + `phase25_staging/imatrix_rich_v200.gguf` (`90.75 MB`, 618 balanced decontaminated chunks). Stopped cleanly with `1.85` units remaining inside the user-approved `<= 10`-unit / `>= 27.0`-unit Step C+D reserve floor (`0` active sessions). |
| **`v2.0.0` Step 1 (Root-Cause Forensics):** 6-Way Orthogonal Swap + 4-Way `ffn_gate_up` Sub-Diag + CPU Byte-Parity Probe | Colab `L4` (`v200swap`, `v200gudiag`) + CPU High-RAM (`v200probe`) (`saimadeel375@gmail.com`) | All stopped | 199.42 | 198.58 | **0.84** | `results/v200/swap_diag_results.json`, `results/v200/gu_diag_results.json`; isolated `ffn_gate_up` (`-0.04303`), Coda `L16..23` (`-0.01556` OOD / `-0.172` Vis), and Unsloth `UD-3.1` custom `<3 bpw` MoE quantizer vs mainline `llama-quantize` (`99.3%–99.99%` byte parity on 2D `attn_q` vs `59%–77%` on 3D MoE) |
| **`v2.0.0` Step 2 (`v6` Base Build):** Empirical-Bayes MoE Imatrix + Coda/Outlier MCKP + Signed-4L `Q2_0` | Colab CPU High-RAM (`v200cpuv6`, `~0.21 CU/hr`) | Stopped | 198.58 | 198.31 | **0.27** | `phase25_v6/Inkling-2-Mini-LA-Quant-2.6bpw-base.gguf` (`8.438 GB`), `2.4bpw-base.gguf` (`7.738 GB`), `phase25_allocations.json` (both CPU `llama-cli` sanity PASS) |
| **`v2.0.0` Step 3 (Phase 3 Scale Distillation):** L2-Anchored Forward-KL Block-Scale Tuning (`2.6bpw` & `2.4bpw`) + Disk-Verified 92-Item Eval + GPU Sanity | Colab `A100-SXM4-40GB` (`v200p3v6`, `v200p324`) | All stopped | 198.31 | 178.67 | **19.64** | Disk-verified & sanity-passed `phase3_2.6bpw/Inkling-2-Mini-LA-Quant-2.6bpw.gguf` (`8.438 GB`, OOD `0.09179`, Vis `1.02409`, Code `0.02045`) and `phase3_2.4bpw/Inkling-2-Mini-LA-Quant-2.4bpw.gguf` (`7.738 GB`, OOD `0.12176`, Vis `0.99116`, Code `0.02541`), `phase3_final_paired_summary.json` |
| **`v2.0.0` Step 4 (Phase 4 Local Benchmarks):** RTX 3060 12 GB + 16 GB RAM Hardware, DSpark, Coding & Playwright Vision Suite | Local RTX 3060 12 GB | — | 178.67 | 178.67 | **0.00** | `results/v200/la_quant_rtx3060.json`, updated `docs/figures/v200_*.png`, README & technical report |
| **Cumulative (`v2.0.0` Completion Session, `saimadeel375@gmail.com`)** | **Colab-First Hybrid** | **All sessions stopped (`0` active, `0.00/hr`)** | **199.42** | **178.67** | **20.75** | **Private HF repo `saimcodes/Inkling-2-Mini-LA-Quant-GGUF` (`private: True`); awaiting user review before release** |

## Checksums & Manifests

- Wave 1 General per-layer retained expert indices & SHA-256: [`results/m4/pruning_manifest.json`](../results/m4/pruning_manifest.json) · [`results/m5/SHA256SUMS`](../results/m5/SHA256SUMS)
- Wave 2 `64E-Coder` per-layer retained expert indices & SHA-256: [`results/v110/pruning_manifest.json`](../results/v110/pruning_manifest.json) · [`results/v110/SHA256SUMS`](../results/v110/SHA256SUMS)
- `v2.0.0` `LA-Quant` allocations, forensic swap diagnostics, Phase 3 tuning reports, SHA-256 checksums, and RTX 3060 baselines: [`results/v200/phase25_allocations.json`](../results/v200/phase25_allocations.json) · [`results/v200/phase25_ood_kld_report.json`](../results/v200/phase25_ood_kld_report.json) · [`results/v200/phase3_tuning_report_2.6bpw.json`](../results/v200/phase3_tuning_report_2.6bpw.json) · [`results/v200/phase3_tuning_report_2.4bpw.json`](../results/v200/phase3_tuning_report_2.4bpw.json) · [`results/v200/phase3_final_paired_summary.json`](../results/v200/phase3_final_paired_summary.json) · [`results/v200/SHA256SUMS_2.6bpw.txt`](../results/v200/SHA256SUMS_2.6bpw.txt) · [`results/v200/SHA256SUMS_2.4bpw.txt`](../results/v200/SHA256SUMS_2.4bpw.txt) · [`results/v200/baseline_ora_rtx3060.json`](../results/v200/baseline_ora_rtx3060.json) · Private HF Staging: `saimcodes/Inkling-2-Mini-LA-Quant-GGUF` (`private: True` pending user review & release sign-off).
