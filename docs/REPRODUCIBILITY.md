# Reproducibility & Compute Provenance Log

- **Author / Maintainer:** Muhammad Saim (`x_aci@hotmail.com`)
- **Code Repository:** `https://github.com/saim-x/inkling-prune`
- **Hugging Face Releases:**
  - Native NVFP4/MXFP8 Safetensors: `https://huggingface.co/saimcodes/Inkling-2-Mini-LA-REAP-64E`
  - GGUF + Vision + DSpark Suite: `https://huggingface.co/saimcodes/Inkling-2-Mini-LA-REAP-64E-GGUF`
- **Upstream Model:** `thinkingmachines/Inkling-2-Mini`
- **Upstream Commit SHA:** `c9d028302cd0f035fdf8e7e91f089a4ce94d2195`
- **Random Seed:** `42`

## Pinned Dependencies & Toolchains

- **Python dependencies:** Locked via `uv.lock` (`pyproject.toml`, Python 3.12).
- **`transformers`:** Git `main` with native `inkling2_loop` (`Inkling2LoopForConditionalGeneration` + `Inkling2LoopDequantizeExperts`).
- **`llama.cpp`:** Pinned to `ggml-org/llama.cpp` commit **`8e23278c7c36f4429fb237467d50e2935a91e655`** (release **`b12818`**) with verified `inkling2-loop.cpp`, `.scale`, vision (`mmproj-F16.gguf`), and mainline DSpark (`--spec-type draft-dspark`) support.

## Calibration & Decontamination Provenance

- **Calibration Mixture (`results/m4/calibration_stats.json`):** 240 sequences (`118,391` tokens total, including `3,456` real visual patch tokens at `image_token_id = 200054` across 24 rendered GUI screenshots) combining `HuggingFaceFW/fineweb-edu`, `nvidia/OpenCodeInstruct`, `nvidia/OpenMathReasoning`, `NousResearch/hermes-function-calling-v1`, and rendered multimodal GUI grounding prompts.
- **13-Gram Decontamination Gate:** Indexed `1,319` GSM8K test questions, `164` HumanEval test prompts, `257` MBPP sanitized test prompts, `1,172` ARC-Challenge test questions, and all 5 Playwright UI task prompts. Zero leaked samples passed into calibration (`removed=0`).

## Wave 1 Compute-Unit Accounting (Google Colab Pro)

| Milestone | Accelerator | Session Name | Balance Before | Balance After | Units Spent | Artifacts Produced |
|---|---|---|---:|---:|---:|---|
| M0–M3 | Local CPU (i5-10400) | — | 188.53 | 188.53 | **0.00** | Package, synthetic fixtures, unit/E2E CI |
| M4 + Tier-1 Healing + MCQA | Colab `A100-SXM4-80GB` (High-RAM) | `inkling-prune-m4` | 188.53 | 170.57 | **17.96** | Pass-stratified saliency stats, 7 ablations, native NVFP4/MXFP8 64E checkpoint, 1-epoch Tier-1 healing, ARC/HellaSwag/MMLU-Pro comparison, HF Safetensors upload |
| M5 GGUF + M6a Smoke/Evals | Colab `L4` (24 GB) | `inkling-prune-m5-l4` | 170.57 | 163.78 | **6.79** | Pinned `llama.cpp` CUDA build, BF16 GGUF, `imatrix.gguf`, `LA-Q4_Mix` (`8.86 GB`), `Q4_K_M`, `IQ4_XS`, `Q8_0`, M6a Vision+DSpark+GSM8K+HumanEval, `SHA256SUMS`, HF GGUF upload |
| M6b Ground-Truth Telemetry | Local RTX 3060 12 GB + 16 GB RAM | — | 163.78 | 163.78 | **0.00** | `llama-bench` (4K–64K), NVML VRAM & psutil RAM telemetry, DSpark sweep (`n-max=2..5`), 5-task Playwright trial |
| **Total Wave 1 (`v1.0.0`)** | **Colab-First Hybrid** | All sessions stopped | **188.53** | **163.78** | **24.75** | Within 15–25 target budget (40-unit hard ceiling) |
| `v1.0.1` A5 Head-to-Head (`UD-Q4_K_XL` & `UD-IQ2_XXS` vs `64E`) | Colab `L4` (interrupted) + `A100-SXM4-40GB` | `inkling-prune-v101` | 163.78 | 153.73 | **10.05** | `results/v101/l4_head_to_head.json` (4-model apples-to-apples GSM8K, HumanEval, ARC-C, HellaSwag, MMLU-Pro) |
| `v1.0.1` A1–A4 + Local A5 Telemetry | Local RTX 3060 12 GB + 16 GB RAM | — | 153.73 | 153.73 | **0.00** | Regenerated A1 plots, repo-wide CI, `1280×800` vision re-check, `IQ4_XS` headroom, `UD-IQ2_XXS` RTX 3060 telemetry & `--reasoning-budget 0` HumanEval |
| **Cumulative (`v1.0.0` + `v1.0.1`)** | **Colab-First Hybrid** | All sessions stopped (`0` active) | **188.53** | **153.73** | **34.80** | `153.73` compute units remaining |

## Checksums & Manifests

- Full per-layer retained expert indices and pruning metadata: [`results/m4/pruning_manifest.json`](../results/m4/pruning_manifest.json)
- Full SHA-256 checksums for all published GGUF & companion artifacts: [`results/m5/SHA256SUMS`](../results/m5/SHA256SUMS)
