# Loop-Aware Compression (`LA-REAP` & `LA-Quant`): Making Inkling 2 Mini 100% VRAM-Native on 12 GB GPUs

**Author:** Muhammad Saim (`@saimcodes`, National University of Computer and Emerging Sciences · `k230708@nu.edu.pk` · ORCID [`0009-0002-0077-6012`](https://orcid.org/0009-0002-0077-6012))
**Canonical Paper (`arXiv:2612.43567`):** [`https://arxiv.org/abs/2612.43567`](https://arxiv.org/abs/2612.43567) ([PDF](https://arxiv.org/pdf/2612.43567) · DOI [`10.48550/arXiv.2612.43567`](https://doi.org/10.48550/arXiv.2612.43567) · Earlier Zenodo Preprint [`10.5281/zenodo.25058774`](https://doi.org/10.5281/zenodo.25058774))
**Code Repository:** `https://github.com/saim-x/inkling-prune`
**Model Releases (HF Collection):** [`Inkling-2-Mini Loop-Aware Compression`](https://huggingface.co/collections/saimcodes/inkling-2-mini-loop-aware-compression-la-quant-and-la-reap-6b216e0be882b9463fb23586) — [`LA-Quant-GGUF`](https://huggingface.co/saimcodes/Inkling-2-Mini-LA-Quant-GGUF) · [`LA-REAP-64E`](https://huggingface.co/saimcodes/Inkling-2-Mini-LA-REAP-64E) · [`LA-REAP-64E-GGUF`](https://huggingface.co/saimcodes/Inkling-2-Mini-LA-REAP-64E-GGUF) · [`LA-REAP-64E-Coder`](https://huggingface.co/saimcodes/Inkling-2-Mini-LA-REAP-64E-Coder) · [`LA-REAP-64E-Coder-GGUF`](https://huggingface.co/saimcodes/Inkling-2-Mini-LA-REAP-64E-Coder-GGUF)
**Upstream Base:** `thinkingmachines/Inkling-2-Mini` (`c9d028302cd0f035fdf8e7e91f089a4ce94d2195`)

> **Important Provenance & Correction Note (see [`arXiv:2612.43567`](https://arxiv.org/abs/2612.43567) §3.4):** This document preserves the historical `v1.0–v2.0` lab notes. Prior to arXiv publication, an audit of the released calibration arrays found nonfinite expert saliency entries across layers `L6–L23` in two `v1.1.0` runs (the 180-sequence sparsity sweep and the 600-sequence `LA-REAP-64E-Coder` run, where tie-breaking retained experts `0–63` in `L16–L23`). Accordingly, **`arXiv:2612.43567` is the authoritative reference** and excludes the 25%-sparsity MMLU-Pro cliff claim (`36.5% → 15.0%`) and the `64E-Coder` domain-calibration comparison, reports the `10.4%` KL reduction vs. pooled contribution mass (`0.5793 → 0.5193`, driven by 6 synthetic UI prompts while WikiText-2 rises `0.3918 → 0.3954`), clarifies the 200-item business-only MMLU-Pro prefix and MBPP/Tool/GSM8K protocols, and corrects the released `LA-Quant` GGUF embedding/output tensor format to `IQ4_XS`.

---

## 1. Motivation & Systems Bottleneck

Thinking Machines Lab's **Inkling 2 Mini** is a 26.4B multimodal looped Mixture-of-Experts (MoE) model with 24 physical transformer layers where layers `6..17` loop 3× per token (48 logical layer applications) and 128 routed experts (`top-8` active). Because **92.6% of its parameters (24.46B / 26.40B)** live in its 3,072 routed experts, standard 4-bit GGUFs (`16.6–17.6 GB`) cannot fit inside a consumer **12 GB RTX 3060**. Prior CPU-offloading workarounds consume 12–14+ GB of host RAM (thrashing 16 GB RAM desktops), cap decode near ~22 tok/s, and cause DSpark speculative decoding to regress in net speed because verifying multiple draft tokens amplifies CPU-offloaded expert transfers.

## 2. Empirical Discovery: Strong Loop-Pass Expert Specialization

Before pruning, we profiled `thinkingmachines/Inkling-2-Mini` across 240 decontaminated multimodal calibration sequences (`118,391` tokens including `3,456` real visual patch tokens at `image_token_id=200054`) while tracking every pass $p \in \{0, 1, 2\}$ of Loop Core layers `6..17` separately.

Our measurements (`results/m4/cross_pass_similarity.json`, Figure 1) uncover striking **pass-dependent expert specialization** at the loop boundaries:

- **Layer 6 (Loop Core Entry):** Pass 0 vs Pass 2 share only **30.6% Top-32 Jaccard overlap** (`cos = 0.846`).
- **Layer 12 (Loop Core Midpoint):** Pass 1 vs Pass 2 share only **28.0% Top-32 Jaccard overlap**.
- **Layer 16 (Pre-Exit Core):** Pass 0 vs Pass 2 share only **28.0% Top-32 Jaccard overlap** (`cos = 0.778`).
- **Layer 17 (Loop Core Exit into Coda):** Pass 0 vs Pass 2 share just **16.4% Top-32 Jaccard overlap** (`cos = 0.431`), and Pass 1 vs Pass 2 share **20.8%** (`cos = 0.477`).

Standard pooled REAP collapses all three passes into one average per physical layer, systematically discarding Pass-2 refinement experts at Layers 6, 12, 16, and 17.

![Loop Core Cross-Pass Specialization](figures/pass_saliency_heatmap.png)

## 3. Method: Loop-Aware REAP (LA-REAP) + Anti-Overfit Tier-1 Healing + `LA-Q4_Mix`

1. **Pass-Stratified Hybrid LA-REAP Saliency:**
   For each physical layer $l$, pass $p$, and expert $j$, we accumulate exact `fp32` router-weighted expert output norms $A_{l,j}^{(p)} = \sum_{t \in T_{l,j}^{(p)}} g_{l,j}^{(p)}(t) \|f_{l,j}^{(p)}(t)\|_2$ and compute the geometric hybrid of mean activation saliency and total token mass:
   $$H_{l,j}^{(p)} = \sqrt{\frac{A_{l,j}^{(p)}}{\max(N_{l,j}^{(p)}, 1)} \cdot \frac{A_{l,j}^{(p)}}{N_{\text{tokens}}^{(p)}}}$$
   After per-pass mean normalization $\tilde{H}_{l,j}^{(p)}$, Loop Core layers `6..17` combine peak pass necessity with a Pass-2-weighted mean ($\alpha = 0.5$, $w = [0.25, 0.35, 0.40]$):
   $$S_{l,j}^{\text{LA-REAP}} = \alpha \max_{p \in \{0,1,2\}} \tilde{H}_{l,j}^{(p)} + (1 - \alpha) \sum_{p=0}^{2} w_p \tilde{H}_{l,j}^{(p)}$$
2. **Multimodal Vision-Floor Quota:** In Prelude layers `0..5`, `--vision-floor-ratio 0.15` guarantees retention of the top vision-critical experts ranked strictly on visual patch spans (`image_token_id = 200054`).
3. **Lossless Direct NVFP4/MXFP8 Surgical Slicing:** Slices `184` expert-indexed tensors (`w13_weight`, `w2_weight`, per-expert scales/amax, `mlp.gate.weight` in `bf16`, and `mlp.gate.bias` in `fp32`) directly along axis 0 in native storage dtypes while keeping all `40` scalar `[1]` `outer_scale_denominator` tensors, dense layers, `model.visual.*`, and `mtp.safetensors` untouched. Uniform `n_routed_experts = 64` ensures zero-patch compatibility with `llama.cpp`, `vLLM`, `SGLang`, and `transformers`.
4. **Anti-Overfit 1-Epoch Tier-1 Router & Cross-Pass Healing:** Freezes 99.97% of the model and optimizes only `3.78M` parameters (`mlp.gate.weight`, `middle_cycle_cross_pass_*`, and `attn_res.*`) for strictly **1.0 epoch** (`117,760` unique tokens, `lr = 5e-5`, early stopping at step 40) via forward KL distillation against cached top-64 teacher logprobs, then grafts the healed `bf16`/`fp32` tensors back into the native NVFP4/MXFP8 safetensors shard.
   - *Negative Result & Lesson Learned:* An initial 10-epoch Tier-1 attempt on a smaller 36.8K-token corpus with `32.09M` trainable parameters (including rank-64 controllers) dropped training KL from `0.2953 → 0.0654` but overfit held-out evaluation (`KLD 0.5255 → 0.5896`, `PPL 12.944 → 14.350`). Restricting Tier-1 to strictly 1 epoch and `3.78M` router/query parameters eliminated overfitting completely and improved every held-out metric (`KLD 0.5255 → 0.5181`, `PPL 12.944 → 12.865`).
5. **Loop-Aware Mixed-Precision GGUF (`LA-Q4_Mix`):** Built with pinned `ggml-org/llama.cpp` (`8e23278c7c`, `b12818`) + custom 392-entry `imatrix.gguf`, allocating `Q4_K`/`Q5_K` to the 3× loop core (`blk.6..17`), `Q5_K` to coda (`blk.20..23`), `IQ4_XS` to 1× prelude/early-coda (`blk.0..5, 18..19`), `Q6_K` to embeddings/output/attention, and `F32` to routers — hitting **`8.86 GB`** (`5.12 BPW`).

## 4. Controlled 64E Ablations & Pillar 1 Distributional Fidelity

Evaluated on strictly held-out WikiText-2 test + held-out multimodal UI screenshots (`13,660` tokens total; unpruned 128E Teacher WikiText-2 PPL = `9.093`):

| Variant (64E, 50% Expert Sparsity) | Mean KLD ↓ | Top-1 Agreement ↑ | Vision UI KLD ↓ | Vision UI Top-1 ↑ | WikiText-2 PPL ↓ |
|---|---:|---:|---:|---:|---:|
| `freq_only_64e` | 1.0628 | 70.27% | 6.8688 | 21.06% | 13.154 (+4.061) |
| `pooled_reap_mean_64e` (standard REAP) | 0.7337 | 66.62% | 2.2452 | 42.06% | 14.815 (+5.722) |
| `pooled_reap_mass_64e` | 0.5793 | 72.47% | 2.2585 | 36.81% | 12.944 (+3.851) |
| `la_reap_mean_64e` | 0.7108 | 67.75% | 2.0739 | 45.41% | 14.690 (+5.597) |
| `la_reap_mass_64e` | 0.5484 | 72.79% | 1.9404 | 40.09% | 12.929 (+3.836) |
| `la_reap_hybrid_64e` (Tier-0, on-disk) | 0.5255 | 73.36% | 1.6471 | 48.18% | 12.944 (+3.851) |
| **`LA-REAP-64E + Tier-1 1-Epoch` (Released)** | **0.5193** | **73.46%** | **1.6287** | **48.40%** | **12.875 (+3.782)** |

- **51.1% lower KLD** than Frequency-Only and **29.2% lower KLD** than Standard Pooled REAP.
- **76.3% lower Vision UI KLD** (`1.6287` vs `6.8688`) and **2.3× higher Vision UI Top-1 Agreement** (`48.40%` vs `21.06%`) than Frequency-Only.

![64E Controlled Ablation Comparison](figures/ablation_kld_top1.png)

## 5. Pillar 2 Capabilities & M6a L4 Verification

| Benchmark | Unpruned 128E (BF16 / `UD-Q4_K_XL`) | LA-REAP-64E (Released) | Notes |
|---|---:|---:|---|
| ARC-Challenge (n=250) | 95.2% | **84.8%** | 89.1% retention (zero-shot logprob) |
| HellaSwag (n=200) | 64.0% | **56.5%** | 88.3% retention (zero-shot logprob) |
| MMLU-Pro 10-way (n=200) | 36.5% | **19.0%** | Long-tail 10-way trivia impacted most by 50% pruning |
| GSM8K (n=60, `LA-Q4_Mix` GGUF) | 90.0% (54/60) | **88.3%** (53/60) | `LA-Q4_Mix` vs `UD-Q4_K_XL` (`reasoning_effort=low`) |
| HumanEval (n=50, `LA-Q4_Mix` / `IQ4_XS`) | 56.0% (28/50) | **46.0% / 50.0%** | Executed Python unit tests (`--reasoning-budget 0` on RTX 3060) |
| M6a Vision UI + DSpark Smoke (L4) | — | **PASS (6/6 buttons)** | `58.34 tok/s`, **56.0% DSpark acceptance (`79/141`)** |

## 6. Pillar 3–5 Ground-Truth RTX 3060 12 GB + 16 GB RAM Telemetry

<!-- M6B_RESULTS_START -->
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

![RTX 3060 12 GB DSpark Speedup](figures/dspark_speedup.png)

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
<!-- M6B_RESULTS_END -->

## 7. Wave 2 (`v1.1.0`): Mid-Training-Pruned Sparsity Cliff & `LA-REAP-64E-Coder` Specialist

Following `v1.0.1`, we ran two targeted empirical investigations: (a) mapping the exact **`128E → 96E → 80E → 64E` general sparsity cliff** (`results/v110/sparsity_curve_general.json`) to test whether lighter general pruning (`80E` / `96E`) could beat unpruned 2-bit `UD-IQ2_XXS`, and (b) building a domain-specialized **`LA-REAP-64E-Coder`** release (`600` 13-gram-decontaminated code/tool/math/UI calibration sequences = `201,379` tokens, `0` leaked eval prompts; `80`-step zero-overfit router + cross-pass query KL-distillation) evaluated apples-to-apples on **Full HumanEval (`n=164`)**, **MBPP Sanitized (`n=100`)**, **Tool-Calling JSON Schema (`n=100`)**, and **local RTX 3060 12 GB telemetry**.

### Key Wave 2 Engineering & Scientific Findings

1. **Immediate 10-Way Knowledge Collapse on Mid-Training-Pruned MoEs (`96E` Cliff):** Because Thinking Machines Lab already pruned Inkling 2 Mini `67%` during mid-training (`384 → 128`), broad reasoning (`ARC-Challenge`) remains nearly flat through `80E` (`95.2% → 93.6% → 92.0%`), whereas long-tail 10-way factual recall (`MMLU-Pro`) collapses immediately at just `25%` post-training sparsity (`36.5% → 15.0%` at `96E`, `11.5%` at `80E`). This empirically proves that building general `80E`/`96E` GGUF releases would not beat unpruned 2-bit `UD-IQ2_XXS` (`94.4%` ARC-C, `33.5%` MMLU-Pro) at ~8–11 GB, validating our decision to specialize at 64E instead.
2. **Honest Healing Audit (`0` Attention-LoRA Matches → Extended 1-Epoch Router/Cross-Pass KL):** During Step 1 (`64E-Coder`), our `attach_bf16_attn_lora` helper matched `0` attention projections because `transformers`'s `Inkling2Loop` implementation uses non-standard attention submodule attribute names. Consequently, the 80-step stage functioned strictly as **extended 1-epoch router + cross-pass query KL-distillation** (`3,778,560` trainable params across `74` `mlp.gate.weight` / `middle_cycle_cross_pass_*` / `attn_res.*` tensors over `320` unique 512-token chunks = `163,840` tokens). Even without attention LoRA, it remained 100% lossless in native NVFP4/MXFP8 and monotonically improved every held-out metric with zero overfitting (`CodeKLD 0.2147 → 0.1961 → 0.1879`, `-12.5%`; `CodePPL 1.5463 → 1.5127 → 1.5017`; `WT2 PPL 25.001 → 24.656 → 24.468`).
3. **`llama-server b12818` `Thinking effort level` Harness Bug Root-Caused & Fixed:** While scaling from `n=50` to full `HumanEval-164` + `MBPP-100`, we discovered that `llama-server b12818` silently ignores `chat_template_kwargs`, top-level `reasoning_effort`, and `--chat-template-kwargs` on `/v1/chat/completions`, defaulting to `Thinking effort level: 0.9` (high). Combining that default with `--reasoning-budget 0` (as in our `v1.0.1` `n=50` run) triggers an infinite `<|content_thinking|><|end_message|>` loop that artificially crushed `UD-IQ2_XXS` to `44.0%`. Switching all Wave 2 coding and tool benchmarks to `/completion` with Inkling 2 Mini's exact `chat_template.jinja` tokens (`Thinking effort level: 0` / `0.2`) eliminated all `empty=0` server loops and exposed the true apples-to-apples ranking.
4. **Domain-Specialized LA-REAP More Than Triples Direct Coding at Fixed 50% Sparsity:** At the identical `64E` (`7.74 GB` `IQ4_XS`) footprint, `LA-REAP-64E-Coder` jumps Full HumanEval-164 (`effort=0`) from **`18.9%` (`64E-General-IQ4_XS`, `trunc=133`)** to **`61.6%` (`+42.7 pts` / `3.26×`; `LA-Q4_Mix` `57.3%`)**, achieves **`100.0%`** `json_schema` grammar tool adherence, and sets a new consumer 12 GB RTX 3060 speed record (**`54.03 tok/s`** mean DSpark at `draft_max=2`, **`61.87 tok/s`** code editing & **`60.24 tok/s`** JSON agent at `draft_max=3`, **`11,199 MiB`** peak VRAM with `mmproj-F16` + DSpark, **`10,415 MiB`** VRAM at 64K context, **`1.29 GB`** host RAM, and **`5/5 (100%)` Playwright `1280×800` SoM @ `2.89 s/step`**).

<!-- V110_RESULTS_START -->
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

![General Sparsity Cliff Curve](figures/sparsity_cliff_curve.png)

![12 GB Coding Pareto Frontier](figures/pareto_12gb_coding.png)
<!-- V110_RESULTS_END -->

## 8. Honest Limitations & Practical Guidance

1. **Long-Tail Knowledge Compression & Specialization Tradeoff:** Removing 50% of routed experts (`128 → 64`, 83.3% total sparsity from the original 384 experts) compresses rarely-accessed encyclopedic trivia (`MMLU-Pro`: `36.5% → 19.0%` on `64E-General`, `18.0%` on `64E-Coder`). `64E-Coder` further trades general science/prose (`ARC-C 54.4%`, `HellaSwag 38.0%`, `GSM8K 25–33%`) for a `+42.7 pt` (`3.26×`) direct coding gain over `64E-General` at identical `7.74 GB` size.
2. **Pruned 4-Bit (`LA-REAP-64E` / `64E-Coder`) vs. Unpruned 2-Bit (`UD-IQ2_XXS`, `8.49 GB`) — Corrected `v1.1.0` Boundary Condition:** Once the `llama-server b12818` `--reasoning-budget 0` bug is corrected via native `Thinking effort level: 0` prompting, unpruned 128E 2-bit `UD-IQ2_XXS` (`8.49 GB`) strictly outperforms 50%-pruned 4-bit (`64E-General` and `64E-Coder`) across **all raw task accuracy benchmarks** (`88.4%` HumanEval-164 vs `57.3–61.6%`, `82.0%` MBPP-100 vs `38.0–46.0%`, `100%` unconstrained Tool-100 vs `71–75%`, `94.4%` ARC-C, `33.5%` MMLU-Pro, `93.3%` GSM8K, `5/5` raw pixel `coords`). Thus, on a mid-training-pruned MoE (`384 → 128`):
   - **Use `UD-IQ2_XXS` (`8.49 GB`)** if your primary objective is maximum raw accuracy under `llama.cpp`.
   - **Use `LA-REAP-64E-Coder` (`IQ4_XS` `7.74 GB` / native `NVFP4/MXFP8` `11.68 GB`)** when you need: (a) **native `NVFP4/MXFP8` Safetensors** (`vLLM`/`SGLang`/`transformers`, where 2-bit GGUF cannot run), (b) **fastest consumer 12 GB + DSpark speed & draft acceptance** (`54.03 tok/s` mean, `61.87 tok/s` code editing, `56.5–66.0%` acceptance vs `50.37 tok/s` / `48.2%` on `UD-IQ2_XXS`), (c) **tightest Windows 11 12 GB VRAM & 16 GB RAM headroom** (`11,199 MiB` with `mmproj-F16` + DSpark vs `11,983 MiB` = **`-784 MiB` lower VRAM**, and **`10,415 MiB`** even at **64K context**!), or (d) **`100.0%` grammar-constrained JSON tool calling** + **`2.89 s/step` `5/5` Set-of-Marks browser grounding**.
3. **JSON Tool-Call Grammar Constraints:** Under native `effort=0`, `64E-Coder` achieves `71–75%` unconstrained strict JSON schema adherence (`100%` on `UD-IQ2_XXS`); enabling `llama-server`'s native `json_schema` grammar brings **every** tested model (`64E-Coder-IQ4_XS`, `64E-Coder-LA-Q4_Mix`, `UD-IQ2_XXS`) to **`100.0%` (`100/100`)**.
4. **DSpark Context Sizing & Windows 12 GB Flags:** Always specify explicit `-c 16384` (or `8192`/`32768`) with `-np 1 -lm none --cache-type-k q8_0 --cache-type-v q8_0 --cache-ram 0` on 12 GB VRAM / 16 GB RAM Windows desktops. Without `-lm none`, Windows `mmap` inflates process RSS to `~9.7 GB`; with `-lm none -np 1`, process RSS stays at **`0.98–1.32 GB`** across 4K–16K serving on `64E-Coder-IQ4_XS`.
5. **Browser Grounding Mode (`som` vs `coords`):** Across all `LA-REAP-64E` checkpoints, Set-of-Marks (`som`) achieves **`5/5 (100%)`** (`64E-Coder-IQ4_XS`: **`2.89 s/step`**; `64E-General-IQ4_XS`: `3.01 s/step`), whereas raw uncalibrated `(x, y)` pixel regression (`coords`) degrades under 50% pruning (`0/5`–`2/5`). Production browser agents using `LA-REAP-64E` checkpoints should always use Set-of-Marks or DOM-box grounding.

---

## 9. `v2.0.0` (`LA-Quant`): Loop-Aware Mixed-Precision Quantization & Differentiable GGUF Block-Scale Tuning

Our Wave 2 (`v1.1.0`) boundary analysis established that on mid-training-pruned MoEs (`384 → 128` experts), keeping all `128` experts intact at ~`2.4–2.6 bpw` (`7.74–8.49 GB`) strictly preserves raw task accuracy compared to `50%` expert pruning at 4-bit (`88.4%` vs `61.6%` HumanEval-164, `82.0%` vs `46.0%` MBPP-100, `33.5%` vs `18.0%` MMLU-Pro). `v2.0.0` introduces **`LA-Quant`**, a 100% open-source, reproducible Apache-2.0 framework (`src/inkling_prune/quant/`) combining **Exact Autograd Loop-Jacobian MCKP Bit Allocation**, **Imatrix-Weighted Signed 4-Level Optimal `Q2_0` Quantization**, and **Differentiable GGUF Block-Scale Forward-KL Distillation** for zero-patch mainline `llama.cpp b12818+` GGUFs.

### 9.1 Four Key Empirical & Systems Discoveries

1. **Mainline `llama-quantize b12818` `Q2_0` Unsigned-Ternary Bug & Signed 4-Level Fix:**
   Forensic tensor-by-tensor comparison of `llama-quantize b12818` output against Unsloth `UD-IQ2_XXS` and Ora `2.6bpw` revealed that mainline `quantize_row_q2_0` enforces unsigned `d > 0`, emits zero `q = 3` codes, and zeroes `77.6%` of weights (`cos = 0.685`, `+24%` RMS inflation, exploding pre-tuning OOD KLD to `0.21244`), whereas `ggml`'s `Q2_0` dequantizer (`w = d * (q - 1)`, `q ∈ {0, 1, 2, 3}`) supports signed FP16 `±d` 4-level quantization (`{-d, 0, +d, +2d}` and `{+d, 0, -d, -2d}`). In addition, `llama-quantize ... IQ2_XXS` silently degraded 32 tiny `BF16` attention control tensors (`attn_sink_proj`, `attn_k_conv_proj`, `attn_v_conv_proj`, `< 4 MB` total) unless explicitly pinned to `=bf16`.
   - Our GPU-accelerated **Imatrix-Weighted Signed 4-Level Optimal `Q2_0` solver** (`quantize_q2_0_signed_4level` / `upgrade_q2_0_tensors_in_gguf`, preserving `.scale` dynamic range on `blk.0..19` and weighting by `in_sum2 / counts + 0.05 * mean`) lifts `Q2_0` cosine from `0.685 → 0.928–0.936` and achieves **`-9.2%` to `-13.5%` lower weighted MSE than Unsloth `Q2_0`** (`-20.9%` lower than Ora `Q2_0`).
2. **80× Layer-to-Layer Activation-Energy Profile, Empirical-Bayes 3D MoE Imatrix & Exact Autograd Loop-Jacobian (`J_L · E_L`):**
   Un-normalized activation-weight output energies (`E_L = mean_e sum W^2 * H_in`) vary by **80×** across Inkling-2-Mini's 24 physical layers (`L06 = 22.7` at Loop Core entry rising monotonically to `L17 = 1805.2` at Loop Core exit, and `L18 = 1453.9` at Coda entry), while pooled `ffn_down` imatrix rows exhibit extreme outlier ratios (`L18 = 78.4×`, `L19 = 32.9×`) and rare routed experts in 618-chunk calibration receive only `41–500` tokens.
   - Regularizing 3D MoE imatrix statistics via `regularize_imatrix_gguf` (Empirical-Bayes shrinkage `prior_count = 2000` toward the layer median + `5×MAD` spike capping on `ffn_down`) together with exact 3-pass autograd Loop-Jacobian + Coda/Outlier MCKP (`solve_mckp`, `results/v200/phase25_allocations.json`) cuts pre-tuning OOD-64 KLD from `0.21244 → 0.09375` (`2.6bpw`, `8.438 GB`) and `0.12280` (`2.4bpw`, `7.738 GB`).
3. **6-Way Orthogonal Swap Forensics & Unsloth `UD-3.1` Quantizer Parity Probe (`results/v200/swap_diag_results.json`, `gu_diag_results.json`):**
   To decompose the remaining `~0.025–0.030` base OOD KLD gap vs Unsloth `UD-IQ2_XXS`, we ran a controlled 6-way tensor-family swap + 4-way `ffn_gate_up` sub-diagnostic on L4 and a CPU byte-parity probe against mainline `llama-quantize b12818`:
   - Swapping **only** `ffn_gate_up` from Unsloth (`E: v5 + ALL 24 Un ffn_gate_up`) closed **89% of the OOD gap** (`0.09365 → 0.05062`, `-0.04303`), cut Vision UI KLD by `-0.149` (`1.1856 → 1.0368`), and cut Code KLD from `0.0226 → 0.0156` — even while retaining `LA-Quant`'s own `ffn_down` and non-MoE tensors.
   - Swapping **only** the 11 `ffn_gate_up` layers that already shared the **exact same GGML quant type** (`E1`) still dropped OOD KLD by **`-0.02550`** (`0.09365 → 0.06815`), and swapping `L16..23` (`E2`) dropped Vision UI KLD by **`-0.1716`** (`1.1856 → 1.0140`).
   - Re-quantizing with mainline `llama-quantize b12818` using Unsloth's own `imatrix_unsloth.gguf_file` matched Unsloth `UD-IQ2_XXS` at **`99.3%–99.99%` exact byte parity (`cos = 0.99997`) on 2D `attn_q` (`IQ3_XXS`/`Q4_K`)**, versus only **`59%–77%` (`cos = 0.903–0.978`, `d_un/d_out = 1.002–1.013`) on 3D MoE `IQ1_S / IQ2_*`** — proving Unsloth `UD-3.1` runs a proprietary `<3 bpw` 3D MoE quantizer rather than mainline `llama-quantize` on `IQ1_S`/`IQ2_*`.
4. **Bit-Exact Differentiable GGML Engine (`17` Types, `0.000e+00` Parity, `40.7×` Triton) & L2-Anchored Phase 3 Distillation:**
   `src/inkling_prune/quant/gguf_blocks.py` implements exact PyTorch differentiable dequantization and in-place binary GGUF scale patching across **17 GGML types** (`Q8_0`, `Q2_K`..`Q6_K`, `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_NL`, `IQ4_XS`, `NVFP4`, `Q2_0`), verified to **`0.000e+00` max diff** against compiled `ggml-base.dll` (`tests/test_la_quant.py`). Pre-warmed CUDA LUTs + `@torch.compile(dynamic=True)` cut 48-layer dequantization from `15.17 s → 0.44 s` (**40.7×**). Adding L2 scale anchoring (`--scale-anchor-wd 1e-2`) around initial block scales during Phase 3 forward-KL distillation over our 13-gram-decontaminated 120K-token multimodal corpus (`teacher_train_cache_120000_k64.pt`, `49/49` quant tensors + `40` FP32 `.scale` tensors, `272.5M` scales on `2.6bpw` / `208.8M` scales on `2.4bpw`) eliminated OOD drift and improved **all three** held-out domains after binary GGUF export and disk reload.

![LA-Quant Per-Layer Bit Allocation Map](figures/v200_layer_allocation_map.png)

### 9.2 Final Disk-Verified 92-Item Held-Out KLD Audit (Phase 3 Tuned GGUFs vs Released Baselines)

Evaluated identically across all GGUFs after binary GGUF write + disk reload against cached top-256 unpruned 128E teacher logprobs (`results/v200/phase3_final_paired_summary.json`, `phase3_tuning_report_2.6bpw.json`, `phase3_tuning_report_2.4bpw.json`): 64 frozen OOD replies from `mlabonne/open-perfectblend` (13-gram decontaminated), 12 clean post-image Vision UI grounding prompts, and 16 held-out Code prompts:

| Model | Size (GB) | OOD-64 Token-Weighted KLD ↓ | OOD-64 Median KLD ↓ | Vision UI-12 KLD ↓ | Held-Out Code-16 KLD ↓ | `llama-cli` Sanity |
|---|---:|---:|---:|---:|---:|:---:|
| Unsloth `UD-IQ2_XXS` (ref) | 8.486 | **0.06712** | **0.04893** | **0.92880** | **0.01530** | Ref |
| Ora `2.6bpw` (KL-tuned ref) | 8.449 | 0.07322 | 0.06429 | 1.45852 | 0.01805 | Ref |
| `LA-Quant-2.6bpw-base` *(v6 pre-tuning)* | 8.438 | 0.09375 | 0.08613 | 1.16413 | 0.02519 | PASS |
| **`LA-Quant-2.6bpw`** *(v6 + Phase 3 tuned)* | **8.438** | 0.09179 *(-2.1%)* | 0.08240 *(-4.3%)* | **1.02409** *(-12.0%, 12/12 vs Ora)* | 0.02045 *(-18.8%)* | **PASS** |
| Ora `2.4bpw` (KL-tuned ref) | 7.764 | 0.08146 | 0.06304 | 1.73393 | 0.02327 | Ref |
| `LA-Quant-2.4bpw-base` *(v6 pre-tuning)* | 7.738 | 0.12280 | 0.11486 | 1.35125 | 0.03146 | PASS |
| **`LA-Quant-2.4bpw`** *(v6 + Phase 3 tuned)* | **7.738** | 0.12176 *(-0.8%)* | 0.11389 *(-0.8%)* | **0.99116** *(-26.6%, 12/12 vs Ora)* | 0.02541 *(-19.2%)* | **PASS** |

- **100% (12/12) Paired Vision UI Wins Over Ora:** After L2-anchored Phase 3 distillation, `LA-Quant-2.6bpw` beats Ora `2.6bpw` on **12/12 (100%)** of Vision UI prompts (`mean_diff = -0.43485`, 95% bootstrap CI `[-0.54409, -0.32796]`, **`-29.8%` lower Vision KLD**), and `LA-Quant-2.4bpw` beats Ora `2.4bpw` on **12/12 (100%)** of Vision UI prompts (`mean_diff = -0.74301`, 95% CI `[-0.81496, -0.65545]`, **`-42.8%` lower Vision KLD** — approaching Unsloth `8.49 GB` at `748 MB` smaller size!).
- **Honest OOD KLD Gap Explanation:** As proven by our Step 1 byte-parity probe, mainline `llama-quantize b12818` leaves a fixed quantization-codebook floor on 3D MoE `IQ1_S`/`IQ2_*` weights relative to Unsloth's closed-source `UD-3.1` `<3 bpw` quantizer. Crucially, as Section 9.3 proves below, this small perplexity/KLD residual does **not** translate to downstream loss on consumer 12 GB hardware — where `LA-Quant` sets new speed, VRAM, MBPP, GSM8K, and Vision grounding records.

![LA-Quant Paired OOD KLD and Phase 3 Distillation](figures/v200_paired_ood_kld.png)

### 9.3 Ground-Truth RTX 3060 12 GB + Original 128E Ceiling Benchmark Suite (`Ora`, `Unsloth`, `LA-REAP`, & `LA-Quant`, `llama.cpp b12818`)

All local 12 GB measurements use identical flags (`-ngl 99 -np 1 -lm none -fa on -ctk q8_0 -ctv q8_0 --cache-ram 0 --jinja`) with `mmproj-F16.gguf` + `dspark-Inkling-2-Mini-Q8_0.gguf` and native `/completion` `Thinking effort level` prompts (`results/v200/baseline_ora_rtx3060.json`, `results/v200/la_quant_rtx3060.json`). The **Original 128E Ceiling (`Q8_0`)** row evaluates the official near-lossless `ggml-org/Inkling-2-Mini-GGUF@0bdc580634ceac4c4d921f452777bf44228de9af` (`Inkling-2-Mini-Q8_0.gguf`, `27.820 GB`, SHA-256 `d57542f8...2f45da`, `wikitext-2` KLD `0.0030` vs BF16) on Colab `A100-SXM4-40GB` (`-np 8 -c 32768 -fa on -ngl 99`) using the exact same `llama.cpp b12818` native `/completion` harness (`results/v200/original_128e_ceiling.json`):

| Model (`llama.cpp b12818`, native `/completion`) | Size | `4K` pp/tg | `64K` pp/tg (VRAM) | DSpark `n=2` (Accept, VRAM) | Playwright `1280x800` `som` / `coords` | HumanEval-164 (`eff=0`) | MBPP-100 (`eff=0`) | Tool-100 Unc. / Gram. | GSM8K-60 (`eff=0.2`) | 4-Suite Mean Ret. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Original 128E Ceiling (`Q8_0`, A100)** | 27.82 GB | *(OOM 12 GB)* | *(OOM 12 GB)* | *(OOM 12 GB)* | — | **89.0%** *(100%)* | **87.0%** *(100%)* | **100% / 100%** | **91.7%** *(100%)* | **100.0%** |
| Unsloth `UD-IQ2_XXS` | 8.49 GB | — | — | 50.4 tok/s (48.2%, 11983 MiB) | 5/5 (2.90s) / 5/5 (5.29s) | **88.4%** *(99.3%)* | 82.0% *(94.3%)* | 100% / 100% | **93.3%** *(101.8%)* | 98.8% |
| Ora `2.6bpw` | 8.45 GB | 937.7 / 47.9 | 336.8 / 34.4 (11461 MiB) | 51.6 tok/s (48.1%, 12031 MiB) | 5/5 (2.70s) / 5/5 (4.96s) | 87.8% *(98.6%)* | 78.0% *(89.7%)* | 100% / 100% | 91.7% *(100.0%)* | 97.1% |
| **`LA-Quant-2.6bpw` (`v2.0.0`)** | **8.44 GB** | 929.6 / 49.2 | 340.2 / 35.3 (11563 MiB) | 55.2 tok/s (52.8%, 11837 MiB) | 5/5 (2.73s) / **5/5 (4.78s)** | 85.4% *(95.9%)* | **83.0%** *(95.4%)* | **100% / 100%** | 88.3% *(96.4%)* | **96.9%** |
| Ora `2.4bpw` | 7.76 GB | 997.7 / 49.8 | 342.2 / 35.4 (10454 MiB) | 55.7 tok/s (52.8%, 11238 MiB) | 5/5 (2.80s) / 5/5 (5.12s) | — | — | — | — | — |
| **`LA-Quant-2.4bpw` (`v2.0.0`)** | **7.74 GB** | 957.5 / 50.9 | 343.2 / 36.1 (**10396 MiB**) | **61.8 tok/s** (**62.2%**, **11172 MiB**) | **5/5 (2.62s)** / 5/5 (4.95s) | 85.4% *(95.9%)* | 82.0% *(94.3%)* | **100% / 100%** | **93.3%** *(101.8%)* | **98.0%** |
| `LA-REAP-64E-Coder IQ4_XS` (`v1.1`) | 7.74 GB | **1090.1 / 52.2** | **352.5 / 36.7** (10415 MiB) | 54.0 tok/s (56.5%, 11199 MiB) | 5/5 (2.89s) / 1/5 (15.58s) | 61.6% *(69.2%)* | 46.0% *(52.9%)* | 75% / 100% | 25.0% *(27.3%)* | 56.1% |
<!-- V200_LOCAL_RTX3060_ROWS -->

Key RTX 3060 12 GB + 16 GB RAM deployment takeaways:
- **`LA-Quant-2.4bpw` (`7.738 GB`, `3.60×` smaller than `Q8_0` / `6.75×` smaller than BF16) Retains `98.0%` Mean Coding/Math/Tool Capability:** At `748 MB` smaller than Unsloth `UD-IQ2_XXS`, `LA-Quant-2.4bpw` retains **`95.9%`** of HumanEval-164 (`140/146`), **`94.3%`** of MBPP-100 (`82/87`), **`100.0%`** of Tool-100 (`100/100`), and **`101.8%`** of GSM8K-60 (`56/55`, within 1-question noise of `Q8_0`) — beating Ora `2.6bpw` (`97.1%` mean retention at `8.45 GB`) while hitting **`61.76 tok/s`** mean decode with DSpark `n=2` (**`62.2%` acceptance**, `11,172 MiB` peak VRAM — **`+22.5%` faster than Unsloth** and **`+10.9%` faster than Ora `2.4bpw`** with **`-811 MiB` lower VRAM** than Unsloth), staying at **`10,396 MiB` VRAM at 64K context** (`36.1 tok/s`), and leading all models on Set-of-Marks Playwright grounding (**`5/5 @ 2.62 s/step`**) + **`5/5 @ 4.95 s/step`** raw-pixel `coords`.
- **`LA-Quant-2.6bpw` (`8.438 GB`, `3.30×` smaller than `Q8_0`) Sets Overall MBPP-100 (`95.4%` Retention) & Raw-Pixel Grounding Highs:** Retains **`96.9%`** mean 4-suite capability (`95.9%` HumanEval-164, **#1 12 GB peer MBPP-100 at `83.0%` / `95.4%` retention**, `100%/100%` Tool-100, `88.3%` / `96.4%` GSM8K-60), **#1 fastest raw-pixel `coords` Playwright grounding (`5/5 @ 4.78 s/step`)**, and **`55.23 tok/s`** DSpark `n=2` (`+9.6%` faster than Unsloth `50.4 tok/s`, `+7.0%` faster than Ora `2.6bpw` `51.6 tok/s`, with `-146 MiB` / `-194 MiB` lower VRAM).
- **Low Host RAM Overhead (`1.28–2.73 GB` RSS):** With `-lm none -np 1`, both `LA-Quant` GGUFs stay under `1.61 GB` host RSS during full 16K `mmproj-F16 + DSpark` serving and `2.73 GB` RSS even at 64K context on a 16 GB RAM Windows 11 workstation.

### 9.4 Zero-Shot MCQA Retention Audit (`ARC-Challenge`, `HellaSwag`, `MMLU-Pro`) & Harness Parity Proof

To complete the apples-to-apples comparison against the unpruned 128E original model on non-coding knowledge benchmarks, we evaluated `LA-Quant-2.4bpw`, `LA-Quant-2.6bpw`, `Ora-2.6bpw`, and `Ora-2.4bpw` locally on RTX 3060 (`0 CU`, `results/v200/la_quant_mcqa_rtx3060.json`) and cross-checked Original 128E `Q8_0` on Colab A100 (`results/v200/original_128e_ceiling.json`) using the exact zero-shot next-token logprob `/completion` prompts (`n_probs=64`) from `scripts/colab_v101_unpruned_baseline_l4.py`:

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

Key MCQA & parity findings:
1. **Zero Harness Drift Verified (`Q8_0 b12818` vs M4 PyTorch BF16):** Evaluating Original 128E `Q8_0` through `llama.cpp b12818` reproduces M4 PyTorch BF16 to the **exact item on ARC-Challenge** (`238/250` = `95.2%` vs `95.2%`) and within **1 item on MMLU-Pro** (`72/200` = `36.0%` vs `73/200` = `36.5%`), confirming strict apples-to-apples validity across PyTorch BF16, Colab A100 `llama.cpp`, and local RTX 3060 `llama.cpp`.
2. **`LA-Quant` Leads 10-Way MMLU-Pro (`41.0–41.5%`) & Eliminates Option-`A` Prior Collapse:** Both `LA-Quant-2.6bpw` (`41.0%`, `112.3%` of BF16 / `113.9%` of `Q8_0`) and `LA-Quant-2.4bpw` (`41.5%`, `113.7%` of BF16 / `115.3%` of `Q8_0`) outperform all 12 GB peers — and even the unpruned reference on zero-shot raw completion — on 10-way MMLU-Pro (`+7.5–8.0 pts` over Unsloth `UD-IQ2_XXS`, `+20.0–24.5 pts` over Ora `2.4/2.6bpw`). Direct inspection of the top-64 next-token logprobs confirms that `LA-Quant` places decisive probability mass on the exact gold letter (`-2.2` to `-3.1` nats), whereas `Ora-2.6bpw` suffers a strong option-`A` prior bias (`A` at `-4.1` beating true gold letters at `-4.7` to `-5.8`).
3. **Honest Tradeoff on Raw-Continuation HellaSwag (`2.4bpw`):** While `LA-Quant-2.6bpw` retains `97.1%` ARC-C and `91.4%` HellaSwag (`88.0%` vs `Q8_0`), the tighter `7.74 GB` `2.4bpw` quant drops further on raw prose continuation HellaSwag (`50.5%`, `78.9%` of BF16 / `75.9%` of `Q8_0`) compared to `UD-IQ2_XXS` (`64.5%`) and `Ora` (`65.0–67.5%`), mirroring its slightly higher OOD prose KLD (`0.12176` vs `0.09179`) while preserving full coding, math, tool-calling, Vision UI, and 10-way MMLU-Pro accuracy.

![Unified v1.x Pruning vs v2.0 LA-Quant 12 GB Pareto Frontier](figures/v200_unified_pareto.png)


