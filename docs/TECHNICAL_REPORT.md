# Loop-Aware REAP (LA-REAP): Making Inkling 2 Mini 100% VRAM-Native on 12 GB GPUs

**Author:** Muhammad Saim (`x_aci@hotmail.com`)
**Repository:** `https://github.com/saim-x/inkling-prune`
**Base Model:** `thinkingmachines/Inkling-2-Mini` (`c9d028302cd0f035fdf8e7e91f089a4ce94d2195`)

## 1. Motivation

Thinking Machines Lab's Inkling 2 Mini is a 26.4B multimodal looped Mixture-of-Experts (MoE) model with 24 physical layers (`core_start=6`, `core_end=18`, `num_passes=3` → 48 logical layer visits per token) and 128 routed experts (`top-8` active). Because 92.6% of its parameters reside in routed experts, running unpruned 4-bit GGUFs on a 12 GB GPU requires offloading half the model to host RAM (~14 GB RAM), throttling decode to ~22 tok/s and causing DSpark speculative decoding to regress in net throughput.

## 2. Method: Loop-Aware REAP (LA-REAP)

1. **Pass-Stratified Saliency ($p \in \{0, 1, 2\}$):** For looped core layers $l \in [6, 17]$, LA-REAP tracks per-pass weighted activation norms $A_{l,j}^{(p)} = \sum_{t} g_{l,j}^{(p)}(t) \|f_{l,j}^{(p)}(t)\|_2$, normalizes per pass, and combines peak pass necessity with pass-weighted mean:
   $$S_{l,j}^{\text{LA-REAP}} = \alpha \max_p \tilde{S}_{l,j}^{(p)} + (1 - \alpha) \sum_p w_p \tilde{S}_{l,j}^{(p)}$$
2. **Multimodal Vision-Floor Protection:** Reserves a top-$m$ vision-critical expert quota in Prelude layers `0..5` during calibration so visual patch routing stays intact.
3. **Lossless Direct NVFP4/MXFP8 Slicing:** Slices `gate.weight`, `gate.bias`, and per-expert NVFP4/MXFP8 weights and scales directly along axis 0 while preserving scalar `outer_scale_denominator` tensors verbatim.
4. **Tier-1 Router & Cross-Pass Gate Healing:** Freezes all expert/attention/embedding/vision parameters and distills only routing gates + cross-pass residual queries via forward KL against cached teacher top-64 logprobs.
5. **Loop-Aware Mixed-Precision GGUF (`LA-Q4_Mix`):** Allocates higher precision (`Q4_K`/`Q5_K`) to 3× loop core layers (`blk.6..17`) and coda (`blk.20..23`) and `IQ4_XS` to 1× prelude/early-coda layers (`blk.0..5, 18..19`).

## 3. Experimental Results

> Verified M4–M6b results will be auto-populated here from raw JSON logs in `results/` upon completion of the Wave 1 evaluation runs.
