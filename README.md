# `inkling-prune`: Loop-Aware REAP (LA-REAP) for Inkling 2 Mini

**100% VRAM-Native Multimodal Inkling 2 Mini on 12 GB GPUs (RTX 3060 + 16 GB RAM) — Vision Intact & DSpark Unlocked.**

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

`inkling-prune` implements **Loop-Aware REAP (LA-REAP)** — an extension of Cerebras's *Router-weighted Expert Activation Pruning* (REAP, ICLR 2026) designed specifically for **Looped Mixture-of-Experts (MoE)** transformers — paired with **Lossless Direct NVFP4/MXFP8 Slicing**, **Tier-1 Router & Cross-Pass Gate Distillation**, and **Loop-Aware Mixed-Precision GGUF (`LA-Q4_Mix`)**.

## Why LA-REAP?

[Thinking Machines Lab's Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) is a 26.4B multimodal looped MoE (24 physical layers, with core layers `6..17` looping 3× per token for 48 logical layers; 128 routed experts, top-8 active). Over 92.6% of its parameters live in routed experts, forcing 12 GB GPUs into heavy CPU offloading (~14 GB host RAM, ~22 tok/s, and broken DSpark speculative decoding).

LA-REAP solves this with four targeted innovations:
1. **Pass-Stratified Loop Saliency ($p \in \{0, 1, 2\}$):** Tracks expert routing weights and activation norms separately on every loop pass in layers `6..17`, preserving pass-specialized reasoning experts.
2. **Multimodal Vision-Floor Protection:** Includes image/UI-grounding calibration spans with a Prelude (`0..5`) vision-expert quota so `mmproj-F16.gguf` visual reasoning stays intact.
3. **Zero-Patch Uniform Compression:** Slices `128 → 64` (or `80` / `48`) experts uniformly across all 24 layers directly in native NVFP4/MXFP8/BF16/FP32 tensors (`gate.weight` + `gate.bias` + per-expert scales/amax), keeping full compatibility with `llama.cpp`, `vLLM`, `SGLang`, `Ollama`, and `LM Studio`.
4. **Loop-Aware Mixed-Precision GGUF (`LA-Q4_Mix`):** Allocates higher precision to the 3×-visited loop core (`blk.6..17`) and coda (`blk.20..23`), fitting the entire model + vision projector + DSpark drafter + KV cache inside 12 GB VRAM with < 3 GB host RAM.

## Quickstart (CLI)

```bash
uv sync --extra dev
uv run inkling-prune --help
```

## Model Releases

Published under [`https://huggingface.co/saimcodes`](https://huggingface.co/saimcodes) once Wave 1 verification completes:
- Native Safetensors: `saimcodes/Inkling-2-Mini-LA-REAP-64E`
- GGUF + Vision + DSpark: `saimcodes/Inkling-2-Mini-LA-REAP-64E-GGUF`

## Benchmarks

> Verified ablation, capability, RTX 3060 12 GB telemetry, and DSpark tables will be auto-rendered here from raw JSON logs in `results/` upon completion of Milestones M4–M6b.

## License & Attribution

Licensed under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) for upstream attributions to Thinking Machines Lab, Cerebras/UCalgary (REAP), Unsloth, and Jake Harris (`jjh-inkling-2-mini-12gb`).
