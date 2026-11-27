# Reproducibility & Compute Provenance Log

- **Author:** Muhammad Saim (`x_aci@hotmail.com`)
- **Upstream Model:** `thinkingmachines/Inkling-2-Mini`
- **Upstream Commit SHA:** `c9d028302cd0f035fdf8e7e91f089a4ce94d2195`
- **Random Seed:** `42`

## Pinned Dependencies & Toolchains

- Python environment pinned via `uv.lock` (`pyproject.toml`).
- `llama.cpp` pinned commit SHA: *(recorded automatically during M5 Colab GGUF build)*.

## Colab Compute-Unit Accounting

| Milestone | Accelerator | Duration | Est. Compute Units | Notes |
|---|---|---:|---:|---|
| M0–M3 | Local CPU | — | 0.00 | Scaffolding, synthetic fixtures, unit + E2E tests |
| M4 | Colab A100 | Pending | Pending | LA-REAP profiling, ablations, slicing, KLD |
| M5 | Colab A100 / L4 | Pending | Pending | Tier-1 healing, evals, pinned GGUF/imatrix/LA-Q4_Mix |
| M6a | Colab T4 / L4 | Pending | Pending | Automated GGUF + Vision + DSpark smoke |
| M6b | Local RTX 3060 12 GB | Pending | 0.00 | Ground-truth 12 GB VRAM / 16 GB RAM + Playwright |
