# Hardware Deployment Guide — RTX 3060 12 GB + 16 GB RAM

This guide covers running `Inkling-2-Mini-LA-REAP-64E-LA-Q4_Mix.gguf` **100% natively in 12 GB VRAM** with **< 3 GB host RAM**, vision intact (`mmproj-F16.gguf`), and **DSpark speculative decoding unlocked**.

## Windows 11 Quickstart (PowerShell)

1. Download the verified GGUF, vision projector, and DSpark drafter onto a drive with ample free space (e.g., `D:`):
   ```powershell
   hf download saimcodes/Inkling-2-Mini-LA-REAP-64E-GGUF `
     Inkling-2-Mini-LA-REAP-64E-LA-Q4_Mix.gguf `
     mmproj-F16.gguf `
     dspark-Inkling-2-Mini-Q8_0.gguf `
     --local-dir D:\models\Inkling-2-Mini-LA-REAP-64E-GGUF
   ```
2. Launch `llama-server` using `scripts/run_3060_12gb.ps1`:
   ```powershell
   .\scripts\run_3060_12gb.ps1 -ModelDir D:\models\Inkling-2-Mini-LA-REAP-64E-GGUF
   ```

## Critical Flags for 12 GB VRAM + 16 GB RAM

- `-ngl 99`: Keep 100% of layers in VRAM (zero CPU offload).
- `-fa on --cache-type-k q8_0 --cache-type-v q8_0`: Compact quantized KV cache supporting 16K–32K+ context inside 12 GB VRAM.
- `--cache-ram 0`: Prevents host RAM creep during long multi-screenshot agent sessions on 16 GB RAM desktops.
- `--jinja`: Ensures accurate Inkling 2 chat and tool-calling formatting.
