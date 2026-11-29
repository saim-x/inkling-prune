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
   # Flagship LA-Q4_Mix (8.86 GB):
   .\scripts\run_3060_12gb.ps1 -ModelDir D:\models\Inkling-2-Mini-LA-REAP-64E-GGUF

   # Recommended for Windows 11 desktops with Chrome/IDE open (IQ4_XS, 7.74 GB — 50.94 tok/s DSpark, 1.29 GB Host RAM, 3.01 s/step 1280x800 Playwright SoM):
   .\scripts\run_3060_12gb.ps1 -ModelDir D:\models\Inkling-2-Mini-LA-REAP-64E-GGUF -Quant IQ4_XS
   ```

## Choosing Between `LA-Q4_Mix` (8.86 GB) and `IQ4_XS` (7.74 GB) on 12 GB GPUs

| Preset | GGUF Size | `llama-server + mmproj` (`no_draft`) | `+ DSpark (draft_max=2)` | Peak Host RSS | Playwright `1280x800` SoM |
|---|---:|---:|---:|---:|---:|
| **`IQ4_XS` (Windows 11 Recommended)** | **7.74 GB** | **48.7 tok/s** (`10,201 MiB` VRAM) | **50.9 tok/s** (`11,780 MiB`* VRAM, `55.3%` accept) | **1.07–1.29 GB** | **5/5 (100%) @ 3.01 s/step** |
| **`LA-Q4_Mix` (Max Loop-Core Precision)** | 8.86 GB | 42.1 tok/s (`10,673 MiB` VRAM) | 46.6 tok/s (`12,047 MiB`* VRAM, `51.6%` accept) | 1.24–1.47 GB | **5/5 (100%) @ 15.48 s/step** |

*\*Includes `~546 MiB` Windows 11 DWM desktop idle VRAM (`llama-server` itself uses `~11,234 MiB ≤ 11,400 MiB` on `IQ4_XS`). On Linux headless servers without desktop VRAM overhead, `LA-Q4_Mix` also stays comfortably under `11.5 GB`.*

## Critical Flags for 12 GB VRAM + 16 GB RAM

- `-ngl 99`: Keep 100% of layers in VRAM (zero CPU offload).
- `-np 1`: Single desktop slot (avoids `llama-server`'s default 4-slot KV & compute buffer over-allocation on 12 GB GPUs).
- `-lm none`: Disables Windows `mmap` working-set inflation (`llama.cpp b12818+`), keeping actual process Host RAM under **2 GB** on 16 GB RAM desktops instead of mapping the 8.86 GB GGUF into the OS working set.
- `-fa on --cache-type-k q8_0 --cache-type-v q8_0`: Compact quantized KV cache supporting 16K–64K context inside 12 GB VRAM.
- `--cache-ram 0`: Prevents host RAM creep during long multi-screenshot agent sessions on 16 GB RAM desktops.
- `--jinja`: Ensures accurate Inkling 2 chat and tool-calling formatting.
