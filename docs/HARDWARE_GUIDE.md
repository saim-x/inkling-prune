# Hardware Deployment Guide — RTX 3060 12 GB + 16 GB RAM

This guide covers running `Inkling-2-Mini-LA-REAP-64E-Coder-IQ4_XS.gguf` (`v1.1.0` specialist) and `Inkling-2-Mini-LA-REAP-64E` (`v1.0.0` general) **100% natively in 12 GB VRAM** with **< 1.6 GB host RAM**, vision intact (`mmproj-F16.gguf`), and **DSpark speculative decoding unlocked**.

## Windows 11 Quickstart (`LA-REAP-64E-Coder-IQ4_XS`, PowerShell)

1. Download the verified GGUF, vision projector, and DSpark drafter onto a drive with ample free space (e.g., `D:`):
   ```powershell
   hf download saimcodes/Inkling-2-Mini-LA-REAP-64E-Coder-GGUF `
     Inkling-2-Mini-LA-REAP-64E-Coder-IQ4_XS.gguf `
     mmproj-F16.gguf `
     dspark-Inkling-2-Mini-Q8_0.gguf `
     --local-dir D:\models\Inkling-2-Mini-LA-REAP-64E-Coder-GGUF
   ```
2. Launch `llama-server` (`b12818+`) with `11,199 MiB` peak GPU VRAM, `1.29 GB` host RAM, and `54.0 tok/s` mean DSpark (`61.9 tok/s` code editing with `--spec-draft-n-max 3`):
   ```powershell
   llama-server `
     -m D:\models\Inkling-2-Mini-LA-REAP-64E-Coder-GGUF\Inkling-2-Mini-LA-REAP-64E-Coder-IQ4_XS.gguf `
     --mmproj D:\models\Inkling-2-Mini-LA-REAP-64E-Coder-GGUF\mmproj-F16.gguf `
     --model-draft D:\models\Inkling-2-Mini-LA-REAP-64E-Coder-GGUF\dspark-Inkling-2-Mini-Q8_0.gguf `
     --spec-type draft-dspark --spec-draft-n-max 2 -ngld 99 `
     -ngl 99 -np 1 -lm none -fa on -c 16384 `
     --cache-type-k q8_0 --cache-type-v q8_0 `
     --cache-ram 0 --jinja --port 8080
   ```
   *(For Wave 1 General `LA-REAP-64E`, use `.\scripts\run_3060_12gb.ps1 -ModelDir D:\models\Inkling-2-Mini-LA-REAP-64E-GGUF -Quant IQ4_XS`.)*

## Choosing Your 12 GB GPU Preset

| Preset | GGUF Size | `llama-server + mmproj` (`no_draft`) | `+ DSpark (draft_max=2)` | Peak Host RSS | Playwright `1280x800` SoM |
|---|---:|---:|---:|---:|---:|
| **`64E-Coder IQ4_XS` (v1.1.0 Fastest 12 GB)** | **7.74 GB** | **51.5 tok/s** (`9,763 MiB` VRAM) | **54.0 tok/s** (`11,199 MiB`* VRAM, `56.5%` accept; **`61.9 tok/s`** edit @ `n-max=3`) | **1.07–1.29 GB** | **5/5 (100%) @ 2.89 s/step** |
| **`64E-General IQ4_XS` (v1.0.0 General)** | 7.74 GB | 48.7 tok/s (`10,201 MiB` VRAM) | 50.9 tok/s (`11,780 MiB`* VRAM, `55.3%` accept) | 1.07–1.29 GB | **5/5 (100%) @ 3.01 s/step** |
| **`64E-General LA-Q4_Mix` (Core 4/5-bit)** | 8.86 GB | 42.1 tok/s (`10,673 MiB` VRAM) | 46.6 tok/s (`12,047 MiB`* VRAM, `51.6%` accept) | 1.24–1.47 GB | **5/5 (100%) @ 15.48 s/step** |
| *Ref: Unpruned 128E `UD-IQ2_XXS` (2-bit)* | *8.49 GB* | *47.3 tok/s (`10,744 MiB` VRAM)* | *50.4 tok/s (`11,983 MiB`* VRAM, `48.2%` accept)* | *1.50–1.60 GB* | *5/5 (100%) @ 2.90 s/step* |
| *Ref: Unpruned 128E `Ora 2.6bpw` (2.6-bit)* | *8.45 GB* | *47.4 tok/s (`10,797 MiB` VRAM)* | *51.6 tok/s (`12,031 MiB`* VRAM, `48.1%` accept)* | *1.38–1.59 GB* | *5/5 (100%) @ 2.70 s/step (`coords`: 5/5 @ 4.96s)* |
| *Ref: Unpruned 128E `Ora 2.4bpw` (2.4-bit)* | *7.76 GB* | *49.0 tok/s (`9,802 MiB` VRAM)* | ***55.7 tok/s** (`11,238 MiB`* VRAM, `52.8%` accept)* | *1.32–1.53 GB* | *5/5 (100%) @ 2.80 s/step (`coords`: 5/5 @ 5.12s)* |
| **`v2.0.0` `LA-Quant 2.6bpw / 2.4bpw` *(Staging)*** | **8.44 / 7.74 GB** | *100% VRAM-native (`b12818+`, zero patches)* | *DSpark + `mmproj-F16` + 64K ctx verified* | *< 1.6 GB (`-lm none`)* | *Vision KLD -13.6% / -18.6% vs Ora pre-tuning* |

*\*Includes Windows 11 DWM desktop idle VRAM (`~546–910 MiB`). On `64E-Coder-IQ4_XS`, even **64K context (`llama-bench -d 65536`)** uses only **`10,415 MiB` VRAM** (`1.87 GB` free inside 12 GB!). On Linux headless servers without desktop VRAM overhead, `LA-Q4_Mix` also stays comfortably under `11.5 GB`.*

## Critical Flags for 12 GB VRAM + 16 GB RAM

- `-ngl 99`: Keep 100% of layers in VRAM (zero CPU offload).
- `-np 1`: Single desktop slot (avoids `llama-server`'s default 4-slot KV & compute buffer over-allocation on 12 GB GPUs).
- `-lm none`: Disables Windows `mmap` working-set inflation (`llama.cpp b12818+`), keeping actual process Host RAM under **1.5 GB** on 16 GB RAM desktops instead of mapping the 7.7–8.9 GB GGUF into the OS working set.
- `-fa on --cache-type-k q8_0 --cache-type-v q8_0`: Compact quantized KV cache supporting 16K–64K context inside 12 GB VRAM.
- `--cache-ram 0`: Prevents host RAM creep during long multi-screenshot agent sessions on 16 GB RAM desktops.
- `--jinja`: Ensures accurate Inkling 2 chat and tool-calling formatting.
- **Direct Effort (`effort=0`) Caveat on `llama-server b12818`:** Do **not** rely on `--reasoning-budget 0` with `/v1/chat/completions` on `b12818` (it triggers an empty-content thinking loop because the server ignores per-request `reasoning_effort` and defaults to `0.9`). Either let `reasoning_effort` run with ample `max_tokens` (`>= 1536`) or call `/completion` directly with Inkling 2 Mini's native `Thinking effort level: 0` system prefix (`<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>`).
