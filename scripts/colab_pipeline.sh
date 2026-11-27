#!/usr/bin/env bash
set -euo pipefail

# One-command resumable Colab Pro GPU runner for inkling-prune
# Requires GPU runtime (A100/L4) and HF_TOKEN env var for private staging uploads.

echo "[$(date -u +%H:%M:%S)] Checking CUDA availability..."
python3 - <<'PY'
import sys, torch
if not torch.cuda.is_available():
    print("FATAL: CUDA not available! Aborting to avoid CPU fallback.", file=sys.stderr)
    sys.exit(1)
props = torch.cuda.get_device_properties(0)
print(f"GPU: {props.name} | VRAM: {props.total_memory / 1e9:.2f} GB | CUDA: {torch.version.cuda}", flush=True)
PY

WORK_DIR="${WORK_DIR:-/content/inkling_work}"
mkdir -p "$WORK_DIR"
echo "[$(date -u +%H:%M:%S)] Workspace ready at $WORK_DIR"
