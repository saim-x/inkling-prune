#!/usr/bin/env bash
set -euo pipefail

LLAMA_SERVER="${LLAMA_SERVER:-llama-server}"
MODEL_DIR="${MODEL_DIR:-./models/Inkling-2-Mini-LA-REAP-64E-GGUF}"
MODEL_FILE="${MODEL_FILE:-Inkling-2-Mini-LA-REAP-64E-LA-Q4_Mix.gguf}"
CTX_SIZE="${CTX_SIZE:-16384}"
DRAFT_MAX="${DRAFT_MAX:-3}"
PORT="${PORT:-8080}"

ARGS=(
  -m "${MODEL_DIR}/${MODEL_FILE}"
  --host 127.0.0.1
  --port "${PORT}"
  -c "${CTX_SIZE}"
  -np 1
  -ngl 99
  -fa on
  --cache-type-k q8_0
  --cache-type-v q8_0
  --cache-ram 0
  -lm none
  --jinja
)

if [[ -f "${MODEL_DIR}/mmproj-F16.gguf" ]]; then
  ARGS+=(--mmproj "${MODEL_DIR}/mmproj-F16.gguf")
fi

if [[ -f "${MODEL_DIR}/dspark-Inkling-2-Mini-Q8_0.gguf" ]]; then
  ARGS+=(--model-draft "${MODEL_DIR}/dspark-Inkling-2-Mini-Q8_0.gguf" --spec-type draft-dspark --spec-draft-n-max "${DRAFT_MAX}" -ngld 99)
fi

exec "${LLAMA_SERVER}" "${ARGS[@]}"
