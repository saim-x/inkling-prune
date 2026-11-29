#!/usr/bin/env bash
set -euo pipefail

LLAMA_SERVER="${LLAMA_SERVER:-llama-server}"
MODEL_DIR="${INKLING_MODEL_DIR:-${MODEL_DIR:-./models/Inkling-2-Mini-LA-REAP-64E-GGUF}}"
QUANT="${QUANT:-LA-Q4_Mix}"
MODEL_FILE="${MODEL_FILE:-Inkling-2-Mini-LA-REAP-64E-${QUANT}.gguf}"
CTX_SIZE="${CTX_SIZE:-16384}"
DRAFT_MAX="${DRAFT_MAX:-2}"
PORT="${PORT:-8080}"

MODEL_PATH="${MODEL_DIR}/${MODEL_FILE}"
if [[ ! -f "${MODEL_PATH}" ]]; then
  echo "Error: Model GGUF not found at ${MODEL_PATH}" >&2
  echo "Download via: hf download saimcodes/Inkling-2-Mini-LA-REAP-64E-GGUF ${MODEL_FILE} mmproj-F16.gguf dspark-Inkling-2-Mini-Q8_0.gguf --local-dir \"${MODEL_DIR}\"" >&2
  exit 1
fi

ARGS=(
  -m "${MODEL_PATH}"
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

if [[ "${NO_DRAFT:-0}" != "1" && -f "${MODEL_DIR}/dspark-Inkling-2-Mini-Q8_0.gguf" ]]; then
  ARGS+=(--model-draft "${MODEL_DIR}/dspark-Inkling-2-Mini-Q8_0.gguf" --spec-type draft-dspark --spec-draft-n-max "${DRAFT_MAX}" -ngld 99)
fi

exec "${LLAMA_SERVER}" "${ARGS[@]}"
