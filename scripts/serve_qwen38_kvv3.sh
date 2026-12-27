#!/usr/bin/env bash
# Launch nvidia/Qwen3.8-27B-NVFP4 with V3 ("Breaking Out of the Box") Certified KV on TensorFold (GB10 SM 12.1).
# Usage:
#   ./scripts/serve_qwen38_kvv3.sh               # 262k context + built-in MTP
#   NO_DRAFTS=1 ./scripts/serve_qwen38_kvv3.sh   # 262k context, pure decode (No-MTP)
#   NO_THINKING=1 ./scripts/serve_qwen38_kvv3.sh # disable thinking wrapper (exact NIAH benchmark mode)
set -euo pipefail

BIN="${BIN:-./tensorfold-v3/zig-out/native/bin/tensorfold-native}"
MODEL="${MODEL:-$HOME/models/hf/Qwen3.8-27B-NVFP4}"
PORT="${PORT:-8898}"
HOST="${HOST:-127.0.0.1}"
CTX="${CTX:-262144}"

EXTRA_ARGS=()
if [[ "${NO_DRAFTS:-0}" == "1" ]]; then
  EXTRA_ARGS+=(--no-drafts)
else
  EXTRA_ARGS+=(--drafter "$MODEL")
fi
if [[ "${NO_THINKING:-0}" == "1" ]]; then
  EXTRA_ARGS+=(--no-thinking)
fi

exec env \
  TF_QWEN35_KVV3="${TF_QWEN35_KVV3:-1}" \
  TF_QWEN35_KVV3_NROWS="${TF_QWEN35_KVV3_NROWS:-0}" \
  TF_QWEN35_KVV3_F_MILLE="${TF_QWEN35_KVV3_F_MILLE:-100}" \
  TF_QWEN35_KVV3_MP="${TF_QWEN35_KVV3_MP:-256}" \
  TF_QWEN35_KVV3_M="${TF_QWEN35_KVV3_M:-0}" \
  TF_QWEN35_KVV3_PROPE="${TF_QWEN35_KVV3_PROPE:-1}" \
  TF_QWEN35_KVV3_SNIS="${TF_QWEN35_KVV3_SNIS:-1}" \
  TF_QWEN35_KVV3_MTP_UNION="${TF_QWEN35_KVV3_MTP_UNION:-1}" \
  "$BIN" serve "$MODEL" \
    --name qwen38-27b-nvfp4 \
    --host "$HOST" --port "$PORT" \
    --context "$CTX" --parallel "${PARALLEL:-1}" \
    --prompt-cache-gib 0 \
    --backend cuda \
    "${EXTRA_ARGS[@]}"
