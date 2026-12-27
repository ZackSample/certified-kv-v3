#!/usr/bin/env bash
# Launch Inkling-2-Mini-Derisked with V3 Certified Sub-Linear Attention (TF_INKLING2_KVV3=1) on TensorFold.
# Usage:
#   ./scripts/serve_inkling2_kvv3.sh                 # 262k context + DFlash2 speculative decoding
#   NO_DRAFTS=1 ./scripts/serve_inkling2_kvv3.sh     # 262k context, pure decode (no drafter)
#   CTX=524288 NO_DRAFTS=1 ./scripts/serve_inkling2_kvv3.sh  # 512k context (409k real tokens)
set -euo pipefail
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN="${TENSORFOLD_BIN:-$REPO_DIR/tensorfold-v3/zig-out/native/bin/tensorfold-native}"
MODEL="${MODEL:-$HOME/models/inkling-2-mini-derisked}"
DRAFTER="${DRAFTER:-$HOME/models/hf/Inkling-2-Mini-DFlash2}"
PORT="${PORT:-8896}"
HOST="${HOST:-0.0.0.0}"
CTX="${CTX:-262144}"

DRAFT_ARGS=()
if [[ "${NO_DRAFTS:-0}" == "1" ]]; then
  DRAFT_ARGS+=(--no-drafts)
elif [[ -d "$DRAFTER" ]]; then
  DRAFT_ARGS+=(--drafter "$DRAFTER")
fi

exec env \
  TF_INKLING2_KVV3=1 \
  TF_KVV3_F_PCT="${TF_KVV3_F_PCT:-10}" \
  TF_KVV3_MP="${TF_KVV3_MP:-256}" \
  TF_KVV3_MAX_ROWS="${TF_KVV3_MAX_ROWS:-4096}" \
  TF_KVV3_MIN_HOT="${TF_KVV3_MIN_HOT:-1024}" \
  "$BIN" serve "$MODEL" \
    --name inkling-2-mini-derisked \
    --host "$HOST" --port "$PORT" \
    --context "$CTX" --parallel "${PARALLEL:-1}" \
    --prompt-cache-gib 0 \
    --backend cuda \
    "${DRAFT_ARGS[@]}"
