#!/usr/bin/env bash
set -euo pipefail

# Qwen4-35B-A3B GSQ-RCO-IQ3_XXS (256K 上下文) NVIDIA L4 一键启动脚本（含 Cloudflare Tunnel 穿透）

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

if [[ -f ".env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source ".env"
  set +a
fi

MODEL_REPO="${MODEL_REPO:-ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF}"
QUANT="${QUANT:-IQ3_XXS}"
NGRAM_PRECISION="${NGRAM_PRECISION:-BF16}"
ENABLE_VISION="${ENABLE_VISION:-false}"
CTX_SIZE="${CTX_SIZE:-262144}"
KV_CACHE_TYPE="${KV_CACHE_TYPE:-q8_0}"
PARALLEL="${PARALLEL:-1}"
BATCH_SIZE="${BATCH_SIZE:-2048}"
UBATCH_SIZE="${UBATCH_SIZE:-512}"
REASONING_EFFORT="${REASONING_EFFORT:-high}"
ENABLE_MTP="${ENABLE_MTP:-false}"
MTP_DRAFT_MAX="${MTP_DRAFT_MAX:-3}"
MODEL_ALIAS="${MODEL_ALIAS:-qwen4-35b-a3b}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-18080}"
API_KEY="${API_KEY:-}"
CF_TUNNEL_TOKEN="${CF_TUNNEL_TOKEN:-}"
CF_PROTOCOL="${CF_PROTOCOL:-http2}"
MODELS_DIR="${MODELS_DIR:-$SCRIPT_DIR/models}"
LLAMA_BIN_DIR="${LLAMA_BIN_DIR:-$SCRIPT_DIR/bin/llama.cpp}"

echo "============================================================"
echo " Qwen4-35B-A3B GSQ-RCO-${QUANT} | 256K Context | NVIDIA L4"
echo "============================================================"

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
else
  echo "❌ 未检测到 nvidia-smi，请确认当前节点已挂载 NVIDIA GPU（推荐 L4 24GB）。"
  exit 1
fi

echo "[Step 1/3] 安装/检查 llama.cpp (CUDA) 与 cloudflared..."
python3 scripts/install_llamacpp.py --bin-dir "$LLAMA_BIN_DIR"

echo "[Step 2/3] 下载/检查模型与 N-gram 表..."
DL_ARGS=(
  --repo "$MODEL_REPO"
  --quant "$QUANT"
  --ngram "$NGRAM_PRECISION"
  --models-dir "$MODELS_DIR"
)
if [[ "$ENABLE_VISION" == "true" ]]; then
  DL_ARGS+=(--vision)
fi
python3 scripts/download_model.py "${DL_ARGS[@]}"

echo "[Step 3/3] 启动 llama-server (256K) + Cloudflare Tunnel 内网穿透..."
SRV_ARGS=(
  --models-dir "$MODELS_DIR"
  --bin-dir "$LLAMA_BIN_DIR"
  --quant "$QUANT"
  --ngram "$NGRAM_PRECISION"
  --ctx-size "$CTX_SIZE"
  --kv-cache-type "$KV_CACHE_TYPE"
  --parallel "$PARALLEL"
  --batch-size "$BATCH_SIZE"
  --ubatch-size "$UBATCH_SIZE"
  --reasoning-effort "$REASONING_EFFORT"
  --mtp-draft-max "$MTP_DRAFT_MAX"
  --alias "$MODEL_ALIAS"
  --host "$HOST"
  --port "$PORT"
  --api-key "$API_KEY"
  --cf-token "$CF_TUNNEL_TOKEN"
  --cf-protocol "$CF_PROTOCOL"
)
if [[ "$ENABLE_MTP" == "true" ]]; then
  SRV_ARGS+=(--enable-mtp)
fi
if [[ "$ENABLE_VISION" == "true" ]]; then
  SRV_ARGS+=(--enable-vision)
fi

exec python3 scripts/start_server.py "${SRV_ARGS[@]}"
