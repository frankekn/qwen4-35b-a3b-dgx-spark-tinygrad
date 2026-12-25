#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG_DIR="${LOG_DIR:-$ROOT_DIR/logs}"
LOG_FILE="${LOG_FILE:-$LOG_DIR/server.log}"
PGID_FILE="${PGID_FILE:-$LOG_DIR/server.pgid}"

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8892}"
MODEL="${QWEN4_MODEL_DIR:-${MODEL:-./models/qwen4-35b-a3b/packed}}"
MODEL_ALIAS="${MODEL_ALIAS:-qwen4-35b-a3b}"
MAX_CONTEXT="${MAX_CONTEXT:-262144}"
MAX_BATCH="${MAX_BATCH:-4}"
PREFILL_CHUNK="${PREFILL_CHUNK:-1024}"
PREFILL_DECODE_STEPS="${PREFILL_DECODE_STEPS:-1}"
MTP="${MTP:-1}"
MTP_K="${MTP_K:-2}"
DFLASH2="${QWEN4_DFLASH2_DIR:-${DFLASH2:-}}"
DFLASH2_FMT="${DFLASH2_FMT:-mxfp8}"
ADAPTIVE_TV="${ADAPTIVE_TV:-1}"
DFLASH2_SCHED="${DFLASH2_SCHED:-}"
DFLASH2_TREE="${DFLASH2_TREE:-0}"
DRAFT_LM_HEAD="${DRAFT_LM_HEAD:-nvfp4}"
KV_FORMAT="${KV_FORMAT:-fp16}"
DEVICE_ACCEPT="${DEVICE_ACCEPT:-1}"
CONTEXT_COPY="${CONTEXT_COPY:-1}"
PLE_CACHE_MB="${PLE_CACHE_MB:-2048}"
PLE_DIR="${PLE_DIR:-}"
PLE_RESIDENT="${PLE_RESIDENT:-0}"
DEFAULT_REASONING_EFFORT="${DEFAULT_REASONING_EFFORT:-high}"
MAX_REASONING_EFFORT="${MAX_REASONING_EFFORT:-}"
# Opt-in (default 0): strip pi >= 1.9.1 `<model>You are powered by the model ...</model>`
# from system/developer prompts to avoid ~2.5x Qwen4 low-effort thinking inflation.
# Alters client system prompts when set to 1; audited in /health, [req] logs, and timings.
STRIP_PI_MODEL_SECTION="${STRIP_PI_MODEL_SECTION:-0}"
DEFAULT_MAX_TOKENS="${DEFAULT_MAX_TOKENS:-16384}"
DEFAULT_TEMPERATURE="${DEFAULT_TEMPERATURE:-0.6}"
DEFAULT_THINKING_TEMPERATURE="${DEFAULT_THINKING_TEMPERATURE-0.9}"
DEFAULT_MAX_THINKING_TOKENS="${DEFAULT_MAX_THINKING_TOKENS:-}"
MAX_CHECKPOINTS="${MAX_CHECKPOINTS:-48}"
MAX_CHECKPOINT_GB="${MAX_CHECKPOINT_GB:-6.0}"
PREFIX_SSD_DIR="${PREFIX_SSD_DIR:-}"
PREFIX_SSD_GB="${PREFIX_SSD_GB:-0}"
WARMUP="${WARMUP:-1}"
TINYGRAD_DIR="${TINYGRAD_DIR:-}"
if [[ -z "${PYTHON_BIN:-}" ]]; then
  if [[ -x "$ROOT_DIR/.venv/bin/python" ]]; then
    PYTHON_BIN="$ROOT_DIR/.venv/bin/python"
  else
    PYTHON_BIN="$(command -v python3)"
  fi
fi
CUDA_BIN="${CUDA_BIN:-/usr/local/cuda/bin}"
WAIT_SECONDS="${WAIT_SECONDS:-240}"

if [[ -d "$CUDA_BIN" && ":$PATH:" != *":$CUDA_BIN:"* ]]; then
  export PATH="$CUDA_BIN:$PATH"
fi
if [[ -n "$TINYGRAD_DIR" ]]; then
  export PYTHONPATH="$ROOT_DIR:$TINYGRAD_DIR${PYTHONPATH:+:$PYTHONPATH}"
else
  export PYTHONPATH="$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}"
fi

build_cmd() {
  if [[ ! -d "$MODEL" ]]; then
    echo "error: model dir not found: $MODEL (set QWEN4_MODEL_DIR or MODEL to your packed checkpoint directory)" >&2
    exit 1
  fi
  local mtp_flag="--mtp"
  [[ "$MTP" == "0" ]] && mtp_flag="--no-mtp"
  local warmup_flag="--warmup"
  [[ "$WARMUP" == "0" ]] && warmup_flag="--no-warmup"
  SERVER_CMD=(
    env DEV=CUDA HCQ_RUNTIME_DEV=CPU:CLANG
    "$PYTHON_BIN" -u "$ROOT_DIR/server_qwen4.py"
    --host "$HOST"
    --port "$PORT"
    --model "$MODEL"
    --model-alias "$MODEL_ALIAS"
    --max-context "$MAX_CONTEXT"
    --max-batch "$MAX_BATCH"
    --prefill-chunk "$PREFILL_CHUNK"
    --prefill-decode-steps "$PREFILL_DECODE_STEPS"
    --mtp-k "$MTP_K"
    "$mtp_flag"
    --draft-lm-head "$DRAFT_LM_HEAD"
    --kv-format "$KV_FORMAT"
    --ple-cache-mb "$PLE_CACHE_MB"
    --default-reasoning-effort "$DEFAULT_REASONING_EFFORT"
    --default-max-tokens "$DEFAULT_MAX_TOKENS"
    --default-temperature "$DEFAULT_TEMPERATURE"
    --max-checkpoints "$MAX_CHECKPOINTS"
    --max-checkpoint-gb "$MAX_CHECKPOINT_GB"
    "$warmup_flag"
  )
  if [[ -n "$DEFAULT_THINKING_TEMPERATURE" && "$DEFAULT_THINKING_TEMPERATURE" != "none" && "$DEFAULT_THINKING_TEMPERATURE" != "off" ]]; then
    SERVER_CMD+=(--default-thinking-temperature "$DEFAULT_THINKING_TEMPERATURE")
  fi
  if [[ -n "$DEFAULT_MAX_THINKING_TOKENS" && "$DEFAULT_MAX_THINKING_TOKENS" != "none" && "$DEFAULT_MAX_THINKING_TOKENS" != "off" && "$DEFAULT_MAX_THINKING_TOKENS" != "-1" ]]; then
    SERVER_CMD+=(--default-max-thinking-tokens "$DEFAULT_MAX_THINKING_TOKENS")
  fi
  if [[ -n "$MAX_REASONING_EFFORT" ]]; then
    local max_effort_norm="${MAX_REASONING_EFFORT,,}"
    if [[ "$max_effort_norm" == "none" || "$max_effort_norm" == "minimal" ]]; then
      max_effort_norm="off"
    fi
    if [[ "$max_effort_norm" != "unlimited" ]]; then
      SERVER_CMD+=(--max-reasoning-effort "$max_effort_norm")
    fi
  fi
  if [[ "$STRIP_PI_MODEL_SECTION" == "1" ]]; then
    SERVER_CMD+=(--strip-pi-model-section)
  fi
  if [[ "$DEVICE_ACCEPT" == "0" ]]; then
    SERVER_CMD+=(--no-device-accept)
  fi
  if [[ "$CONTEXT_COPY" == "0" ]]; then
    SERVER_CMD+=(--no-context-copy)
  fi
  if [[ -n "$PREFIX_SSD_DIR" ]]; then
    SERVER_CMD+=(--prefix-ssd-dir "$PREFIX_SSD_DIR" --prefix-ssd-gb "$PREFIX_SSD_GB")
  fi
  if [[ -n "$PLE_DIR" ]]; then
    if [[ ! -d "$PLE_DIR" ]]; then
      echo "error: PLE dir not found: $PLE_DIR" >&2
      exit 1
    fi
    SERVER_CMD+=(--ple-dir "$PLE_DIR")
  fi
  if [[ "$PLE_RESIDENT" == "1" ]]; then
    SERVER_CMD+=(--ple-resident)
  fi
  if [[ -n "$DFLASH2" ]]; then
    if [[ ! -d "$DFLASH2" ]]; then
      echo "error: DFlash2 dir not found: $DFLASH2 (set QWEN4_DFLASH2_DIR or DFLASH2 to your drafter directory)" >&2
      exit 1
    fi
    SERVER_CMD+=(--dflash2 "$DFLASH2" --dflash2-fmt "$DFLASH2_FMT")
    if [[ "$ADAPTIVE_TV" == "0" ]]; then
      SERVER_CMD+=(--no-adaptive-tv)
    fi
    if [[ -n "$DFLASH2_SCHED" ]]; then
      SERVER_CMD+=(--dflash2-sched "$DFLASH2_SCHED")
    fi
    if [[ "$DFLASH2_TREE" == "1" ]]; then
      SERVER_CMD+=(--dflash2-tree)
    fi
  else
    local sched_req="${DFLASH2_SCHED:-${QWEN4_DFLASH2_SCHED:-}}"
    sched_req="${sched_req,,}"
    if [[ "$sched_req" == "conf" || "$sched_req" == "deepinfer" ]]; then
      echo "error: DFLASH2_SCHED=$sched_req requires DFLASH2 / QWEN4_DFLASH2_DIR to be set" >&2
      exit 1
    fi
  fi
}

stop_server() {
  if [[ ! -f "$PGID_FILE" ]]; then
    echo "server is not running (no pgid file at $PGID_FILE)"
    return 0
  fi
  local pgid
  pgid="$(cat "$PGID_FILE")"
  if [[ -n "$pgid" ]]; then
    kill -- "-$pgid" 2>/dev/null || true
    for _ in $(seq 30); do
      kill -0 -- "-$pgid" 2>/dev/null || break
      sleep 0.5
    done
    kill -9 -- "-$pgid" 2>/dev/null || true
  fi
  rm -f "$PGID_FILE"
  echo "server stopped"
}

status_server() {
  local probe_host="$HOST"
  [[ "$probe_host" == "0.0.0.0" || -z "$probe_host" ]] && probe_host="127.0.0.1"
  if curl -sf -m 2 "http://${probe_host}:${PORT}/health"; then
    echo
  else
    echo "health: unreachable at http://${probe_host}:${PORT}/health"
    return 1
  fi
}

start_background() {
  shift || true
  build_cmd
  mkdir -p "$LOG_DIR"
  stop_server >/dev/null 2>&1 || true

  local probe_host="$HOST"
  [[ "$probe_host" == "0.0.0.0" || -z "$probe_host" ]] && probe_host="127.0.0.1"

  set -m
  "${SERVER_CMD[@]}" "$@" > "$LOG_FILE" 2>&1 < /dev/null &
  local pid=$!
  set +m
  echo "$pid" > "$PGID_FILE"

  for i in $(seq "$WAIT_SECONDS"); do
    if curl -sf -m 2 "http://${probe_host}:${PORT}/health" >/dev/null 2>&1; then
      echo "server ready in ${i}s (pgid=$pid, http://${probe_host}:${PORT}, model=$MODEL_ALIAS, max_ctx=$MAX_CONTEXT, max_batch=$MAX_BATCH, mtp=$MTP${DFLASH2:+, dflash2=$DFLASH2})"
      return 0
    fi
    if ! kill -0 "$pid" 2>/dev/null; then
      echo "error: server exited early; tail of $LOG_FILE:" >&2
      tail -n 60 "$LOG_FILE" >&2
      rm -f "$PGID_FILE"
      return 1
    fi
    sleep 1
  done
  echo "error: timed out after ${WAIT_SECONDS}s waiting for /health; tail of $LOG_FILE:" >&2
  tail -n 60 "$LOG_FILE" >&2
  stop_server >/dev/null 2>&1 || true
  return 1
}

cmd="${1:-run}"
case "$cmd" in
  run)
    shift || true
    build_cmd
    exec "${SERVER_CMD[@]}" "$@"
    ;;
  start)
    start_background "$@"
    ;;
  stop)
    stop_server
    ;;
  status)
    status_server
    ;;
  *)
    echo "usage: $0 {run|start|stop|status} [extra server_qwen4.py args...]" >&2
    exit 2
    ;;
esac
