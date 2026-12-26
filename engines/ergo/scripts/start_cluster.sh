#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
FLEET_CONF="${FLEET_CONF:-$ROOT_DIR/fleet.conf}"
MODEL_DIR="${MODEL_DIR:-}"
HTTP_LISTEN="${HTTP_LISTEN:-0.0.0.0:8000}"
IPC_PORT="${IPC_PORT:-18700}"
KV_PAGES="${KV_PAGES:-16384}"
PREFILL_CHUNK="${PREFILL_CHUNK:-8192}"
MODEL_NAME="${MODEL_NAME:-ergo-uncensored-janght3}"
API_KEY="${ERGO_API_KEY:-}"
MAX_CONC="${MAX_CONC:-4}"
NO_DSPARK=0
WAIT_READY=1

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model|--model-dir) MODEL_DIR="${2:-}"; shift 2 ;;
    --fleet) FLEET_CONF="${2:-}"; shift 2 ;;
    --listen) HTTP_LISTEN="${2:-}"; shift 2 ;;
    --port) HTTP_LISTEN="0.0.0.0:${2:-8000}"; shift 2 ;;
    --ipc-port) IPC_PORT="${2:-}"; shift 2 ;;
    --kv-pages) KV_PAGES="${2:-}"; shift 2 ;;
    --prefill-chunk) PREFILL_CHUNK="${2:-}"; shift 2 ;;
    --model-name) MODEL_NAME="${2:-}"; shift 2 ;;
    --api-key) API_KEY="${2:-}"; shift 2 ;;
    --max-conc) MAX_CONC="${2:-}"; shift 2 ;;
    --no-dspark) NO_DSPARK=1; shift ;;
    --no-wait) WAIT_READY=0; shift ;;
    *) echo "Unknown option: $1" >&2; exit 1 ;;
  esac
done

if [[ -z "$MODEL_DIR" ]]; then
  echo "Error: Set MODEL_DIR or pass --model <path-to-Ergo-UNCENSORED-JANGHT3.0>" >&2
  exit 1
fi

if [[ ! -f "$FLEET_CONF" ]]; then
  echo "Missing $FLEET_CONF (run './ergospark discover' first)" >&2
  exit 1
fi

while IFS= read -r _l || [[ -n "$_l" ]]; do
  _l="${_l%%#*}"; _l="${_l%$'\r'}"
  [[ "$_l" =~ ^[[:space:]]*([A-Z0-9_]+)=([^[:space:]]+)[[:space:]]*$ ]] && printf -v "${BASH_REMATCH[1]}" '%s' "${BASH_REMATCH[2]}"
done < "$FLEET_CONF"
RANK0_HOST="${RANK0_SSH##*@}"
REMOTE_MODEL_DIR="${MODEL_DIR/#\~\//\$HOME/}"
HTTP_PORT="${HTTP_LISTEN##*:}"
echo "$HTTP_PORT" > "$ROOT_DIR/.last_http_port" 2>/dev/null || true
DSPARK_FLAG=""
DSPARK_LABEL="ON"
if [[ "$NO_DSPARK" == "1" ]]; then
  DSPARK_FLAG="--no-dspark"
  DSPARK_LABEL="OFF"
fi

echo "[ergospark] Syncing binaries & stopping any prior processes across 4 DGX Sparks..."
SYNC_PIDS=()
for r in 0 1 2 3; do
  ssh_var="RANK${r}_SSH"
  host="${!ssh_var}"
  (
    ssh -n -o StrictHostKeyChecking=no "$host" "mkdir -p $BIN_DIR $LOG_DIR $SERVICE_DIR && (pkill -x ergofront 2>/dev/null || true) && (pkill -x ergo_rank 2>/dev/null || true) && for _ in {1..40}; do pgrep -x ergo_rank >/dev/null || break; sleep 0.1; done"
    if [[ -f "$ROOT_DIR/bin/ergo_rank" ]]; then
      scp -q -o StrictHostKeyChecking=no "$ROOT_DIR/bin/ergo_rank" "$host:$BIN_DIR/.ergo_rank.tmp"
      ssh -n -o StrictHostKeyChecking=no "$host" "chmod +x $BIN_DIR/.ergo_rank.tmp && mv -f $BIN_DIR/.ergo_rank.tmp $BIN_DIR/ergo_rank"
    fi
    if [[ "$r" == "0" && -f "$ROOT_DIR/bin/ergofront" ]]; then
      scp -q -o StrictHostKeyChecking=no "$ROOT_DIR/bin/ergofront" "$host:$BIN_DIR/.ergofront.tmp"
      ssh -n -o StrictHostKeyChecking=no "$host" "chmod +x $BIN_DIR/.ergofront.tmp && mv -f $BIN_DIR/.ergofront.tmp $BIN_DIR/ergofront"
    fi
    scp -q -o StrictHostKeyChecking=no "$FLEET_CONF" "$host:$BIN_DIR/fleet.conf"
  ) &
  SYNC_PIDS+=("$!")
done
for p in "${SYNC_PIDS[@]}"; do wait "$p"; done

T0=$SECONDS
for r in 0 1 2 3; do
  ssh_var="RANK${r}_SSH"
  wt_var="RANK${r}_WEIGHTS"
  host="${!ssh_var}"
  wt="${!wt_var}"
  ssh -n -f -o StrictHostKeyChecking=no "$host" "setsid $BIN_DIR/ergo_rank --weights $wt --fleet $BIN_DIR/fleet.conf --rank $r --mode serve --port $IPC_PORT --prefill-chunk $PREFILL_CHUNK --kv-pages $KV_PAGES $DSPARK_FLAG > $LOG_DIR/rank${r}.log 2>&1 < /dev/null & echo \$! > $SERVICE_DIR/rank${r}.pid" >/dev/null 2>&1
done

KEY_FLAG=""
if [[ -n "$API_KEY" ]]; then
  printf -v _qkey '%q' "$API_KEY"
  KEY_FLAG="--api-key $_qkey"
fi
ssh -n -f -o StrictHostKeyChecking=no "$RANK0_SSH" "setsid $BIN_DIR/ergofront --tokenizer \"$REMOTE_MODEL_DIR/tokenizer.json\" --engine 127.0.0.1:$IPC_PORT --bind \"$HTTP_LISTEN\" --model-name \"$MODEL_NAME\" --max-conc \"$MAX_CONC\" $KEY_FLAG $DSPARK_FLAG > $LOG_DIR/ergofront.log 2>&1 < /dev/null & echo \$! > $SERVICE_DIR/ergofront.pid" >/dev/null 2>&1

if [[ "$WAIT_READY" == "1" ]]; then
  echo -n "[ergospark] Loading 391.1 GiB weights from NVMe & initializing 4-Spark ring"
  for _ in $(seq 1 60); do
    READY=$(ssh -n -o BatchMode=yes -o StrictHostKeyChecking=no "$RANK0_SSH" "grep -q 'IPC server listening' $LOG_DIR/rank0.log 2>/dev/null && echo 1 || echo 0" 2>/dev/null || echo 0)
    if [[ "$READY" == "1" ]] && curl -fsS --max-time 2 "http://${RANK0_HOST}:${HTTP_PORT}/health" >/dev/null 2>&1; then
      ELAPSED=$((SECONDS - T0))
      echo " done (${ELAPSED}s)!"
      echo ""
      echo "4x DGX Spark cluster READY at http://${RANK0_HOST}:${HTTP_PORT} (1M context · prefix cache ON · DSpark ${DSPARK_LABEL})"
      echo "  - OpenAI Chat Completions : POST http://${RANK0_HOST}:${HTTP_PORT}/v1/chat/completions"
      echo "  - OpenAI Responses API    : POST http://${RANK0_HOST}:${HTTP_PORT}/v1/responses"
      echo "  - Anthropic Messages API  : POST http://${RANK0_HOST}:${HTTP_PORT}/v1/messages"
      echo "  - Model List              : GET  http://${RANK0_HOST}:${HTTP_PORT}/v1/models"
      echo "  - Health Check            : GET  http://${RANK0_HOST}:${HTTP_PORT}/health"
      exit 0
    fi
    echo -n "."
    sleep 1
  done
  echo ""
  echo "Timed out waiting for the cluster. It may still be starting. Check './ergospark logs 0'." >&2
  exit 1
else
  echo "[ergospark] Started cluster; HTTP API on http://${RANK0_HOST}:${HTTP_PORT}"
fi
