#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
FLEET_CONF="${FLEET_CONF:-$ROOT_DIR/fleet.conf}"
MODEL_DIR="${MODEL_DIR:-}"
HTTP_LISTEN="${HTTP_LISTEN:-0.0.0.0:8000}"
IPC_PORT="${IPC_PORT:-9100}"
MAX_CTX="${MAX_CTX:-1048576}"
WAIT_READY=1

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model) MODEL_DIR="${2:-}"; shift 2 ;;
    --fleet) FLEET_CONF="${2:-}"; shift 2 ;;
    --listen) HTTP_LISTEN="${2:-}"; shift 2 ;;
    --port) HTTP_LISTEN="0.0.0.0:${2:-8000}"; shift 2 ;;
    --ipc-port) IPC_PORT="${2:-}"; shift 2 ;;
    --max-ctx) MAX_CTX="${2:-}"; shift 2 ;;
    --no-wait) WAIT_READY=0; shift ;;
    *) echo "Unknown option: $1" >&2; exit 1 ;;
  esac
done

if [[ -z "$MODEL_DIR" ]]; then
  echo "Error: Set MODEL_DIR or pass --model <Kimi-K3.1-Pro-CYBER-JANGT-dir>" >&2
  exit 1
fi

if [[ ! -f "$FLEET_CONF" ]]; then
  echo "Missing $FLEET_CONF (run './k3spark discover' first)" >&2
  exit 1
fi

source "$FLEET_CONF"
HTTP_PORT="${HTTP_LISTEN##*:}"

echo "[k3spark] Syncing binaries & stopping any prior processes across 4 DGX Sparks..."
SYNC_PIDS=()
for r in 0 1 2 3; do
  ssh_var="RANK${r}_SSH"
  host="${!ssh_var}"
  (
    ssh -n -o StrictHostKeyChecking=no "$host" "mkdir -p $BIN_DIR $LOG_DIR $SERVICE_DIR && (pkill -x k3front 2>/dev/null || true) && (pkill -x k3gb10_rank 2>/dev/null || true) && for _ in {1..40}; do pgrep -x k3gb10_rank >/dev/null || break; sleep 0.1; done"
    if [[ -f "$ROOT_DIR/bin/k3gb10_rank" ]]; then
      scp -q -o StrictHostKeyChecking=no "$ROOT_DIR/bin/k3gb10_rank" "$host:$BIN_DIR/.k3gb10_rank.tmp"
      ssh -n -o StrictHostKeyChecking=no "$host" "chmod +x $BIN_DIR/.k3gb10_rank.tmp && mv -f $BIN_DIR/.k3gb10_rank.tmp $BIN_DIR/k3gb10_rank"
    fi
    if [[ "$r" == "0" && -f "$ROOT_DIR/bin/k3front" ]]; then
      scp -q -o StrictHostKeyChecking=no "$ROOT_DIR/bin/k3front" "$host:$BIN_DIR/.k3front.tmp"
      ssh -n -o StrictHostKeyChecking=no "$host" "chmod +x $BIN_DIR/.k3front.tmp && mv -f $BIN_DIR/.k3front.tmp $BIN_DIR/k3front"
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
  vis_arg=""
  if [[ "$r" == "0" ]]; then
    vis_arg="--vision-dir \"$MODEL_DIR\""
  fi
  ssh -f -o StrictHostKeyChecking=no "$host" "nohup $BIN_DIR/k3gb10_rank --serve --fleet $BIN_DIR/fleet.conf --rank $r --weights $wt $vis_arg --ipc-port $IPC_PORT --max-ctx $MAX_CTX > $LOG_DIR/rank${r}.out 2>&1 < /dev/null & echo \$! > $SERVICE_DIR/rank${r}.pid"
done

ssh -f -o StrictHostKeyChecking=no "$RANK0_SSH" "nohup $BIN_DIR/k3front --tokenizer-dir \"$MODEL_DIR\" --listen \"$HTTP_LISTEN\" --rank0 127.0.0.1:$IPC_PORT > $LOG_DIR/k3front.out 2>&1 < /dev/null & echo \$! > $SERVICE_DIR/k3front.pid"

if [[ "$WAIT_READY" == "1" ]]; then
  echo -n "[k3spark] Loading 406 GB weights via O_DIRECT NVMe & initializing dual-200GbE RDMA ring"
  for _ in $(seq 1 45); do
    READY=$(ssh -n -o BatchMode=yes -o StrictHostKeyChecking=no "$RANK0_SSH" "grep -q 'IPC server listening' $LOG_DIR/rank0.out 2>/dev/null && echo 1 || echo 0" 2>/dev/null || echo 0)
    if [[ "$READY" == "1" ]] && curl -fsS --max-time 2 "http://${RANK0_SSH}:${HTTP_PORT}/health" >/dev/null 2>&1; then
      ELAPSED=$((SECONDS - T0))
      echo " done (${ELAPSED}s)!"
      echo ""
      echo "4x DGX Spark cluster READY at http://${RANK0_SSH}:${HTTP_PORT}"
      echo "  - OpenAI Chat Completions : POST http://${RANK0_SSH}:${HTTP_PORT}/v1/chat/completions"
      echo "  - OpenAI Responses API    : POST http://${RANK0_SSH}:${HTTP_PORT}/v1/responses"
      echo "  - Messages API            : POST http://${RANK0_SSH}:${HTTP_PORT}/v1/messages"
      exit 0
    fi
    echo -n "."
    sleep 1
  done
  echo ""
  echo "Timed out waiting for the cluster. It may still be starting. Check './k3spark logs 0'." >&2
  exit 1
else
  echo "[k3spark] Started k3gb10 cluster; HTTP API on http://${RANK0_SSH}:${HTTP_PORT}"
fi
