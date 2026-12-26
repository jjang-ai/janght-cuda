#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
FLEET_CONF="${FLEET_CONF:-$ROOT_DIR/fleet.conf}"
HTTP_PORT="${HTTP_PORT:-8000}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --fleet) FLEET_CONF="${2:?Missing fleet file}"; shift 2 ;;
    --port) HTTP_PORT="${2:?Missing HTTP port}"; shift 2 ;;
    *) echo "Unknown option: $1" >&2; exit 1 ;;
  esac
done

if [[ ! -f "$FLEET_CONF" ]]; then
  echo "Missing $FLEET_CONF (run './k3spark discover' first)" >&2
  exit 1
fi

source "$FLEET_CONF"

printf "%-6s %-20s %-15s %-12s %-14s %-16s %s\n" "RANK" "HOSTNAME" "SSH_HOST" "DAEMON" "MEM_AVAIL" "GPU_CLOCK" "WEIGHTS"
printf "%s\n" "--------------------------------------------------------------------------------------------------------"

for r in 0 1 2 3; do
  ssh_var="RANK${r}_SSH"
  wt_var="RANK${r}_WEIGHTS"
  host="${!ssh_var}"
  wt="${!wt_var}"
  INFO=$(ssh -n -o BatchMode=yes -o StrictHostKeyChecking=no -o ConnectTimeout=4 "$host" "
    H=\$(hostname -s 2>/dev/null || hostname)
    PID=\$(pgrep -x k3gb10_rank | head -n1 || true)
    FPID=\$(pgrep -x k3front | head -n1 || true)
    ST='stopped'
    [[ -n \"\$PID\" ]] && ST=\"up(\$PID)\"
    [[ -n \"\$FPID\" ]] && ST=\"\${ST}+http\"
    MA=\$(awk '/MemAvailable:/{printf \"%.2f GiB\", \$2/1048576.0}' /proc/meminfo)
    CLK=\$(nvidia-smi --query-gpu=clocks.current.graphics --format=csv,noheader 2>/dev/null | head -n1 || echo 'n/a')
    WT_OK='missing'
    [[ -f $wt ]] && WT_OK=\$(du -h $wt 2>/dev/null | awk '{print \$1}')
    printf '%s|%s|%s|%s|%s\n' \"\$H\" \"\$ST\" \"\$MA\" \"\$CLK\" \"\$WT_OK\"
  " 2>/dev/null || echo "unreachable|down|n/a|n/a|n/a")
  IFS='|' read -r hname st ma clk wtok <<< "$INFO"
  printf "rank%-2d %-20s %-15s %-12s %-14s %-16s %s\n" "$r" "$hname" "$host" "$st" "$ma" "$clk" "$wtok"
done

echo ""
if curl -fsS --max-time 2 "http://${RANK0_SSH}:${HTTP_PORT}/health" >/dev/null 2>&1; then
  echo "API Health: READY at http://${RANK0_SSH}:${HTTP_PORT}"
  echo "  - OpenAI Chat Completions : http://${RANK0_SSH}:${HTTP_PORT}/v1/chat/completions"
  echo "  - OpenAI Responses API    : http://${RANK0_SSH}:${HTTP_PORT}/v1/responses"
  echo "  - Messages API (/v1/msg)  : http://${RANK0_SSH}:${HTTP_PORT}/v1/messages"
else
  echo "API Health: NOT LISTENING on http://${RANK0_SSH}:${HTTP_PORT}"
fi
