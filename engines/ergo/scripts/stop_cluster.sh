#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
FLEET_CONF="${FLEET_CONF:-$ROOT_DIR/fleet.conf}"

if [[ $# -gt 0 ]]; then
  if [[ $# -ne 2 || "$1" != --fleet || ! -f "${2:-}" ]]; then
    echo "Expected --fleet <existing fleet file>" >&2
    exit 1
  fi
  FLEET_CONF="$2"
fi

if [[ ! -f "$FLEET_CONF" ]]; then
  echo "Missing $FLEET_CONF" >&2
  exit 1
fi

while IFS= read -r _l || [[ -n "$_l" ]]; do
  _l="${_l%%#*}"; _l="${_l%$'\r'}"
  [[ "$_l" =~ ^[[:space:]]*([A-Z0-9_]+)=([^[:space:]]+)[[:space:]]*$ ]] && printf -v "${BASH_REMATCH[1]}" '%s' "${BASH_REMATCH[2]}"
done < "$FLEET_CONF"

failed=0
for r in 0 1 2 3; do
  ssh_var="RANK${r}_SSH"
  host="${!ssh_var}"
  if ! ssh -n -o StrictHostKeyChecking=no "$host" "pkill -x ergofront 2>/dev/null || true; pkill -x ergo_rank 2>/dev/null || true; for _ in {1..40}; do pgrep -x ergo_rank >/dev/null || break; sleep 0.1; done"; then
    echo "Could not confirm stop on rank $r" >&2
    failed=1
  fi
done
if (( failed )); then exit 1; fi
echo "Stopped ergospark cluster."
