#!/usr/bin/env bash
# Runs tests/test_janght_moe on one Spark whose GPU is free, with a time, heat and memory guard.
# Every process stays a child of this script. The last line printed is the verdict.
#   BIN=/path/test_janght_moe   use this binary; without it, build in BUILD first
#   CAP_S=840                   total seconds, build included
set -u
cd "$(dirname "$0")/.."
CAP_S=${CAP_S:-840}
BUILD=${BUILD:-$PWD/build-gpu-test}
CUDA=${CUDA:-/usr/local/cuda}
LOG=${LOG:-$PWD/janght_gpu_test.log}
MAX_GPU_C=${MAX_GPU_C:-93} MAX_BOARD_C=${MAX_BOARD_C:-100} MIN_FREE_KB=${MIN_FREE_KB:-4194304}
THERMAL=${THERMAL:-/sys/class/thermal} MEMINFO=${MEMINFO:-/proc/meminfo} POLL_S=${POLL_S:-2}
SECONDS=0
child=""
: > "$LOG" || { echo "VERDICT: NOT RUN, cannot write $LOG"; exit 2; }

verdict() { echo "VERDICT: $1 (${SECONDS} s, log $LOG)"; exit "$2"; }

tree() { local p; echo "$1"; for p in $(pgrep -P "$1"); do tree "$p"; done; }

stop_child() {
  [ -n "$child" ] || return 0
  local all; all=$(tree "$child")
  kill -TERM $all 2>/dev/null
  for _ in 1 2 3 4 5 6 7 8 9 10; do kill -0 $all 2>/dev/null || break; sleep 0.5; done
  kill -KILL $all 2>/dev/null
  wait "$child" 2>/dev/null
  child=""
}
trap 'stop_child; verdict "STOPPED from outside" 3' TERM INT HUP

# Runs "$@" with its output in the log. Sets why when the guard stopped it.
why=""
guarded() {
  local low=0 gpu board free z t rc
  why=""
  "$@" >> "$LOG" 2>&1 &
  child=$!
  while kill -0 "$child" 2>/dev/null; do
    gpu=$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits 2>/dev/null | head -1)
    board=0
    for z in "$THERMAL"/thermal_zone*/temp; do
      t=$(cat "$z" 2>/dev/null) || continue
      case $t in ''|*[!0-9]*) continue ;; esac
      [ "$t" -gt "$board" ] && board=$t
    done
    free=$(awk '/^MemAvailable:/{print $2}' "$MEMINFO")
    case $gpu in ''|*[!0-9]*) why="cannot read the GPU temperature" ;; *) [ "$gpu" -ge "$MAX_GPU_C" ] && why="GPU at $gpu C" ;; esac
    [ "$board" -ge $((MAX_BOARD_C * 1000)) ] && why="board at $((board / 1000)) C"
    if [ "${free:-0}" -lt "$MIN_FREE_KB" ]; then low=$((low + 1)); else low=0; fi
    [ "$low" -ge 2 ] && why="only $((${free:-0} / 1024)) MiB of memory free"
    [ "$SECONDS" -ge "$CAP_S" ] && why="over the $CAP_S s time limit"
    [ -n "$why" ] && { stop_child; return 99; }
    sleep "$POLL_S"
  done
  wait "$child"; rc=$?
  child=""
  return $rc
}

command -v nvidia-smi > /dev/null || verdict "NOT RUN, no nvidia-smi" 2
[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null)" ] || verdict "NOT RUN, something else is using the GPU" 2

if [ -z "${BIN:-}" ]; then
  [ -x "$CUDA/bin/nvcc" ] && command -v cmake > /dev/null || verdict "NOT RUN, nvcc or cmake is missing; build elsewhere and set BIN" 2
  guarded cmake -S . -B "$BUILD" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER="$CUDA/bin/nvcc" \
    && guarded cmake --build "$BUILD" --target test_janght_moe -j 8 \
    || verdict "BUILD FAILED${why:+, $why}" 2
  BIN=$BUILD/test_janght_moe
  echo "built in ${SECONDS} s"
fi

export LD_LIBRARY_PATH="$CUDA/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
echo "--- kernels ---" >> "$LOG"
guarded "$BIN"
rc=$?
sed -n '/^--- kernels ---$/,$p' "$LOG" | tail -n +2
[ -n "$why" ] && verdict "STOPPED, $why" 3
[ $rc -eq 0 ] && verdict "ALL PASS" 0
[ $rc -eq 1 ] && verdict "FAILED, $(grep -c ' FAIL ' "$LOG") checks" 1
verdict "CRASHED, exit code $rc" 1
