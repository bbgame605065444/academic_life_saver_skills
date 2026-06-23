#!/usr/bin/env bash
# Run a queue of commands one at a time, each gated on the GPU being idle.
# Hands-off engine: launch in the background and you get notified when the
# queue drains. Resumable — completed lines are recorded so a rerun continues.
#
#   gpu_gate.sh --queue FILE [--gpu IDX] [--threshold PCT] [--mem-threshold MiB]
#               [--interval SEC] [--consec N] [--logdir DIR] [--continue-on-fail]
#
# QUEUE FILE: one shell command per line. Blank lines and lines starting with
# '#' are ignored. Each command runs in the foreground (blocking) so the next
# gate sees a truly idle GPU once it finishes.
#
# Progress:  <queue>.done    completed line hashes (skipped on rerun)
#            <queue>.failed  failed lines + return codes
#            <logdir>/<ts>_<hash>.log   per-command stdout+stderr
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

QUEUE=""; THRESH=10; GPU=0; INTERVAL=30; CONSEC=2; MEM_THRESH=0; LOGDIR=""; CONT_FAIL=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --queue)            QUEUE="$2"; shift 2;;
    --gpu)              GPU="$2"; shift 2;;
    --threshold)        THRESH="$2"; shift 2;;
    --mem-threshold)    MEM_THRESH="$2"; shift 2;;
    --interval)         INTERVAL="$2"; shift 2;;
    --consec)           CONSEC="$2"; shift 2;;
    --logdir)           LOGDIR="$2"; shift 2;;
    --continue-on-fail) CONT_FAIL=1; shift;;
    *) echo "[gpu_gate] unknown arg: $1" >&2; exit 2;;
  esac
done
[[ -n "$QUEUE" ]] || { echo "[gpu_gate] need --queue FILE" >&2; exit 2; }
[[ -f "$QUEUE" ]] || { echo "[gpu_gate] queue not found: $QUEUE" >&2; exit 2; }

DONE="${QUEUE}.done"; FAILED="${QUEUE}.failed"; touch "$DONE"
LOGDIR="${LOGDIR:-$(dirname "$QUEUE")/gpu_gate_logs}"; mkdir -p "$LOGDIR"
echo "[gpu_gate] queue=$QUEUE gpu=$GPU threshold=${THRESH}% logdir=$LOGDIR"

while IFS= read -r line || [[ -n "$line" ]]; do
  [[ -z "${line//[[:space:]]/}" || "$line" == \#* ]] && continue
  id=$(printf '%s' "$line" | sha1sum | cut -c1-12)
  if grep -q "^$id " "$DONE" 2>/dev/null; then
    echo "[gpu_gate] skip (already done): $line"; continue
  fi
  echo "[gpu_gate] next cell: $line"
  bash "$HERE/gpu_wait.sh" --gpu "$GPU" --threshold "$THRESH" \
       --mem-threshold "$MEM_THRESH" --interval "$INTERVAL" --consec "$CONSEC"
  ts=$(date +%Y%m%d_%H%M%S); log="$LOGDIR/${ts}_${id}.log"
  echo "[gpu_gate] launching → $log"
  if bash -lc "$line" >"$log" 2>&1; then
    echo "$id  $(date -Iseconds)  OK    $line" >> "$DONE"
    echo "[gpu_gate] OK: $line"
  else
    rc=$?
    echo "$id  $(date -Iseconds)  FAIL rc=$rc  $line" >> "$FAILED"
    echo "[gpu_gate] FAILED rc=$rc: $line (log: $log)"
    [[ "$CONT_FAIL" -eq 1 ]] || { echo "[gpu_gate] stopping (use --continue-on-fail to keep going)"; exit "$rc"; }
  fi
done < "$QUEUE"
echo "[gpu_gate] queue drained — all cells processed."
