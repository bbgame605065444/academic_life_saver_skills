#!/usr/bin/env bash
# Block until a target NVIDIA GPU is idle (util < threshold for N consecutive
# checks), then exit 0. Designed to be run inside Claude Code's Monitor tool
# until-loop, or stand-alone before launching a job.
#
#   gpu_wait.sh [--gpu IDX] [--threshold PCT] [--mem-threshold MiB]
#               [--interval SEC] [--consec N]
#
# Defaults: gpu 0, threshold 10%, mem-threshold 0 (ignored), interval 30s,
# consec 2 (must read idle twice in a row to debounce momentary dips).
set -uo pipefail

THRESH=10; GPU=0; INTERVAL=30; CONSEC=2; MEM_THRESH=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpu)            GPU="$2"; shift 2;;
    --threshold)      THRESH="$2"; shift 2;;
    --mem-threshold)  MEM_THRESH="$2"; shift 2;;
    --interval)       INTERVAL="$2"; shift 2;;
    --consec)         CONSEC="$2"; shift 2;;
    *) echo "[gpu_wait] unknown arg: $1" >&2; exit 2;;
  esac
done

command -v nvidia-smi >/dev/null || { echo "[gpu_wait] nvidia-smi not found" >&2; exit 3; }

hits=0
while true; do
  # nvidia-smi csv 输出是逗号分隔（"81, 9758"）：必须把逗号转成空白，否则
  # read 把两个字段粘成一个 token（"81,9758"），算术比较报错 → 门控永不释放。
  # Fixed 2026-06-02.
  read -r util mem < <(nvidia-smi -i "$GPU" \
      --query-gpu=utilization.gpu,memory.used \
      --format=csv,noheader,nounits 2>/dev/null | tr -d ' ' | tr ',' ' ' | tr '\n' ' ')
  util="${util:-100}"; mem="${mem:-999999}"
  if [[ "$util" -lt "$THRESH" && ( "$MEM_THRESH" -eq 0 || "$mem" -lt "$MEM_THRESH" ) ]]; then
    hits=$((hits+1))
    echo "[gpu_wait] gpu$GPU idle: util=${util}% mem=${mem}MiB ($hits/$CONSEC)"
    if [[ "$hits" -ge "$CONSEC" ]]; then
      echo "[gpu_wait] gpu$GPU FREE — releasing gate"
      exit 0
    fi
  else
    hits=0
    echo "[gpu_wait] gpu$GPU busy: util=${util}% mem=${mem}MiB — waiting ${INTERVAL}s"
  fi
  sleep "$INTERVAL"
done
