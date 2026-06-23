# GPU-gated, idempotent runner pattern (step 8)

The goal: launch an experiment that **never contends** with a job already on the GPU,
**resumes** cleanly if it dies, and doesn't fall into the conda-`PATH` relaunch trap.
Launch it in the background and stop the turn — it runs across turns.

## Why each piece exists

- **GPU gate** — poll until the currently-running job's *script process* exits, then
  start. Gating on the parent script (not just `train.py`) avoids jumping into the gap
  between a job's train and eval phases.
- **Idempotent (skip-if-done)** — if a cell's output file already exists, skip it. This
  is what makes a killed/restarted batch *resume* instead of redoing finished work.
- **conda `PATH` export** — a background/cron-relaunched shell often lacks conda on
  `PATH`, so `python` exits `rc=127` and the loop "mysteriously" dies. Export it.
- **Per-item resource knobs** — memory-heavy items (more channels/experts) get a smaller
  batch size so one outlier doesn't OOM the whole batch.

## Template

```bash
#!/usr/bin/env bash
# <what this runs and why>. Additive: new flags default-off; each run uses its own
# --tag → its own output dir, so prior results are untouched. GPU-gated; idempotent.
set -uo pipefail
export PATH=/home/ll/miniconda3/bin:$PATH          # PATH-trap guard (python rc=127)
export PYTORCH_ALLOC_CONF=expandable_segments:True
cd /path/to/repo
mkdir -p logs
LOG=logs/<name>.log
COMMON="--epochs 50 ... --new_flag value"          # the recipe (one variable vs control)

run() {  # $1=item $2=tag $3=batch_size
  local IT="$1" TAG="$2" BS="$3" OUT="eval/${IT}_${TAG}.csv"
  if [ -f "$OUT" ]; then echo "[run] SKIP ${IT}/${TAG} (done)" | tee -a "$LOG"; return; fi
  echo "[run] $(date) >>> ${IT}/${TAG} bs=${BS}" | tee -a "$LOG"
  if python train.py --item "$IT" --tag "$TAG" --batch_size "$BS" $COMMON >>"$LOG" 2>&1; then
    if python eval.py  --item "$IT" --run "runs/${IT}_${TAG}" >>"$LOG" 2>&1; then
      echo "[run] $(date) ${IT}/${TAG} DONE → $OUT" | tee -a "$LOG"
    else echo "[run] $(date) ${IT}/${TAG} EVAL FAIL" | tee -a "$LOG"; fi
  else echo "[run] $(date) ${IT}/${TAG} TRAIN FAIL" | tee -a "$LOG"; fi
}

# GPU gate: wait for the currently-running batch (and any train proc) to exit
echo "[run] $(date) GPU-GATE: waiting..." | tee -a "$LOG"
while pgrep -f "other_running_runner.sh" >/dev/null 2>&1 || pgrep -f "train.py --item" >/dev/null 2>&1; do sleep 60; done
sleep 20
echo "[run] $(date) gate open. python=$(which python)" | tee -a "$LOG"

run datasetA  myvariant 32
run datasetB  myvariant 16   # heavier → smaller batch (OOM guard)
echo "[run] $(date) ALL DONE" | tee -a "$LOG"
```

Launch and verify it is *waiting*, not contending:

```bash
chmod +x run_<name>.sh
nohup bash run_<name>.sh >/dev/null 2>&1 &
sleep 5; tail -n 3 logs/<name>.log          # should show "GPU-GATE: waiting..."
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
```

Then **stop the turn**. Report: what's queued, in what order, the ETA, and how to watch
(`tail -f logs/<name>.log`).

## Reordering / skipping a queued batch mid-flight

Editing a running bash script is unreliable. Instead, kill the *script* process (not its
python child, whose cmdline differs) — the in-flight train continues and its checkpoint
still saves; later cells won't start. Then relaunch a corrected, idempotent runner: it
skips the finished cells and resumes. If you killed mid-train, the checkpoint exists, so
add a one-line eval-recovery for that cell at the top of the new runner.

Note: `pkill`/`kill` may report a nonzero exit (signal propagation) — verify with a
separate `pgrep` rather than trusting the exit code.
