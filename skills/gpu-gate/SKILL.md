---
name: gpu-gate
description: Gate GPU jobs — wait until an NVIDIA GPU is idle, then auto-launch the next queued sweep/training command. Use when the user wants to queue experiments to run when the GPU frees up, auto-launch the next sweep cell, monitor GPU util and start tasks automatically, or chain training runs back-to-back on a shared GPU.
---

# GPU Gate

Watch an NVIDIA GPU and launch queued work the moment it goes idle. Project-agnostic: you supply a **queue file** of shell commands; the engine handles GPU polling, sequencing, logging, and resume.

`scripts/` (resolve relative to this SKILL.md):
- `gpu_wait.sh` — blocks until a GPU is idle (util < threshold for N consecutive reads), then exits 0. For Monitor until-loops or pre-launch gating.
- `gpu_gate.sh` — runs a whole queue file, gating each command on `gpu_wait.sh`. Resumable.

Defaults: `--gpu 0 --threshold 10 --interval 30 --consec 2`. `--consec 2` debounces momentary dips (must read idle twice). Add `--mem-threshold MiB` to also require free VRAM (catches jobs that idle the SMs but hold memory).

## Pick a mode

**Mode A — hands-off (recommended).** Run the whole queue as one background process; get notified when it drains. No /loop needed.

1. Build the queue file — one command per line, `#` comments ok. One line per sweep cell / training run. Example `/tmp/sweep.queue`:
   ```
   # Best_v1 EffiCANet — remaining Weather horizons
   bash sweep_efficanet_qgate.sh --horizon 192
   bash sweep_efficanet_qgate.sh --horizon 336
   bash sweep_efficanet_qgate.sh --horizon 720
   ```
2. Launch in the background (Bash `run_in_background: true`):
   ```
   bash ~/.claude/skills/gpu-gate/scripts/gpu_gate.sh --queue /tmp/sweep.queue --threshold 10
   ```
3. You'll be notified on completion. Progress is in `<queue>.done` / `<queue>.failed`; per-cell logs in `<queue dir>/gpu_gate_logs/`. Stops on first failure unless `--continue-on-fail`.

**Mode B — agent-in-the-loop (use with `/loop`).** You stay in control between cells (e.g. to inspect metrics before launching the next).

1. Block on the GPU using the **Monitor** tool so you're notified the instant it frees:
   ```
   bash ~/.claude/skills/gpu-gate/scripts/gpu_wait.sh --threshold 10 --gpu 0
   ```
   (Monitor surfaces each stdout line; the loop exits when the gate releases.)
2. When it releases, launch the next pending cell (background Bash), inspect results.
3. Re-arm by continuing the `/loop`. End the loop when the queue is empty.

## Notes
- Foreground execution in Mode A is intentional: the next gate only opens after the current cell finishes and the GPU truly idles.
- Multi-GPU: run one `gpu_gate.sh` per `--gpu IDX` with separate queue files.
- Don't lower `--threshold` to 0; background processes (display, other users) keep util slightly above zero. ~5–10% is the right idle band.
- Verify `nvidia-smi` exists and pick the right `--gpu` index (`nvidia-smi -L`) before relying on the gate.
