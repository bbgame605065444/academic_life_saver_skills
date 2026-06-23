---
name: layerwise-diagnosis
description: Run and interpret layer-wise diagnostics on trained Lorentz-RWKV checkpoints using the diagnosis/layerwise/ suite (GPU capture → CPU analyze → report → remediation plan). Use whenever the user wants to diagnose a trained model or checkpoint (native or NAS subnet), asks why a model underperforms or barely beats a linear/ridge baseline, wants to check manifold/geometry health (light-cone position, curvature utilization, K-mismatch), suspects dimension collapse or redundant/identity layers, wants residual analysis (missing periodicity, lag-24 ACF), σ-calibration checks, or a layer-by-layer comparison of two checkpoints. Also use when the user mentions 逐层诊断, 诊断 a checkpoint, capture/analyze, diagnosis/layerwise_out, or finishes training a model and wants to understand what is wrong with it.
---

# Layer-wise Diagnosis of Lorentz-RWKV Checkpoints

Diagnose a trained checkpoint layer by layer: **capture** activations over the full test set (GPU) → **analyze** with CPU modules → **interpret** findings against known problem patterns → propose prioritized fixes.

The suite lives in `diagnosis/layerwise/` and is zero-coupling: it only reads checkpoints, it never writes into experiment directories. All outputs go to `diagnosis/layerwise_out/<run_name>/`.

## Hard constraints — internalize before doing anything

1. **Never contend with a running experiment for the GPU.** Capture needs the GPU (CUDA RWKV kernel). Check `nvidia-smi` first. If any compute process is running, queue the capture through the gated runner (Phase 1) instead of running it directly — a diagnostic is never worth slowing down a multi-hour training run. `capture.py` has its own busy-check and refuses to start on a busy GPU; never pass `--force` to override it while an experiment is running.

2. **Real diagnostics use the FULL test set.** `--smoke` (3 batches) exists only to verify the pipeline works; smoke outputs get a `_smoke` suffix and analysis modules refuse them. Never present smoke numbers as findings.

3. **MSE validation gates trust.** After capture, the suite recomputes test MSE from its own artifacts and compares it to the checkpoint's known baseline (native: its `metrics.json`; NAS: its eval grid CSV). If `capture_meta.json` → `validation.mse_match` is `false` (>2% deviation), the capture loaded the wrong thing (wrong subnet config, wrong split, wrong checkpoint) and every downstream analysis is meaningless. Stop, find the mismatch cause, re-capture. Never interpret an unvalidated capture.

4. **Native and NAS captures need separate processes.** They bind conflicting `models`/`layers` packages (top-level vs Time-Series-Library copies). One `python -m diagnosis.layerwise.capture` invocation per target — separate shell commands satisfy this automatically; never try to capture both targets inside one Python process.

## Phase 0 — Establish the target and what already exists

Two kinds of target:

| Target | What identifies it | Example |
|---|---|---|
| **native** | run dir under `experiments/results_real/<dataset>/<hash>/seed_<s>/h<H>` containing `config.json` + `checkpoint.pth` + `metrics.json` | `experiments/results_real/ETTh1/03e04e4f/seed_0/h96` |
| **nas** | supernet run dir under `experiments/elastic/runs/<name>` **plus** a child config (width/depth/K/horizon) | `ETTh1_nas_beta0_efficanet_clamp7_relmse_3d_h96_50ep` sliced at width=256 depth=3 K=0.5 h=96 |

Before launching anything, check `diagnosis/layerwise_out/` for an existing capture of the same target:
- `capture_meta.json` exists with `mse_match: true` → capture done; skip to Phase 2 (or Phase 3 if `analysis/` is already populated).
- Only `_smoke` dirs exist → pipeline verified, but no real capture yet; do Phase 1.
- User only wants interpretation of existing results → jump straight to Phase 3.

If the user gives a NAS run without a child config, get the best child from the run's eval grid CSV (`experiments/elastic/eval/<run_name>_grid.csv`, lowest denorm-MSE row) and confirm it with the user.

## Phase 1 — Capture (GPU, queued)

Compose the commands (full CLI in `references/pipeline-reference.md`). Always smoke first, then full — a smoke failure costs 1 minute, a full-capture failure costs the whole GPU slot:

```bash
# native target
python -m diagnosis.layerwise.capture --target native \
    --checkpoint_folder <ckpt_dir> \
    --output diagnosis/layerwise_out/<run_name> --batch_size 64 --smoke
python -m diagnosis.layerwise.capture --target native \
    --checkpoint_folder <ckpt_dir> \
    --output diagnosis/layerwise_out/<run_name> --batch_size 64

# NAS target: replace --checkpoint_folder with
#   --run_dir <supernet_run_dir> --width W --depth D --K K --horizon H
```

Run-name convention: `native_<dataset>_h<H>` and `nas_<dataset>_w<W>_d<D>_K<K-no-dot>_h<H>` (e.g. `nas_ETTh1_w256_d3_K05_h96`).

**Run path depends on GPU state** (`nvidia-smi --query-compute-apps=pid --format=csv,noheader`):

- **GPU busy** (the usual case): append commands to a queue file and start the gated runner in the background (Bash `run_in_background: true`). Each queue line must be self-contained — prefix it with `cd <repo_root> && ` so it runs correctly no matter where the runner was started:
  ```bash
  cat >> diagnosis/layerwise_out/capture.queue <<'EOF'
  cd /mnt/sdc/codes/Lorentz-rwkv && <smoke command on one line>
  cd /mnt/sdc/codes/Lorentz-rwkv && <full command on one line>
  EOF
  bash diagnosis/layerwise/gpu_gated_run.sh \
      --queue diagnosis/layerwise_out/capture.queue --mem-threshold 2048
  ```
  The runner executes each line once the GPU is idle (util <10%, mem <2GiB, zero compute procs, debounced). Tell the user it will start automatically when the GPU frees. Progress: `<queue>.done` / `<queue>.failed`; per-command logs in `diagnosis/layerwise_out/gpu_gate_logs/`. Already-done lines are skipped on re-run, so appending to an existing queue is safe.
- **GPU idle**: run the commands directly, still smoke → full.

**After capture**: confirm `capture_meta.json` → `validation.mse_match == true` before going further.

## Phase 2 — Analyze (CPU, anytime, re-runnable)

Pure CPU; safe to run regardless of GPU state, and safe to re-run (idempotent overwrite).

```bash
for MOD in residual baseline geometry representation calibration; do
    python -m diagnosis.layerwise.analyze_$MOD --capture_dir diagnosis/layerwise_out/<run_name>
done
python -m diagnosis.layerwise.report --capture_dir diagnosis/layerwise_out/<run_name>
```

- `analyze_calibration` only produces results for NAS captures (needs the σ head). On native it writes `{skipped, reason}` and exits cleanly — that is not a failure.
- To compare two captures (native vs NAS, or before/after a fix):
  ```bash
  python -m diagnosis.layerwise.report --capture_dir <dir_A> --compare_dir <dir_B>
  ```

## Phase 3 — Interpret

This is where the value is — never stop at "the report was generated". Read **`references/interpretation.md`** now; it has the health thresholds, the six known problem patterns (A–F), the symptom→root-cause decision tree, and the per-module verdict JSON locations (they differ between modules).

1. Collect every warning/pathological verdict from `analysis/*.json` (see interpretation.md §1 for where each module stores its verdicts).
2. Read `report_zh.md` for the aggregated layer-health table and `analysis/report_summary.json` for `top_findings`.
3. Map each finding to a problem pattern (A–F) or flag it as a new pattern. Check the known caveats — some metrics have interpretation traps (e.g. geodesic/euclidean ratio < 1 is partly a Minkowski-metric artifact, not direct proof that geometry is unused).
4. Cross-check surprising verdicts against the figures (`figures/*.png`) before reporting them.
5. Produce the findings summary in this shape (Chinese, matching the report language):

```
## 诊断结论 — <target>
### 验证状态        ← MSE match、窗口数、能否信任
### 病理发现        ← 每条：证据(数值) → 对应模式(A–F) → 根因
### 健康项          ← 没问题的部分同样要报告（避免误修）
### 行动清单        ← P0/P1/P2，每条附"验证实验"（怎么确认修复有效）
```

## Generalizing beyond ETTh1

- **Native checkpoints on any dataset** (ETTh1/ETTh2/ETTm1/ETTm2/Weather/Electricity/Traffic): work out of the box — the loader reads the dataset name from the checkpoint's `config.json` and the MSE baseline from its `metrics.json`.
- **NAS subnets on non-ETTh1 datasets**: `diagnosis/layerwise/loaders.py:load_nas` currently asserts `dataset == "ETTh1"` and hardcodes the reference MSE. Diagnosing a NAS run on another dataset requires a small extension of `load_nas` first — see "Extending to new datasets" in `references/pipeline-reference.md`. Tell the user before making that change.
- **Window counts differ per dataset** — validate against the loader's reported count (ETTh1's 2785 is not a universal constant).

## References

- `references/pipeline-reference.md` — full CLI of capture/analyze/report, artifact inventory, queue-file format, self-tests, extending to new datasets.
- `references/interpretation.md` — verdict JSON locations, health thresholds, six problem patterns, decision tree. **Always read before writing the Phase 3 summary.**
