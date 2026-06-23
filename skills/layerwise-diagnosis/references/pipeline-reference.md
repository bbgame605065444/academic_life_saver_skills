# Pipeline Reference — CLI, artifacts, queue format, extension points

Full command surfaces for `diagnosis/layerwise/`. Everything runs from the repo root.

## capture.py (GPU)

```
python -m diagnosis.layerwise.capture
    --target {native,nas}             # required
    --output <dir>                    # required; convention: diagnosis/layerwise_out/<run_name>
    --batch_size 64                   # lower it if the checkpoint is huge (NAS w256: 64 is fine)
    --device cuda
    --reservoir 4096                  # per-layer unbiased token sample size
    --aligned_batches 8               # batches used for cross-layer aligned token sampling (CKA)
    --aligned_per_batch 512
    --seed 0
    --smoke                           # 3 batches only; output dir gets "_smoke" suffix automatically
    --force                           # skip the GPU-busy self-check — never use while experiments run

  # native target:
    --checkpoint_folder <experiments/results_real/<dataset>/<hash>/seed_<s>/h<H>>

  # nas target:
    --run_dir <experiments/elastic/runs/<name>>
    --width W --depth D --K K --horizon H
```

Behavior worth knowing:
- Built-in GPU-busy self-check: refuses to start if any compute process or significant VRAM usage is detected (defensive; the normal flow is to run it behind the gated runner so the GPU is already free).
- MSE validation runs automatically at the end: recomputes test z-MSE from saved predictions and compares to the reference (native: `metrics.json` in the checkpoint folder; NAS: hardcoded grid CSV value in `loaders.py`). Result lands in `capture_meta.json` → `validation.mse_match` (boolean) — `false` means do not trust the capture.
- Native loader resolves the dataset from the checkpoint's `config.json` → `cli_args.dataset` and builds it via `dataloaders.factory.build_dataset` (supports ETTh1/ETTh2/ETTm1/ETTm2/Weather/Electricity/Traffic/synthetic).
- NAS loader is currently ETTh1-only (see "Extending to new datasets" below).

## Analysis modules (CPU)

All five share the same CLI:

```
python -m diagnosis.layerwise.analyze_residual       --capture_dir <dir> [--allow_smoke] [--selftest]
python -m diagnosis.layerwise.analyze_baseline       --capture_dir <dir> [--allow_smoke] [--selftest]
python -m diagnosis.layerwise.analyze_geometry       --capture_dir <dir> [--allow_smoke] [--selftest]
python -m diagnosis.layerwise.analyze_representation --capture_dir <dir> [--allow_smoke] [--selftest]
python -m diagnosis.layerwise.analyze_calibration    --capture_dir <dir> [--allow_smoke] [--selftest]
```

- `--allow_smoke`: lets a module read a `_smoke` capture — only for pipeline debugging, never for real findings.
- `--selftest`: runs the module against a synthetic fixture with known pathologies (no capture needed, no GPU). Use after editing module code.
- What each module produces:

| Module | Analyzes | Outputs |
|---|---|---|
| residual | prediction errors: ACF, Ljung-Box, spectrum, per-channel/horizon/phase | `analysis/residual.json`, `figures/residual_*.png` |
| baseline | naive / seasonal-naive / ridge comparison on the same windows | `analysis/baseline.json`, `figures/baseline_*.png` |
| geometry | light-cone classification, K_fit, δ-hyperbolicity, curvature utilization, radius stratification | `analysis/geometry.json`, `figures/geometry_*.png` |
| representation | CKA, effective rank, scale-clustering ARI, probe R² | `analysis/representation.json`, `figures/representation_*.png` |
| calibration | (NAS only) PIT, coverage, σ growth, CRPS, clamp sensitivity | `analysis/calibration.json`, `figures/calibration_*.png` |

## report.py (CPU)

```
python -m diagnosis.layerwise.report --capture_dir <dir> [--compare_dir <dir2>] [--allow_smoke] [--selftest]
```

- Aggregates all `analysis/*.json` into `report_zh.md` (layer health table + findings + recommendations) and `analysis/report_summary.json` (`overall_verdict`, `top_findings`).
- `--compare_dir`: produces an additional comparison report (e.g. NAS vs native, or post-fix vs pre-fix).
- Re-run any time; it only reads what the analysis modules wrote.

## Gated runner (GPU queue)

```
bash diagnosis/layerwise/gpu_gated_run.sh --queue <queue_file> \
     [--gpu 0] [--threshold 10] [--mem-threshold 2048] [--interval 30] [--consec 2]
```

- Queue file: one shell command per line; `#` comments and blank lines ignored.
- Waits until GPU util < threshold AND VRAM < mem-threshold AND zero compute processes, debounced over `--consec` consecutive reads, before launching each line.
- Fail-fast: stops the queue on the first failing command. Progress in `<queue>.done` / `<queue>.failed`; per-command logs in `<queue_dir>/gpu_gate_logs/<timestamp>_<hash>.log`.
- Re-running the script skips lines already recorded in `<queue>.done` — appending new commands to an existing queue file is the intended workflow.
- The personal `gpu-gate` skill (`~/.claude/skills/gpu-gate/`) is an equivalent alternative; the repo-local script additionally checks compute-process count and is preferred here because it travels with the repo.

## Artifact inventory (`diagnosis/layerwise_out/<run_name>/`)

```
capture_meta.json        # model/data/validation info — check validation.mse_match FIRST
predictions.npy          # [N,H,V] z-score predictions
predictions_denorm.npy   # [N,H,V] raw units
targets.npy / targets_denorm.npy
inputs.npy               # [N,L,V] input windows (baselines use these)
train_inputs.npy / train_targets.npy   # train-split windows (ridge fitting)
sigma_z.npy / log_sigma.npy            # NAS only: σ and unclamped log σ
revin_stats.npz          # per-window normalization stats
layer_stats.json         # per-layer streaming stats (cone classification / manifold residual / radius)
tokens_reservoir.npz     # per-layer unbiased token sample (≤ reservoir size per layer)
tokens_aligned.npz       # cross-layer same-row token sample (for CKA) + row_meta
window_index.npy
capture.log
analysis/<module>.json   # per-module results incl. verdicts
figures/<module>_*.png
report_zh.md             # final aggregated report (Chinese)
```

## Self-tests (no GPU, no checkpoint needed)

After editing any suite code, validate with the built-in self-tests before running real captures:

```bash
python diagnosis/layerwise/common.py
python diagnosis/layerwise/streaming_stats.py
python diagnosis/layerwise/hooks.py              # uses the CPU placeholder model
python diagnosis/layerwise/synthetic_fixture.py
python -m diagnosis.layerwise.analyze_residual --selftest
python -m diagnosis.layerwise.analyze_geometry --selftest
# ... same pattern for the other analyze modules and report.py
```

## Extending to new datasets (NAS targets)

`diagnosis/layerwise/loaders.py` → `load_nas()` currently:
1. **Asserts `dataset == "ETTh1"`** — relax this assert to allow the new dataset.
2. Builds the TSL data with hardcoded `data="ETTh1", root_path=.../ETT-small/, data_path="ETTh1.csv"` — parameterize from the run's `config.json` (the NAS run dir records its dataset/root_path/data_path).
3. **Hardcodes the reference MSE** (`grid_csv_mse`) used for capture validation — point it at the new run's grid CSV (`experiments/elastic/eval/<run_name>_grid.csv`, the row matching the requested child config), or read it dynamically.

Native targets need no code changes for any dataset already supported by `dataloaders/factory.py`.

Keep the changes minimal and additive — this suite is read by other tooling and the zero-coupling rule means nothing in `experiments/` or `models/` may import from it.

## Known reference values (for validation sanity checks)

| Capture | Reference test z-MSE | Source |
|---|---|---|
| native ETTh1 h96 (`03e04e4f/seed_0/h96`, d64/L2/K1.0) | 0.3920 | checkpoint `metrics.json` |
| NAS ETTh1 h96 best child (w256/d3/K0.5, `ETTh1_nas_beta0_efficanet_clamp7_relmse_3d_h96_50ep`) | 0.3790 | eval grid CSV |
| ridge closed-form baseline, ETTh1 h96 | 0.3814 | `analysis/baseline.json` |

ETTh1 test split = 2785 windows (LTSF 12/4/4 convention, seq_len 96 / pred_len 96).
