# Interpretation Reference — verdicts, thresholds, problem patterns, decision tree

How to turn `analysis/*.json` + `report_zh.md` into a diagnosis with prioritized fixes.
Calibrated on the ETTh1 double diagnosis (native d64/L2/K1.0 MSE 0.3920 vs NAS w256/d3/K0.5 MSE 0.3790,
full 2785-window test set, 2026-06); thresholds and patterns generalize, the specific numbers are anchors.

## 1. Where each module stores its verdicts (they are NOT uniform)

| File | Verdict location | Shape |
|---|---|---|
| `analysis/geometry.json` | `verdicts` | dict of `{level, detail}` — keys: `cone_preservation`, `radius_health`, `hyperbolicity`, `curvature_utilization`, `rel_drift` |
| `analysis/representation.json` | `verdicts` | dict of `{level, detail}` — keys: `redundancy`, `dimensionality`, `scale_structure`, `capacity_saturation`, `token_motion` |
| `analysis/baseline.json` | `verdict` (str) + `summary` | `summary` has `overall`, `model_beats_ridge`, `gain_vs_ridge_pct` |
| `analysis/residual.json` | `summary.verdicts` + `summary.overall` | dict of plain strings — keys: `per_horizon_error`, `per_channel_error`, `ljung_box_test`, `residual_acf`, `normality_test`, `heteroscedasticity_test`, `frequency_analysis`, `error_by_phase`, `zscore_vs_denorm_consistency` |
| `analysis/calibration.json` | `overall_verdict` (NAS) or `{skipped, reason}` (native) | structured fields: `pit`, `coverage`, `sigma`, `crps`, `sharpness`, `clamp` |
| `analysis/report_summary.json` | `overall_verdict`, `top_findings[]` | each finding: `{severity, text, section}` |

Levels everywhere: `healthy` / `warning` / `pathological`.

## 2. Health thresholds (per metric)

| Metric | Healthy | Warning | Pathological | Where to read it |
|---|---|---|---|---|
| Manifold residual: on-hyperboloid fraction (at fitted K) | >99.9% | 95–99.9% | <95%, or any cone-exterior tokens | geometry → `cone_classification` |
| K_fit vs expected-K relative deviation | <1% | 1–10% | >10% | geometry → `K_fit` |
| Token pairs with geodesic/euclidean ratio >1.2 | >10% | 1–10% | <1% | geometry → `curvature_utilization` |
| δ-hyperbolicity gap (real − null surrogate) | >0.05 | 0–0.05 | ≤0 | geometry → `delta_hyperbolicity` |
| Effective-rank ratio (erank/d) | >25% | 10–25% | <10% | representation → `effective_rank` |
| Adjacent-layer CKA | <0.9 | 0.9–0.98 | >0.98 (layer ≈ identity, redundant) | representation → `linear_cka` |
| Residual lag-24 ACF | <0.1 | 0.1–0.3 | >0.3 (daily cycle not learned) | residual → `residual_acf` |
| Gain vs ridge linear baseline | >3% | 0–3% | <0 (loses to closed-form linear) | baseline → `gain_vs_ridge` |
| coverage@90 (NAS σ head) | 85–95% | ±5–10pp off | >10pp off | calibration → `coverage` |
| σ growth with horizon | monotonic increase | flat | decreasing | calibration → `sigma` |

## 3. The six known problem patterns

### Pattern A — Hyperbolic geometry unused (the most common core finding)

**Evidence signature**: geodesic/euclidean ratio p50 < 1 across all layers, ~0% pairs >1.2; δ-gap ≤ 0
(no tree structure); per-scale radius distributions fully overlap (multi-scale not radially encoded);
effective rank low (token cloud is "one thick line" on the manifold, angular collapse).

**Interpretation caveat**: ratio < 1 alone is partly inherent Minkowski-metric compression — do **not**
cite it as standalone proof. The combination (no pairs >1.2 + δ-gap ≤ 0 + radius overlap across scales +
angular collapse) is the real evidence.

**What it explains**: curvature insensitivity (changing K does nothing because tokens sit in the
near-Euclidean region), cross-channel-mixer no-gain, numerically-fixed-K still no-gain.

**Fixes** (priority order):
- P0 narrative: on data without tree structure, hyperbolic geometry acts as harmless regularization, not hierarchy modeling — adjust claims; validate on data that HAS hierarchy (e.g. Traffic road-network channels, or synthetic tree data).
- P1: enlarge embedding radius (init_scale sweep) and re-measure the ratio.
- P1: add hierarchical supervision (partial-order constraint between scales).

### Pattern B — NAS curvature elasticity dead (architecture bug)

**Evidence signature**: after `set_active_config(K=X)` with X≠1, block layers still show K_fit = 1.000;
geometry K-transition shows `onhyp_at_activeK ≈ 0` but `onhyp_if_buildK ≈ 1.0`.

**Root cause** (code-level): `models/lorentz_elastic.py` `set_active_config` only updates `blk.K` /
`blk.tmix.curvature`; `ln1/ln2/ffn/res1/res2` keep build-time K. The tmix output gets lifted at active-K
but is immediately "washed back" to the build-K manifold by residual/LN. K-elasticity perturbs one
intermediate constant without changing model geometry.

**Impact**: the NAS K search dimension is searching noise; "K=0.5 is best" conclusions are spurious.

**Fixes**: (a) propagate K to all submodules in `set_active_config` (must sync BOTH copies —
top-level and `Time-Series-Library/`), or (b) drop K from the search space and give the budget to
width/depth. After fixing, re-run this diagnosis to verify K_fit follows active K.

### Pattern C — Loses to (or barely beats) the linear baseline

**Evidence signature**: `gain_vs_ridge_pct` < 0, or positive but < 3%; per-horizon curve shows
the model wins only at short horizons and loses at long ones.

**Root cause**: usually co-occurs with Pattern D — nonlinear capacity isn't converting into prediction
gain because the predictable structure of the dataset is mostly linear (daily cycle + trend).

**Fixes**:
- P0: add a linear skip (`y = Linear(x) + f_θ(x)`) so the deep part learns only the residual; floor = ridge.
- P0 (paper): add ridge/DLinear rows to the result tables — reviewers will ask.
- P1: focus claims on short horizons (where the model genuinely wins), or use horizon-weighted training.

### Pattern D — Dimension collapse + depth redundancy

**Evidence signature**: erank/d < 10% in multiple layers; adjacent CKA > 0.98 for FFN→block_out
(LorentzFFN ≈ identity) and/or rope→efficanet (EffiCANet ≈ identity); probe R² peaks at an early layer
and never improves with depth; only tmix layers show low CKA (actually doing work).

**What it explains**: "capacity saturation" — making the model wider/deeper does nothing because the
added capacity immediately collapses.

**Fixes**:
- P1: shrink the model (the same accuracy should hold at a fraction of d_model/depth); extend NAS width search downward.
- P1: investigate why FFN learned identity (gate/residual init pressure?).
- P2: effective-rank regularization or DropPath to force layer differentiation.

### Pattern E — Residual structure (the model is missing something learnable)

**Evidence signature**: lag-k ACF > 0.3 at a period the data has (for hourly data: lag-24 daily cycle);
Ljung-Box p≈0 (residuals far from white noise); one channel's error several × the median; error
concentrated in a time-of-day band; heteroscedastic + heavy-tailed residuals.

**Root cause check**: compare the dominant residual period against the patch scales — e.g. scales
[4,8,16] cannot align a 24-hour cycle.

**Fixes**:
- P0: change patch scales to include the missing period (e.g. [4,8,24] — must divide seq_len).
- P1: per-channel loss weighting or per-channel reporting for the outlier channel.
- P1: heteroscedasticity → NLL head is the right direction (validated where calibration is healthy).

### Pattern F — σ calibration (check before blaming the NLL head)

**Evidence signature healthy**: coverage@90 ≈ 90%, σ grows with horizon, CRPS/MAE < 1, clamp choice irrelevant.
**Evidence signature pathological**: coverage@90 < 50%, U-shaped PIT histogram, σ collapsed/inflated.

**Key insight from ETTh1**: σ pathology is dataset-specific (Traffic/Electricity with many channels +
β=0 gradient vanishing), NOT a universal NLL-head defect. Diagnose per dataset before "fixing" σ.

**Fixes when pathological**: β > 0 in the β-NLL loss, σ warmup, or `--nll_stable_sigma` (softplus σ).

## 4. Decision tree (symptom → check → root cause)

```
Symptom: changing K has no effect on accuracy (curvature insensitivity)
 ├─ check geometry.verdicts.curvature_utilization
 │   ├─ ratio≈1 and >1.2-fraction≈0  → Pattern A (tokens near-Euclidean) → enlarge radius / different data
 │   └─ ratio fine but K_fit ≠ active K → Pattern B (K not propagated)   → fix set_active_config

Symptom: wider/deeper model gives no gain (capacity saturation)
 ├─ check representation.verdicts.{dimensionality, redundancy, capacity_saturation}
 │   ├─ erank ratio <10%        → Pattern D (collapse)   → shrink / regularize
 │   └─ CKA>0.98 on some layers → those layers redundant → remove layers / check init

Symptom: overall MSE worse than other papers / expectations
 ├─ check baseline.summary.gain_vs_ridge_pct
 │   ├─ <0  → Pattern C (loses to linear) → add linear skip
 │   └─ >0 but small → check residual.summary.verdicts.residual_acf
 │       └─ pathological at lag-24 → Pattern E (missing daily cycle) → patch scales += 24

Symptom: NLL training unstable / cannot select good checkpoints
 ├─ check calibration verdicts
 │   ├─ coverage<50% + U-shaped PIT → σ-collapse (Pattern F) → β>0 / σ warmup
 │   └─ coverage normal → σ is NOT the problem; look elsewhere (Patterns C/D/E)
```

## 5. Reporting discipline

- Every pathological finding needs: the metric value, the threshold it crossed, which pattern it maps to, and the proposed fix WITH a verification experiment ("how we'll know the fix worked").
- Report healthy items too — they prevent wasted fixes (e.g. "σ calibration is healthy, do not touch the NLL head").
- When a verdict seems surprising, look at the corresponding figure before reporting it
  (`figures/` mapping: geometry → `geometry_cone_*.png`, `geometry_curvature_util.png`, `geometry_delta_hyp.png`,
  `geometry_radius_by_layer.png`; representation → `representation_cka_heatmap.png`, `representation_effective_rank.png`,
  `representation_probe_r2.png`; residual → `residual_acf.png`, `residual_horizon_curve.png`; baseline →
  `baseline_horizon_compare.png`, `baseline_skill_heatmap.png`; calibration → `calibration_*.png`).
- Findings that don't match any pattern A–F are the most valuable ones — flag them explicitly as new patterns and describe the evidence carefully.
