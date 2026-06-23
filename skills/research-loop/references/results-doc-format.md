# Results-doc format (step 9)

The results doc is the **structured tables** — the place a reader (or a future paper)
goes for "what are the numbers". Where the research log is narrative, this is dense and
comparative. The cardinal rule: **show all the reference points, in one consistent unit,
with an honest verdict** — so no one can cherry-pick a misleading number.

## The main table: every variant, each vs baseline

One row per dataset/setting; columns for the baseline and **every experiment variant**,
each annotated with **Δ-vs-baseline**. Don't keep variants in scattered sub-sections — a
reader wants them side by side.

```markdown
| setting | baseline | variant-A (Δ) | variant-B (Δ) | variant-C (Δ) | verdict |
|---|---|---|---|---|---|
| ETTm1 | 0.3896 | **0.3685 (−5.4%)** ✅ | 0.3688 (−5.3%) | 0.3813 (−2.1%) | A best; C= real-MoE |
```

- Pick **one unit** and state it (e.g. all-horizon-avg denorm MSE, test split). Don't mix
  units (a normalized 0.96 next to a denorm 0.45 is how people mislead themselves).
- Put the metric **and its Δ-vs-baseline** in each cell. The Δ is what readers actually compare.
- Mark in-progress cells (`⏳`) and skipped cells (`—(skipped)`) explicitly, so "blank"
  never gets misread as "zero" or "done".

## Reference points: don't report a number in isolation

A single MoE/model number is meaningless without its baselines. Report the full set so a
"win" can't hide. Example reference set for a mixture/ensemble model:

| reference | meaning |
|---|---|
| best-single | best fixed single component (no combining) |
| uniform / ensemble | equal-weight average — the trivial-but-strong baseline |
| the model | the learned/combined output |
| oracle | per-sample best-of-components — a label-dependent ceiling, *not deployable* |

The honest test is often **model vs uniform**, not model vs baseline: beating a weak
baseline while *losing to the equal-weight average* means the gain is ensembling, not the
mechanism you claimed.

## Verdict: real effect vs artifact, and what to cite

End each result with a verdict that protects future readers from citing a trap:
- **Did it meet the pre-registered criterion?** (from the research-log plan)
- **Real or artifact?** e.g. "beats baseline but loses to uniform ⇒ ensemble gain, not
  routing"; or "the −2.4% was a checkpoint-selection artifact (saved an untrained gate)".
- **Reporting rule** — say which row to cite for which claim, and which rows are **traps**
  (don't headline): undertrained checkpoints, wrong-unit numbers, metrics that look good
  but fail the real test.

## Parameter / cost accounting (if relevant)

If you report model size, state the **method** and don't conflate total with active:
`total = sum(p.numel())`; `active = params whose forward runs under the routing` (= total
for a dense/soft model; = backbone + top-k for a sparse one). Keep params separate from
FLOPs (a weight-shared model can be small in params but run the trunk K×).
