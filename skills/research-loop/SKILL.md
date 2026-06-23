---
name: research-loop
description: >-
  A disciplined research-iteration loop for empirical ML / code experiments:
  diagnose a problem with code + real numbers → write it up → literature-review
  principled fixes with citation links → plan one falsifiable experiment →
  implement it as an additive, default-OFF change → smoke-test → queue it
  GPU-gated → backfill the results doc → pick the next problem. Use this
  WHENEVER the user is doing iterative empirical research: diagnosing why a
  model/metric underperforms, designing the next ablation, asking "what should I
  try next", running and documenting experiments on a shared GPU, or wanting to
  turn a vague "make X better" into a documented, falsifiable experiment.
  Trigger even when the user only describes a symptom ("train loss drops but val
  is flat", "the gate loses to baseline", "ETTm2 is worse than the baseline") or
  says "improve" / "fix" / "investigate" / "diagnose" / "loop on this" — this
  skill structures the whole investigate→experiment→document cycle, not one step.
---

# Research loop

This skill turns research from "tinker until something works" into a **repeatable,
documented loop**. Each pass produces a falsifiable experiment and a written record,
so findings compound instead of evaporating. It is built for empirical work where
experiments run on a GPU and take minutes-to-hours — so **one iteration spans turns**:
you drive the loop up to *launching* the experiment, then stop; the next iteration
resumes when results land.

The examples below are from a Lorentz-RWKV time-series codebase, but the loop is
general — substitute your own files, runner, and metric.

## The loop (9 steps, one pass)

```
1 diagnose (code+numbers) → 2 write the problem → 3 literature review →
4 write the lit review (cite links) → 5 plan ONE experiment → 6 implement (additive, OFF by default) →
7 smoke-test → 8 queue GPU-gated, then STOP ──(hours pass)──▶ 9 backfill results → back to 1
```

You will usually run steps 1–8 in one turn and step 9 (plus the next step 1) when the
experiment finishes. Keep a short todo list so you don't drop a step.

### 1. Diagnose with code and numbers — not from memory

The single most common failure is theorizing a cause without measuring it. **Write a
throwaway script** that reads the *actual* logs / checkpoints / CSVs and extracts the
evidence: the curve that misbehaves, the per-group breakdown, the exact number that's
wrong. Quote `file:line` for anything structural. The output of this step is a
*quantified symptom*, e.g. "val_mse bottoms at the first joint epoch (ep10) then rises
to 0.652 while train_loss keeps falling 5.9→4.3" — never a guess like "probably
overfitting." If you can't measure it yet, the first experiment is a measurement.

Prefer a script over eyeballing: it's reproducible and you can re-run it next iteration.

### 2. Write the problem down (research-log)

Append a dated entry to the **research log** (`references/research-log-format.md`): the
symptom, the diagnostic numbers/tables from step 1, and your *hypothesis of the
mechanism*. Writing forces precision and gives the lit review (step 3) a concrete target.
A problem you can't state in two sentences with a number isn't diagnosed yet — go back to 1.

### 3. Literature review — find principled fixes

Look for **published, principled** solutions to the *mechanism* you named (not ad-hoc
hacks). Use `WebSearch` / `WebFetch`, the project's own paper references, and your
knowledge of the field. Two discipline checks that save whole wasted iterations:
- **Reconcile with prior results.** Before proposing X, check the project's notes/memory
  and git history — has X been tried or ruled out here? Don't re-run a dead end.
- **Prefer a paper behind it.** A method with a citation and a known mechanism is more
  likely to generalize than something you invented to fit this one symptom.

### 4. Write the lit review with citation links

In the research log, list the candidate fixes — each as *one-line mechanism + a real,
resolvable link* (arXiv id, DOI, or URL) — then state which you'll try first and why.
The links matter: they let you (and the user) verify the claim and find implementation
details later. Don't cite from memory if you can fetch and confirm.

### 5. Plan ONE experiment (falsifiable)

A good plan fits in a few lines and pins down four things:
- **The one variable** you change (change one thing → an interpretable result).
- **The control / baseline** you compare against.
- **The falsifiable success criterion** — a specific inequality on a specific metric,
  written *before* running so the goalposts can't move. E.g. "`MoE_test < uniform_test`
  on ETTm2" or "val_mse improves ≥2% over the β=0 control".
- **The exact command** that will run it.

If a change is worth running, it's worth predicting what result would *falsify* the
hypothesis. Vague goals ("see if it's better") produce uninterpretable runs.

### 6. Implement — additive and OFF by default

Make the change so that **with the new flag absent, behavior is byte-identical** to
before. This is not pedantry: it protects experiments already running, keeps prior
results reproducible, and lets you A/B the change cleanly. Concretely:
- New behavior behind a `--flag` / config key that defaults to the current behavior.
- Guard new loss/branch code with `if flag:` so the default path is untouched.
- If a file is duplicated in the repo (e.g. two `layers/` copies), sync both.
- Record the new knob in whatever config/manifest the run writes, so eval can rebuild it.

### 7. Smoke-test (cheap, on CPU)

Before spending GPU hours, prove two things with a tiny CPU run:
- **Regression**: with the flag off, the smoke still passes (byte-identical path intact).
- **New path works**: with the flag on, it runs end-to-end and the new code executes
  (print a diagnostic — a histogram, a shape, a loss term — that confirms it's active).
If eval reloads checkpoints, also confirm `load_state_dict` round-trips the new params.

### 8. Queue on the GPU — gated, idempotent, non-contending — then STOP

**Never contend with a running job.** Use the gpu-gated idempotent runner pattern in
`references/gpu-runner-pattern.md`: wait until the current job exits, skip any cell whose
output already exists (so restarts resume), and export the conda `PATH` to avoid the
`rc=127` relaunch trap. Launch it in the background, confirm it's *waiting* (not
contending), report the queue state, and **stop the turn**. The experiment runs across
turns; trying to block on it wastes context.

### 9. Document the result, then loop

When the run finishes:
- **Backfill the results doc** (`references/results-doc-format.md`): the metric in a
  consistent unit (e.g. all-horizon-avg), **Δ-vs-baseline**, *all* relevant reference
  points (not just the favorable one), and an **honest verdict** — did it meet the
  step-5 criterion? Is it a real effect or an artifact (e.g. an ensemble gain mislabeled
  as a routing gain)? Flag traps so a future reader doesn't cite a misleading number.
- **Save the durable finding** to memory (what was non-obvious and will matter next time).
- **Pick the next problem** from what the results exposed: the largest unexplained gap,
  the criterion that failed, or the new question raised — and go to step 1.

## Cross-cutting principles

- **Numbers before narrative.** Every claim about what's wrong traces to a measurement.
- **Additive, default-off.** The default path stays byte-identical; new work never
  disturbs running experiments or prior results.
- **Principled over ad-hoc.** Lit-backed methods, reconciled against prior results, beat
  one-off hacks that overfit a single symptom.
- **Set the falsifiable criterion before running.** No moving goalposts.
- **GPU etiquette.** Gate, idempotent, don't contend, export conda PATH.
- **Honest reporting.** Show all reference points; distinguish real effects from
  artifacts; report what *failed*; mark traps. A clean negative result is a result.
- **One iteration per turn.** Drive to launch, then stop and report. Resume on completion.

## Artifacts this loop maintains

| file | what | format |
|---|---|---|
| research log (append-only `.md`) | the narrative: per-iteration problem → diagnosis → lit review (cited) → plan → result | `references/research-log-format.md` |
| results doc (structured `.md`) | the tables: every variant × metric, Δ-vs-baseline, verdict | `references/results-doc-format.md` |

Read the relevant reference file when you reach the step that writes to that artifact.
The gpu-runner template (step 8) is in `references/gpu-runner-pattern.md`.

## Starting a fresh investigation

If no research log exists yet, create one and write the first problem entry (step 2)
before diagnosing further — naming the problem is half the work. If you're handed a vague
"make X better", your first job is steps 1–2: turn it into a measured symptom with a
hypothesis. Don't jump to a fix before you can state the problem with a number.
