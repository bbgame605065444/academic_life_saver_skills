# Research-log format (steps 2, 4, 9)

The research log is an **append-only narrative** — one entry per iteration, newest at the
bottom (or top; pick one and keep it). It records *how you got here*: the problem, what
the literature says, what you tried, and what happened. It is the thing that lets the next
iteration (and the next person) avoid re-deriving everything. Keep entries tight; link to
the results doc for big tables rather than pasting them.

One markdown file per investigation, e.g. `research_log_<topic>.md`.

## Entry template

```markdown
## Iter N — <one-line problem title>  (YYYY-MM-DD)

**Problem.** <2-sentence symptom WITH a number>, e.g. "val_mse bottoms at the first
joint epoch (ep10=0.626) then rises to 0.652 while train_loss keeps falling 5.9→4.3."
**Evidence.** <the diagnostic — a small table or the script + key numbers; quote file:line>

**Hypothesis (mechanism).** <why it happens>, e.g. "train minimizes NLL but we select on
MSE; NLL drops via σ-collapse, not μ → MSE flat. Plus immediate joint-phase overfit."

**Literature.** Candidate principled fixes (mechanism — link):
- β-NLL: weight per-elem NLL by detached (σ²)^β so σ-collapse stops dominating the
  gradient — Seitzer et al. 2022, https://arxiv.org/abs/2203.09168
- ReduceLROnPlateau: decay LR on val stall instead of burning patience — standard.
> Reconciled with prior results: <what's already been tried/ruled out here, with a link
> to the note/commit>.

**Plan.** Change ONE thing: <flag/module>. Control: <baseline>. Success criterion
(set before running): <metric inequality>. Command: `...`. Default-off ⇒ byte-identical.

**Result.** <filled in step 9> — met criterion? <yes/no + number>. Real or artifact?
<verdict>. Δ-vs-baseline: <%>. Full table: <link to results doc §>. Next: <the problem
this exposed → iter N+1>.
```

## Why each field

- **Problem with a number** — forces step 1 to actually measure; "probably overfitting"
  is not a problem statement.
- **Hypothesis (mechanism)** — gives the lit review a precise target and makes the result
  interpretable (you predicted *why*, so the result confirms or refutes a mechanism).
- **Literature with links** — real, resolvable citations let anyone verify the claim and
  find implementation details; "reconciled with prior results" prevents re-running dead ends.
- **Plan with a pre-registered criterion** — no moving goalposts; the result is a clean
  yes/no against something you committed to before seeing it.
- **Result with an honest verdict** — including "didn't work" and "the gain was an
  artifact, not the mechanism I hypothesized". This is what compounds.
