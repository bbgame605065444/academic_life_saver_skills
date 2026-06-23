---
name: learn-pack
description: >-
  Turn a research-paper PDF into a self-verifying "手算=单元测试" (hand-calc = unit
  test) teaching package — a learn_<topic>/ directory with a by-hand walkthrough,
  from-scratch numpy code + autograder, illustrative figures, a deeper numerical
  study, and a connection doc wiring the method to the Lorentz-RWKV codebase.
  Modeled on the existing learn_cyclenet/ and learn_wavelet/ packages. Use this
  skill whenever the user types /learn-pack, points at a PDF (especially under
  ref_paper/) and asks to "write a tutorial", "讲解这篇论文", "做个教学包", "学这个方法",
  "手算 + 从零实现", or wants to understand a paper by re-deriving its core
  mechanism by hand and re-implementing it from scratch with tests and plots.
  Also trigger when the user wants to connect a paper's idea to this repo's code,
  or asks for a hands-on, hand-calculation-driven explainer of any TS / geometry /
  NAS / wavelet method. Prefer this skill over a plain prose summary whenever the
  goal is to *learn a method deeply by building it*, not just read about it.
---

# learn-pack · 论文 → 「手算=单元测试」教学包

Produce a `learn_<topic>/` package that teaches one paper's core mechanism the way
`learn_cyclenet/` and `learn_wavelet/` do: the reader works the math out **by hand**,
then implements it from scratch in plain numpy, and an autograder checks the code
against the **exact numbers they computed by hand**. The package ships fully built and
self-verified — the reference solution is green and the figures are rendered before the
learner ever opens it.

These packages are valuable because they collapse three things that are usually separate
— a derivation, a unit test, and runnable code — into one mutually-reinforcing object.
That only works if you protect the invariants below; a package that looks right but whose
autograder doesn't actually pin the hand-calc is worthless.

## The one non-negotiable idea: 手算 = 单元测试

A learner computes, say, `gather_cycle([3,1,-2,-2], 2, 8) = [-2,-2,3,1,-2,-2,3,1]` on
paper in `01_*_by_hand.md`. That **same array** is an assertion in `check_*.py`, and the
**same toy signal** is emitted by `generate_data.py`. Three files, one set of numbers, in
a triangle:

```
01_*_by_hand.md  ──(same toy data)──►  generate_data.py
       │                                      │
   (same numbers as assertions)         (feeds the code)
       ▼                                      ▼
            check_*.py  ◄──(grades)──  *_template.py / solution
```

If those three drift apart, the package silently lies to the learner. Keep them locked.
This is why the **toy example must be designed first** (stage 1) and everything else
flows from it.

## Inputs

- **A paper PDF path** (required) — usually under `ref_paper/`. Read it.
- **The concept to teach** (optional) — if absent, pick the single most teachable core
  mechanism yourself (see stage 1).
- **The repo mechanism it maps to** (optional) — if absent, grep the codebase to find it
  (stage 5). Every package ends by wiring the idea to real `file:line` in this repo.
- **Output**: `learn_<topic>/` at the repo root (e.g. `learn_bignas/`), numbered files +
  `figs/`, mirroring the two exemplars.

## Before writing anything: study the two gold-standard packages

Read these in full first — they are the spec by example. Match their voice, section
structure, file naming, comment density, and the bilingual-but-Chinese-primary register.
You are imitating their *form* exactly while filling it with the new paper's *content* —
with **one deliberate addition they predate**: every new `01_*_by_hand.md` now opens with a
`## 0. 前置知识与动机` ramp before the intuition (see stage 2). Add it even though the two
exemplars jump straight to "a) 一句话直觉"; everything else about their structure you copy as-is.

- `learn_cyclenet/` — `README.md`, `01_rcf_by_hand.md`, `02_rcf_from_scratch/{generate_data,*_template,check_*,visualize}.py` + `solution/`, `03_connection_to_repo.md`.
- `learn_wavelet/` — same skeleton, plus a **second** code module (`03_graph_wavelet/`) and the standard deeper study `05_algebraic_vs_tangent/{study.py,RESULTS.md}`.

`references/package_spec.md` in this skill has the exact per-file contracts (docstrings,
the `--use` loader, the `check()` helper, the README section order). Read it before
generating the code files so you don't re-derive the conventions from scratch.

## Hard constraints — internalize before doing anything

1. **Pure CPU, `numpy` + `matplotlib` only** (`networkx` allowed for graph layout).
   **No torch, no GPU, no `pywt`** — no library that performs the very operation being
   taught. Hand-writing it *is* the lesson. A welcome side effect: these packages never
   contend for the GPU, so they're safe to build/verify while experiments run.
2. **Figures**: `matplotlib.use("Agg")` before importing `pyplot`; save PNGs to the
   package's `figs/` (never `plt.show()`). Copy the bundled `assets/cjkfont.py` into each
   code module and call `setup_cjk_font()` so Chinese labels render.
3. **Language**: all prose, code comments, and `print()` output in **Chinese**; math in
   LaTeX (`$…$` / `$$…$$`). This matches the audience (the Lorentz-RWKV author) and the
   two exemplars.
4. **Template / solution split**: the learner edits `*_template.py` (bodies are
   `raise NotImplementedError("TODO: 请你实现这个函数")`, docstrings carry the formula, a
   worked hand-calc example, and a one-line hint). A complete `solution/` mirrors the
   interface. `check_*.py` and `visualize.py` both take `--use {template,solution}`.
5. **Everything runnable standalone** via `HERE = os.path.dirname(os.path.abspath(__file__))`
   and relative paths; no repo imports inside the package (it must run even if copied out).

## Workflow

Work the stages in order; each builds on the last. The "why" matters more than the
checklist — read it.

**0 · Read the paper, anchor it.** Extract the one core mechanism, its governing
equations (note the paper's own equation numbers — you'll cite them), the period/scale/
dimension priors it uses, and its honest failure mode (the exemplars use these: CycleNet's
Traffic weakness, HGWNN's δ-dependence). Then **web-search** to confirm venue/arXiv id and
to gather 2–3 literature anchors (the canonical prior work, a competing method) for the
connection doc and the deeper study. Don't invent citations — verify them.

**1 · Pick the mechanism and design the engineered-clean toy. This is the crux.**
Choose the *smallest* example that (a) keeps every hand-calc number clean (integers or
simple fractions), (b) makes the mechanism's benefit *visible and dramatic*, and (c) makes
any learnable parameter converge to a clean closed form. See **The toy-number recipe**
below — get this provably right (actually hand-check 2–3 values) before writing a single
doc, because everything downstream is pinned to it.

**2 · Write `01_<topic>_by_hand.md`** — the soul. Open with a **background ramp before any
theory**, then the worked mechanism. Arc: `## 0. 前置知识与动机（先读）` → one-sentence
intuition → key notation → fully worked hand-calcs on the toy data (show every step) →
exercises with `<details>`-collapsed answers → a couple of engineering details tied to
paper §s → "你现在应该能回答" self-check. Every boxed number in the hand-calc becomes a
`check_*.py` assertion.

   The leading **§0** exists because a reader who meets the core mechanism cold has nothing to
   attach it to — they memorize steps instead of understanding them. It does two jobs, in this
   order:
   - **动机** — the problem the paper attacks and *why the familiar methods fall short* on it
     (concrete and honest, e.g. "复数只有一个旋转平面，单周期之外的多尺度低频抓不住"), so the
     mechanism that follows reads as a *fix for a named gap*, not an arbitrary trick. Ground the
     "fall short" claim in the prior work you verified in stage 0 — don't invent the gap.
   - **前置工具** — the minimal math/CS the paper *assumes but never teaches*, just enough to
     follow the derivation (e.g. for NUMERION: 复数乘法、四元数、Cayley–Dickson 递归构造). One or
     two lines each, every item tagged with where it gets used later ("§3 手算 cd_mul 会用到").

   Keep §0 a **ramp, not a textbook**: pull only what *this* paper leans on, then stop — it sets
   up the intuition that follows, it doesn't replace it. ⚠️ If you include a refresher
   micro-example here, use **throwaway numbers, never the stage-1 toy data** — the load-bearing
   手算 toy is introduced exactly once, in the §c hand-calc, so the 手算=单元测试 triangle stays
   uncontaminated.

**3 · Build the code module(s) `02_<topic>_from_scratch/`** (add `03_…` if the paper has a
second teachable piece, as `learn_wavelet` does for graph wavelets). Per
`references/package_spec.md`: `generate_data.py` (toy signal **identical** to the
hand-calc, plus a "realistic" signal for the winning demo), `*_template.py`, `check_*.py`,
`visualize.py`, `solution/`, and a copy of `cjkfont.py`.

**4 · Self-verify — the gate.** Do not proceed until all pass (see the gate section).

**5 · Write `0N_connection_to_repo.md`.** A three-way table 教学包 ↔ 论文(Eq#) ↔ 仓库. The
repo column must cite **real `file:line`** — grep for the actual implementation, never
guess. Include the one subtle gotcha (e.g. the phase-convention offset), and tie the idea
to this project's research narrative (the channel-axis diagnosis, hyperbolicity-vs-gain,
the relevant sweep variant). End with "接下来可以做什么".

**6 · Write the deeper study `0M_<study>/{study.py,RESULTS.md}`** (standard, not optional).
A small **numerical ablation**, float64 CPU, comparing the paper's approach against this
repo's variant or a couple of design choices (the exemplar contrasts HGWNN's exp/log
tangent sandwich vs the repo's algebraic lift vs a centroid). Every claim in `RESULTS.md`
must be backed by a number in a table the `study.py` actually prints, ending with a
"机制结论" section. This is where the package earns its keep as a research artifact, not
just a tutorial — it should reconcile the paper with what this project already found.

**7 · Write `README.md` last** (you now know the real file tree). Section order, matching
the exemplars: 这是什么 (numbered learning outcomes ending in "回头能读懂论文 §X") →
constraints box → 学习路线图 table (步/时间/做什么) → 文件树 → 提示 (`--use solution`
fallback) → 一句话总览 → 下一站 (repo source pointers with `file:line`).

**8 · Final report.** Print the directory tree, confirm the autograder is green on
`solution`, and list the rendered figures with the headline number each one shows (e.g.
"RCF 把 MSE 降了 62%").

## The toy-number recipe (load-bearing — do not rush it)

The whole package's integrity rests on the toy example. Design it against these rules:

- **Tiny + divisible.** Pick dimensions that divide cleanly (period `W=4`, signal length
  `12`; Haar on `8 = 2³` points). Avoid sizes that force ragged padding in the hand-calc.
- **Integers or simple fractions out.** Choose inputs so every intermediate is clean:
  CycleNet's `Q*=[3,1,-2,-2]`; Haar's `[4,6,10,12,8,6,5,5]` → integer coeffs. If a step
  yields `2.7183…`, change the inputs.
- **Make the magic visible.** Engineer the example so the mechanism's payoff is obvious:
  CycleNet's residual is a clean staircase *only after* removing the cycle; Haar's
  linear-ramp signal has *constant* detail per level. The reader should *see* why the
  method works.
- **Closed-form convergence for learnable parts.** If something is "learned" (CycleNet's
  `Q`), rig the data so it converges to an obvious closed form — e.g. residual with
  per-phase mean 0 ⇒ learned `Q` = exact per-phase mean = `Q*`. State this explicitly in
  the hand-calc so the learner trusts the optimizer.
- **A separate "realistic" signal for the winning demo.** The hand-calc toy proves
  correctness; a second, noisier signal (still numpy-generated, seeded) drives the figure
  that shows the method *beating a baseline* under honest conditions (CycleNet wins because
  history `L=16 < W=24`; pick the analogous honest setup). Print the headline delta.

Anti-patterns: random floats in the hand-calc; dimensions that don't divide; an example
where the method doesn't visibly win; a learned parameter with no clean target.

## Self-verification gate

Run these from inside the package and require each to pass before declaring done. A
package the learner can't trust is worse than none.

1. `python generate_data.py` — produces the toy data (and prints it for eyeballing).
2. `python check_*.py --use solution` → prints `✅ 全部通过`. Every hand-calc number is an
   assertion here; this proves the triangle is locked.
3. `python check_*.py` (template) → fails fast with `NotImplementedError` — confirms the
   learner has real work, and that the autograder isn't accidentally green on stubs.
4. `python visualize.py --use solution` → writes **every** advertised PNG to `figs/`.
5. `python solution/*_solution.py` → its `__main__` self-check (re-asserts the hand-calc)
   prints its ✓.
6. The "realistic" figure's printout shows the method **beating** the baseline. If it
   doesn't win, the demo is dishonest — fix the setup, not the numbers.
7. `python study.py` (deeper study) runs and prints the tables `RESULTS.md` cites.

If any fails, fix and re-run — don't paper over it in prose.

## Files this skill bundles

- `assets/cjkfont.py` — copy verbatim into each code module (it's identical across
  packages; don't re-author it).
- `references/package_spec.md` — exact per-file skeletons and the README section spec.
  Read it before stage 3.
