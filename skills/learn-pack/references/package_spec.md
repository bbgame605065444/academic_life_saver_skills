# learn-pack · 文件契约 (per-file contracts)

Exact skeletons for every file in a `learn_<topic>/` package. These are distilled from
`learn_cyclenet/` and `learn_wavelet/`; when in doubt, open those files and copy the
shape. Replace `<topic>` / `<mech>` with the concept (e.g. `rcf`, `haar`, `bignas`).

## Directory layout

```
learn_<topic>/
├── README.md                       # master index (write LAST)
├── 01_<topic>_by_hand.md           # the soul: hand-calc tutorial
├── 02_<mech>_from_scratch/         # primary code module
│   ├── generate_data.py
│   ├── <mech>_template.py          # learner fills TODOs
│   ├── check_<mech>.py             # autograder (--use {template,solution})
│   ├── visualize.py                # Agg → ../figs/  (--use ...)
│   ├── cjkfont.py                  # copy of assets/cjkfont.py
│   ├── data/                       # generate_data.py output (created at runtime)
│   └── solution/<mech>_solution.py # reference impl + __main__ self-check
├── 03_<mech2>_from_scratch/        # OPTIONAL second module (if paper has 2 pieces)
├── 04_connection_to_repo.md        # 教学包 ↔ 论文 ↔ 仓库 (renumber to follow modules)
├── 05_<study>/                     # deeper numerical study (standard)
│   ├── study.py
│   └── RESULTS.md
└── figs/                           # all PNGs (scripts write here)
```

Number the connection doc and study to follow the code modules (cyclenet: `03_connection`
because it has one module; wavelet: `04_connection` + `05_study` because it has two). Keep
`01` = by-hand and the study last.

## `generate_data.py`

- Module docstring restates the toy construction in words, mirroring `01_*_by_hand.md`
  exactly (signal = component + residual, with the actual numbers).
- `HERE`/`DATA` via `os.path.dirname(os.path.abspath(__file__))`; `os.makedirs(DATA, exist_ok=True)`.
- Save the **toy** arrays (the ones the hand-calc and autograder use) AND a seeded
  **realistic** array for the winning figure. Use `np.random.default_rng(seed)` — never
  unseeded randomness (breaks reproducibility of the demo).
- `main()` prints each saved array so the learner can eyeball that it matches the hand-calc,
  and ends with a "→ 现在去实现 …_template.py 的 TODO，再跑 check_*.py" pointer.

## `<mech>_template.py`

- Each function to implement has: a docstring with **(i)** the formula in LaTeX-ish text,
  **(ii)** a worked example copied from `01_*_by_hand.md` (`例（01 手算）：f(...) = ...`),
  **(iii)** a one-line `提示：` with the numpy idiom, then body
  `raise NotImplementedError("TODO: 实现 <name>")`.
- `import numpy as np` only. No torch.
- `if __name__ == "__main__":` prints "这是模板。实现 TODO 后跑 check_*.py。卡住看 solution/。"

## `check_<mech>.py` (autograder)

```python
# -*- coding: utf-8 -*-
"""check_<mech>.py — 自动批改：用 01_<topic>_by_hand.md 的手算数字断言你的实现。
用法: python check_<mech>.py [--use solution]"""
import argparse, importlib, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)

def _load(use):
    if use == "solution":
        sys.path.insert(0, os.path.join(HERE, "solution"))
        return importlib.import_module("<mech>_solution")
    return importlib.import_module("<mech>_template")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--use", default="template", choices=["template", "solution"])
    a = ap.parse_args(); m = _load(a.use)
    print(f"[check] 批改对象: {a.use}")
    n_pass = 0
    def check(name, got, want):
        nonlocal n_pass
        got = np.asarray(got, float); want = np.asarray(want, float)
        if got.shape == want.shape and np.allclose(got, want, atol=1e-5):
            print(f"  ✅ {name}"); n_pass += 1
        else:
            print(f"  ❌ {name}\n     期望 {want.tolist()}\n     得到 {got.tolist()}")
            raise SystemExit(1)
    # --- 每一条 want 都是 01 手算里的数字 ---
    check("<fn>(...)", m.<fn>(...), [...])
    # ...
    print(f"\n✅ 全部通过（{n_pass} 项）—— 你的实现与手算一致！")
    print("   下一步：python visualize.py  看图")

if __name__ == "__main__":
    main()
```

Rules: the literal `want` values are the **same numbers** boxed in `01_*_by_hand.md`. Cover
every implemented function, include at least one end-to-end / oracle-backbone case, and one
"learned parameter converges to closed form" case if applicable. Fail fast (`SystemExit(1)`)
on the first mismatch with a clear expected-vs-got message.

## `visualize.py`

- `matplotlib.use("Agg")` before `import matplotlib.pyplot as plt`; `from cjkfont import
  setup_cjk_font; setup_cjk_font()`.
- `FIGS = os.path.abspath(os.path.join(HERE, "..", "figs"))`; `os.makedirs(FIGS, exist_ok=True)`.
- Same `_load(use)` + `--use` flag as the autograder.
- 2–3 figures, each `fig.savefig(os.path.join(FIGS, "figN_*.png"), dpi=130)` then
  `plt.close()` and `print(f"  写出 {p}")`. Titles/labels in Chinese.
- One figure must be the **honest winning demo**: fit the method and a baseline on the
  realistic signal, evaluate on held-out windows, plot both predictions vs truth, and put
  the headline delta in the title (`f"… 降了 {(1-mse_a/mse_b)*100:.0f}%"`). Small numpy
  helpers (`_fit_linear` with ridge, `_windows` sliding-window) live in this file — see
  `learn_cyclenet/02_rcf_from_scratch/visualize.py`.

## `solution/<mech>_solution.py`

- Same interface as the template, fully implemented, terse correct numpy.
- `if __name__ == "__main__":` runs a self-check that **re-asserts the `01` hand-calc**
  with `assert np.allclose(...)` and prints `[solution] 自检通过 ✓`. This is a second,
  independent lock on the triangle.

## `01_<topic>_by_hand.md`

Section arc (keep the lettered structure):
- Top blockquote: "这是整个教学包的灵魂。请准备纸和笔…你手算出来的数字，恰恰就是 … 代码的单元测试答案", plus the paper citation (authors, title, venue, arXiv id).
- **`## 0. 前置知识与动机（先读）`** — a short ramp *before* any theory, in two parts:
  **动机** (the problem + why the familiar methods fall short, so the mechanism reads as a fix
  for a named gap — ground it in the stage-0 prior work, don't invent it) and **前置工具** (the
  minimal prerequisites the paper assumes but never teaches — 1–2 lines each, every item tagged
  with where it's used, e.g. "§c 手算会用到"). A ramp, not a textbook: only what this paper
  leans on. Any refresher micro-example uses **throwaway numbers, never the stage-1 toy data**
  (the load-bearing 手算 toy appears exactly once, in **c)**).
- **a)** 一句话直觉 (+ a contrast table vs the familiar baseline, e.g. STD, Fourier).
- **b)** 关键记号 (define every symbol; state the priors, e.g. period lengths per dataset).
- **c)** 手算演示 — the toy data, then each operation worked **逐格/逐步**, with a forward
  and an inverse/round-trip where applicable. Box the final numbers.
- 练习 1..n with `<details><summary>点击展开答案</summary> … </details>` worked solutions.
- **d)** 工程细节 (2–3 items tied to paper §s: normalization/RevIN, loss, channel-independence…).
- **e)** "你现在应该能回答" — 3–4 conceptual questions, then the "下一步：cd 02_… 实现 …" pointer.

## `0N_connection_to_repo.md`

- One-line framing of what this doc does.
- **三方对照表** | 教学包(02 代码) | 论文(Eq#/§) | 仓库(`file.py:line`) | — repo column from real grep.
- A "容易绕晕的点" subsection for the one subtle convention mismatch (e.g. phase offset),
  with an algebraic check that the two conventions agree.
- How the variant is actually run in this repo (the sweep script + flags).
- The research-narrative tie-in: connect the paper's honest weakness to this project's
  diagnosis (channel-axis hierarchy, hyperbolicity-vs-gain, the sweep deltas). This is the
  intellectual payoff — make it specific and cite repo artifacts.
- "接下来可以做什么" — 2–3 concrete next steps.

## `0M_<study>/study.py` + `RESULTS.md`

- `study.py`: float64 CPU numpy, no torch. Compares the paper's approach vs the repo's
  variant vs 1–2 alternatives across a small grid (curvature K, filter type, scale…),
  measuring concrete quantities (manifold-constraint residual, gradient norm, failure rate,
  reconstruction error…). Prints markdown tables to stdout.
- `RESULTS.md`: a header fixing conventions, then one section per measurement with the
  table, then a **机制结论** section where every sentence is backed by a number from a
  table above, ending with a **总评** (which approach wins and why). Anchor claims to the
  literature found in stage 0. See `learn_wavelet/05_algebraic_vs_tangent/RESULTS.md`.

## `README.md` (write last)

Section order, matching the exemplars:
1. Title + blockquote (who it's for, paper citation, PDF path under `ref_paper/`).
2. **这是什么** — the 手算=单元测试 pitch + numbered learning outcomes, last outcome =
   "回头能读懂论文 §X / 对应上仓库的 …".
3. **约束** — pure CPU, numpy+matplotlib, no torch/GPU/pywt, Agg→PNG to `figs/`.
4. **学习路线图** table (步 | 时间 | 做什么) — one row per stage the learner does.
5. **文件树** — the actual tree with inline comments.
6. **提示** — `solution/` fallback, `--use solution` to preview, TODO bodies raise
   `NotImplementedError`, everything Chinese.
7. **一句话总览** — the method in one quotable sentence.
8. **下一站** — repo source files (with `file:line`) the learner can now read.
