# Thesis: working rules for Claude

Loaded automatically for any work under `thesis/`. The format of the thesis is fixed and enforced
by tools; every task that touches the drafts, the manuscript or the figures goes through them.

## Runbooks (step-by-step, tag them in a request)
- `runbooks/convert_draft.md`: convert drafts the author has checked to LaTeX, and report.
- `runbooks/new_figure.md`: make a new figure (diagram, plot, image grid) and place it.

## Before any thesis task
- Read `FORMAT_RULES.md` (how the thesis looks, and which tool enforces each rule) and
  `drafts/REVISION_RULES.md` (how text is written and revised, the author's voice).
- The author's corrections are binding; anything unverifiable goes in a `> NOTE:` line.
- The instructions in `guidelines/` (the university template, including each chapter's own
  instructions in `guidelines/Chapter/*.tex`, e.g. Chapter 2 at most 10 pages) are binding. Never
  drop or relax one, even on request; point out the conflict instead.
- Whenever a rule or constraint is mentioned (to the author or in a file), state its source:
  the file (and the quoted line where useful), e.g. `guidelines/Chapter/2_Literature_review.tex`.

## Concise version (from 2026-12-14)
- The thesis is being compacted to under 90 pages, better under 80 (references and appendices included). Read `COMPACTING_RULES.md` before
  editing any draft; it says what must not change and where the full version (v1) is kept.

## Chapter digests (read before writing a chapter)
- `digests/chapter_<N>.md` records what a finished chapter established: terms, markers, headings,
  figure/table numbers, numbers, and review decisions. Before writing or revising any chapter, read
  the digests of the chapters it builds on (every chapter after 3 builds on `digests/chapter_3.md`).
- When a chapter is finished (author-reviewed and in format), write its digest in the same form.

## Additional runs
- The first version of the thesis assumes that no additional experiment or measurement is run
  (author, 2026-12-07). `additional_runs.md` records every run we might add later, with its plan, cost
  and the passages it would change. Write a missing experiment as a limitation or as future work,
  never as a placeholder or a promise, and add new ideas for runs to that file.

## Background inventory
- `background_inventory.md` lists every background concept the chapters rely on, for Chapter 2.
  When writing any chapter, add a row (or your chapter to an existing row) for each concept the
  chapter uses but does not define. Never delete another chapter's row.

## Text
- Write and edit **only** `drafts/*.md`, in the syntax of `drafts/README.md`. Never put
  formatting (fonts, spacing, LaTeX layout) in a draft.
- Never edit `manuscript/Chapter/*.tex` generated from a draft (they start with `% GENERATED`);
  they are overwritten on every build. Layout lives in `manuscript/main.tex` only.
- Build with `tools/build.sh [chapter]`. It runs, in order: the tool tests, the draft lint, the
  conversion, LaTeX, and the build check. A task is finished only when the build exits 0:
  no lint error, no `Overfull`, no font, margin or figure error.
- `build.sh -f` (preview despite lint errors) is for showing work in progress, never for
  delivering. `<!-- lint-ok: CODE -->` is for a proven false positive only; say so in the report.

## Figures
- Every figure is produced by a script in `figures_src/` built on `diagram.py` (primitives) and
  `style.py` (fonts, sizes, colours, layout check). Start a new one from `figure_template.py`.
- No `fontsize=`, colour codes or font names in figure scripts; no `fig.savefig`: use
  `style.save` and end with `sys.exit(style.finish())`.
- Install figures only with `tools/make_figures.sh` (register a new script in its `JOBS`). Never
  copy figures into `manuscript/Figure/` by hand. A figure is done when its script prints
  `[layout] ...: clean` and `check_build.py --figures` reports no error. Look at the rendered
  figure too: the check proves nothing overlaps, not that the figure is clear.
- Figure scripts need `$HOME/.conda/envs/thesis-env/bin/python` (matplotlib + Arial); data in
  `$HOME/thesis_fig_data/`.

## Changing a rule
1. Change `FORMAT_RULES.md` first (and its section 14 if it departs from the template).
2. Change the one place that applies it (`main.tex`, `tools/md2tex.py`, `figures_src/style.py`).
3. Change or add the check (`tools/lint_drafts.py`, `tools/check_build.py`, `style.check_layout`)
   and a test in `tools/test_format_tools.py`.
4. Rebuild everything (`tools/make_figures.sh`, then `tools/build.sh`) and look at the result.

## Environment
- LaTeX builds locally (TeX Live, `latexmk`). The tools are stdlib Python; `tools/build.sh`
  copies previews to `Desktop/thesis_documentation/`.
- Do not run `sdm_unips/tests` locally (heavy torch tests); the thesis tools are light and safe.
