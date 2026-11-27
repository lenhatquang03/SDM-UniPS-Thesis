# Runbook: convert checked drafts to LaTeX

Use this when the author says, for example: *"I have checked `drafts/4_b1_wtconv.md`; follow
`thesis/runbooks/convert_draft.md`"*. Follow the steps in order. Do not skip step 5 (looking at the
result) or step 6 (the report in the given form).

All commands run from the repository root (`~/SDM-UniPS-thesis`).

## Ground rules

1. **The content is frozen.** The author has checked the draft. Do not reword, reorder, add or
   delete any sentence, number, caption or heading. The only edits allowed in a draft are the
   mechanical fixes marked *fix* in the table of step 3. Anything else: ask the author, or leave
   it, and list it in the report.
2. **Use the tools, never work around them.** Do not edit the generated `manuscript/Chapter/*.tex`
   files (they start with `% GENERATED`), do not change `manuscript/main.tex` layout, the rules
   (`FORMAT_RULES.md`) or the tools (`tools/*.py`), do not build with `-f` for the final result,
   and do not add `<!-- lint-ok -->` to silence a real problem. If a tool looks wrong, stop and
   report it.
3. **Never invent.** No bibliography data, figure, number or file name that you have not seen in
   the repository, the logs or a source the author gave. Ask instead.
4. Registries are not rules; you may add entries to them when a step says so:
   `tools/citations.py` (CITE), `tools/md2tex.py` (CHAPTER_LABELS, LABELS),
   `tools/build.sh` (MAP), and the chapter list at the end of `manuscript/main.tex`.
5. Commit to git only if the author asks.

## Step 1: know what is converted

- The draft(s) the author named, and the chapter id of each: `4_b1_wtconv.md` → `4`,
  `appendix_b_per_object.md` → `B`.
- `build.sh` converts **every** draft that has text, every time; the chapter you give it only
  selects which preview and report are produced.
- Read `thesis/drafts/README.md` (the Markdown syntax) if you have not in this session.

## Step 2: structural prerequisites (only when the draft adds something new)

| The draft has | Make sure that | If not |
|---|---|---|
| A new or renamed chapter title (`# Title`) | the title is a key of `CHAPTER_LABELS` in `tools/md2tex.py`; `manuscript/main.tex` has `\chapter{TITLE IN CAPITALS}`, `\label{...}` and `\subfile{Chapter/<file>}` for it; `tools/build.sh` MAP maps the draft to its `.tex` | add the entries (registry). Chapters 1–9 and appendices A–D are already mapped |
| A new `##` / `###` heading | its text is not used as a heading in another draft (the label is made from the text) | if `check_build` reports `label defined twice`, add a distinct label for it in `LABELS` (registry) |
| A new citation `[Author Year]` | it is a key of `CITE` in `tools/citations.py`, and its BibTeX key exists in `manuscript/reference.bib` | add both **only** with verified data (the paper in `Desktop/thesis_documentation/references/`, or details the author gave); otherwise ask |
| A figure `[FIGURE: Figure/x.pdf — Caption.]` | `manuscript/Figure/x.pdf` exists and is produced by a script in `figures_src/` | follow `thesis/runbooks/new_figure.md`, or ask; a line without a file (`[FIGURE: description]`) is a placeholder and stays one |

## Step 3: lint the draft and fix what is mechanical

```
python3 thesis/tools/lint_drafts.py thesis/drafts/<file>.md
python3 thesis/tools/lint_drafts.py --codes          # what each code means
```

| Code | What to do |
|---|---|
| E01 heading | unknown chapter title → step 2; `####` → *ask* |
| E02 symbol outside math | *fix*: wrap the symbol (or `K = 10`) in `$...$` |
| E03 `512 x 512` | *fix*: `512 × 512` |
| E04 number style | *fix*: `2048` (four digits, no comma), `34,921` (five or more) |
| E05 figure line | missing full stop or wrong separator → *fix*; missing file → step 2 |
| E06 table | missing full stop → *fix*; no `Table:` line or wrong cell count → *ask* (it is content) |
| E07 reference | plural `Figures 3.1 and 3.2` → *fix* (`Figure 3.1 and Figure 3.2`); `Section 3.1` → *fix* to `[[Exact heading]]` when the target is certain; misspelt `[[heading]]` with one obvious target → *fix*; unknown figure/table number or citation → step 2 or *ask* |
| E08 figure/table never referred to | *ask* (needs a sentence the author writes or approves) |
| E09 character | Greek letters and math symbols → *fix*: `$\lambda$`, `$\tau$`, `$\approx$` |
| E10 unbalanced `$`, `` ` ``, `**` | *fix* only when the intended span is unambiguous; else *ask* |
| E11 unsupported Markdown | stray `---` → *fix* (remove); link, image, HTML → *ask* |
| E12 code block | unclosed → *fix* if the end is obvious; line over 72 characters → *ask* |
| E13 display math not closed | *fix* if the end is obvious; else *ask* |
| W01–W07 | change nothing; list them in the report |

Repeat until the lint shows **0 errors**. Keep a list of every *fix* (line, before → after).

## Step 4: build until it is in format

```
bash thesis/tools/build.sh <chapter>
```

It runs the tool tests, the lint, the conversion, LaTeX and the build check. It must end with exit
status 0 and no `BUILD NOT IN FORMAT` line.

| It stops at | Meaning | What to do |
|---|---|---|
| `format tools are broken` | a tool test fails | stop; report it (do not edit the tools) |
| lint errors | step 3 is not finished | back to step 3 |
| `LaTeX failed` | an error in `manuscript/build/main.log` (`grep -n -A3 '^!'`) | usually a character or markup in the draft: *fix* if mechanical, else *ask* |
| `overfull box` / `outside the text block` | a line or table runs past the margin | find the source line in the message; a long unbreakable code name in text or a table the converter could not fit (its warning says so) → *ask* (shorten or split is content) |
| `not a thesis font` / `figures:` errors | a figure is wrong | regenerate it: `bash thesis/tools/make_figures.sh <job>`, see `new_figure.md` |
| `undefined reference` / `citation` | a `[[...]]`, figure number or citation does not resolve | step 2 / step 3 E07 |

To convert several chapters: one `build.sh` run converts them all; then produce each report with
`python3 thesis/tools/conversion_report.py <chapter>`.

## Step 5: look at the result

1. Read `Desktop/thesis_documentation/chapter_<N>_report.md` (path on this machine:
   `/mnt/c/Users/Quang/Desktop/thesis_documentation/`).
2. Look at `chapter_<N>_pages.png` (the Read tool shows images): every page as a thumbnail. Check
   that tables fit, directory trees are drawn as trees, figures are present and readable, no
   `FIGURE PLACEHOLDER` or `MISSING CAPTION` box appears unless expected.
3. If a page looks wrong, render it larger and look again:
   `pdftoppm -f <page> -l <page> -r 80 -png <preview folder>/chapter_<N>_preview.pdf <scratch>/page`
   (`<scratch>`: the session's scratchpad directory).

## Step 6: hand over

Run the final build with `-o`, which opens the chapter preview and its page sheet on the author's
screen:

```
bash thesis/tools/build.sh -o <chapter>
```

Then reply in exactly this form:

```
Chapter <N>: IN FORMAT (or NOT IN FORMAT, with the reason)
Preview:    C:\Users\Quang\Desktop\thesis_documentation\chapter_<N>_preview.pdf
Report:     ...\chapter_<N>_report.md     Page sheet: ...\chapter_<N>_pages.png
Converted:  <s> sections, <f> figures, <t> tables, pages <a>-<b>
Edits made to the draft (mechanical only):
  - line <n>: <before> -> <after>        (or: none)
Needs your decision:
  - <lint warnings, asked items, placeholders, anything left open>   (or: nothing)
```
