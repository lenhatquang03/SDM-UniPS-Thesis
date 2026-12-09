# Thesis format rules

The single reference for how the thesis looks. The university template in `thesis/guidelines/` is
the base; where this file departs from it, section 14 says what changed and why. If a rule here and
the template disagree, this file wins; if a rule needs to change, change it here first, then in the
place that applies it.

## 1. Where each rule is applied, and how it is checked

Formatting is never typed by hand into the text. Every rule below lives in exactly one place:

| What | Applied by | Never in |
|---|---|---|
| Page, fonts, spacing, headings, headers, captions, floats, lists, lists of figures/tables | `manuscript/main.tex` (preamble) | the chapter files, the drafts |
| Tables, directory trees, code blocks, equations, captions, citations, cross-references | `tools/md2tex.py` (draft → chapter) | the drafts, by hand in `Chapter/*.tex` |
| Figure fonts, sizes, colours, shapes | `figures_src/style.py`, `figures_src/diagram.py` | figure scripts, image editors |

The drafts (`drafts/*.md`) hold content only; `drafts/README.md` lists what to write for each
element. `Chapter/*.tex` files generated from a draft are overwritten on every build: edit the draft.

Two commands produce everything, and both refuse to finish quietly when a rule is broken:

| Command | Runs | Fails when |
|---|---|---|
| `tools/build.sh [N]` | `test_format_tools.py` → `lint_drafts.py` → `md2tex.py` → LaTeX → `check_build.py` | a tool test fails; a draft breaks a rule (lint error); the build has a LaTeX error, an overfull line, a word outside the margins, a foreign font, or a bad figure |
| `tools/make_figures.sh [job]` | every figure script (each saves through `style.save`) → install in `manuscript/Figure/` → `check_build.py --figures` | a figure has a layout problem (nothing is installed), or an installed figure has the wrong width, resolution or fonts |

Section 15 maps each rule to the check that enforces it. The step-by-step procedures for the two
common tasks are `runbooks/convert_draft.md` (drafts → LaTeX) and `runbooks/new_figure.md`.
With a chapter number, `build.sh` also writes `chapter_<N>_report.md` and `chapter_<N>_pages.png`
next to the previews; `make_figures.sh` renders every new figure to
`Desktop/thesis_documentation/figures/`. A build is in format when `build.sh`
exits 0; `build.sh -f` builds a preview despite lint errors and is never the delivered state.

## 2. Page

- A4, **two-sided** (printed double-sided, author's decision 2026-12-09): margins top 2 cm,
  bottom 2 cm, inner (binding side) 3.5 cm, outer 2.5 cm. Odd pages of the PDF are right-hand
  pages (inner margin on the left), even pages left-hand pages (inner margin on the right). The
  text block is 15 cm wide on both, and that is the width every figure is drawn at.
- The parity LaTeX mirrors by (the page counter) must equal the physical page parity in the PDF,
  or a page prints with its margins on the wrong side. So the counter is reset only on odd
  physical pages: a blank page follows the cover and the inner cover, the acknowledgment starts
  on page 5, and `\cleardoublepage` precedes `\pagenumbering{roman}` and `\pagenumbering{arabic}`.
  Pages 1–2 are therefore the cover sheet; a copy printed without them keeps every parity.
  Inserted blank pages carry no header or number (`emptypage`).
- Each chapter starts on a new page.

## 3. Fonts and sizes

| Element | Font | Size |
|---|---|---|
| Body text, headings | Times (Vietnamese-capable T5 version, `vietnam` + `times`) | 13 pt |
| Mathematics | Times (`newtxmath`), so digits and letters match the text | 13 pt |
| File names, paths, code, object names | Inconsolata, scaled 0.9 (`zi4`) | follows the text it is in |
| Captions | Times, label in bold (`Figure 3.1:`) | `\small` (11.9 pt) |
| Tables, directory trees, code blocks | Times / Inconsolata | `\small` (11.9 pt) |
| Text inside figures | Arial | 7–7.5 pt at printed size (section 9.2) |

Only these sizes are used. No other font, colour or size is introduced in the text.

## 4. Paragraphs

- Justified, line spacing one and a half (`\onehalfspacing`), 6 pt between paragraphs.
- First line indented 15 pt, including the first paragraph after a heading.
- English hyphenation is on (`babel` English). Long file names, which cannot be hyphenated, break
  at any character instead of running into the margin.
- A display equation belongs to the sentence around it: the text after it continues the same
  paragraph, without an indent, when it starts in lower case ("where ...", "and ...").
- Prose, not bullet points. When an enumeration is needed inside a sentence: (i) ..., (ii) ...,
  (iii) .... A list only if there is truly no other way (Markdown `- item` / `1. item`), and then
  one style for the whole thesis: filled round bullets, `1.` numbers, no space between items.
- Each chapter opens with an overview paragraph and ends with a conclusion paragraph, both in the
  normal text style (no bold, no box).

## 5. Headings

All headings bold, 13 pt, hanging shape (wrapped lines align after the number).

| Level | Draft | Looks like | Indent |
|---|---|---|---|
| Chapter | `#` (title set in `main.tex`) | `CHAPTER 3. BASELINE AND EXPERIMENTAL FRAMEWORK`, centred, upper case | — |
| Section | `##` | `3.1    Datasets` | 0 pt |
| Subsection | `###` | `3.1.1    hdlong-complexv1 and MerlMix` | 30 pt |
| Subsubsection | (avoid) | `a,  Title` | 50 pt |

Space before a heading = one paragraph gap (6 pt); after = half of it. Titles in title case for
sections and subsections. A run-in heading inside a paragraph (`**Backbone.** ...`) is bold text,
not a heading level, and does not appear in the table of contents.

## 6. Running head and page numbers

- Body pages: chapter label and title at the top on the outer side (right on odd pages, left on
  even pages) with a thin rule under it; page number at the bottom on the outer side. Chapter
  opening pages: no running head, page number at the bottom on the outer side.
- Arabic numbers from Chapter 1 to the end.
- Front matter: no number on the cover pages, acknowledgment, abstract and table of contents;
  roman numbers (i, ii, ...) at the bottom on the outer side from the List of Figures to the List of
  Abbreviations, on every page including continuation pages.

## 7. Front matter order

Cover, inner cover, acknowledgment (100–150 words), abstract (200–350 words, one paragraph),
table of contents, list of figures, list of tables, list of abbreviations. In the lists, every
entry starts with its label in a fixed box (`Figure 3.10`, `Table 3.2`) and the text hangs after
it. A caption longer than one sentence appears in the list by its first sentence only.

## 8. Cross-references and citations

- Written with a capital and a non-breaking space: `Figure 3.1`, `Table 3.2`, `Section 3.1.4`,
  `Chapter 4`, `Equation (3.2)`. Every figure, table and equation is referred to in the text at
  least once, before or near where it appears.
- References in IEEE style, numbered in order of citation: `[4]`, `[1]–[3]`. Only cited works
  appear in the reference list. Every idea, figure or result from another work is cited; a figure
  adapted from a paper says so in its caption ("adapted from [4]").

## 9. Figures

### 9.1 In the text

- Floating (`[htbp]`), centred, at the full text width (15 cm). Figures are drawn at that width,
  so nothing is scaled and every figure has the same text size.
- Caption **below** the figure: `Figure N.M:` in bold, then one descriptive sentence ending in a full stop
  (more only when a legend is needed), `\small`. Captions describe; they do not
  interpret.
- Numbered per chapter (3.1, 3.2, ...).
- Diagrams as vector PDF; photographs and image grids as PNG at 300 dpi.

### 9.2 Drawing figures (`figures_src/`)

Every figure, generated or adapted, follows the look of the SDM-UniPS paper (Ikehata, CVPR 2023;
Fig. 2 for diagrams, Figs. 5–6 for normal maps). All values are constants in `style.py`; every
diagram shape (module, feature box, group, marker, arrow, token, thumbnail) comes from
`diagram.py`. A figure script:

1. draws at the final size (`canvas(15.0, h)` or `canvas(7.3, h)` for diagrams);
2. sets no font size, colour or font itself;
3. saves with `style.save(fig, path)` (layout check, then write) and ends with
   `sys.exit(style.finish())`;
4. is registered in `tools/make_figures.sh`, the only way a figure reaches `manuscript/Figure/`.

`figures_src/figure_template.py` is the starting point (a diagram and a plot that follow all of
the above).

- **Font:** Arial only, including mathematics (`$B^{(1)}$` is set in Arial; `\mathcal` and
  symbols Arial lacks, such as `\vdots`, are not used because they pull in other fonts). Sizes at printed size: **7.5 pt** for names inside boxes
  (`FS_NAME`), **7 pt** for everything else: shapes, annotations, axis labels, legends
  (`FS_LABEL`), group titles (`FS_GROUP`, grey); **6.5 pt bold** for the number in a marker. Sentence case,
  no bold except marker numbers.
- **Size:** draw at the final width: 15 cm (full) or 7.3 cm (half). Never resize in LaTeX.
- **No text touches anything:** a text sits fully inside its box with at least 2 pt to spare
  left and right and 1 pt above and below (boxes are sized to their text plus about 0.15 cm);
  it stays at least 1 pt from any shape it is not inside and 0.5 pt from every arrow and line,
  never overlaps an image, a token square, a marker or another text, and never leaves the
  figure.
  `style.save` measures this on every figure (diagrams, plots and image grids alike) before
  writing it, and the script exits with status 1 when a figure is not clean.
- **Panels:** sub-figures labelled `(a) Title`, `(b) Title`, centred below each panel. No title
  inside the image; the caption carries the description.

Architecture and data-flow diagrams (SDM-UniPS Fig. 2):

| Element | Style |
|---|---|
| Panel background | very light fill, no border: green `#EAF4E2` for the main pipeline, blue-grey `#E8EEF5` for a zoomed-in sub-module |
| Feature maps / tensors | solid green boxes `#70AD47`, white text inside |
| Tokens / per-pixel vectors | small squares; green `#70AD47` before aggregation, orange `#F4B183` / `#FFC000` after |
| Learned attention modules | white rounded rectangle, thin grey outline; the word "Transformer" in red `#C00000` under the module name |
| Other modules | white rounded rectangle, thin grey outline |
| Module groups | dashed grey rectangle `#7F7F7F`; title in grey above its top-left corner |
| Arrows | thin dark grey `#595959`, small filled heads; dashed for "from other samples / images" |
| Operations (sum) | circled ⊕ in dark grey |
| Images | real thumbnails (input image, mask, normal map), not icons |
| Shapes / sizes | in parentheses under the box, e.g. `(K, 256, 128, 128)`; above it when the space below is taken |
| Modification points (thesis-specific) | circled numbers in red `#C00000`, outside the changed component: above its top-right corner (a box) or above the group's top-right corner (a group) |

Normal maps and error maps (SDM-UniPS Figs. 5–6):

- Normal maps as RGB = (n + 1) / 2; background black or white, the same within a figure.
- Grid: rows = objects, columns = methods; method name and K under each column; per-image MAE
  in white at the bottom of the image (`MAE=9.8°`).
- Error maps: one sequential colour map for the whole thesis, the same range across the methods
  compared, with a colour bar.

Plots (curves, bars):

- White background, light grey major grid `#D9D9D9`, no top/right spines.
- Series colours in this order: green `#70AD47`, orange `#ED7D31`, blue `#4472C4`, red `#C00000`,
  grey `#7F7F7F`. A model keeps its colour in every figure (assigned once in `style.py`).
- Error bars = ± paired SE where the text reports paired SE, stated in the caption.
- Axis labels with units: `MAE (°)`, `optimizer step`.

## 10. Tables

- Floating (`[htbp]`), centred, caption **above** the table (`Table N.M:` in bold, one
  descriptive sentence, `\small`), numbered per chapter.
- Horizontal rules only: a top rule, a rule under the header, a bottom rule (`booktabs`); a
  closing `**Total**` row gets its own rule. No vertical lines, no double lines.
- Body and header `\small`; header bold; best value in bold where values are compared.
- Text columns left-aligned, numeric columns right-aligned; a Markdown alignment marker
  (`:---`, `:---:`, `---:`) overrides this.
- **Never wider than the text.** `md2tex.py` measures every cell with the real font metrics and
  decides: natural widths if the table fits; else a header much longer than its column is
  stacked on two lines; else columns whose text can wrap become paragraph columns, each at least
  as wide as its longest unbreakable word. If even that cannot fit, the build prints a warning
  and the table must be shortened or split; it is never shrunk below `\small`.
- Tables are for inventories (files, settings, counts) and results; reasoning goes in prose.

## 11. Equations and symbols

- Display equations numbered `(N.M)` at the right, part of the sentence (punctuate around them).
- Every symbol is mathematics, also in running text and captions: `$K = 10$`, `$R = 512$`,
  `$m = 2048$`, never `K = 10`.
- Sizes use the multiplication sign: `512 × 512` or `$512 \times 512$`, never `512 x 512`.
- Tensor shapes in parentheses inside math: `$(K, 4, 512, 512)$`.
- Numbers: four digits plain (`2048 pixels`, `4312 objects`), five or more with a thousands comma
  (`34,921 scenes`), in text and tables alike; always plain inside math and shapes. Large counts
  may use M/K (`63.8M parameters`).

## 12. Code, file names and directory listings

- File names, paths, object names and code identifiers in typewriter (Markdown backticks):
  `light_means.config`, `KitchenPot@gold-metallic-paint3`. Dataset and model names (MerlMix,
  PolarPS, SDM-UniPS) are ordinary text.
- **Directory listings** are drawn as trees (`dirtree`), not as verbatim text: indented one
  paragraph indent, `\small`, names in typewriter, comments in roman aligned in one column
  (wrapped inside that column when long), kept on one page. In the draft, write the listing as a
  fenced code block with box-drawing characters (`├──`, `└──`, `│`) or with two-space
  indentation, and comments after `  #`.
- Other code blocks: `\small` typewriter, indented one paragraph indent, kept on one page, lines
  of at most 72 characters (the build warns about longer lines).

## 13. Language

English throughout (US hyphenation patterns). Vietnamese appears only in names (cover,
acknowledgment), which the T5 fonts render with their diacritics.

## 14. Departures from the template, and why

Kept from the template: two-sided layout with mirrored margins, Times 13 pt, one-and-a-half spacing, 6 pt paragraph gap, 15 pt
indent (also after headings), heading formats and indents, chapter title format, table of
contents format, small captions with bold labels, figure numbering per chapter, IEEE references.

| Template | Now | Why |
|---|---|---|
| Running head and page number on the inner side in the body (`LO,RE`), right on chapter openings | outer side everywhere (`LE,RO`) | the outer edge is where a reader looks when turning pages, and one rule for every page |
| Page counter reset on even pages (abstract, each `\pagenumbering`) | reset only on odd physical pages, blank pages after the covers (section 2) | with `twoside`, a reset on an even page swaps the mirrored margins of every page after it |
| `\headheight` 10 pt | 16 pt | the running head is 15.6 pt tall; fancyhdr warned on every page |
| `\usepackage{babel}` (no language → `nil`) | `babel` English | `nil` has no hyphenation patterns: no word was ever hyphenated, so justified lines stretched and long words ran into the margin |
| Courier typewriter (from `times`) | Inconsolata, scaled 0.9 | Courier is about 20% wider: directory listings and table cells ran past the margin |
| Computer Modern mathematics | Times mathematics (`newtxmath`) | digits and letters in formulas matched neither the text nor each other |
| Table example with `\|\|c c\|\|` double vertical lines, caption below | horizontal rules only, caption above | standard for scientific tables and the SDM-UniPS paper; the reader sees what the table is before reading it |
| `\numberline` redefinition for "Figure 3.1" in the lists | `titletoc` entries with a fixed label box; first sentence of long captions | the redefinition overflowed its box and the entries did not align |
| Front-matter continuation pages without a number | roman number on every front-matter page | the second page of the List of Figures had no number |
| `verbatim` in `\footnotesize` for listings | `dirtree` trees and `fancyvrb` in `\small` | verbatim cannot wrap: comments were cut off at the margin |
| `\emergencystretch` set per chapter | set once in `main.tex` | one place for layout |

## 15. Enforcement: which check guards which rule

| Rule (section) | Enforced by | Code / message |
|---|---|---|
| Two-sided A4, mirrored margins, nothing past the margin (2, 4) | `check_build.py` pdf: every word inside the text block of its physical page (odd 99.2–524.4 pt, even 70.9–496.1 pt), every page A4; this also catches a counter parity that differs from the physical one | `outside the text block` |
| Fonts: Times, Times math, Inconsolata; Arial in figures (3, 9.2) | `check_build.py` pdf + figures (`pdffonts`) | `not a thesis font`, `figures use Arial only` |
| No overfull line, no undefined reference/citation, no missing file (4, 8) | `check_build.py` log | `overfull box`, `undefined ...` |
| Hyphenation, paragraph and equation layout (4) | `main.tex`; `md2tex.py` (equations stay in their paragraph) | tests `Text` |
| Headings: one chapter title, `##` and `###` only (5) | `lint_drafts.py` | E01 |
| Length of the abstract and the acknowledgment, one paragraph (7) | `lint_drafts.py` | E14 |
| Captions: full stop, short form in the lists (7, 9.1, 10) | `lint_drafts.py`; `md2tex.py` | E05, E06, W05; tests `Text` |
| Every figure and table referred to; references resolve (8) | `lint_drafts.py`; `md2tex.py` warnings | E07, E08 |
| Figure layout: no text touching anything (9.2) | `style.check_layout` via `style.save`; scripts exit 1 | `[layout] ...` |
| Figure width, PNG resolution, made by a script (9) | `check_build.py` figures | `cm wide`, `dpi`, `not produced by any script` |
| Tables: booktabs, alignment, never wider than the text (10) | `md2tex.py`; `check_build.py` overfull | tests `Tables`; `wider than the text` warning |
| Symbols in math, × for sizes, number style (11) | `lint_drafts.py` | E02, E03, E04 |
| Directory trees, code blocks of at most 72 characters (12) | `md2tex.py`; `lint_drafts.py` | tests `Trees`; E12 |
| Characters the fonts lack, unbalanced markup, unsupported Markdown (3, 12) | `lint_drafts.py` | E09, E10, E11, E13 |
| Prose over lists; "object" not "scene"; dashes (4, REVISION_RULES) | `lint_drafts.py` (warnings) | W01, W02, W03 |
| The tools themselves keep these rules | `test_format_tools.py`, run first by `build.sh` | 24 tests |

`python3 tools/lint_drafts.py --codes` lists every lint code. What no tool can judge, and is
checked by reading the result: every caption describes and does not interpret; an adapted figure
is credited; a figure is clear, not only free of overlaps; prose reads as prose.
