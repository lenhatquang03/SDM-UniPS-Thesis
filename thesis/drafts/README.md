# Drafts

Write each chapter here, in Markdown. The `.tex` files in `../manuscript/Chapter/` are generated
from these files; do not edit those by hand.

## Workflow
1. Write (or rewrite) a section in the chapter's `.md` file.
2. Ask for a revision. Revisions come back as a list of issues, each with its location and a
   suggested fix; you decide what to change. Files are edited directly only when you ask.
3. When a chapter (or section) is final, ask for it to be converted. The conversion produces the
   `.tex` chapter with the template's formatting, citations and figure/table environments.

## Conventions
Write content only. Never add formatting (fonts, spacing, indentation): the template applies it.

| Need | Write | Example |
|---|---|---|
| Section / subsection | `##` / `###` (the chapter title is `#`) | `## Datasets` |
| Inline math / display math | `$...$` / `$$...$$` (LaTeX syntax) | `$K = 10$` |
| Citation | name the work any recognizable way; the conversion turns it into a proper citation | `SDM-UniPS [Ikehata 2023]` or just `ConvNeXt` |
| Figure | a placeholder line describing it | `[FIGURE: data flow of SDM-UniPS, modification points marked]` |
| Existing figure | the file path | `[FIGURE: Figure/fig_2x2.png — the decoupled 2x2]` |
| Table | a normal Markdown table, caption on the line above | `Table: Synthetic training pool.` |
| Cross-reference | refer to the section or figure by name | `see Implementation Details` |
| Note to the reviewer (not thesis text) | a quote line starting with `NOTE:` | `> NOTE: check this number` |

Lists are allowed while drafting, but the template asks for prose in the final text (enumerate inline
as (i), (ii), (iii)). The revision will flag lists that should become paragraphs.

## Files
`1_introduction.md` … `9_conclusions.md`, `abstract.md`, `acknowledgement.md`, and one file per
appendix. Headings follow `thesis_outline.md` (Desktop/thesis_documentation).
