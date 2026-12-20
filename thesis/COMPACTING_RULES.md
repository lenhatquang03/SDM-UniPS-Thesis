# Compacting rules (from 2026-12-14)

The thesis is being cut from 156 pages (Chapter 1 to the last appendix, references included) to a
concise version. Read this file before editing any draft for the concise version. The rules of
`FORMAT_RULES.md`, `drafts/REVISION_RULES.md` and `guidelines/` still apply.

## Goal (author, 2026-12-15)
- **Updated 2026-12-16:** the supervisor sets no hard limit, but a thesis that is too long looks unfiltered and
  disrespectful to its readers. The author's limit is under 90 pages, better under 80, counted from Chapter 1 to the
  last appendix, references and appendices included. (Before: ideal 50–60, at most 70.)
- **Updated 2026-12-20:** the final version must land between 80 and 90 pages (Chapter 1 to the last appendix,
  references and appendices included); under 80 is not enforced.

## Full version (v1)
- The author's reference copy is `Desktop/thesis_documentation/thesis_v1_print.pdf` (177 pages,
  built 2026-12-08). Never overwrite, move or delete it.
- The v1 sources are in git commit `f657e05` (2026-12-09: v1 plus the guideline fixes). Read a v1
  draft with `git show f657e05:thesis/drafts/<file>.md`.
- `Desktop/thesis_documentation/full_version/` holds the 180-page PDF of 2026-12-09 and a copy of
  those sources, so that the author can look up details that reviewers ask about. Never edit it.

## Rules given by the author (binding)
1. No new idea or analysis.
2. The arguments, the statistics, the figures, the formulas and the conclusions stay the same as in v1.
3. Respect the current format.
4. Compacting is not only cutting: reword so that the text still flows naturally.

## Rules confirmed by the author (2026-12-15, binding)
- **A. Must stay:** the four research questions and their answers, every main result with its ±
  error, the rules fixed in advance and their verdicts, the negative results and the limitations.
- **B. Exact numbers:** copied from v1 with the same rounding, sign, unit and K, never recalculated.
- **C. Same strength of claim:** hedges ("probably", "suggests", "we did not test this") stay. No
  claim gets stronger because its caveat was cut.
- **D. Check per chapter:** list v1's claims and numbers before compacting a chapter, check the new
  text against the list, and report everything removed.
- **E. No squeezing:** fonts, spacing, margins and figure sizes stay the same.
- **F. One chapter at a time:** the author reviews each chapter before the next one starts. After a
  few chapters the author may say that the rest can be compacted without waiting for a review.

## What may go (author, 2026-12-15)
1. **Page count:** the references and the appendices both count (author, 2026-12-16).
2. **Appendices** may shrink (e.g. merge the per-object tables of Appendix B, keep only the results
   of the derivations in C and D).
3. **Figures, formulas and tables that the text does not mention** are removed. Show the author the
   list of intended removals first and wait for approval. This is the exception to rule 2 above.
   University rule behind it, `guidelines/Chapter/Appendix_A.tex`: "Tất cả các hình vẽ, bảng biểu,
   công thức, và tài liệu tham khảo trong ĐATN nhất thiết phải được SV giải thích và tham chiếu tới
   ít nhất một lần."
4. **Tables** may be merged freely.
5. **Secondary detail** may go entirely, but only these three kinds: worked examples, step-by-step
   tensor shapes, repeated setup. Anything else needs the author's approval. For the concise
   version this overrides `drafts/REVISION_RULES.md` section 3a, rule 3 (real shapes everywhere).

## What the author wants removed (2026-12-15; details are settled chapter by chapter)
1. Integration sections of Chapters 3-7: no tensor shapes tracked through the components; a
   high-level description with brief input/output shapes is enough.
2. "Training and Comparison Setup" sections: repeated settings are cited, not repeated.
3. Sections after "Results" of each variant: decide per chapter what contributes to the main
   conclusion, especially the checks and the scope of the verdicts.
4. Appendix derivations and proofs: remove the unimportant ones, or all if possible.

## Measured on 2026-12-15 (v1 at `f657e05`)
- All prose removed, everything else kept (33 figures, 40 tables, all displayed equations, headings,
  captions): about 50 pages, or 54 with the 5 pages of references. Without the references and the
  appendices: 37 pages.
- v1 has about 56,000 words of prose; a full page of text holds about 450 words.

## Numbering (author, 2026-12-20)

The compacted version numbers figures, tables and equations in normal increasing order. When reporting what was
removed, or what was merged into what, always name the items by their v1 number (add the new number only as
"now Table 5.3").
