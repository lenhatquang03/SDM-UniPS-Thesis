# Digest: Chapter 1, Introduction (with the abstract and the front matter)

The text is `thesis/drafts/1_introduction.md` (first version complete, 2026-12-08; Sections 1.1 to 1.5
reviewed once by the author and corrected; the overview, the conclusion, the abstract and the
acknowledgment are not reviewed yet). **Length: 6 pages, the maximum** of
`guidelines/Chapter/1_Introduction.tex`; about half of the last page is free.


**Concise version (2026-12-21):** now 4 pages; the sections below describe v1. 1.1 lost the light-measuring passage, 1.2 is "Possible Improvements" (no "existing methods" part), 1.4 no longer says WESS does not help; 1.5 mentions only Appendices A and B.
## 1. Once-only rule
Chapter 1 names the problem, the places for improvement and the four questions. It does not repeat the
review or the scope of Chapter 2, and it contains no result that Chapters 4 to 9 do not report.

## 2. Headings (do not reuse)
Problem Statement (1.1) · Possible Improvements (1.2; the overview of existing methods was removed on 2026-12-15, it is in Chapter 2) · Research Objectives and
Conceptual Framework (1.3) · Contributions (1.4) · Organization of Thesis (1.5). The template calls 1.2
"Background and Problems of Research"; the author had it renamed because it overlaps with the title of
Chapter 2. Its content still follows the template (current results first, then their limits), and the
template says that its structure is a suggestion ("cấu trúc có thể thay đổi ít nhiều").

## 3. Figure
Figure 1.1 `fig_model_overview.pdf` (script `figures_src/ch1_introduction.py`): how the models build on
each other, with the question and the chapter of each.

## 4. Title
Registered with the university: **"Improving SDM-UniPS with Frequency-Aware Saliency Sampling and
Deformable Attention"**. It is on both cover pages. Section 1.3 says that WESS is the "frequency-aware
saliency sampling" of the title. This settles the open title question in the digests of Chapters 7 to 9.

## 5. Decisions made in the reviews
- "places for improvement", never "weaknesses" of SDM-UniPS.
- Claims about SDM-UniPS that we did not measure are written with "if". Measured: the errors are largest
  on the most curved parts (B1, Section 5.7.1). Not measured: how many of the drawn pixels fall on smooth regions.
- Simple sentences, and only papers the author would read (`drafts/REVISION_RULES.md`, rules 12 and 13).

## 6. Front matter
- `drafts/abstract.md` (345 words, limit 350) and `drafts/acknowledgement.md` are converted by
  `tools/build.sh` like the chapters; the linter checks their length (E14).
- List of abbreviations: `manuscript/glossary.tex`. The outline proposal was removed from
  `manuscript/Cover.tex`; a copy is in `guidelines/Cover.tex`.

## 7. Open points
- The author makes the acknowledgment personal, and confirms the academic title of the supervisor and the
  date on the covers (12/2026).
