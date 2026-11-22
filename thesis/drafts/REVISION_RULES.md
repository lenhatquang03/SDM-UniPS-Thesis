# Revision rules

How revisions of the drafts in this folder are done. The text is the author's; a revision points
out problems and proposes the smallest fix. It never replaces the author's writing with new writing.

## 1. Keep the author's voice
1. **Smallest change that fixes the problem.** Fix a wrong word, not the sentence; fix a sentence,
   not the paragraph. If a sentence is correct and clear, leave it alone even if it could be phrased
   differently.
2. **Suggest, do not rewrite.** Each issue is reported as *location → problem → suggested fix*. The
   author decides and applies the change. Files are edited directly only when the author asks for a
   specific edit.
3. **Keep the author's habits:** sentence length and rhythm, word choice, how paragraphs open and
   close, how arguments are ordered. Do not "upgrade" vocabulary or add stylistic flourishes.
4. **No new content.** If something is missing (a step in an argument, a definition, a number), the
   revision says what is missing and asks; it does not write the missing passage.
5. **Unclear passages are flagged, not rewritten.** The revision explains what a reader might
   misunderstand; the author rewrites it.
6. **Grammar is fixed directly and listed** (grammar, spelling, articles, agreement, punctuation,
   contractions, broken sentences), so the author still sees each correction instead of receiving a
   silently polished text.

7. **Edits made directly when the author asks for a language pass.** Only these three kinds,
   applied in the file; everything else stays a listed suggestion.
   - **Tense.** Present for standing facts: what a dataset contains, what a method or model does,
     what a table or figure shows. Past for what was done in this work: procedures, decisions,
     training runs, measurements. One tense per action within a paragraph.
   - **Transitions.** Add a connective where the link between two sentences or paragraphs is
     missing, and replace one that states the wrong link (e.g. "However" with no contrast). Plain
     connectives only (then, also, in contrast, as a result, finally); a transition never adds a
     claim.
   - **Synonyms.** Replace an ordinary word repeated in the same or the next sentence with a
     synonym of exactly the same meaning. Technical terms are never varied (dataset and model
     names, "scene", "pixel", "MAE", any term the thesis defines): for those, consistency beats
     variety.

8. **Tiny inaccuracies are fixed directly and listed with their source**: a wrong number, a wrong
   term (e.g. "object" where "scene" is meant), a wrong verb (e.g. "scaled" for "divided"), a
   claim narrowed by a word ("only"). Only when the correct value is verified in code, logs or
   results. Anything unverified, anything that needs a new sentence of content, and anything that
   changes the argument stays a listed suggestion for the author.

9. **Missing captions are generated directly.** Every table and figure without one gets a
   one-sentence descriptive caption based on what it shows (`Table: ...` line above a table,
   caption text in the `[FIGURE: ...]` placeholder). Captions describe, they do not interpret
   results; the author may reword them.

10. **Template mechanics are done directly, without asking**: a reference in the text to every
    table, figure and equation ("Table 3.1 summarizes ..."), short bullet lists turned into a
    sentence or an inline (i), (ii), (iii) enumeration using the author's own words, and similar
    formal requirements of the template.
11. **Ask as little as possible.** Small decisions are made and reported, not asked. Questions are
    kept for facts that cannot be checked and for choices that change the content or the argument.

## 2. What a revision checks
- **Accuracy:** every number and claim against the code, logs, run results and handoff notes, with
  the source given for each correction.
- **Argument:** claims supported by evidence; no overstated result; pre-registered rules reported as
  written.
- **Structure:** the outline, the once-only rule (Ch. 3), the template's requirements (overview and
  conclusion paragraph per chapter, prose instead of bullets in the final text, every figure, table
  and equation referred to in the text).
- **Language:** as in rule 1.6.

## 3. Plagiarism
- Every idea, result, figure or definition taken from another work is cited. Citations are added at
  conversion time; the revision flags any borrowed statement that names no source.
- Text close to a source's wording is flagged. Either it becomes a marked quotation, or the author
  rewrites it in their own words.
- Figures adapted from papers are credited in the caption ("adapted from [x]").
- The author's own earlier reports (Project III, progress reports) are also sources: reused passages
  are rewritten or cited, per the university's rules on self-plagiarism.

## 4. Authorship record
- Drafts are committed to git as they are written (`thesis/drafts/`), so the history shows the text
  developing in the author's hands. Commit before and after each revision round.
- Check the university's policy on AI-assisted editing. If it asks for a disclosure, a short
  statement in the front matter covers this workflow ("an AI assistant was used to review drafts
  for accuracy and language and to typeset the document; all text was written by the author").
