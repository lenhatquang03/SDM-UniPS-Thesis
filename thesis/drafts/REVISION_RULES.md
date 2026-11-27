# Writing and revision rules

How the drafts in this folder are written and revised (strategy changed 2026-11-25 to meet the
deadline). Claude writes most sections in the author's voice; the author reviews every section and
has the final word on content, wording and claims.

## 1. Roles and process
1. **Claude writes, the author reviews.** For each section Claude writes the text directly in the
   chapter's `.md` file, from the outline, the code, the logs, the run results and the handoff
   notes. The author reads it and asks for changes; those changes are applied as given.
2. **The author's corrections are binding** and also teach the voice: a phrase the author rewrites
   or rejects is not used again.
3. **Open points stay visible.** Anything that cannot be checked, any choice that changes the
   content or the argument, and any claim the author should confirm is marked with a `> NOTE:` line
   in the draft, not decided silently. Everything else is decided and reported, not asked.
4. **Passages the author wrote are kept.** They are edited only under section 3 (language and
   mechanics), not rewritten.
5. **One section at a time**, in the order of `thesis_timeline.md`. Each round: write, report what
   was written and what needs confirming, author reviews, apply changes.

## 2. The author's voice
Derived from the author's own drafts (Datasets) and their messages. Write like this:
- **First person plural**: "we made use of", "we decided", "we first randomly picked".
- **Plain, direct sentences** of medium length, mixed with some longer ones that chain a few
  clauses together (a reason, a condition and a consequence in one sentence). Not every sentence
  is short and clean; an occasional long, slightly convoluted sentence is part of the voice.
- **Practical motives, stated plainly**: "To avoid unnecessary technical decisions later on, we
  decided to ..."; the reason comes in the same sentence as the decision.
- **Concrete before abstract**: say what the thing is, then show it (a real file name, a real
  object name in code font, a table, a directory tree), then explain.
- **Connectives the author uses**: "In contrast", "Note that", "Then", "Finally", "In short",
  "As a result", "As such", "Therefore", "because", "with respect to", "as regards" (written
  without the "to", the grammatical form), "However" (only for a real contrast). "Simply" for
  an easy step.
- **Sections open by stating what is used or done**, not with background or motivation essays.
- **Tables for inventories** (files, settings, counts), prose for reasoning.
- **Modest claims**: report what the numbers show and no more; "reduces", not "removes", when the
  data says reduces.
- **Avoid what the author does not write**: ornate vocabulary ("delve", "crucial", "pivotal",
  "leverage", "intricate"), rhetorical openings and closings, chains of "Furthermore/Moreover",
  "not only ... but also", lists of three for rhythm, heavy em-dash use, summaries that repeat the
  paragraph.

## 3. Language and mechanics (applied directly, listed in the report)
1. **Tense.** Present for standing facts: what a dataset contains, what a method or model does,
   what a table or figure shows. Past for what was done in this work: procedures, decisions,
   training runs, measurements. One tense per action within a paragraph.
2. **Transitions.** Add a connective where the link between sentences or paragraphs is missing;
   replace one that states the wrong link. A transition never adds a claim.
3. **Synonyms.** Vary an ordinary word repeated in the same or the next sentence. Technical terms
   are never varied (dataset and model names, "object", "pixel", "MAE", any defined term).
4. **Grammar and spelling** are fixed directly (articles, agreement, punctuation, contractions,
   broken sentences).
5. **Terminology fixed by the author**: "object" (not "scene") for the training unit, i.e. one
   object@material directory or one PolarPS placement.
6. **Captions**: every table and figure gets a one-sentence descriptive caption (`Table: ...` above
   a table; caption text in the `[FIGURE: ...]` placeholder). Captions describe, they do not
   interpret.
7. **Template mechanics**: every table, figure and equation is referred to in the text; lists
   become prose or inline (i), (ii), (iii) enumerations; each chapter has an overview paragraph at
   the start and a conclusion paragraph at the end. Typography (symbols in math, × for sizes,
   number style, captions) follows `../FORMAT_RULES.md`.

## 4. Accuracy
- Every number and claim is checked against the code, logs, run results and handoff notes, and
  the source is given in the report.
- No overstated result. Pre-registered rules are reported as written, including their verdicts.
- Chapter 3 once-only rule: 3.2 says what SDM-UniPS does; 3.3 says what this thesis built or
  changed and only points back to 3.2.
- Anything unverified is marked `> NOTE:` for the author, never stated as fact.

## 5. Plagiarism
- Every idea, result, figure or definition taken from another work is cited (citations are added
  at conversion time from the names in the draft).
- Text is written fresh, never close to a source's wording; direct quotations are marked as such.
- Figures adapted from papers are credited in the caption ("adapted from [x]").
- The author's earlier reports (Project III, progress reports) are also sources: reused passages
  are rewritten or cited, per the university's rules on self-plagiarism.

## 6. Authorship record
- Drafts are committed to git before and after each round (`thesis/drafts/`).
- Check the university's policy on AI-assisted writing. Any disclosure must describe this workflow
  accurately, e.g.: "An AI assistant drafted parts of the text from the author's experiments,
  notes and outline, and typeset the document; the author reviewed, revised and approved all text
  and is responsible for its content."
