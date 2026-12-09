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

8. **Every sentence has a clear, named subject** (author, 2026-11-29). Do not start a sentence with
   "It", "This" or "These" when the antecedent is an idea rather than one named thing, and do not
   compress two comparisons into one clause. Bad: "It is also the receptive field of one layer,
   whereas that of the whole backbone is larger, since ..."; good: "The numbers in Table 4.1
   describe a single WTConv layer. The backbone as a whole sees a larger area, because ...".
9. **Every number says what it counts and what it belongs to** (author, 2026-11-29). Name the layer,
   model or quantity each number refers to, in the same sentence. Bad: "With three levels, for
   example, this is 1600 weights against 300"; good: "the plain depthwise convolution would need a
   $40 \times 40$ kernel with 1600 weights per channel, whereas the WTConv layer uses 325".
10. **Avoid stock phrases that recur across chapters** (author, 2026-11-29), e.g. "The reason is
   practical" (already used in Chapter 3). Give the reason directly in a plain sentence.
11. **Cite, do not repeat** (author, 2026-12-01). When a sentence points to an earlier section or
   chapter, it does not also restate what that section says (e.g. "trained exactly like B1 (see
   Section 3.3.4): the same pool, seed, schedule, batch ..."). Repeat a detail only where the
   argument at that point needs it. Restating every cited setting reads as machine-written.
12. **Keep the sentences simple** (author, 2026-12-08, on Section 1.1). One idea per sentence, in words the
   author would use. No long sentence that compares two methods at once, and no figurative sentence
   ("The price is a harder problem"): say directly what is harder and why.
13. **Cite only papers the author would read** (author, 2026-12-08). No citations from distant fields (steel
   inspection, robot touch sensors) only to show that the topic matters.

## 3a. Chapter structure (author's review of Chapter 4, 2026-11-29; binding for every chapter)
1. **Overview and conclusion last.** The overview paragraph at the start of a chapter and the
   conclusion paragraph at its end are written only after all sections of the chapter are written
   and reviewed. Until then the chapter has neither (the lint warning W06 is expected meanwhile).
2. **Structure of the chapters that describe our changes** (Chapters 4–7; author, 2026-11-29;
   Chapter 4 is the model, see `digests/chapter_4.md`). The overall flow and the logic behind it
   are fixed, and so are the sub-sections of Results; everything else may be adapted to the
   chapter.
   1. **Motivation.** Start from photometric stereo, or directly from a limitation of SDM-UniPS
      (or of the model the chapter builds on); propose our solution, what it is and why we use it;
      then state intuitively what the answer to the chapter's question will tell us. Only
      high-level information.
   2. **How the proposed component works**, at a high level, with symbols only ($C$, $H$, $W$) and
      no real shapes; it says that the concrete values come in the integration section.
   3. **Integration** into the model (the true build-up), with the concrete tensor shapes realized:
      input and output of the component (rule 3 below), a step-by-step walkthrough mirroring the
      steps of the previous section, the parameter count, and any design choice the integration
      requires.
   4. **Training and comparison setup**, pointing back to Chapter 3 for everything shared.
   5. **Results**, with these sub-sections, in this order: results on the synthetic test split;
      results on DiLiGenT; per-object results on DiLiGenT; training cost.
   Section labels are made from the heading text, so headings must be unique across the thesis:
   every chapter names its variant in the headings of the setup and Results sections, as Chapter 4
   does ("Training and Comparison Setup of B1", "Results of B1 on DiLiGenT", ...; in Chapter 5
   "Results of B2 on DiLiGenT", and so on).
3. **Real shapes at the boundaries of every new component** (author, 2026-11-29). For each component
   we add or change, its input (the output of the previous model component) and its output (the
   input of the next model component) are tracked with real tensor shapes, e.g. $(4K, 96, 64, 64)$.
   Refer to the Chapter 3 section or table that already gives a shape (e.g. Table 3.4); re-derive
   and state it where Chapter 3 does not. The section that explains how a component works uses
   symbols ($C$, $H$, $W$) only; the real shapes go in the section that fits it into the model
   (e.g. Chapter 4, Backbone Integration).
4. **No overlapping tables or figures** (author, 2026-11-29). Never keep two tables or figures that
   show the same information; merge them, or keep one and move what only the other had into prose.
5. **Headings name the change**: a section title says, in meaning, what we change or introduce
   (e.g. "From Depthwise to Wavelet Convolution"), not a claim about the old component.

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
