# Digest: Chapter 8, Discussion

Read this before writing Chapter 9, Chapter 1 or the abstract. It records what Chapter 8
established, so later chapters refer to it instead of repeating it. The text itself is
`thesis/drafts/8_discussion.md` (status: complete, all sections, overview and conclusion written;
reviewed by the author section by section, 2026-12-07; no `> NOTE:` lines). The chapter must stay
**under 10 pages** (author, 2026-12-07); it has 9.


**Concise version (2026-12-20):** now about 5.6 pages; the sections below describe v1. Same six sections; Table 8.1 and
Figure 8.1 unchanged; v1 Tables 8.2 (parameters and added work) and 8.3 (paper vs thesis training) are now text in
Cost against Gain and Distance to the Published Results.
## 1. Once-only rule
Chapter 8 is the only place where the following are discussed. Later chapters point to them with
`[[Heading]]`, `Figure 8.1` or `Table 8.N`: the comparison of all thirteen runs with Model A, cost
against gain, why synthetic gains do not carry over to DiLiGenT, why no later variant clearly beats
B1, the distance to the published SDM-UniPS, and the threats to validity of the whole comparison.
It introduces no new model, term or symbol; all names are those of the digests of Chapters 3–7.

## 2. Headings (targets for `[[...]]`; do not reuse as headings elsewhere)
All Variants Side by Side (8.1) · Cost against Gain (8.2) · Synthetic against Real Objects (8.3) ·
Why No Later Variant Clearly Beats B1 (8.4) · Distance to the Published Results (8.5) · Threats to
Validity (8.6). Bold run-in heads: 8.3 Objects, Lighting, Number of images; 8.4 Gains and losses that
cancel, Differences close to the noise; 8.6 One training per configuration, Ten real objects,
DiLiGenT guided our decisions, Checks at fixed weights, Changes that were not separated.

## 3. Figures and tables
| No. | File / caption start | Content |
|---|---|---|
| Fig 8.1 | fig_all_transfer.pdf | synthetic test MAE against DiLiGenT MAE at (a) $K = 4$, (b) $K = 16$, both as differences from B1, twelve runs |
| Tab 8.1 | synthetic test MAE of all thirteen runs | and paired difference from **Model A** on DiLiGenT, $K = 4, 8, 16$ |
| Tab 8.2 | number of parameters of each variant | work added in training and at evaluation |
| Tab 8.3 | training of SDM-UniPS | paper against this thesis |
Figure from `figures_src/ch8_discussion.py` (job `discussion`, argument `$HOME/runs`). White markers =
importance weights. **Reference models:** Table 8.1 compares with Model A, Figure 8.1 with B1; name
the reference in every sentence (the author misread one that did not).

## 4. Numbers stated in Chapter 8 (reuse, do not recompute)
DiLiGenT differences are printed with two decimals in this chapter (three in Chapters 4–7).
- **Against Model A** ($K = 4 / 8 / 16$; Model A 12.38 / 10.53 / 9.78°, test 6.307°): B1 +0.06 / −0.14 /
  −0.24; Model C −0.21 / −0.02 / +0.01; Model C + WESS −0.11 / −0.04 / −0.08 (lowest test MAE, 6.140°);
  Model D +0.39 / +0.19 / +0.01; Model D + WESS-IW −0.19 / −0.23 / −0.26 (only run beyond $\delta$ at all
  three $K$; about 3% of the error of Model A at $K = 16$). Without Ball, $K = 16$: Model D + WESS-IW
  −0.02 ± 0.06, B1 −0.12 ± 0.07.
- **Against B1:** Model D + WESS-IW is the only run with a lower mean MAE at all three $K$, −0.25 / −0.09 /
  −0.02, i.e. equal at $K = 16$; without Ball −0.06 ± 0.06 at $K = 4$ (post hoc; added 2026-12-08, so the gain at $K = 4$ comes mostly from Ball); test MAE 6.242 against 6.247°.
- **Synthetic against real:** Model C, Model C + WESS, Model D and B2 ($\tau = 2$) beat B1 on the test split
  by 0.041–0.106° and lose to it on DiLiGenT by 0.10–0.33° ($K = 8$) and 0.16–0.27° ($K = 16$). Model D +
  WESS-IW against Model D: test MAE +0.038°, DiLiGenT −0.59 / −0.42 / −0.27°. The three runs worst on the
  test split are also worse than B1 on DiLiGenT at every $K$.
- **Shared shapes:** by file name, every shape in 430 of the 431 test objects also occurs in training
  (also stated in Section 3.1.5); no object is in two sets.
- **Objects:** rank correlation of per-object errors between any two runs at least 0.90 ($K = 16$); mean over
  runs 5.8° (Ball) to 19.6° (Harvest); best and worst run differ by 0.79°. On Reading the four runs above
  lose 0.34–0.62° to B1 at $K = 16$, the second training of B1 nothing.
- **Cost:** parameters 62.76M (Model A), 63.84M (B1, B2, Model D; +1.7%), 67.89M (Model C; +8.2%). Model C
  minus Model D + WESS-IW: equal at $K = 4$ (0.02 ± 0.07°), Model D + WESS-IW better by 0.21 and 0.27° at
  $K = 8$, 16.
- **Balance of the decoupled decoder against B1:** decoder alone +0.33 ($K = 4$), +0.25 ($K = 16$); WESS-IW
  −0.59, −0.27. Against the mean of the two B1 trainings (post hoc), Model D + WESS-IW −0.19 / −0.11 / −0.06;
  Model C and Model D +0.22 each at $K = 16$.
- **Published results:** paper 7.7 / 6.5 / 6.1° at $K = 4 / 8 / 16$; released weights through our evaluation
  6.58° ($K = 8$), 6.08° ($K = 16$), better than B1 in 100 of 100 trials at $K = 16$ (sets of 10,000 pixels,
  no $K = 4$, code version not recorded); Model A about 1.6 times the published error, 3.7° apart at
  $K = 16$. Paper: 34,921 scenes of four objects, 410 models, 3–6 images, four A100, about three days;
  ours: 3450 objects, about 200 shapes, 10 images, one RTX 5090, about 28 h. In the paper, a nearly
  identical network improves from 17.0° to 8.4° (synthetic, directional light) with PS-Mix.
- **Standard error over the ten objects** (post hoc, $K = 16$): B1 over Model A 0.24 ± 0.22° (trials: ±0.07);
  Model D + WESS-IW over Model D 0.27 ± 0.14°, better on 9 of 10 objects.

## 5. Positions taken (author agreed; keep them in Chapters 1 and 9)
- **Recommendation:** Model D + WESS-IW when few images are available, B1 with 16 images. Always add that
  the gain over B1 at $K = 4$ comes mostly from Ball (author, 2026-12-08).
- **Model D + WESS-IW** is "a promising variant and not an established improvement over B1".
- **Why B1 is hard to beat:** it brings a small gain without changing how the model is trained ("in our
  reading"; not proven). Later variants bring costs that cancel their gains.
- **Model C** does not remove the sample-set bias; it can only dilute the influence of the draw.
- **Synthetic against real:** causes are possible explanations, not results. The number of images alone
  cannot be the cause; shared shapes and mixed lighting are candidates.
- **Distance to the paper:** not caused by the evaluation; the training data are considered the most
  important cause, not tested. Comparisons between our models stay valid; whether the gains hold at the
  scale of the paper is unknown.

## 6. Decisions made in the Chapter 8 reviews (apply them in every chapter)
- **No additional experiments in the first version.** Missing ones are limitations or future work, never
  placeholders or promises; all candidates are in `thesis/additional_runs.md`.
- **Training time is not a topic.** GPUs (always an RTX 5090) were rented anew per architecture, on
  different machines: approximate hours only, no percentages, never "the same machine".
- "Scene" is used only for PS-Mix, whose scenes hold four objects; our training unit stays "object".
- The limit "a single kind of real lighting" was removed from 8.6 by the author; do not put it back.

## 7. Open points for later chapters
Sections 9.1 and 9.2 are written and approved (2026-12-08): see `digests/chapter_9.md`.
- **Section 9.1** answers the research questions; 8's conclusion announces "the answers to our research
  questions and suggestions for future work". Final wording of RQ1–RQ4: `thesis_outline.md`.
- **Section 9.2** should take up: tuning $\tau$ and $\lambda$ for Model D + WESS-IW (named in 8.1; only
  $\tau = 1$, $\lambda = 0.25$ was trained), test objects with shapes that do not occur in training and
  confirmation on real objects (8.3), repeated trainings, Model C's blocks separately, the decoupled
  decoder with carrier tokens, and exact-score presampling; also (author, 2026-12-07) the decoupled
  evaluation of the Model D runs and training data closer to PS-Mix. Plans and costs: `thesis/additional_runs.md`.
- **Chapter 1 and the abstract** must not claim more than section 5 above; the thesis title is still to be
  revisited (`digests/chapter_7.md`, section 8).
- Background inventory: Chapter 8 added the row on PS-Wild and PS-Mix.
