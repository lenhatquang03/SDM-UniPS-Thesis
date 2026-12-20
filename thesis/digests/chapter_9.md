# Digest: Chapter 9, Conclusions

Read this before writing Chapter 1, Chapter 2 or the abstract. It records what Chapter 9
established, so that Chapter 1 asks exactly the questions that Chapter 9 answers. The text itself is
`thesis/drafts/9_conclusions.md` (status: complete; read as a whole and approved by the author,
2026-12-08; no `> NOTE:` lines). It has about 3.4 pages; the author allows a little more than three,
preferably under 5.


**Concise version (2026-12-21):** now 3 pages (v1 pages 129-136); same sections and answers, reworded; see removed_details.md.
## 1. Once-only rule
Chapter 9 is the only place where the four research questions are answered together and where future
work is suggested. It introduces no new result, model, term or symbol, and has no figure or table. It
summarizes and cites, and does not repeat the discussion of Chapter 8.

## 2. Headings
Summary (9.1) · Suggestion for Future Works (9.2). Both are fixed by the template
(`guidelines/Chapter/6_Conclusions.tex`: 9.1 restates the problems solved and those that remain, 9.2
proposes future directions). Bold run-in heads: 9.1 Wavelet convolutions, Sampling by wavelet energy,
Diluting the sample set with more context, Separating the context from the sample set; 9.2 The
decoupled decoder with WESS-IW, Training and test data, Carrier tokens and deformable attention,
Sampling by the size of the gradient.

## 3. Research questions (final wording; Chapter 1 reuses it) and their answers
All differences are in mean MAE on DiLiGenT.
- **RQ1:** Does replacing the depthwise convolutions in the backbone of SDM-UniPS with wavelet
  convolutions make the predicted normals more accurate?
  **Yes, but the gain is small and needs enough images.** B1 against Model A: equal at $K = 4$, better
  by 0.14° ($K = 8$) and 0.24° ($K = 16$); second training of B1: 0.17° at $K = 16$. Much of it is Ball.
- **RQ2:** Does drawing the training pixels by their wavelet energy, instead of uniformly, make the
  predicted normals more accurate, and if not, why?
  **No, under the decoder of B1.** B2 against B1: worse at every $K$, by 0.42° at $K = 16$; importance
  weights did not repair it. Reason: the drawn pixels attend to each other, so a non-uniform draw
  changes their context (sample-set bias). The bias is measured; that it causes the loss is inferred.
- **RQ3:** Does context from the dense feature map, read through deformable attention and carrier
  tokens, make the predicted normals more accurate, and does it reduce the cost of WESS?
  **Only with few images; and yes, it reduces the cost.** Model C against B1: better by 0.27° ($K = 4$),
  worse by 0.12° ($K = 8$) and 0.26° ($K = 16$). At $K = 16$ WESS costs B1 0.42° but makes Model C better
  by 0.10°, mostly from three objects.
- **RQ4:** When the drawn pixels no longer attend to each other, does WESS with importance weights beat
  a uniform draw, and does the gain come from where the energy map places the draw?
  **Yes to both parts.** Model D + WESS-IW against Model D: better by 0.42° ($K = 8$) and 0.27°
  ($K = 16$); against the shuffled control: 0.38° and 0.29°. But Model D itself is worse than B1 by 0.25°
  at $K = 16$, so against B1, Model D + WESS-IW is better by 0.25° ($K = 4$, mostly Ball) and 0.09°
  ($K = 8$, just above $\delta$), and equal at $K = 16$.

## 4. The thread through the four questions (keep it in Chapter 1 and the abstract)
- RQ3 and RQ4 both start from the answer to RQ2, the context that the drawn pixels give each other. Model
  C keeps them attending to each other and adds context that does not depend on the draw, which **dilutes**
  the sample set. The decoupled decoder no longer lets them attend to each other, which **separates** the
  context from the sample set.
- **Order of events:** Model C was designed before the probe measured the sample-set bias, when the cost of
  WESS was seen as a lack of context. Never write that Model C was a response to the measured bias. RQ4
  arose from the answer to RQ2; Chapter 1 should say so.

## 5. Positions taken (author agreed)
- Model D + WESS-IW is "a promising variant, not an established improvement over B1".
- **Closing message:** "a pixel sampler cannot be judged apart from the decoder": drawing by the wavelet
  energy made the model less accurate under the decoder of B1, cost nothing on average under that of
  Model C, and helped under the decoupled decoder. It is worded as what "our runs suggest".
- **Four remaining problems:** (1) far less accurate than the published SDM-UniPS (Model A 9.78° against
  6.1° at $K = 16$), the training data being the suspected, untested cause; (2) small gains, ten real
  objects, mostly single trainings; (3) the synthetic test split does not reliably predict real objects;
  (4) we do not know why the decoupled decoder makes a uniform draw less accurate than B1, or why WESS-IW
  then helps.
- **Why the gain of WESS-IW is unexplained:** the importance weights cancel the extra influence of the
  pixels drawn more often, so Model D and Model D + WESS-IW train towards the same objective, and the probe
  found no reduction of the noise. Do not write that WESS-IW helps "by focusing on important pixels".

## 6. Future work named in 9.2, in this order
Decoupled evaluation of the Model D runs (no training needed) · repeated trainings of B1, Model D and Model
D + WESS-IW · tuning $\tau$ and $\lambda$ for Model D + WESS-IW (a smaller $\lambda$ raises the limit
$1/\lambda$ on the weights; choose on real objects outside the final comparison) · a test split without
shared shapes and more real objects · training data closer to PS-Mix · the two blocks of Model C separately ·
carrier tokens in the context set of the decoupled decoder · drawing by the size of the gradient
[Katharopoulos 2018]. Plans and costs: `thesis/additional_runs.md`.

## 7. Decisions made in the Chapter 9 reviews (apply them in every chapter)
- **Connect the ideas.** A summary of several variants must say how each one follows from the previous one;
  a list of separate results is not enough.
- **State the dependence on Ball** wherever a gain over another model rests mostly on that object (8.1 and
  9.1 for Model D + WESS-IW at $K = 4$, 9.1 for B1).
- **Contradictions between chapters** were removed from Chapters 3–8 and the appendices (2026-12-07/08). The
  digests of these chapters hold the corrected statements; where the outline disagrees, the digests win.

## 8. Open points for Chapter 1 and the abstract
- Chapter 1 states RQ1–RQ4 in the wording of section 3 and must not claim more than sections 3 and 5.
- The thesis title is settled: see `digests/chapter_1.md`, section 4.
