# Digest: Chapter 6, C: Carrier Tokens and Deformable Attention

Read this before writing any chapter that builds on Chapter 6 (Chapters 7–9). It records what
Chapter 6 established, so later chapters refer to it instead of repeating it. The text itself is
`thesis/drafts/6_c_carrier_dat.md` (status: complete, all sections, overview and conclusion written;
sections reviewed by the author up to "Cost of WESS under the Decoder of Model C", 2026-12-05; no
`> NOTE:` lines remain). Chapter 6 follows the structure of Chapter 4 (`drafts/REVISION_RULES.md`
§3a.2), extended by a section on the decoder × sampler design after the Results (precedent: the
Diagnosis of Chapter 5).


**Concise version (2026-12-20):** now 9 pages (author accepted 9); the sections below describe v1. Headings left: Motivation: Dense Context
for the Drawn Pixels, Deformable Pixel Attention and Carrier Tokens, Deformable Pixel Attention, Carrier Tokens, Decoder
Integration (run-in Settings, Evaluation and parameters), Training and Comparison Setup of Model C, Results of Model C
(run-in heads), Cost of WESS under the Decoder of Model C (with the checks, the scope and the conclusion). Table 6.1 =
v1 Tables 6.2-6.4 merged; figures and equations keep their numbers. The overview states Question 3.
## 1. Once-only rule
Chapter 6 is the only place where the following are described. Later chapters point to them with
`[[Heading]]`, `Figure 6.N`, `Table 6.N` or `Equation (6.N)`, and never re-explain them: why the
drawn pixels need context that does not depend on the draw, the admitted design mistake and the
rejected first design (pixels attend only to carriers, as in Perceiver IO), the deformable pixel
attention (offsets (6.1), grouped keys, attention with relative bias (6.2)), the carrier tokens
(mask-weighted pooling (6.3), shared light-axis aggregation, position MLP, hierarchical attention
(6.4)), the four deviations from FasterViT, the real shapes of Model C's decoder, the evaluation
caching, the parameter count, the choice of keys and of $s$, 64 carriers and $L$, the two Model C
runs, their results and cost, and the $2 \times 2$ verdict with Equation (6.5).

## 2. Terms defined in Chapter 6 (use them exactly; do not vary them)
| Term | Meaning | Defined in |
|---|---|---|
| Model C | B1 + deformable pixel attention + carrier tokens, uniform draw through the B2 code with $\lambda = 1$ (run `modelC_uniform`) | Motivation; Training and Comparison Setup of Model C |
| Model C + WESS | Model C with the main B2 sampler ($\tau = 1$, $\lambda = 0.25$, $q = 2$), unweighted loss (run `modelC_wess`); differs from Model C only in $\lambda$, from B2 only in the decoder | Training and Comparison Setup of Model C |
| deformable pixel attention | per-pixel DAT/Deformable DETR hybrid: the pixel is its own reference point; reads $G \times P$ points of each image's GLC within $s$ cells; before the light-axis aggregation | Deformable Pixel Attention |
| offsets $\Delta_{ikgj}$, reach $s$ | $s \tanh(r)$ in GLC cells; $s$ is a ceiling, not a target | Equation (6.1) |
| groups $G$, points $P$, heads $M$ | channels split into $G$ groups, each read at its own $P$ points; $P$ key tokens of $C$ values; $M$ heads, $M/G$ per group | Deformable Pixel Attention |
| relative position bias $b_h$ | learned table per head over displacements up to $s$ cells, read at the offset of its group $g(h)$ | Equation (6.2) |
| carrier tokens, carriers $\Gamma$ | one token per fixed window of the image ($g \times g$ grid), mask-weighted average of $\mathrm{Conv}_{3 \times 3} F_k$ plus pooled observation; empty windows dropped, $T$ kept | Carrier Tokens, Equation (6.3) |
| $\mu_x$ | share of foreground pixels (mask value 1) among the $4 \times 4$ image pixels of GLC cell $x$ | Equation (6.3) |
| position MLP | two-layer MLP of $(x, y) \in [-1, 1]^2$, added to every pixel vector and carrier | Carrier Tokens (Position) |
| hierarchical attention | $L$ layers: carrier self-attention $\mathcal{T}^{\mathrm{c}}$, then joint attention $\mathcal{T}^{\mathrm{j}}$ over $[X; \tilde{\Gamma}]$; last layer queries pixels only | Equation (6.4) |
| decoder × sampler design ($2 \times 2$) | B1, B2, Model C, Model C + WESS (Table 6.1) | Training and Comparison Setup of Model C |
| cost of WESS under a decoder | (decoder + WESS) − (decoder, uniform), paired on DiLiGenT | Training and Comparison Setup of Model C |
| change of the cost | Equation (6.5): [(Model C + WESS) − Model C] − [B2 − B1]; negative = WESS costs less under Model C | Equation (6.5) |

## 3. Modification markers
Chapter 6 changes marker 3 of Figure 3.5 (the pixel-sampling Transformer); Figure 6.3 draws marker 3
on the group "Pixel-sampling Transformer of Model C", new blocks outlined in dashed red. Model C is
built on B1, not on B2. **Admission (binding, author):** the rejected first design would have
removed the sample-set bias (B) of Equation (5.12); Model C keeps the drawn pixels attending to each
other (and its carriers carry pixel information in layer 2), so it can at most make (B) smaller —
"In hindsight, this was a mistake on our part" (Motivation; wording confirmed by the author
2026-12-05). **Chapter 7 returns to the rejected design**: a decoder in which the drawn pixels no
longer attend to each other (Chapter 6 conclusion).

## 4. Headings (targets for `[[...]]`; do not reuse as headings elsewhere)
Motivation: Dense Context for the Drawn Pixels · Deformable Pixel Attention and Carrier Tokens ·
Deformable Pixel Attention · Carrier Tokens · Decoder Integration · Tensor Shapes in the Decoder of
Model C · Keys from the GLC Map of Each Image · Reach, Number of Carriers and Depth · Training and
Comparison Setup of Model C · Results of Model C · Results of Model C on the Synthetic Test Split ·
Results of Model C on DiLiGenT · Per-object Results of Model C on DiLiGenT · Training Cost of
Model C · Cost of WESS under the Decoder of Model C · Checks of the Verdict · Scope of the Verdict.
The step names of the walkthrough (Offsets, Keys, Attention, Residual and MLP, Windows and pooling,
Light-axis aggregation, Position, Hierarchical attention) are the same in Section 6.2 and
Section 6.3.1.

## 5. Figures, tables, equations
| No. | File / caption start | Content |
|---|---|---|
| Fig 6.1 | fig_c_deformable.pdf | deformable pixel attention for one pixel and one image: offsets, grouped keys, query, residual |
| Fig 6.2 | fig_c_carriers.pdf | (a) window grid and carriers on DiLiGenT Bear with one WESS draw; (b) carrier construction and one hierarchical layer |
| Fig 6.3 | fig_c_decoder.pdf | pixel-sampling Transformer of Model C with shapes, marker 3, new blocks dashed red (blue background) |
| Fig 6.4 | fig_c_objects.pdf | per-object Model C − B1 and noise reference − B1 at $K = 16$ |
| Tab 6.1 | four runs of the decoder × sampler design | decoder, sampler, role |
| Tab 6.2 | validation and test results | B1, reference, B2, Model C, Model C + WESS |
| Tab 6.3 | mean MAE on DiLiGenT | B1, Model C, Model C + WESS, Model C − B1 at $K = 4, 8, 16$ |
| Tab 6.4 | cost of WESS under the decoder of Model C | (C+WESS) − C, Eq. (6.5), (C+WESS) − B1 at $K = 4, 8, 16$ |
| Eq 6.1–6.5 | offsets; attention with bias; carrier pooling; hierarchical layer; change of the cost | |
All figures come from `figures_src/ch6_carrier.py` (job `carrier` in `tools/make_figures.sh`,
arguments `$DATA/wess $HOME/runs`; Figure 6.2a uses the Bear npz of Chapter 5, Figure 6.4 the
`diligent_eval.jsonl` of the runs). **Colours:** Model C in `style.MODEL_COLORS['C']`; the noise
reference in B1's colour, lighter (as in Figure 5.5).

## 6. Numbers stated in Chapter 6 (reuse, do not recompute)
- Architecture: $s = 4$ cells = 16 px (32 px square); $G = 4$ groups of 64 channels, $P = 4$
  points, $M = 8$ heads of 32; offset field $(K, 32, 128, 128)$, channel $8g + 2j$ = $x$, $8g + 2j + 1$
  = $y$; keys $(2048, K, 4, 256)$, about 328,000 reads for $K = 10$; bias tables $9 \times 9$ per head,
  heads $2g, 2g+1$ → group $g$ (DAT convention, any fixed pairing works); MLP 256 → 1024 → 256.
  Carriers: $8 \times 8$ windows of $64 \times 64$ px ($16 \times 16$ cells); $(64, K, 259)$ → $T \le 64$,
  about 35 kept on average (last epoch; every epoch of both runs); position MLP 2 → 512 → 384;
  $L = 2$ layers, joint attention at most 2112 tokens; all four blocks 8 heads, MLP 1024.
  Evaluation: only the offset field and $\Gamma^{(0)}$ cached per trial.
- Parameters: deformable attention 806,030 (offset net 14,848; projections 263,936; bias 648;
  MLP 525,568; LayerNorms 1030); carrier conv 590,080; position MLP 198,528; two carrier SABs
  2,460,672; added 4,055,310; Model C 67,890,845 vs B1 63,835,535 (+6.4%).
- Reasoned (not tuned) choices: $s = 4$ (ceiling; query already holds ±1 cell; WESS localization
  16 px); 64 carriers (32 : 1 between FasterViT's about 12 : 1 — $7 \times 7$ windows with
  $2 \times 2$ carriers — and 49 : 1 from its ablation, checked against the paper 2026-12-05;
  window 64 px = twice the 32 px span; at most 3% extra light-axis tokens); $L = 2$ = B1's
  spatial-axis blocks.
- Training: fingerprint `dca709407e0adb11`, seed 42, 151 epochs, decay at step 56,592, LR equal to
  B1 at 6493 steps, from scratch, no interruption, 0 skipped steps; gradient norms of the new blocks
  above zero at every logged step; Model C + WESS ESS 0.403 → 0.514 vs B2 0.403 → 0.511 (max gap
  0.005 ESS, 0.012 interior tilt).
- Synthetic: test MAE B1 6.247, Model C 6.178 (−0.069, more than 10× the B1 twin gap 0.004),
  Model C + WESS 6.140 (best); val loss 0.02733 / 0.02651 / 0.02579; test loss 0.02560 / 0.02484 /
  0.02395; val MAE Model C 6.286 (best, −0.123 vs B1).
- DiLiGenT, Model C − B1: −0.272 ± 0.101 / +0.119 ± 0.076 / +0.256 ± 0.069 at $K = 4 / 8 / 16$
  (worse in 64/100 at $K = 16$; mean over $K$ +0.034); MAE 9.79 vs 9.54 at $K = 16$. Model C − A:
  −0.214 ± 0.103 / −0.023 / +0.014. Per object at $K = 16$: losses of Model C on Goblet 0.80,
  Buddha 0.69, Reading 0.40, Harvest 1.39 (ref 0.81); Pot2 0.76 = noise (ref 0.82); gains Pot1 0.95,
  Ball 0.51; without Ball +0.341 ± 0.071 vs ref +0.110 (post hoc).
- Cost: about 54.7 h (Model C), 45.1 h (Model C + WESS), 33.7 h (B1); difference between the two runs
  most likely the rented machines; approximate hours only (author, 2026-12-07); not profiled.
- $2 \times 2$ (rule written in `context_handoff.md` before Model C + WESS finished; verdict: met):
  cost under B1 +0.315 / +0.367 / +0.418 (Table 5.6); cost under Model C +0.105 ± 0.076 /
  −0.021 ± 0.065 / −0.096 ± 0.043; Eq. (6.5) −0.210 ± 0.106 / −0.388 ± 0.091 / **−0.514 ± 0.082**;
  Model C + WESS − B1 −0.167 ± 0.078 / +0.098 ± 0.072 / +0.160 ± 0.068. Post-hoc checks: with the B1
  twin as uniform arm −0.438 ± 0.081; negative on 7/10 objects, 5 beyond δ; Ball −2.31, Harvest
  −1.34, Pot2 −0.92; leave-one-out −0.60 to −0.31; without those three −0.080 ± 0.047. Rough
  training noise of Eq. (6.5) 2 × 0.076 ≈ 0.15.

## 7. Decisions made in the Chapter 6 reviews (apply them in every chapter)
- **Admit design mistakes plainly** when the later evidence shows them; state what the design
  could and could not do (Model C "can make term (B) smaller ... but cannot remove it").
- **Walkthrough step names match the "how it works" section**, and the integration section opens
  by saying so and pointing to the figures where each step sits.
- **Every shape change is spelled out** (e.g. the reshape $(K, 4, 64, 128, 128)$ before the read;
  reduce $128 \to 8$ before flattening to $(64, K, 256)$).
- **Learned vs fixed** must be explicit for every table or weight (the bias tables are learned);
  conventions taken from a paper are labelled as conventions.
- **Deviations from a source design** each get their reason, including the risk argument (keeping
  everything attending to everything avoids an abrupt change of the architecture).
- **A pre-registered verdict gets its own section**, separate from Results (§3a.2 fixes the
  Results sub-sections); post-hoc checks and scope limits follow it in labelled sub-sections.
- **Do not oversell a later chapter** in a conclusion: say what the next model changes, not what
  it will achieve (Chapter 5 ending softened 2026-12-05).
- Explanations the author asked for in review but chose not to include (the group/head intuition)
  are not added to the text.

## 8. Open points
- None in the draft. Background inventory rows added for Perceiver IO / cross-attention, window
  attention, relative position bias and absolute positional embedding (to be pruned if Chapter 2
  overflows its 10 pages, `guidelines/Chapter/2_Literature_review.tex`).
