# Digest: Chapter 4, B1: Wavelet Convolution Backbone

Read this before writing any chapter that builds on Chapter 4 (Chapters 5–9). It records what
Chapter 4 established, so later chapters refer to it instead of repeating it. The text itself is
`thesis/drafts/4_b1_wtconv.md` (status: complete, reviewed by the author, 2026-11-29). Chapter 4 is
also the **model for the structure of Chapters 5–7** (`drafts/REVISION_RULES.md` §3a.2).

**Concise version (2026-12-16):** now 6 pages. Headings left: Motivation: From Depthwise to Wavelet Convolution ·
Wavelet Convolution · Backbone Integration (cascade levels, parameters, fixed filters) · Training and Comparison Setup
of B1 · Results of B1 (run-in heads, no sub-sections). One table only: Table 4.1 = v1 Tables 4.2 + 4.3; v1 Table 4.1 is
a sentence in Backbone Integration. Figures and equations keep their numbers. Sections 4-6 below describe v1.

## 1. Once-only rule
Chapter 4 is the only place where the following are described. Later chapters point to them with
`[[Heading]]` or `Figure 4.N` / `Table 4.N`, and never re-explain them: how a WTConv layer works
(Haar transform, filtering of the sub-bands, cascade, synthesis, base convolution, Equations (4.1)
and (4.2)), the definition of the receptive field, the per-stage cascade levels (3, 3, 2, 1), the
real shapes of a stage-1 WTConv layer, why the Haar filters are buffers, the parameter counts of B1,
and the A-versus-B1 results (synthetic, DiLiGenT, per object, cost).

## 2. Terms defined in Chapter 4 (use them exactly; do not vary them)
| Term | Meaning | Defined in |
|---|---|---|
| WTConv / WTConv layer | the wavelet convolution [Finder 2024] that replaces the $7 \times 7$ depthwise convolution in all 18 ConvNeXt blocks | Motivation, Wavelet Convolution |
| sub-bands LL, LH, HL, HH | outputs of the Haar transform: LL = scaled block average (low frequencies); LH, HL, HH = differences between columns, rows, diagonals (high frequencies) | Wavelet Convolution, Eq. (4.1) |
| detail bands | LH, HL and HH together, $D^{(i)}$ | Wavelet Convolution |
| cascade level, $\ell$ | each repetition of the Haar split on the unfiltered (raw) LL band; $\ell$ = number of levels of a stage | Wavelet Convolution (Cascade), Number of Cascade Levels per Stage |
| deepest (last) cascade level | level $\ell$; "coarsest" is used only to describe levels, never as a column name | Number of Cascade Levels per Stage |
| base convolution | the $5 \times 5$ depthwise convolution of the layer input at full resolution, gain starting at 1.0 | Wavelet Convolution (Synthesis) |
| gain | learned per-channel scale; 0.1 at the start for sub-band channels, 1.0 for the base convolution | Wavelet Convolution |
| receptive field (of a kernel) | width of the window of input cells that one output depends on, in cells of the layer's input; $k$ for a plain $k \times k$ kernel, $5 \cdot 2^i$ for the $5 \times 5$ kernel at level $i$ | Wavelet Convolution (Cascade) |
| B2 ($\tau = 1$, $\lambda = 1$) | the second training of the B1 configuration (B2 sampler code path with $\lambda = 1$, i.e. a uniform draw); the noise reference. Never call it "B1 twin" or "second B1 training" in the thesis | Training and Comparison Setup |

## 3. Modification markers
Chapter 4 changes marker 1 of Figure 3.5 (the depthwise convolutions of the backbone); Figure 4.2
draws marker 1 on the WTConv box. **The next variant (B2, Chapter 5) is built on B1, not on Model A**
(stated in the Chapter 4 conclusion): B2 = B1's WTConv backbone + a new training pixel sampler
(marker 2), guided by the energy of the wavelet sub-bands that WTConv already computes.

## 4. Headings (targets for `[[...]]`; do not reuse as headings elsewhere)
Motivation: From Depthwise to Wavelet Convolution · Wavelet Convolution · Backbone Integration ·
Tensor Shapes in a Stage-1 Layer · Number of Cascade Levels per Stage · Fixed Haar Filters ·
Training and Comparison Setup of B1 · Results of B1 · Results of B1 on the Synthetic Test Split ·
Results of B1 on DiLiGenT · Per-object Results of B1 on DiLiGenT · Training Cost of B1.
Section labels are made from the heading text, so Chapters 5–7 name their variant in the headings
that follow this pattern, as Chapter 4 does with B1 (e.g. "Results of B2 on DiLiGenT"); see
REVISION_RULES §3a.2.

## 5. Figures and tables
| No. | File / caption start | Content |
|---|---|---|
| Fig 4.1 | fig_wtconv.pdf | one WTConv layer drawn with two levels, symbols only (blue background) |
| Fig 4.2 | fig_b1_backbone.pdf | the backbone of B1 and one stage-1 block, WTConv with marker 1, shapes per canonical tensor |
| Fig 4.3 | fig_b1_objects.pdf | per-object paired MAE difference against Model A at $K = 16$, B1 and B2 ($\tau = 1$, $\lambda = 1$), ± paired SE, ±0.08° band |
| Tab 4.1 | Cascade levels and shapes of the WTConv layer in each stage | per stage: input/output, $\ell$, last-level sub-bands, receptive field (cells), map width (cells) |
| Tab 4.2 | Validation and test results of Model A, B1 and B2 ($\tau = 1$, $\lambda = 1$) | synthetic splits |
| Tab 4.3 | Mean MAE on DiLiGenT … paired difference against Model A | $K = 4, 8, 16$; header "B2" = B2 ($\tau = 1$, $\lambda = 1$), defined in the caption |
All three figures come from `figures_src/ch4_wtconv.py` (job `wtconv` in `tools/make_figures.sh`;
the plot reads `~/runs/*/diligent_eval/diligent_eval.jsonl`).
**Model colours are fixed** in `style.MODEL_COLORS`: Model A grey, B1 green, B2 orange, C blue.
Use them in every later plot.

## 6. Numbers stated in Chapter 4 (reuse, do not recompute)
- WTConv: Haar basis, $5 \times 5$ kernels, gains 0.1 (sub-bands) / 1.0 (base). Parameters per layer
  $(27 + 104\ell)\,C$ against $50C$ for the $7 \times 7$ depthwise convolution with bias; weights per
  channel $25 + 100\ell$ (325 for $\ell = 3$) against $(5 \cdot 2^\ell)^2$ (1600) for a plain kernel
  with the same receptive field.
- Cascade levels (3, 3, 2, 1) for stages 1–4 at $G = 256$: largest $\ell \le 3$ keeping the last-level
  sub-bands at least $4 \times 4$. Receptive fields 40, 40, 20, 10 cells against map widths 64, 32, 16, 8.
  Stage 1: 160 pixels of the canonical tensor against 28 for Model A's $7 \times 7$ kernel.
- Stage-1 layer: input/output $(4K, 96, 64, 64)$; level-1 sub-bands $(4K, 96, 4, 32, 32)$, level 2
  $(4K, 96, 4, 16, 16)$, level 3 $(4K, 96, 4, 8, 8)$; 32,544 parameters against 4800.
- Parameters: Model A **62,759,855** (62.8M), B1 **63,835,535** (63.8M), +1,075,680 (+1.7%):
  83,232 / 166,464 / 639,360 / 186,624 by stage. Source: training logs. Chapter 3 was corrected to 62.8M.
- Training: same pool (fingerprint dca709407e0adb11), seed 42, 151 epochs, decay from step 56,592;
  learning rates identical at all 6493 logged steps; 0 skipped steps in A, B1, B2 ($\tau = 1$, $\lambda = 1$).
- Synthetic: test MAE A 6.307, B1 6.247, B2 ($\tau = 1$, $\lambda = 1$) 6.251 (B1-configuration gap 0.004);
  validation MAE 6.410 / 6.409 / 6.358; validation loss 0.02760 / 0.02733 / 0.02707; test loss
  0.02617 / 0.02560 / 0.02562.
- DiLiGenT mean MAE (A / B1 / B2 ($\tau = 1$, $\lambda = 1$)): K=4 12.38 / 12.43 / 12.31; K=8 10.53 / 10.39 / 10.44;
  K=16 9.78 / 9.54 / 9.61. Paired vs A (100 trials): B1 +0.057 ± 0.076, −0.142 ± 0.070, −0.243 ± 0.069
  (better in 66/100 at K=16); B2 ($\tau = 1$, $\lambda = 1$) −0.068 ± 0.085, −0.094 ± 0.067, −0.166 ± 0.062.
  B2 ($\tau = 1$, $\lambda = 1$) − B1: −0.125 (K=4), +0.048 (K=8), +0.076 (K=16) → noise at K=4 exceeds δ.
- Per object at K=16 (B1 − A): Ball −1.32, Bear +0.71, Buddha −0.35, Cat −0.03, Cow +0.08, Goblet −0.33,
  Harvest −1.04, Pot1 +0.83, Pot2 −0.70, Reading −0.29. Both trainings agree on Ball, Buddha, Goblet,
  Reading (better) and Bear, Pot1 (worse); disagree on Cat, Harvest, Pot2. Without Ball (post hoc):
  B1 −0.123 ± 0.065, B2 ($\tau = 1$, $\lambda = 1$) −0.013.
- Cost: training about 33.7 h (B1) vs 27.6 h (A); B2 ($\tau = 1$, $\lambda = 1$) 33.5 h. Approximate hours only, no percentages (author, 2026-12-07).

## 7. Decisions made in the Chapter 4 reviews (apply them in every chapter)
All are written as rules in `drafts/REVISION_RULES.md` (§3 items 8–10, §3a):
- Chapter structure (§3a.2): Motivation → how the component works (symbols only) → integration with
  real shapes → training and comparison setup → Results with the four fixed sub-sections.
- Overview and conclusion paragraphs are written last (§3a.1).
- Real shapes at the input and output of every new component, referring to Chapter 3 where it has
  them (§3a.3); the "how it works" section uses symbols only.
- No two tables or figures with the same information (§3a.4).
- Headings name the change (§3a.5).
- Every sentence has a clear named subject; every number says what it counts; no stock phrases that
  recur across chapters (§3, items 8–10).
- Every rule or constraint is stated with its source; `guidelines/` instructions are binding
  (`thesis/CLAUDE.md`).
- A comparison of weights must name both layers ("If we were to use a plain depthwise convolution
  instead of WTConv …").
- Unverifiable items are dropped rather than asserted (the shape test was removed because its pass
  could not be confirmed).
