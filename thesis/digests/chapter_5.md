# Digest: Chapter 5, B2: Wavelet-Energy Saliency Sampling

Read this before writing any chapter that builds on Chapter 5 (Chapters 6–9). It records what
Chapter 5 established, so later chapters refer to it instead of repeating it. The text itself is
`thesis/drafts/5_b2_wess.md`, with its derivations in `thesis/drafts/appendix_c_derivations.md`
(status: complete, all sections, overview and conclusion reviewed by the author, 2026-12-04; two
`> NOTE:` lines remain open, see section 8). Chapter 5 follows the structure of Chapter 4
(`drafts/REVISION_RULES.md` §3a.2), extended by a Pre-training Check before the setup and a
Diagnosis after the Results.

**Concise version (2026-12-16):** now 12 pages; the sections below describe v1. Headings left: Motivation: From Uniform
to Wavelet-Energy Pixel Sampling, Wavelet-Energy Saliency Sampling, Sampler Integration, Where the Energy Is Taken,
Pre-training Check of the Energy Map, Shuffled-energy Control, Choice of the Temperature, Training and Comparison Setup
of B2, Results of B2 (run-in heads), Diagnosis of B2, Accuracy of B2 by Curvature, Training Objective of B2,
Importance-weighted B2, Gradient Variance and Sample-set Bias.
Equations: (5.1)-(5.6) as in v1, (5.7) = v1 (5.12) with terms (A) and (B), (5.8) = $V$ (v1 5.14), (5.9) = $D$ (v1 5.15).
Figures: 5.1, 5.2, 5.3 = per object (v1 5.5), 5.4 = deciles (v1 5.6). Tables: 5.1 places, 5.2 temperature grid (v1 5.3),
5.3 all results incl. B2-IW (v1 5.4-5.6 + Figure 5.7), 5.4 gradient probe (v1 5.7). No pointers to Appendix C. Appendix C was removed on 2026-12-21; no chapter points to it.

## 1. Once-only rule
Chapter 5 (with Appendix C) is the only place where the following are described. Later chapters
point to them with `[[Heading]]`, `Figure 5.N`, `Table 5.N` or `Equation (5.N)`, and never re-explain
them: how WESS turns the detail bands into probabilities (energy, top-2, rim and interior,
standardization, softmax, uniform share, Equations (5.1)–(5.3)), the ESS (5.4), the curvature
$\kappa$ (5.5), curvature tilt (5.6), albedo leakage (5.7), the MAE gain $\Delta$ and the net gain
$\Delta_{\mathrm{net}}$ (5.8, 5.9), where the energy is taken and why (the tap-site screen), the
real shapes of the sampler, the pre-training checks (premise, shuffled control, choice of $\tau$),
the five B2 runs and their results, the training objective of a non-uniform draw with its split
into a shifted target (A) and a sample-set bias (B) (5.10–5.12), importance weights (5.13), B2-IW,
the variance probe with its noise $V$ and bias $D$ (5.14, 5.15), and the derivations of Appendix C
(shuffled-map concentration, expected loss under a non-uniform draw, variance of the weighted
gradient, expected value of $D$).

## 2. Terms defined in Chapter 5 (use them exactly; do not vary them)
| Term | Meaning | Defined in |
|---|---|---|
| WESS | Wavelet-Energy Saliency Sampling, the training pixel sampler of B2 | Motivation |
| B2 (main run) | B1 + WESS with $\tau = 1$, $\lambda = 0.25$, $q = 2$, top-2 (run `modelB2_wess`); "B2" without values means this run | Training and Comparison Setup of B2 |
| B2 ($\tau$, $\lambda$) variants | B2 ($\tau = 2$, $\lambda = 0.25$), B2 ($\tau = 0.5$, $\lambda = 0.25$), B2 ($\tau = 1$, $\lambda = 0$); always written with both values | Training and Comparison Setup of B2, Table 5.4 |
| B2 ($\tau = 1$, $\lambda = 1$) | uniform draw through the B2 code: the noise reference of Chapter 4 (never "B1 twin") | Chapter 4; Table 5.4 |
| B2-IW | B2 with importance weights $w_i = 1/(N p_i)$ and drawing with replacement (run `modelB2_iw`) | Importance-weighted B2 |
| energy, energy map $E$ | Equation (5.1): length of the LH, HL, HH coefficients over the $C$ channels of a cell; $E$ = mean of the two largest of the $K$ maps (5.2) | Wavelet-Energy Saliency Sampling |
| rim $\mathcal{B}$ / interior $\mathcal{I}$ | interior = energy cells fully inside the mask, eroded by $q$ cells; rim = the rest of the mask, $1 + q$ cells (24 px at $q = 2$); rim keeps $p_i = 1/N$ | Wavelet-Energy Saliency Sampling, Tensor Shapes of the Sampler |
| $N$, $N_I$, $N_B$ | pixels inside the mask / interior / rim (not $n$: $n_i$ is the normal) | Wavelet-Energy Saliency Sampling |
| temperature $\tau$, uniform share $\lambda$ | softmax temperature in units of $\sigma_I$; share of the interior drawn uniformly; every pixel keeps $p_i \ge \lambda / N$ | Equation (5.3) |
| ESS | $1 / (N \sum p_i^2)$, share of the object over which a draw effectively spreads; 1 = uniform | Equation (5.4) |
| curvature $\kappa$, $\Omega$ | gradient magnitude of the GT normal field; $\Omega$ = mask eroded by about 4 px | Where the Energy Is Taken, (5.5) |
| curvature tilt / energy tilt | mean $\kappa$ (resp. energy) of the drawn pixels over that of the object (resp. interior); 1 = uniform | (5.6); Choice of the Temperature |
| albedo leakage | partial Spearman correlation $\rho_{EG \cdot \kappa}$ of energy and image gradient given curvature | (5.7) |
| MAE gain $\Delta$, net gain $\Delta_{\mathrm{net}}$ | $\mathrm{MAE}_{\mathrm{B1}}(S) - \mathrm{MAE}_{\mathrm{B1}}(U)$; $\Delta - \Delta_{\mathrm{null}}$ (null = shuffled map) | (5.8), (5.9) |
| shuffled map / null arm | energy cells randomly permuted: values kept, location destroyed | Where the Energy Is Taken, Shuffled-energy Control |
| shifted target (A), sample-set bias (B) | the two terms of $\mathrm{E}[L_{\mathrm{B2}}] - L_{\mathrm{eval}}$; (B) exists because drawn pixels attend to each other | (5.11), (5.12) |
| noise $V$, bias $D$ | variance probe: spread of $R = 16$ step gradients; distance of mean gradients in units of noise, $\approx 1.07$ without shift | (5.14), (5.15), Appendix C.4 |
| first-round B1 | the B1 before the GroupNorm correction; Phase 0, the shuffled control and the $\tau$ grid ran on it | Pre-training Check of the Energy Map |

## 3. Modification markers
Chapter 5 changes marker 2 of Figure 3.5 (the training pixel sampler); Figure 5.2 draws marker 2 on
the sampler group. B2 is built on B1, not on Model A. **The next variant (Model C, Chapter 6) keeps
B1 and changes marker 3** (the pixel-sampling Transformer): it adds context read from the whole feature
map through deformable attention and carrier tokens, while the drawn pixels still attend to each other
(Chapter 5 conclusion, softened during the Chapter 6 review so as not to oversell Model C). Chapter 7 (decoupled decoder) builds on the sample-set bias (B) of Equation
(5.12) and on Appendix C.

## 4. Headings (targets for `[[...]]`; do not reuse as headings elsewhere)
Motivation: From Uniform to Wavelet-Energy Pixel Sampling · Wavelet-Energy Saliency Sampling ·
Sampler Integration · Where the Energy Is Taken · Tensor Shapes of the Sampler · Parameters and
Evaluation Path of B2 · Pre-training Check of the Energy Map · Premise of the Energy Map ·
Shuffled-energy Control · Choice of the Temperature · Training and Comparison Setup of B2 · Results
of B2 · Results of B2 on the Synthetic Test Split · Results of B2 on DiLiGenT · Per-object Results of
B2 on DiLiGenT · Training Cost of B2 · Diagnosis of B2 · Accuracy of B2 by Curvature · Training
Objective of B2 · Importance-weighted B2 · Gradient Variance and Sample-set Bias.
Appendix C (title "Derivations for the Sampling Objective"): Concentration of a Shuffled Energy Map
(C.1) · Expected Training Loss under a Non-uniform Draw (C.2) · Variance of the Importance-weighted
Gradient (C.3) · Expected Value of the Bias Statistic (C.4).

## 5. Figures and tables
| No. | File / caption start | Content |
|---|---|---|
| Fig 5.1 | fig_wess_steps.png | WESS steps on DiLiGenT Bear, Pot2, Ball with B2's stem: image, $E$, rim/interior, $p_i$, drawn pixels |
| Fig 5.2 | fig_wess_integration.pdf | where WESS sits in B2, shapes per sample, marker 2 (blue background) |
| Fig 5.3 | fig_wess_sites.png | three tap sites on mannequin (hdlong, K = 3), Cow, Pot2 with B1's stem: image, $\kappa$, $G$, energies |
| Fig 5.4 | fig_wess_cells.pdf | why a merged 8 px cell covers 16 × 16 px (sub-tensor pixels, stem cells, four phases) |
| Fig 5.5 | fig_b2_objects.pdf | per-object B2 − B1 and B2 ($\tau = 1$, $\lambda = 1$) − B1 at $K = 16$ |
| Fig 5.6 | fig_b2_deciles.pdf | B2 − B1 and reference − B1 per curvature decile at $K = 16$ |
| Fig 5.7 | fig_b2iw.pdf | B2 − B1 and B2-IW − B1 at $K = 4, 8, 16$ |
| Tab 5.1 | nine candidate places | tap-site screen on the corrected B1 at ESS 0.45 |
| Tab 5.2 | shuffled-energy control | seven quantities, pre-written bands, $\tau = 1$ and 2 |
| Tab 5.3 | temperature grid | ESS, energy tilt, $\Delta$, $\Delta_{\mathrm{null}}$, $\Delta_{\mathrm{net}}$, kept |
| Tab 5.4 | the five B2 runs | $\tau$, $\lambda$, probe ESS, question |
| Tab 5.5 | ESS, energy tilt, validation and test | B1 and five B2 runs, ordered by training ESS |
| Tab 5.6 | paired difference against B1 on DiLiGenT | five B2 runs at $K = 4, 8, 16$ |
| Tab 5.7 | gradient noise ratio and bias $D$ | five samplers, B1 weights and B2-IW epoch-19 weights |
All figures come from `figures_src/ch5_wess.py` (job `wess` in `tools/make_figures.sh`, arguments
`$DATA/wess $HOME/runs`). Data: `figures_src/ch5_wess_data.py` (B2 stem, DiLiGenT; npz in
`~/thesis_fig_data/wess/`) and `figures_src/ch5_wess_sites_data.py` (B1 stem); checkpoints
downloaded from the HF backup to `~/thesis_fig_data/ckpt/`. Appendix C's numerical check:
`figures_src/appc_upsampling_check.py`. **Colours:** B2 orange; in Figures 5.5 and 5.6 the noise
reference B2 ($\tau = 1$, $\lambda = 1$) is drawn in B1's green, lighter (in Figure 4.3 it was
orange); B2-IW is orange hatched.

## 6. Numbers stated in Chapter 5 (reuse, do not recompute)
- Sampler: tap = raw level-1 sub-bands of the first WTConv layer of stage 1, $(4K, 96, 4, 32, 32)$,
  spatial-splitting path only; energy $(4K, 32, 32)$ → merged $(K, 64, 64)$ → top-2 $(64, 64)$;
  cells 8 px, true localization about 16 px; rim 3 cells = 24 px, 37.9% of the mask on average
  (median 33.5%, 431 val objects, from a $\tau = 3$ draw; independent of $\tau$, $\lambda$, weights);
  expected split of 2048: 776 rim + 318 interior uniform + 954 energy-directed (46.6%) at
  $\lambda = 0.25$, 776 / 0 / 1272 at $\lambda = 0$; interior < 256 px → uniform (1 of 431 objects).
  No parameters: B2 has 63,835,535, as B1; no gradient through the sampler; evaluation never uses it.
- Tap-site screen (corrected B1, ESS 0.45, rule: tilt +0.05, albedo ≤ +0.05, valid null): chosen place
  tilt 1.244, albedo 0.267, $\Delta_{\mathrm{net}}$ +0.49 ± 0.05; third layer 1.223 / 0.278; input
  images level 3: 1.061 / 0.491 / +0.03; no candidate passed; nulls 1.001–1.019. First screen ran on
  the first-round B1 before B2 was trained.
- Premise (first-round B1, sampler without rim): $\rho(E, \kappa)$ median +0.46, positive in 98.6%;
  $\Delta$ median +0.79°, positive in 79.6%; 39.6% of the draw near the outline vs 8.5% uniform;
  objects drawn more on the outline have smaller $\Delta$ (−0.14).
- Shuffled control: 6/7 pass at $\tau = 1$, 7/7 at $\tau = 2$; $\rho$ → −0.008, tilt → 1.0007;
  $\Delta_{\mathrm{null}}$ +0.162 ± 0.037 (ESS 0.100) and +0.059 ± 0.025 (ESS 0.614); shuffled draw
  more concentrated at the same $\tau$ (0.100 vs 0.231), derived in Appendix C.1 (σ ratio 0.664).
- $\tau$ grid: ESS 0.109 / 0.388 / 0.665 / 0.821 / 0.935 for $\tau$ = 0.5 / 1 / 1.5 / 2 / 3;
  $\Delta_{\mathrm{net}}$ +0.571 / +0.461 ± 0.063 / +0.286 / +0.198 / +0.117; floor ESS ≥ 0.25 decided
  ($\tau = 0.5$ excluded); interpolated net gain at $\tau = 1$ +0.486 (post hoc); corrected B1 ESS 0.45.
- Training (all from scratch, LR identical to B1 at 6493 steps; one skipped step in
  B2 ($\tau = 2$, $\lambda = 0.25$) at step 54,174): training ESS 1.000 / 0.854 / 0.483 / 0.368 / 0.157
  for $\lambda = 1$ / $\tau = 2$ / main / $\lambda = 0$ / $\tau = 0.5$; main ESS 0.403 → 0.511, energy
  tilt 2.14 → 1.68 over training.
- Synthetic test MAE: B1 6.247, $\lambda = 1$ 6.251, $\tau = 2$ 6.206, main 6.279, $\lambda = 0$ 6.417,
  $\tau = 0.5$ 6.508; main has lower losses (val 0.02700, test 0.02527) but higher MAE than B1.
- DiLiGenT vs B1 at $K = 16$ (paired, ± SE over 100 trials): $\lambda = 1$ +0.076 ± 0.049,
  $\tau = 2$ +0.268, main +0.418 ± 0.078 (9.96° vs 9.54°, worse in 69/100), $\lambda = 0$ +0.126,
  $\tau = 0.5$ +0.771; main vs Model A +0.176 ± 0.056. Ball: main +2.20 vs reference −0.23
  (ESS 0.019 on Ball: highlights); without Ball main +0.220 ± 0.055, reference +0.110, $\lambda = 0$
  −0.034 (below $\delta$, i.e. level with B1). "More concentrated loses more" holds on DiLiGenT only at $\lambda = 0.25$: $\lambda = 0$ is the
  exception, and is unexplained (it beats the main run by 0.29°, without Ball by 0.25°). WESS runs lose to B1 at $K = 8$ and 16, not at
  every $K$ ($\tau = 2$ is level at $K = 4$). Harvest, Pot2 losses = noise (reference moves the same).
- Cost: main 34.2 h vs B1 33.7 h; all B2 runs 33.5–34.2 h; approximate hours only (author, 2026-12-07).
- Curvature deciles (pre-registered): most curved decile −0.032 ± 0.024 vs reference −0.167 →
  not supported; flat 80% +0.46 to +0.67; ninth decile +0.17; per-decile noise up to 0.25°. The
  deciles group pixels by curvature, not by error, so they do not test the loss/MAE inference of the
  synthetic results (fewer large errors, more moderate ones); never write that they confirm it.
- B2-IW (pre-registered rule: within 0.08° of B1 → target): +0.536 ± 0.070 vs B1 at $K = 16$;
  vs B2 +0.203 / +0.216 / +0.117 at $K$ = 4 / 8 / 16; test MAE 6.414; weights mean 0.9995–1.0007,
  per-object max 2.93 (bound 4); about 2% repeated pixels.
- Variance probe (20 val objects, R = 16, pre-registered rule; null D added after the first run):
  noise ratio WESS-IW 1.263 (B1) / 1.178 (B2-IW ep. 19), shuffled 1.272 / 1.274, paired log gap
  −0.007 ± 0.096 / −0.078 ± 0.085; D null 0.97 / 1.14, with replacement 1.12 / 1.10, WESS-IW
  14.9 / 16.9, shuffled 15.8 / 13.8, above the null maximum in 20/20 objects; squared shift
  0.75–0.93 × the summed noise of one step gradient (Equation (C.14)).

## 7. Decisions made in the Chapter 5 reviews (apply them in every chapter)
- **Cite, do not repeat** (`REVISION_RULES.md` §3 rule 11): when pointing to an earlier section,
  do not restate its contents (the setup section of a chapter only cites [[Hardware and Shared
  Settings]] and [[Evaluation Protocol]]).
- **Figures are drawn immediately** in the session that writes or revises a section, and appear in
  the review PDF; no `[FIGURE: ...]` placeholders (memory `figures-drawn-immediately`).
- **Random variables explicit**: whenever an expectation is written, name what is random (e.g. the
  drawn pixel indices $s_k$ with $P(s_k = i) = p_i$) and state that the expectation is over the
  draw for a given object, render and set of weights. Say plainly when a simple formula is
  misleading and give the correct one (Equations (5.10) → (5.11)).
- **Every statistic gets its reading**: a formula that is simple but hard to interpret (e.g. $D$)
  is dissected, in the text or in the appendix, and its value is translated into a statement about
  training (e.g. "the shift is about as large as the noise of one step").
- **Point to the table**: when a conclusion comes from a table, say which columns or rows give it.
- **Pre-registered rules** are reported with their verdict; a check added after a first run (the
  null of $D$) is said to be so; post hoc analyses (without Ball, interpolated null) are labelled.
- **Mathematical inference first, experiment later** is welcome (author): e.g. the
  loss/MAE inference in the synthetic results. Check that the experiment tests the inference itself:
  the curvature deciles of the Diagnosis do not (corrected 2026-12-08).
- **State the premise explicitly** before testing it, and separate what a result shows from what
  motivated a design (the rim: 40% of the draw on the outline motivated it; the premise does not
  rest on the outline).
- **Numerical claims must match the table**: "no smaller" was wrong where the value was smaller but
  not significantly; write "smaller, but by less than one standard error".
- Do not use "regime" or other vague words for a range of values; give the numbers.

## 8. Open points
- `> NOTE:` in Motivation: why the draw follows the wavelet energy rather than the ground-truth
  curvature (available in training); the text gives the two reasons we can support.
- `> NOTE:` in Gradient Variance and Sample-set Bias: why the variance probe used B2-IW near epoch
  20 (the script took the backup closest to 20; the text says "after warmup, at the peak learning
  rate").
