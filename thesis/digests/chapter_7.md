# Digest: Chapter 7, Decoupled Context/Query Decoder

Read this before writing any chapter that builds on Chapter 7 (Chapters 8–9, Chapter 1, the
abstract). It records what Chapter 7 established, so later chapters refer to it instead of
repeating it. The text itself is `thesis/drafts/7_decoupled_decoder.md` (status: complete, all
sections, overview and conclusion written; reviewed by the author section by section, 2026-12-06;
no `> NOTE:` lines). Chapter 7 follows the structure of Chapter 4 (`drafts/REVISION_RULES.md`
§3a.2), with a pre-training check before the setup (precedent: Chapter 5) and a verdict section
after the Results (precedent: Chapter 6).


**Concise version (2026-12-20):** now 9 pages; the sections below describe v1. Headings left: Motivation: Separating
the Context Set from the Query Set, Decoupled Context and Query Sets (absorbs v1 7.3), Pre-training Check of the
Decoupled Decoder, Training and Comparison Setup of Model D, Results of Model D (run-in heads), Gain of WESS-IW under
the Decoupled Decoder (absorbs the checks, scope and conclusion). Figure 7.2 carries the tensor shapes; Figure 7.3 =
v1 Figure 7.4; Table 7.2 = v1 Tables 7.3 + 7.4; Table 7.3 = v1 Table 7.5; Equation (7.1) only. The overview states
Question 4.
## 1. Once-only rule
Chapter 7 is the only place where the following are described. Later chapters point to them with
`[[Heading]]`, `Figure 7.N`, `Table 7.N` or `Equation (7.N)`, and never re-explain them: the
decoupled decoder (context set $U$, query set $Q$, self term, the five steps), the expected
training loss under it (7.1) and why terms (A) and (B) vanish (7.2, 7.3), the mismatch of decoding
paths, its shapes and five design choices, the decoupled gradient probe (Table 7.1), the training of
Model D, Model D + WESS-IW and Model D + shuffled WESS-IW (online ESS matching), their results and
cost, and the gain and placement rules with their verdicts.

## 2. Terms defined in Chapter 7 (use them exactly; do not vary them)
| Term | Meaning | Defined in |
|---|---|---|
| decoupled decoder | training-only decoder: uniform context set attends to itself; each query attends to the context set of the previous layer plus itself (one softmax over $m_U + 1$ tokens); queries never attend to each other; context never reads queries; loss on queries only | Motivation; Decoupled Context and Query Sets |
| context set $U$, $m_U$ | 2048 pixels drawn uniformly without replacement, independent of the queries, overlap allowed; $U^{(L)}$ not computed | Decoupled Context and Query Sets |
| query set $Q$, queries $s_k$ | $m = 2048$ pixels drawn by the sampler under study | Decoupled Context and Query Sets |
| $L_{\mathrm{D}}$ | $\frac{1}{m}\sum_k w_{s_k} \mathcal{L}_{s_k}(s_k, U)$; $w_i = 1/(N p_i)$ for WESS-IW, 1 for uniform | Head and loss step |
| mismatch of decoding paths | training: context never attends to the query; evaluation (path of B1): companions attend back to pixel $i$. Sampler-independent gap that replaces the sample-set bias; "Our fix thus does not close the gap" | Decoupled Context and Query Sets |
| Model D | B1 with the decoupled decoder and uniform queries (B2 code, $\lambda = 1$, no weights, without replacement); run `modelX` | Motivation; Training and Comparison Setup of Model D |
| Model D + WESS-IW | Model D with the sampler of B2-IW ($\tau = 1$, $\lambda = 0.25$, $q = 2$, with replacement, weights of Eq. (5.13)); run `modelZ` | same |
| Model D + shuffled WESS-IW | Model D + WESS-IW with the $64 \times 64$ energy map permuted at every draw, temperature chosen per object and draw by bisection so its ESS equals that of the real map at $\tau = 1$ (own weights); run `modelZshuf_ess` | Training and Comparison Setup of Model D |
| gain rule | WESS-IW helps under the decoupled decoder if Model D + WESS-IW beats Model D by more than δ at both $K = 8$ and 16; harms if worse by more than δ at both; neutral otherwise; the shuffled run only if it helps | Gain of WESS-IW under the Decoupled Decoder |
| placement rule | the gain depends on where the energy map places the draw if Model D + WESS-IW beats Model D + shuffled WESS-IW by more than δ at both $K = 8$ and 16; shuffled vs Model D reported only | same |

**Naming decision (author, 2026-12-06):** rules are named by what they decide and spelled out in
full where applied; never "Rule A/B/C" (design-note names), and names must differ between chapters.
The probe rules of Section 7.4 stay "the first … fourth rule" inside that section only; elsewhere
refer to the probe by its section, not by rule number.

## 3. Modification marker and story thread
Chapter 7 changes marker 3 of Figure 3.5 (pixel-sampling Transformer), as Chapter 6; Figure 7.2
draws marker 3 on "Spatial-axis communication, decoupled". Built on B1, not Model C (one-factor
$2 \times 2$; Model C costlier and less accurate than B1 at $K = 8$, 16). It "follows the idea behind
the first design of Model C", drawn pixels that do not attend to each other, with pixels instead of
carriers. **Framing (author, binding):** the aim is that a model trained with WESS is trained
towards what it is evaluated on, by removing both terms of Eq. (5.12) (shifted target = (A),
sample-set bias = (B)); the decoupled decoder achieves this only up to the mismatch of decoding
paths, which was noticed before training (probe second rule) and is kept as a limitation. That the
two Model D runs share one objective is "one consequence of Equation (7.1)", not an aim.

## 4. Headings (targets for `[[...]]`; do not reuse as headings elsewhere)
Motivation: Separating the Context Set from the Query Set · Decoupled Context and Query Sets ·
Decoupled Decoder Integration · Tensor Shapes in the Decoupled Decoder · Design Choices of the
Decoupled Decoder · Parameters and Evaluation Path of Model D · Pre-training Check of the Decoupled
Decoder · Training and Comparison Setup of Model D · Results of Model D · Results of Model D on the
Synthetic Test Split · Results of Model D on DiLiGenT · Per-object Results of Model D on DiLiGenT ·
Training Cost of Model D · Gain of WESS-IW under the Decoupled Decoder · Checks of the Gain and
Placement Rules · Scope of the Gain and Placement Rules. Walkthrough step names (Two draws,
Light-axis aggregation, Context self-attention, Query attention, Head and loss) are the same in
Sections 7.2 and 7.3.1.

## 5. Figures, tables, equations
| No. | File / caption start | Content |
|---|---|---|
| Fig 7.1 | fig_d_attention.pdf | attention pattern: (a) B1 all-to-all; (b) U→U, Q→U + self |
| Fig 7.2 | fig_d_decoder.pdf | one training step, $L = 2$, shared light-axis aggregation, $U^{(2)}$ not computed, marker 3 |
| Fig 7.3 | fig_d_objects.pdf | per object at $K = 16$: Model D − B1, Model D + WESS-IW − B1 (hatched), reference − B1 |
| Fig 7.4 | fig_d_rules.pdf | per object at $K = 16$: gain rule and placement rule differences |
| Tab 7.1 | gradient noise ratio and bias $D$ | four samplers, decoupled vs decoder of B1, B1 weights |
| Tab 7.2 | five runs | decoder, sampler, role |
| Tab 7.3 | validation and test results | B1, reference, B2-IW, Model D, + WESS-IW, + shuffled |
| Tab 7.4 | mean MAE on DiLiGenT | B1, Model D, Model D + WESS-IW, both minus B1, $K = 4, 8, 16$ |
| Tab 7.5 | differences between the decoupled runs | gain rule, placement rule, shuffled vs uniform |
| Eq 7.1–7.3 | $\mathrm{E}[L_{\mathrm{D}}] = \frac{1}{N}\sum_i \mathrm{E}_U[\mathcal{L}_i(i,U)]$; (A) = 0; (B) = 0 | |
All figures from `figures_src/ch7_decoupled.py` (job `decoupled`, argument `$HOME/runs`).
**Colours:** Model D = `style.MODEL_COLORS['D']` (SERIES[3], red; added 2026-12-06); Model D +
WESS-IW = same colour hatched (convention of B2-IW); noise reference in B1's green, lighter.

## 6. Numbers stated in Chapter 7 (reuse, do not recompute)
- Shapes: draws (2048) + (2048); light-axis $(2048, K, 259)$ per set → $(2048, 384)$, 4096 pixels per
  object; $L = 2$ blocks, 8 heads × 48; query logits $(2048, 2048)$ + self $(2048, 1)$ → $(2048, 2049)$;
  three attention passes instead of B1's two. Expected overlap $2048^2/N$ ≈ 40–200 pixels (2–10%)
  for masks of 21,325–110,448 px. Parameters 63,835,535 (= B1).
- Probe (B1 weights, 20 val objects, R = 16; rules 2026-11-14): noise ratio / D decoupled / D B1:
  null 1.004 / 0.85 / 0.72; uniform w/ repl. 1.009 / 0.90 / 1.09; WESS-IW 1.081 / 0.79 / 20.2;
  shuffled 1.097 / 0.90 / 14.8. Uniform decoupled vs coupled median D 1.00 (max 1.93); decoupled null
  max 2.58; paired log gap −0.015 ± 0.038; coupled noise ratios 1.244 / 1.247. 12/20 objects
  rendered from a different camera than Table 5.7's run (untraced); Table 5.7 unchanged.
- Training: fingerprint `dca709407e0adb11`, seed 42, 151 epochs, decay at 56,592, LR = B1 at 6493
  steps, from scratch, no interruption; skipped steps: Model D 1 (epoch 125), others 0. Model D ESS
  1.000, interior share 0.633; Model D + WESS-IW ESS 0.403 → 0.504 (B2-IW 0.403 → 0.501), tilt
  2.38 → 1.76 (1.77), weight means 0.9994–1.0009, max ≈ 2.9. Shuffled: ESS gap ≤ 0.0043 (epoch
  means), τ 1.34–1.43, match residual < 0.0002, interior 0.633 both.
- Synthetic (val loss / val MAE / test loss / test MAE): Model D 0.02691 / 6.329 / 0.02553 / 6.204
  (best in all four); + WESS-IW 0.02739 / 6.392 / 0.02554 / 6.242; + shuffled 0.02760 / 6.423 /
  0.02618 / 6.286; B2-IW 0.02764 / 6.460 / 0.02656 / 6.414.
- DiLiGenT means $K = 4/8/16$: Model D 12.77 / 10.72 / 9.79; + WESS-IW 12.18 / 10.30 / 9.52;
  + shuffled 12.69 / 10.68 / 9.81. Model D − B1 +0.334 ± 0.075 / +0.333 ± 0.046 / +0.253 ± 0.043
  (worse 71–75/100); + WESS-IW − B1 −0.252 ± 0.088 / −0.090 ± 0.061 / −0.018 ± 0.056. First WESS
  run not worse than B1 at $K = 16$ (earlier: +0.126 to +0.771).
- Per object $K = 16$ vs B1: Model D losses Goblet +0.93, Reading +0.34 (reference level); Pot2,
  Harvest, Cat = noise; without Ball +0.266 ± 0.046 (ref 0.110). + WESS-IW: Ball −1.14 ± 0.18;
  without Ball +0.107 ± 0.042.
- Gain rule (met): −0.586 ± 0.062 / −0.423 ± 0.051 / −0.271 ± 0.048 (better 84 and 75/100 at
  $K = 8, 16$); without Ball −0.320 / −0.159; better on 9/10 objects, beyond δ on 8/10 (always say which), Cow +0.45; leave-one-out
  −0.159 to −0.352. Placement rule (met): −0.512 ± 0.074 / −0.384 ± 0.058 / −0.291 ± 0.061;
  without Ball −0.246 / −0.140; Goblet +0.33, Buddha +0.23 against; leave-one-out −0.140 to −0.359.
  Shuffled − Model D −0.074 / −0.039 / +0.020 (per object up to ±0.65).
- Demoted cost rule (written in advance, reported, not used): cost +0.536 → −0.271, change
  −0.807 ± 0.101 ($K = 8$: −1.006 ± 0.106) → "reduces"; "removes" needed ±δ band (gain not
  foreseen); passes for any cost below +0.456; mixes Model D + WESS-IW − B2-IW −0.553 ± 0.100 and
  Model D − B1 +0.253.
- Cost: about 30.7 h (Model D), 30.8 h (+ WESS-IW), 33.7 h (B1); no longer than B1, extra work hidden
  in the variation between rented machines; approximate hours only (author, 2026-12-07).

## 7. Decisions made in the Chapter 7 reviews (apply them in every chapter)
- **Pre-registration timing (author confirmed, 2026-12-06):** no Model D + WESS-IW result was seen
  before the rules were written (2026-11-18, 00:08; its DiLiGenT evaluation ran at 01:26).
- **Shuffled-run amendment:** report only the online-matched run, with exactly one plain sentence:
  "The decision rule was fixed before training; the online matching replaced a fixed temperature
  after a first attempt did not hold the match." The voided τ probe is not mentioned.
- **Evaluation path:** Model D runs are evaluated with B1's coupled decoder (design choice); a
  decoupled evaluation is a deferred side-run, decided after the first full version (memory
  `deferred-side-runs`). The text says only that we did not evaluate along their own path.
- **Plain verdict sentences** open every Results sub-section (applied to Chapters 4–7 on
  2026-12-06): say whether the change makes SDM-UniPS better or worse before the numbers.
- **No repeated wording across chapters:** check 6–7-word phrases against earlier drafts; vary
  openers ("This chapter describes and tests", "In short", "Two limits apply", "Note that").
- **Results vs verdict section:** Results compare each model with B1; the verdict section compares
  the decoupled runs with each other and refers back rather than repeating numbers.
- **SE convention:** SD of the 100 paired differences / 10 (the design notes' smaller SEs are wrong).
- Y (exact-score presampling) is not in Chapter 7; it appears only in Section 9.2.

## 8. Open points for later chapters
- RQ1–RQ4: final wording agreed by the author on 2026-12-07, in `thesis_outline.md` and used by
  Section 9.1; Chapter 1 reuses it. RQ4 = the two questions of Chapter 7.
- "First run that beats a uniform draw" needs "clearly": Model C + WESS already beat Model C by 0.096°
  at $K = 16$ only (Table 6.4).
- The thesis title (outline: "…Latent Carrier Tokens") is to be revisited with Chapter 1: WESS helps
  only under the decoupled decoder, and Model C did not beat B1 on DiLiGenT.
- Background inventory: Chapter 7 added to the cross-attention / Perceiver IO row.
