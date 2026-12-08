# Additional runs and measurements (not part of the first version)

**Decision (author, 2026-12-07).** The first version of the thesis is completed on the assumption
that **no additional experiment or measurement is run**. The text must stand on the thirteen
trained runs and the probes that exist. This file records everything we might add later, so that
every session can find it. Nothing here is approved to run, and nothing here may be announced in the
drafts as coming.

**How the drafts treat these items.** A missing experiment is stated as a limitation ("we did not
test ..."), an explanation that depends on one is called possible and untested, and a suggestion
goes to "Suggestion for Future Works" (Section 9.2). No placeholder and no `> NOTE:` line waits
for a result.

**When one of them is run:** write its decision rule here first (claim, metric, null, threshold),
then run it, then change the passages in its last column, and move its row to "Done".

## Overview

| No. | Item | What it would decide | Cost | Passages to change |
|---|---|---|---|---|
| 1 | Decoupled evaluation of the three Model D runs | whether the mismatch of decoding paths costs Model D its accuracy | evaluation only, about 10–15 GPU h | Ch 7 results and scope, Ch 8 |
| 2 | Data comparison, synthetic against DiLiGenT | how the images differ, as a basis for explaining the lost gains | CPU, needs the full datasets (rented machine) | 8.3 |
| 3 | Tuning $\tau$ and $\lambda$ for Model D + WESS-IW | whether WESS-IW can beat B1 clearly | one training per setting, about 31 h each | 8.1, 9.2 |
| 4 | Repeated trainings (other seeds) of B1, Model D, Model D + WESS-IW, Model C | whether the differences exceed the noise of training; a better $\delta$ | about 31–55 h per training | 3.4, 8.4, 8.6, 9.2 |
| 5 | Model C with only one of its two blocks | which block causes the gains and losses | two trainings, about 45–55 h each | Ch 6 scope, 9.2 |
| 6 | Gradient probe on Model C | whether Model C reduces the sample-set bias itself | code port, then minutes to hours of GPU | Ch 6 scope |
| 7 | Decoupled decoder with carrier tokens | whether pooled context helps without the sample-set bias | new code, one training | 9.2 |
| 8 | Exact-score presampling ("Y") | whether a sampler that follows the true score beats the energy map | new code, one training | 9.2 only |
| 9 | Training and test split by shape | whether a split without shared shapes predicts DiLiGenT better | retraining of every compared model | 8.3, 9.2 |
| 10 | Released weights again, at $K = 4, 8, 16$ with our 2048-pixel sets | exact reference for the distance to the paper | evaluation only, on a pre-GroupNorm commit | 8.5 |
| 11 | Shape-matched shuffled control for WESS-IW | whether the gain needs the surface, not only clusters of the same shape | one training, about 31 h | Ch 7 scope |
| 12 | Training data closer to PS-Mix (more shapes, single-light images next to mixed ones) | whether the data explain the distance to the published SDM-UniPS, and whether WTConv and WESS-IW still help a stronger model | new or re-mixed data, then at least Model A, B1 and Model D + WESS-IW again | 8.3, 8.5, 9.2 |

Costs in hours are taken from the trainings we already have and are approximate (rented machines).

## 1. Decoupled evaluation of the Model D runs
Plan discussed 2026-12-07, not approved to run.

**Why.** Model D (`modelX`), Model D + WESS-IW (`modelZ`) and Model D + shuffled WESS-IW (`modelZshuf_ess`) were trained with the decoupled decoder, but EVERY evaluation used B1's coupled path: per-epoch validation (best.pt selection; `Net.forward` draws a context set only when `sample_ids` is None, `model.py:628`), the test split, and DiLiGenT (inference loop `_decode_pixels`, `model.py:685`). No retraining needed. best.pt of X and Z is epoch 150 (final weights); earlier epochs not kept, so re-selection is impossible and likely moot.

**Pre-registered form (write into the thesis as post hoc; original rules used coupled eval).** Paired DiLiGenT, 100 trials, decided at K=8 and 16, δ=0.08°:
- M1 = Model D decoupled − Model D coupled → < −δ at both K: "mismatch cost Model D accuracy"; else "not shown to matter". Null 0.
- M2 = Model D decoupled − B1 coupled (K=16) → within ±δ: "as accurate as B1 when evaluated as trained"; > +δ: "loss remains". Null = current +0.253.
- M3 = gain rule under matched eval: Model D + WESS-IW − Model D, both decoupled, < −δ at both K → holds; else "gain depends on evaluation path". Shuffled run allows re-checking the placement rule.
- Integrity arm first: Model D decoupled with two context seeds; if mean difference > 0.02° (δ/4) at K=16, average over 4 context draws.

**Design.** Per object and trial: one context set of 2048 pixels, uniform without replacement, seed derived from the trial, identical for every run (keeps pairing); every mask pixel decoded as a query against it with its self term; context features computed once; overlap allowed; chunking irrelevant (queries do not attend to each other). B1 not re-evaluated (changes no decision). Test split optional; DiLiGenT decides.

**Implementation (needs user approval: evaluation logic).** Flag `--decoupled_eval` in `eval_diligent.py` + inference branch of `Net.forward` (`model.py:685`); reuse `_decode_decoupled` / `context_ids`. Flag off must reproduce coupled output (equality check, shown to user). Static review only locally (never run `sdm_unips/tests` or a full Net forward on the local machine).

**Hardware (assessed 2026-12-07): RTX 4090, 24 GiB, very likely fits.** Evidence: pre-GroupNorm A and B1 were *trained* on 4090s (batch 2, K=10, 512², with gradients); DiLiGenT crops are all resized to 512×512 (eval logs), batch 1, `no_grad`, K ≤ 16; decoupled extra ≈ 130 MB/chunk (2048×2049×8 heads fp32) + 2048×384 context. No eval has logged peak memory, so unmeasured. Consequences of a different GPU: kernels differ → results not bit-identical to the stored 5090 `diligent_eval.jsonl`, so (a) re-run the COUPLED eval of the same checkpoints on the 4090 too (M1, M3 within one machine), (b) flag-off rerun vs stored 5090 values = measured hardware-noise null, must be ≪ δ for M2 to be readable. Time ≈ 1.5–3 h per DiLiGenT eval on a 4090; total ≈ 10–15 GPU h with the coupled re-runs. Torch ≥ 2.7 / cu128 supports the 4090.

**First step when approved:** flag-off check on the 4090, Ball, K=16, printing `torch.cuda.max_memory_allocated()` → gives fit (peak), hardware noise vs stored values, and time per trial. Ask the user for the box paths of the three best.pt files (eval log shows `/mnt/18TData/ps1/runs/...`) and of DiLiGenT; write the commands for the user to run.

**Thesis edits after it runs:** Ch 7 limitation/scope paragraphs (mismatch), Model D DiLiGenT paragraph, Ch 8 discussion of Model D; the pre-registered verdicts stay unchanged.

## 2. Data comparison, synthetic against DiLiGenT
Planned in `~/reports/wess_report/context_handoff.md` and `thesis_timeline.md` (Sat 21 Nov), never
run. Three measurements are open: (i) the brightness of the foreground pixels, (ii) the directions of
the ground-truth normals, (iii) the share of pixels in shadow or highlight. DiLiGenT is available
locally (`~/thesis_fig_data/diligent`); the synthetic datasets are not. A random subset of objects
would be enough for distributions and much cheaper than the full pool. A difference between the
images would not by itself show why a variant loses accuracy; that needs a training run.
Already done from existing results (2026-12-07): the runs agree on which objects are difficult (rank
correlation of per-object MAE between any two runs at least 0.79 / 0.89 / 0.90 at $K = 4 / 8 / 16$).

## 3. Tuning $\tau$ and $\lambda$ for Model D + WESS-IW
Only $\tau = 1$, $\lambda = 0.25$ was trained under the decoupled decoder. Under the decoder of B1 the
setting mattered: loss against B1 at $K = 16$ was 0.42° (main B2), 0.27° ($\tau = 2$), 0.13°
($\lambda = 0$) and 0.77° ($\tau = 0.5$). First candidates: $\tau = 2$, $\lambda = 0.25$ and $\tau = 1$
with a smaller, non-zero $\lambda$. Decide in advance how the setting is chosen: choosing it on DiLiGenT makes DiLiGenT a
development set, and the synthetic validation split does not predict DiLiGenT for small gains (8.1).
Correction (2026-12-07): $\lambda = 0$ is not a candidate for WESS-IW, because the importance weights are
bounded only by $1/\lambda$; use a smaller but non-zero value, e.g. $\lambda = 0.1$ (weights up to 10). The
losses above were measured under the decoder of B1 without weights, where WESS is a cost: they show
that the setting matters, not which direction helps under the decoupled decoder.
Not an argument for this item: in Figure 8.1, B2 ($\tau = 2$) lies next to Model D, not next to Model D
+ WESS-IW (0.27° to 0.29° apart at every $K$).

## 4. Repeated trainings
The noise threshold $\delta = 0.08$° comes from one pair of trainings (B1 and B2 with $\tau = 1$,
$\lambda = 1$), which differ by 0.125° at $K = 4$. The comparisons that would profit most are Model D +
WESS-IW against B1 and against Model D.

## 5. to 7. Model C and the decoupled decoder
The deformable pixel attention, the carrier tokens and the position embedding were only trained
together. The gradient probe (`variance_probe.py`) runs on B1 and on the decoupled decoder, not on
Model C; it would have to be ported. Chapter 7 explains why its context is made of pixels and not of
carriers; the combination is untested.

## 8. Exact-score presampling
Design in `~/reports/modelY_design/context_handoff_Y.md`; literature and feasibility in
`plan_y_sampler_literature/` and `plan_y_ats_feasibility/` (repository root, not committed). It appears
in the thesis only in Section 9.2.

## 9. Split by shape
The split was made per object, i.e. per combination of shape and material or per PolarPS placement.
By file name, every shape of 430 of the 431 test objects also occurs in the training split (counted
2026-12-07 from `scene_manifest.json` of Model A and the split of `build_mixed_split`, seed 42; 115 of
115 hdlong-complexv1, 93 of 93 MerlMix, 222 of 223 PolarPS objects).

## 10. Released weights
`~/probe_results/validate_diligent_eval.log`: the released weights of Ikehata, evaluated with our
`eval_diligent.py`, reach 6.58° at $K = 8$ and 6.08° at $K = 16$ (paper: 6.5° and 6.1°). That run used
sets of 10,000 pixels, had no $K = 4$, and its code version was not recorded (an early version, author).

## 11. Shape-matched shuffled control
**Decided not to run** (author, 2026-11-23; reasons in `~/reports/modelZ_design/context_handoff_Z.md`,
"Morphology-matched control: decided NOT to run"). Listed for completeness; do not propose it again
without new evidence. The thesis claims only what the concentration-matched control supports.

## 12. Training data closer to PS-Mix
Added with Chapter 9 (author, 2026-12-07). Section 8.5 considers the training data the most important
cause of the distance to the paper, without a test. Cheapest form: keep the pool of hdlong-complexv1
and MerlMix but render a share of the images under one directional or point light instead of the
Dirichlet mix (a change of the loader only), which tests the lighting; more shapes need new data.

## Smaller open points
- Effect of the GroupNorm correction alone on the accuracy of Model A (3.3.3).
- What the trained WTConv kernels filter (4.1, 4 conclusion).
- Energy taken from later stages than stage 1 (5.3).
- Whether the per-image read of the deformable pixel attention follows shadows and highlights; other
  values of its reach, points and carriers (6.3).
- Why Model C and Model D both lose on Goblet and Reading (6.5, 7.6).
- Training time of the single blocks (6.5).

## Done
None yet.
