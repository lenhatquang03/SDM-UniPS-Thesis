# Details removed from the concise version, and where v1 has them

Pages are the printed page numbers of `Desktop/thesis_documentation/thesis_v1_print.pdf`
(PDF page = printed page + 21). Kept for rule D of `COMPACTING_RULES.md` and for questions from reviewers.

**Numbering (author, 2026-12-20):** the compacted version numbers its figures, tables and equations in normal
increasing order. Every report of what was removed or merged, here and to the author, names items by their v1 number.

## Chapter 1 (v1 pages 1-6)

| Removed | v1 section |
|---|---|
| Brightness depends on the normal, the material and the light at once; the example of a dark pixel with three possible causes (author, 2026-12-16) | 1.1 |
| Why measuring the lights is not always practical (white sphere, dome), and that a universal method needs neither (author, 2026-12-16) | 1.1 |
| B2 is less accurate than B1, by 0.42° with 16 images (author, 2026-12-16; Chapters 5 and 9 report it) | 1.4 |
| The whole overview of existing methods (calibrated, uncalibrated, universal; PS-FCN, SDPS-Net, UniPS 14.7°, LINO-UniPS, GeoUniPS); Chapter 2 covers it | 1.2 |
| On smooth regions, neighbouring pixels have almost the same normal | 1.2 |
| What a wavelet convolution should gain: a larger area without smoothing away fine changes | 1.3, Question 1 |
| The wavelet energy comes from the transform that B1 already computes | 1.3, Question 2 |
| In SDM-UniPS, a different draw also changes the information that each pixel receives (1.2 still says that a pixel learns only from the other drawn pixels) | 1.3, Question 4 |
| Chapter-by-chapter detail: noise threshold (Ch. 3), check before training (Ch. 5), control placed at random (Ch. 7), cost and synthetic/real/published comparison (Ch. 8), derivations in the appendices | 1.5 |

## Chapter 2 (v1 pages 7-16)

| Removed | v1 section |
|---|---|
| Neither the camera nor the object moves; examples of universal light (lamps, daylight or a mixture) | 2.1 |
| Reason for the choice of literature | 2.1 |
| Number and kinds of materials in MERL; under several lamps the contributions add up | 2.2.1 |
| A surface that faces the camera appears light blue | 2.2.1 |
| Equation (2.2), the depthwise sum; weight count 13,920 against 451,584 | 2.2.2 |
| LayerNorm needs no statistics over a batch; "zero mean and unit variance" for GroupNorm (now "normalizes") | 2.2.2 |
| Why the softmax is divided by the square root of d | 2.2.3 |
| A uniform draw equals the mean over all pixels on average (Equation (2.4) still shows it) | 2.2.5 |
| DPSN is fully connected; PS-FCN also uses the neighbourhood of a pixel | 2.3.1 |
| How GCNet (Chen 2020) estimates the lights, and its problems with light that is not directional | 2.3.1 |
| The name "global lighting contexts" for the features of UniPS; the error of SDM-UniPS is less than half that of UniPS (Table 2.1 shows it) | 2.3.1 |
| Runtime for 16 images: Uni MS-PS 35.3 s, SDM-UniPS 1.8 s ("much slower" stays) | 2.3.1 |
| MWCNN (Liu 2018) | 2.3.2 |
| Large planar surfaces would otherwise dominate the training of Bae et al. | 2.3.3 |
| Swin Transformer (Liu 2021); the points of DAT follow the content of the image; most of these methods were made for recognition | 2.3.4 |
| Repetitions of 2.3 in the gaps: emphasis through the weights of the loss; a drawn pixel reads the map only at its own position | 2.4 |

## Chapter 3 (v1 pages 17-40)

| Removed | v1 section |
|---|---|
| Directory trees and file lists of all datasets (v1 Tables 3.2 and 3.3); how object, placement and material names are built; textures joined with AND/OR/XOR | 3.1.1-3.1.3 |
| *Input*/*Output* lines and the shapes after every layer (the figures still show them); Equation (3.1), output size of a convolution | 3.2 |
| Equations (3.2) attention and (3.3) PMA (now Equation (2.3) and words); Table 3.5 (block counts now in Table 3.4) | 3.2.2, 3.2.3 |
| Number each stage cell summarizes after "only a few layers"; why PSPNet pools at several sizes; grids 2x2 and 3x3 | 3.2.2 |
| PS-Mix scenes hold four objects each; the step schedule of the paper (x0.8 every ten epochs) | 3.2.4 |
| Values 10^-4, 0.05, clipping at 1.0, bfloat16, 2 x 4 accumulation details (Appendix A has them) | 3.3.1 |
| Long reasoning for WSD (how we came to it while building the resume mechanism); "after at least 40 epochs" in the decay rule | 3.3.1 |
| Guard limits 20 in a row / 30% of 200 steps (Appendix A); non-finite HDR pixels set to zero; checkpoints every epoch and remote copy every five | 3.3.1 |
| Kernel size of the Gaussian filter kept; PyTorch `F.normalize` formula | 3.3.2 |
| The log warns when a part receives zero gradient; gradients stayed finite, so clipping let the steps through; first-round checkpoints cannot be loaded | 3.3.3 |
| BatchNorm would also mix the images of different objects and lights | 3.3.3 |
| Software versions; about 11 minutes per epoch; fingerprint of the object list (Appendix A) | 3.3.4 |
| Base seed 2024 (Appendix A) | 3.4 |

## Chapter 4 (v1 pages 41-52)

| Removed | v1 section |
|---|---|
| SDM-UniPS knows neither the light directions nor the material; the 49 weights of a kernel act on every frequency | 4.1 |
| How the Haar transform is run as a strided convolution; general weight count $25 + 100\ell$ against $(5 \cdot 2^\ell)^2$ (the example for $\ell = 3$ stays); count of weights, biases and gains behind $(27 + 104\ell) C$ | 4.2 |
| With all wavelet gains at zero, the layer is a plain $5 \times 5$ depthwise convolution | 4.2 |
| The whole walk through the shapes of a stage-1 layer; its 32,544 parameters against 4800; added parameters per stage (83,232 / 166,464 / 639,360 / 186,624) | 4.3.1 |
| Table 4.1 (cascade levels); how the rule gives each stage its levels, step by step; how many real values a $4 \times 4$ and a $1 \times 1$ sub-band give the kernel; cells near the border see only part of the map; padding for odd sizes | 4.3.2 |
| Learning rates compared at all 6493 logged steps; fingerprint, seed and schedule repeated from Chapter 3 | 4.4 |
| Test loss 2.2% and validation loss 1.0% lower (the losses are in the table); differences of single objects other than Ball and Pot2 (Figure 4.3 and Appendix B have them) | 4.5 |
| 3.5 standard errors from zero at $K = 16$; training time of the second run (33.5 hours) | 4.5 |
| Tables 4.2 and 4.3 are merged into one (now Table 4.1) | 4.5 |

In Section 4.4 the description of the second B1 training now only points to the evaluation protocol of Chapter 3 (author, 2026-12-16).

## Chapter 5 (v1 pages 53-79)

Numbering, v1 -> now: Tables 5.1, 5.3, 5.7 -> 5.1, 5.2, 5.4; Tables 5.4, 5.5, 5.6 and Figure 5.7 merged -> Table 5.3;
Figures 5.5, 5.6 -> 5.3, 5.4; Equations (5.12), (5.14), (5.15) -> (5.7), (5.8), (5.9).

| Removed | v1 section |
|---|---|
| Figures 5.3 (energy maps of three candidate places, with the discussion of the mannequin head, Cow and Pot2) and 5.4 (how 16 x 16 pixels become four cells) | 5.3 |
| Why the sample is below 1% of the image; why a mean or maximum over the images was not used, in detail | 5.1, 5.2 |
| The shapes of every step of the sampler; how the sub-tensors are merged; how the mask is averaged and eroded; median rim share 33.5%; split of the draw at $\lambda = 0$ (776, 0, 1272) | 5.3 |
| Why the share directed by the energy cannot exceed about 62% while the rim keeps its uniform rate | 5.3 |
| Draws without replacement put slightly more pixels in the rim than its probability | 5.2 |
| Rim of 24 pixels with about 38% of the draw; the split 776 / 318 / 954 (46.6%) at $\lambda = 0.25$; fallback to the uniform draw below 256 interior pixels (author, 2026-12-20) | 5.3 |
| Hook, buffers, 6432 parameters of the stem; B2 has exactly as many parameters as B1 | 5.3 |
| How the candidate places were matched (33 values of $\tau$, weighting of combined levels); the probe first ran on the first-round B1 and kept its choice; the third layer is as good as the first; the two considerations behind the choice (finest map, closest to the images); caveat that B2 trains its stem from random weights | 5.3 |
| Equations (5.7) partial correlation, (5.8) and (5.9) MAE gains (now in words or in the text) | 5.3 |
| Table 5.2 with all seven quantities of the shuffled control; identical uniform errors as a check of the probe; correlation of $-0.14$ between the share on the outline and the MAE gain | 5.4 |
| Post-hoc estimate of the null gain at equal ESS (+0.059, net +0.486); ESS 0.162 of the shuffled draw at $\tau = 1$ | 5.4 |
| Learning rates equal at 6493 steps; details of the skipped step (54,174, 233 times the median); training losses cannot be compared between samplers | 5.5 |
| Validation loss and MAE, test loss and energy tilt of every run (v1 Table 5.5), ESS of the runs in the probe; energy tilt 2.14 to 1.68; share of the interior 0.626 against 0.634 | 5.6 |
| $\tau = 0.5$ worse in 81 of 100 trials; B2 without Ball on Cat, Reading, Cow; training hours of the other B2 runs | 5.6 |
| B2 against the noise reference per decile (0.59 to 0.13); noise within a decile up to 0.25; the deciles do not test the inference from loss and MAE; mean error 13.5 in the most curved decile | 5.7 |
| Equations (5.10), (5.11), (5.13): the simple form of the expected loss, why it is misleading, and the full form (v1 Equation (5.12), now (5.7), and the text keep the result) | 5.7 |
| Mean of the weights (0.9995 to 1.0007) and largest weight (2.93); when weights reduce the noise; test MAE of B2-IW against B2 in the text (both are in the merged table, now Table 5.3) | 5.7 |
| Dropout off, render fixed, 63.8M parameters in the probe; why epoch 19; formula that reads $D$; paired log ratios of the noise ($-0.007 \pm 0.096$, $-0.078 \pm 0.085$) | 5.7 |
| Pointers to Appendix C | 5.4, 5.7 |

## Chapter 6 (v1 pages 80-98)

Numbering, v1 -> now: Table 6.1 -> text; Tables 6.2, 6.3, 6.4 merged -> Table 6.1 (the B2 and noise-reference columns
are dropped, they are in v1 Tables 4.2 and 5.5); Figures 6.1-6.4 and Equations (6.1)-(6.5) keep their numbers.

| Removed | v1 section |
|---|---|
| Repetition of the Chapter 5 numbers (0.162 at ESS 0.100) in the motivation | 6.1 |
| *Input*/*Output* lines of both blocks; the offset network's layers; why $P$ must be larger than 1; what the LayerNorm of the query does; $M$ a multiple of $G$ | 6.2.1 |
| Carriers skip the deformable attention (restore if asked; author kept the K = 4, 8 values and main claims, 2026-12-20); the step-by-step account of the joint attention in the last layer; FasterViT departures (ii)-(iv) shortened to one sentence (why the relative position bias costs memory kept in a clause) | 6.2.2 |
| Section 6.3.1 in full (tensor shapes, channel layout of the offsets, window sizes in cells and pixels); parameters per block (806,030; 590,080; 198,528; 2,460,672); 8 heads with an MLP width of 1024 | 6.3, 6.3.1 |
| The two alternative dense maps (aggregation at all 16,384 cells, mean over images); the shadow-following is now one hedged sentence; the reach argument from the interpolated GLC; windows twice the reach; carriers add at most 3% of tokens | 6.3.2, 6.3.3 |
| Fingerprint, seed, schedule, learning rates at 6493 steps, no skipped step; Table 6.1 (2 x 2 design) as a table; logged number of carriers per epoch; ESS of Model C + WESS by epoch (0.403 -> 0.514) and its gap to B2 (0.005, 0.012) | 6.4 |
| Validation loss 3.0% and MAE 0.123 lower; test loss 3.0% lower; 64 and 54 of 100 trials; 3.7 standard errors; Model C against Model A at $K = 4$ and 8; Pot2 numbers; reason for the different training times (only "different rented machines" left) | 6.5 |
| 56 of 100 trials; synthetic loss percentages of WESS under Model C; leave-one-out range ($-0.60$ to $-0.31$) | 6.6, 6.6.1 |

## Chapter 7 (v1 pages 99-119)

Numbering, v1 -> now: Figures 7.1, 7.2 keep their numbers (7.2 now carries the tensor shapes of one training sample,
author 2026-12-20); Figure 7.3 removed (author approved; per-object values in Appendix B); Figure 7.4 -> Figure 7.3.
Table 7.1 keeps its number; Table 7.2 -> text; Tables 7.3 + 7.4 merged -> Table 7.2 (columns B1, Model D, Model D +
WESS-IW and the two differences against B1; rows of the noise reference, B2-IW and the shuffled run -> text or
Tables 4.1 / 5.3); Table 7.5 -> Table 7.3. Equation (7.1) kept; Equations (7.2), (7.3) removed (author approved).

| Removed | v1 section |
|---|---|
| Repeated explanations of terms (A) and (B); "trained towards a different objective" repetitions | 7.1 |
| The long account of the decoding-path mismatch (kept: what it is, why small, kept as a limitation); "holds only for given weights / large group of similar pixels" | 7.2 |
| Section 7.3.1 in full (tensor shapes; now in Figure 7.2); 7.3.2 design choices cut to one reason each in 7.2; overlap of 40-200 pixels (2%-10%); 7.3.3 parameters/evaluation path folded into 7.2 | 7.3 |
| Probe: largest per-object values (1.93, 2.58); fresh context per draw; dropout off; separate seeds; "evidence rather than proof"; log-ratio difference ($-0.015 \pm 0.038$); camera note cut to one sentence | 7.4 |
| Fingerprint, seed, schedule, 6493 steps, LR check, skipped step; Table 7.2 as a table; temperature range 1.34-1.43, gap 0.0002, interior share 0.633; ESS 0.403 -> 0.504, tilt 2.38 -> 1.76, mean and largest weights; why B1 and not Model C as base | 7.5 |
| Validation MAE 0.080 lower and 1.5% loss; 71-75 and 53 of 100 trials; noise of training at $K$ = 4/8/16 (-0.125, +0.048, +0.076); Pot2/Harvest/Cat numbers (0.87, 0.30, 0.30 vs 0.82, 0.81, 0.38); Goblet and Reading also lost by Model C; Model D + WESS-IW on Goblet/Pot2 (0.66, 0.57); Ball loss of Model D (0.14); training cost reduced to one sentence | 7.6 |
| 84/75 and 74/65 of 100 trials; Model C gain comparison (0.096 at $K$ = 16); leave-one-out ranges (0.159-0.352, 0.140-0.359); $K$ = 8 values without Ball (0.320, 0.246); Ball values in the rules (-1.28, -1.65); Reading just above $\delta$ (-0.08); Harvest second to Ball (-0.91); per-object spread of the shuffled run (up to 0.65); 7.7.1 and 7.7.2 merged into the conclusion | 7.7 |

## Chapter 8 (v1 pages 120-128)

Numbering, v1 -> now: Table 8.1 and Figure 8.1 keep their numbers; Tables 8.2 and 8.3 -> text (author approved), so
no Table 8.2 or 8.3 remains. No equations.

| Removed | v1 section |
|---|---|
| Model A's DiLiGenT means in 8.1 (kept in 8.5); B2 ($\tau = 1$, $\lambda = 1$) "to a lesser extent" reaching the gain of B1; how to read the quarters of Figure 8.1; the markers of Model D and B2 ($\tau = 2$) overlapping | 8.1 |
| Table 8.2 as a table (all its content kept in the text); why training times are not compared | 8.2 |
| Repetitions in the three explanations (rewording only; all numbers kept) | 8.3 |
| "The gain of WESS-IW shrinks faster with K than the loss of the decoder" (implied by the numbers kept) | 8.4 |
| Table 8.3 as a table (all its content kept in the text); the light types of hdlong/MerlMix spelled out in 8.5 (kept in 8.3) | 8.5 |
| Threat "checks at fixed weights": the probe findings restated (now a pointer to Section 7.3) | 8.6 |

## Chapter 9 (v1 pages 129-136)

Rewording only; no figures, tables or equations. Shortened: the bridge paragraph before Question 3 (now one
sentence); the design story of Model C ("a pixel whose companions gather around a few creases learns little about the
rest of the object", now a clause); in the fourth problem, the explanation that the importance weights cancel the extra
influence of pixels drawn more often (now "train towards the same objective"); in future work, "which might make it a
better guide to real objects" and "because our synthetic test split did not predict small gains on real objects";
"The two blocks of Model C were only trained together" (implied by the suggestion).

## Appendices (author approved; truncated 2026-12-21)

| Removed | v1 |
|---|---|
| Appendix C, Derivations for the Sampling Objective (C.1-C.4), in full | Appendix C |
| Appendix D, Derivations for the Dead Coarse Branch (D.1-D.4), in full; its pointer at the end of the dead-branch paragraph in Section 3.3.3 | Appendix D, Section 3.3.3 |
| Table A.4 (evaluation settings) and its section; its mention in the Appendix A overview | Appendix A |

The removed drafts and generated .tex files are kept in `thesis/removed_appendices/` (and in commit f657e05).
