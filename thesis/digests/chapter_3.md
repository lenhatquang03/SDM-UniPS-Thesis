# Digest: Chapter 3, Baseline and Experimental Framework

Read this before writing any chapter that builds on Chapter 3 (all of Chapters 4–9). It records
what Chapter 3 established, so later chapters refer to it instead of repeating it. The text itself
is `thesis/drafts/3_baseline_framework.md` (status: complete, reviewed by the author, 2026-11-28).

**Concise version (2026-12-15):** now 15 pages. Section 5 below lists the v1 numbers; in the concise version the
tables are 3.1 datasets, 3.2 objects per dataset and split (new 2026-12-16, recomputed from the run's
scene_manifest.json), 3.3 stage feature maps with the light-axis block counts (v1 3.4 + 3.5), 3.4 AdamW averages
(v1 3.6), 3.5 evaluation sets (v1 3.7); figures keep their numbers; Equation (3.1) is the loss (v1 3.4), (3.2) the MAE
(v1 3.5). Attention is Equation (2.2) (v1 2.3). The directory trees, v1 Tables 3.2/3.3 and v1 Equations (3.1)-(3.3) are
gone (`removed_details.md`). Appendix D was removed on 2026-12-21, and with it the pointer at the end of the dead-branch paragraph.

## 1. Once-only rule
Chapter 3 is the only place where the following are described. Later chapters point to them with
`[[Heading]]` or `Figure 3.N` / `Table 3.N`, and never re-explain them:
datasets and split, the SDM-UniPS architecture and its tensor shapes, the training pipeline and
schedule, the three deviations from the released code, the dead coarse branch and its GroupNorm fix,
hardware, and the evaluation protocol (metric, fixed renders/pixels, DiLiGenT trials, noise threshold).

## 2. Terms defined in Chapter 3 (use them exactly; do not vary them)
| Term | Meaning | Defined in |
|---|---|---|
| object | the training unit: one object@material folder (hdlong-complexv1, MerlMix) or one PolarPS placement; never "scene" | Datasets |
| Model A | the baseline: SDM-UniPS + the three deviations + GroupNorm in the fusion head | Implementation Details (opening), Baseline Correction |
| sampling strategy / sampling scheme | the rule that chooses which pixels are decoded during training; never the K images | Training Pipeline |
| canonical tensor | any 256 × 256 backbone input: the 4K sub-tensors (spatial-splitting path) + K downsized images (downsampling path) | Encoder, Backbone |
| spatial-splitting path / downsampling path | the two ways a 512 × 512 image becomes 256 × 256 tensors | Encoder |
| stage-s feature map $B^{(s)}$ | backbone outputs: $B^{(1)}$ (96, 64, 64) fine but shallow ... $B^{(4)}$ (768, 8, 8) coarse but deep | Backbone, Table 3.4 |
| light-axis communication | Transformer blocks over the K images of each cell (2, 3, 5 blocks for $B^{(2)}$–$B^{(4)}$) | Encoder |
| coarse branch | stage 4 + its light-axis blocks + PPM; reaches the output only through the bottleneck ReLU | Fusion, Baseline Correction |
| GLC | global lighting context, (K, 256, 128, 128) | Merging |
| light-axis aggregation / spatial-axis communication | decoder steps: K tokens → one vector (light-axis Transformers of 2 and 3 blocks, then PMA); 2048 pixels attend to each other (2 blocks) | Non-local Interaction |
| $C$ | channel dimension in the attention and PMA formulas (not $d$) | Light-axis communication |
| $\delta = 0.08$° | DiLiGenT noise threshold (not $\tau$, which is the B2 temperature) | Evaluation Protocol |
| B1, B2, $\tau$, $\lambda$ | B1 = wavelet convolutions (Ch. 4); B2 = wavelet-energy pixel sampling (Ch. 5), $\tau$ temperature (smaller = more concentrated), $\lambda$ uniform share | Baseline Correction, "What we observed" |

## 3. Modification markers (red circled numbers in Figures 3.5, 3.6, 3.9, 3.10)
1 depthwise convolutions of the backbone → Chapter 4 · 2 training pixel sampler → Chapter 5 ·
3 pixel-sampling Transformer (light-axis aggregation + spatial-axis communication) → Chapters 6 and 7 ·
4 fusion head → corrected in Baseline Correction (Chapter 3).
Chapter 3 already says (Spatial-axis communication) that the spatial attention makes each pixel's
loss depend on the other pixels drawn with it, "a property that becomes central in Chapter 5".
Chapter 3's conclusion ends by leading into Chapter 4 (the depthwise convolutions).

## 4. Headings (targets for `[[...]]`)
Datasets · hdlong-complexv1 and MerlMix · PolarPS · DiLiGenT · From Objects to Training Samples ·
Object Pool and Splits · SDM-UniPS · Pre-processing · Scale-invariant Spatial-light Feature Encoder ·
Non-local Interaction with Pixel-sampling Transformer · Normal Prediction Head · Implementation
Details · Training Pipeline · Deviations from the Released Code · Baseline Correction: the Dead
Coarse Branch · Hardware and Shared Settings · Evaluation Protocol. The calculations behind the dead
coarse branch (ReLU, AdamW, GroupNorm) are in Appendix D (`drafts/appendix_d_dead_branch.md`).
Do not reuse these as headings in another chapter (labels are made from the text).

## 5. Figures and tables
| No. | File / caption start | Content |
|---|---|---|
| Fig 3.1–3.4 | fig_data_hdlong / merlmix / polarps / diligent | dataset examples |
| Fig 3.5 | fig_sdmunips_overview.pdf | whole model, shapes, markers 1–4 |
| Fig 3.6 | fig_sdmunips_encoder.pdf | encoder |
| Fig 3.7 | fig_sdmunips_split.pdf | P = 2 splitting on a toy image |
| Fig 3.8 | fig_sdmunips_lightaxis.pdf | light-axis communication reshape |
| Fig 3.9 | fig_sdmunips_fusion.pdf | UPerNet fusion, bottleneck = only path of coarse branch |
| Fig 3.10 | fig_sdmunips_decoder.pdf | pixel-sampling Transformer + head |
| Fig 3.11 | fig_sdmunips_aggregation.pdf | light-axis aggregation + PMA for one pixel |
| Tab 3.1–3.3 | datasets overview; hdlong/MerlMix camera files; DiLiGenT object files | |
| Tab 3.4 | four stage feature maps | |
| Tab 3.5 | light-axis reshapes | |
| Tab 3.6 | AdamW squared-gradient averages of the coarse branch (first round) | |
| Tab 3.7 | the three evaluation sets | |
A new figure in a later chapter that zooms into a Chapter 3 component should look like Figures 3.8
and 3.11 (blue background) and reuse the same names and shapes.

## 6. Numbers stated in Chapter 3 (reuse, do not recompute)
- Pool 4312 objects = 1198 hdlong-complexv1 + 886 MerlMix + 2228 PolarPS; split 8:1:1 per source:
  train 3450 (1668 + 1782), validation 431, test 431 (208 + 223 each); seed 42; fingerprint dca709407e0adb11.
  No object is in two sets, but every shape in 430 of the 431 test objects also occurs in training, by file name (added 2026-12-07; discussed in Section 8.3).
- K = 10 images per training object; R = 512, G = 256, P = 2; m = 2048 decoded pixels.
- Training: AdamW 1e-4, wd 0.05, effective batch 8 (2 × 4), clip 1.0, bf16, 432 steps/epoch;
  WSD: 5 warmup epochs, decay from step 56,592 over 8640 steps to 65,232 = 151 epochs, cosine to 1%.
- Model A: 62.8M parameters (62,759,855, training log; 63.8M is B1), ~35M in the coarse branch; GroupNorm adds 6144; about 27.6 h on a rented RTX 5090 (GPU rented anew per architecture, not the same machine; training times are approximate everywhere, author 2026-12-07)
  (~11 min/epoch); 0 skipped steps; all 13 parts non-zero gradient at all 6493 logged steps.
- Evaluation: validation 1 fixed render, test 5 fixed renders, 2048 fixed uniform pixels each;
  DiLiGenT 10 objects × 10 trials at K ∈ {4, 8, 16}, seed 2024, normal-derived mask, no light-intensity
  division; paired difference + SE over 100 pairs; noise: B1 twin 0.076° (K = 16), 0.004° test MAE (0.0045 unrounded; written 0.004° everywhere since 2026-12-07) → δ = 0.08°.
- Retraining: Model A, B1 and the B2 variants were retrained after the fix; later variants trained once.

## 7. Decisions made in the Chapter 3 reviews (apply them in every chapter)
- Do not announce pre-registration in general; just report a pre-registered rule and its verdict where it applies.
- Each component walkthrough gives *Input:* / *Output:* shapes; visualizations only for complicated components.
- The released code is cited as `[Ikehata 2023, code]` (GitHub); the paper as `[Ikehata 2023]`.
- Appendix references print as "Appendix X" (`[[Hyperparameters]]`). There is no Appendix D (removed
  2026-12-08): the probes are described in Chapters 5 and 7, checkpoints and backup in Section 3.3.
