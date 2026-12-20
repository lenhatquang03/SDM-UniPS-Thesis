# Digest: Chapter 2, Background and Literature Review

Read this before writing Chapter 1 or the abstract. It records what Chapter 2 established. The text
itself is `thesis/drafts/2_background_literature_review.md` (status: complete; approved by
the author, 2026-12-08).
**Length: exactly 10 pages, the maximum** (`guidelines/Chapter/2_Literature_review.tex`). The last page
has a few free lines; any longer addition needs a cut elsewhere.


**Concise version (2026-12-21):** now 8 pages; the sections below describe v1 (removals in removed_details.md). Appendix D, which this digest names, was removed on 2026-12-21; MWCNN [Liu 2018] and Swin [Liu 2021] are no longer cited.
## 1. Once-only rule
Chapter 2 is the only place for the general concepts, the review of earlier work and the research gap.
Later chapters keep the details they need. Chapter 1 may name the gap in a few sentences, but does not
repeat the review.

## 2. Headings (do not reuse)
2.1 Scope of Research · 2.2 Background: Image Formation and Surface Normals, Convolutional Building Blocks,
Attention and Transformers, Wavelet Transform, Importance Sampling · 2.3 Related Works: From Calibrated to
Universal Photometric Stereo, Frequency and Wavelet Methods, Non-uniform Sampling of Training Pixels,
Attention with Limited Cost · 2.4 Summary and Research Gap (run-in heads: The convolutions of the backbone,
The draw of the training pixels, The context of the drawn pixels).

## 3. Figures, tables and equations
| No. | Content |
|---|---|
| Fig 2.1 | fig_photometric_stereo.pdf: directions at a surface point; Cat under four lights and its normal map |
| Fig 2.2 | fig_transformer_block.pdf: Transformer block; self- against cross-attention |
| Tab 2.1 | five universal networks: encoder, decoder, training sets, MAE on DiLiGenT with all 96 images |
| Eq 2.1–2.4 | image formation; depthwise convolution; attention; importance sampling |
Figures from `figures_src/ch2_background.py` (job `background`).

## 4. Scope
Universal setting (unknown light, no light model); one object with its mask; only the normal map is
predicted; orthographic camera. Out of scope: depth, material and light estimation, several views,
calibrated near light.

## 5. Numbers and their sources
- DiLiGenT, all 96 images: UniPS 14.7° (Ikehata 2023); SDM-UniPS 5.80, Uni MS-PS 5.38, LINO-UniPS 4.75,
  GeoUniPS 4.65° (all Tam 2026). LINO-UniPS itself reports 4.65° for itself and 5.01° for Uni MS-PS.
- Trained on PS-Mix: LINO-UniPS 5.60, Uni MS-PS 5.75, SDM-UniPS 5.80° (Chen 2026). Our reading: much of the
  progress since SDM-UniPS seems to come from the data.

## 6. Research gap (Chapter 1 must not claim more)
- **RQ1:** LINO-UniPS uses wavelets around its Vision Transformer; WTConv was tested on recognition only. To our
  knowledge, nobody has put wavelet convolutions inside the backbone of a universal network and measured
  this change alone.
- **RQ2:** photometric stereo has emphasized difficult regions through the loss, to our knowledge not through the
  draw. PointRend and Bae et al. draw non-uniformly but predict each point on its own, whereas the drawn
  pixels of SDM-UniPS attend to each other.
- **RQ3:** we found no work that uses deformable attention or carrier tokens in such a decoder.
- **RQ4** is not a gap in the literature; it arose from our own results.
- We do not compete with the newest networks in accuracy. The building blocks are not ours; the contribution is
  their adaptation to SDM-UniPS and a controlled test of each change, whether or not it helps.
- The "to our knowledge" claims were checked by web searches on 2026-12-08; repeat them before submission.

## 7. Decisions
- The gap is narrow, and LINO-UniPS is named openly (author).
- Only works whose full text we can read are cited (author). Left out for this reason: Belhumeur 1999, Kish
  1965 (replaced by Martino 2017) and FUPS-Net (Ju 2025).
- The mathematics of the dead branch (ReLU, AdamW, GroupNorm) is in Appendix D, not here.
- Name a step instead of writing "the first step" (author, on GCNet).
