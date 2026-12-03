# Background inventory (for Chapter 2, Section 2.1)

The list of background concepts that the thesis uses and that `drafts/2_background_literature_review.md`
(section "Background") must explain. It is a working file, not a draft: it is never converted or
linted. Chapter 2 is written from it at the end.

## How to add to it (any chapter, any session)
- When a chapter uses a concept that a reader may not know and that the chapter does not define
  itself, add a row to the matching group, or add your chapter to "Needed by" if the row exists.
- Never delete or reword another chapter's row; add to it. Mark a row done only when Chapter 2
  explains it.
- "Needed by": the chapter and section (or `[[Heading]]`) where the concept is first relied on.
- "Explained inline": where a later chapter already explains the part it needs. Chapter 2 then
  gives the general concept and that chapter keeps its inline explanation (once-only rule: the
  general definition lives in Chapter 2; the argument that uses it stays where it is).
- "Depth": `para` (one paragraph), `eq` (needs an equation), `fig` (needs a figure).
- "Candidate source": a suggestion to check, not yet in `reference.bib` unless already cited.
- Chapter 2 is at most 10 pages, background included (source: `guidelines/Chapter/2_Literature_review.tex`,
  "Chương này có độ dài không quá 10 trang"). This list is the full inventory; when Chapter 2 is
  written, only what fits is explained there, and the rest is explained where it is used.

## 1. Photometric stereo
| Topic | What to explain | Needed by | Explained inline | Depth | Candidate source | Status |
|---|---|---|---|---|---|---|
| Image formation | radiance, irradiance, the role of the normal, light and view directions | Ch 3 SDM-UniPS | — | eq | textbook / Woodham 1980 | open |
| BRDF | reflectance as a function of light and view; Lambertian vs. non-Lambertian; measured BRDFs (MERL database) | Ch 3 [[hdlong-complexv1 and MerlMix]] | Ch 3 names MERL only | para | Matusik 2003 (MERL) | open |
| Photometric stereo settings | calibrated, uncalibrated, universal; orthographic camera, fixed viewpoint | Ch 3 SDM-UniPS (opening) | Ch 3 states the universal task in one sentence | para | Woodham 1980; Ikehata 2022/2023 | open |
| Normal maps | unit normal per pixel, camera frame, RGB encoding $(n + 1)/2$ | Ch 3 Datasets, Figures 3.1–3.4 | — | para | — | open |
| Shading cues | shading gradients, specular highlights, cast and attached shadows as evidence of the normal | Ch 4 Motivation, Ch 5 Motivation | Ch 4 lists them | para | — | open |
| Angular error / MAE | arccos of the dot product, in degrees | Ch 3 Evaluation Protocol | Ch 3 gives the formula | eq | — | open |

## 2. Architecture building blocks
| Topic | What to explain | Needed by | Explained inline | Depth | Candidate source | Status |
|---|---|---|---|---|---|---|
| Convolution basics | kernel, stride, padding, receptive field; output-size formula | Ch 3 Encoder | Ch 3 gives the output-size formula | eq | — | open |
| Depthwise and pointwise convolution | one kernel per channel vs. $1 \times 1$ channel mixing; parameter counts | Ch 3 Backbone, Ch 4 Motivation | Ch 4 gives the depthwise sum (Eq. 4.1) | eq | Chollet 2017 (Xception) | open |
| ConvNeXt(-T) | stem, four stages (3, 3, 9, 3 blocks), downsampling layers, the block: $7 \times 7$ depthwise conv, LayerNorm, $1 \times 1$ expand (×4), GELU, $1 \times 1$ project, layer scale, residual | Ch 3 Backbone, Ch 4 | Ch 3 gives stage shapes (Table 3.4) | fig | Liu 2022 | open |
| Activations | ReLU (and the dead-ReLU failure), GELU | Ch 3 Fusion, Baseline Correction | Ch 3 explains the dead ReLU | para | — | open |
| UPerNet | lateral convs, top-down FPN path, PPM on the deepest map, final fusion | Ch 3 Fusion | Ch 3 walks through the data flow (Figure 3.9) | para | Xiao 2018; Lin 2017; Zhao 2017 | open |
| Attention and the Transformer block | scaled dot-product attention, multi-head attention, pre-norm block with MLP and residuals; permutation invariance | Ch 3 Light-axis communication | Ch 3 gives single-head attention | eq | Vaswani 2017 | open |
| PMA / Set Transformer | pooling a set with a learned seed query | Ch 3 Light-axis aggregation | Ch 3 gives the PMA formula | para | Lee 2019 | open |
| Haar discrete wavelet transform | the four $2 \times 2$ filters, LL/LH/HL/HH sub-bands, orthonormality and exact inverse, multi-level cascade | Ch 4 Wavelet Convolution, Ch 5 energy map | Ch 4 [[Wavelet Convolution]] gives the four filters (Eq. 4.1), orthonormality and the cascade | eq + fig | Mallat 1989 | open |
| Deformable attention | sampling offsets predicted per query, attention over sampled points | Ch 6 | — | eq | Zhu 2021 (Deformable DETR); Xia 2022 (DAT) | open |
| Carrier tokens | a small set of tokens that summarize and relay global context | Ch 6 | — | para | Hatamizadeh 2023 (FasterViT) | open |
| Morphological erosion | shrinking a binary mask by a structuring element (max-pooling of the complement) | Ch 5 [[Tensor Shapes of the Sampler]] | Ch 5 says what it does to the mask | para | — | open |
| Bilinear interpolation | sampling a feature map at a continuous position | Ch 3 Sampling and interpolation; Ch 5 energy upsampling | Ch 3 says what it does | para | — | open |

## 3. Training and optimization
| Topic | What to explain | Needed by | Explained inline | Depth | Candidate source | Status |
|---|---|---|---|---|---|---|
| MSE loss on unit normals | relation $2 - 2\cos\theta$ to the angular error | Ch 3 Training Pipeline | Ch 3 gives it | — | — | covered in Ch 3 |
| Adam and AdamW | first and second moment estimates, bias correction, per-parameter step size, decoupled weight decay | Ch 3 Training Pipeline, Baseline Correction (Table 3.6) | Ch 3 explains the squared-gradient average it needs | eq | Kingma 2015; Loshchilov 2019 | open |
| Normalization layers | BatchNorm, LayerNorm, GroupNorm: which axes each averages over; why batch statistics fail with tiny batches | Ch 3 Baseline Correction; LayerNorm in ConvNeXt and Transformers | Ch 3 explains GroupNorm vs. BatchNorm for its choice | eq | Ioffe 2015; Ba 2016; Wu 2018 | open |
| Gradient clipping | clipping by global norm | Ch 3 Training Pipeline | Ch 3 states it | para | Pascanu 2013 | open |
| Gradient accumulation | micro-batches summed into one effective batch | Ch 3 Training Pipeline | Ch 3 explains it | — | — | covered in Ch 3 |
| Mixed precision (bfloat16) | reduced-precision forward/backward, why bf16 needs no loss scaling | Ch 3 Training Pipeline | Ch 3 names it | para | Micikevicius 2018 | open |
| Learning-rate schedules | warmup, step, cosine, WSD | Ch 3 Training Pipeline | Ch 3 explains WSD and why | — | Hu 2024 | covered in Ch 3 |
| Weight initialization | Xavier uniform | Ch 3 Deviations | Ch 3 names it | para | Glorot 2010 | open |

## 4. Sampling and statistics
| Topic | What to explain | Needed by | Explained inline | Depth | Candidate source | Status |
|---|---|---|---|---|---|---|
| Dirichlet distribution | random convex weights | Ch 3 From Objects to Training Samples | Ch 3 uses it | para | — | open |
| Hard-example and non-uniform sample selection | drawing training samples more often where the model errs: online hard example mining, PointRend's uncertain-point selection with a uniform share | Ch 5 [[Motivation: From Uniform to Wavelet-Energy Pixel Sampling]] | Ch 5 names both in one sentence | para | Shrivastava 2016; Kirillov 2020; Katharopoulos 2018 | open |
| Softmax with temperature | $\tau$ controls concentration | Ch 5 [[Wavelet-Energy Saliency Sampling]] | Ch 5 says what $\tau$ does (Equation (5.3)) | eq | — | open |
| Sampling with and without replacement | multinomial draws; inclusion probabilities not proportional to $p$ when $p$ is peaked | Ch 5 [[Wavelet-Energy Saliency Sampling]] | Ch 5 explains the spill onto low-$p$ pixels in one paragraph | para | — | open |
| Importance sampling and importance weights | unbiased estimate of a uniform mean under a non-uniform draw; weights $1/(n p_i)$; variance | Ch 5 analysis, Ch 7 | Ch 5 derives what it needs (Appendix C) | eq | Owen 2013; Katharopoulos 2018 | open |
| Effective sample size | $1 / \sum p_i^2$ | Ch 5 [[Wavelet-Energy Saliency Sampling]] | Ch 5 defines it (Equation (5.4)) and its reading as a fraction | eq | Kish 1965 | open |
| Rank correlation | Spearman's $\rho$; partial rank correlation | Ch 5 [[Where the Energy Is Taken]] | Ch 5 gives the partial correlation (Equation (5.7)) | para | — | open |
| Paired comparison and standard error | paired differences over shared trials | Ch 3 Evaluation Protocol | Ch 3 explains it | — | — | covered in Ch 3 |
