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
| Image formation | radiance, irradiance, the role of the normal, light and view directions | Ch 3 SDM-UniPS | — | eq | textbook / Woodham 1980 | done, 2.2.1 (Eq. 2.1; radiance and irradiance left out) |
| BRDF | reflectance as a function of light and view; Lambertian vs. non-Lambertian; measured BRDFs (MERL database) | Ch 3 [[hdlong-complexv1 and MerlMix]] | Ch 3 names MERL only | para | Matusik 2003 (MERL) | done, 2.2.1 |
| Photometric stereo settings | calibrated, uncalibrated, universal; orthographic camera, fixed viewpoint | Ch 3 SDM-UniPS (opening) | Ch 3 states the universal task in one sentence | para | Woodham 1980; Ikehata 2022/2023 | done, 2.1 |
| Normal maps | unit normal per pixel, camera frame, RGB encoding $(n + 1)/2$ | Ch 3 Datasets, Figures 3.1–3.4 | — | para | — | done, 2.2.1 |
| Shading cues | shading gradients, specular highlights, cast and attached shadows as evidence of the normal | Ch 4 Motivation, Ch 5 Motivation | Ch 4 lists them | para | — | done, 2.2.1 (short) |
| Angular error / MAE | arccos of the dot product, in degrees | Ch 3 Evaluation Protocol | Ch 3 gives the formula | eq | — | covered in Ch 3 |

## 2. Architecture building blocks
| Topic | What to explain | Needed by | Explained inline | Depth | Candidate source | Status |
|---|---|---|---|---|---|---|
| Convolution basics | kernel, stride, padding, receptive field; output-size formula | Ch 3 Encoder | Ch 3 gives the output-size formula | eq | — | not in Ch 2 (page limit); Ch 3 gives the output size |
| Depthwise and pointwise convolution | one kernel per channel vs. $1 \times 1$ channel mixing; parameter counts | Ch 3 Backbone, Ch 4 Motivation | Ch 4 gives the depthwise sum (Eq. 4.1) | eq | Chollet 2017 (Xception) | done, 2.2.2 (Eq. 2.2) |
| ConvNeXt(-T) | stem, four stages (3, 3, 9, 3 blocks), downsampling layers, the block: $7 \times 7$ depthwise conv, LayerNorm, $1 \times 1$ expand (×4), GELU, $1 \times 1$ project, layer scale, residual | Ch 3 Backbone, Ch 4 | Ch 3 gives stage shapes (Table 3.4) | fig | Liu 2022 | done, 2.2.2 (figure: 4.2) |
| Activations | ReLU (and the dead-ReLU failure), GELU | Ch 3 Fusion, Baseline Correction | Ch 3 explains the dead ReLU | para | — | GELU named in 2.2.2; dead ReLU in Ch 3 and Appendix D |
| UPerNet | lateral convs, top-down FPN path, PPM on the deepest map, final fusion | Ch 3 Fusion | Ch 3 walks through the data flow (Figure 3.9) | para | Xiao 2018; Lin 2017; Zhao 2017 | done, 2.2.2 |
| Attention and the Transformer block | scaled dot-product attention, multi-head attention, pre-norm block with MLP and residuals; permutation invariance | Ch 3 Light-axis communication | Ch 3 gives single-head attention | eq | Vaswani 2017 | done, 2.2.3 (Eq. 2.3, Figure 2.2) |
| PMA / Set Transformer | pooling a set with a learned seed query | Ch 3 Light-axis aggregation | Ch 3 gives the PMA formula | para | Lee 2019 | done, 2.2.3 |
| Haar discrete wavelet transform | the four $2 \times 2$ filters, LL/LH/HL/HH sub-bands, orthonormality and exact inverse, multi-level cascade | Ch 4 Wavelet Convolution, Ch 5 energy map | Ch 4 [[Wavelet Convolution]] gives the four filters (Eq. 4.1), orthonormality and the cascade | eq + fig | Mallat 1989 | done, 2.2.4 (general idea; filters in Ch 4) |
| Deformable attention | sampling offsets predicted per query, attention over sampled points | Ch 6 [[Deformable Pixel Attention]] | Ch 6 gives the hybrid it uses (per-query reference point, offset network, grouped keys, relative bias; Equations (6.1), (6.2)) | eq | Zhu 2021 (Deformable DETR); Xia 2022 (DAT) | done, 2.3.4 (idea; equations in Ch 6) |
| Carrier tokens | a small set of tokens that summarize and relay global context | Ch 6 [[Carrier Tokens]] | Ch 6 gives its variant of FasterViT's hierarchical attention (Equations (6.3), (6.4)) and the four deviations | para | Hatamizadeh 2024 (FasterViT, ICLR 2024) | done, 2.3.4 (idea; equations in Ch 6) |
| Cross-attention and the Perceiver IO decoder | queries attending to a different set of keys and values; a decoder whose output queries read only a small latent set and never each other | Ch 6 [[Motivation: Dense Context for the Drawn Pixels]] (the rejected first design); Ch 6 [[Tensor Shapes in the Decoder of Model C]] (last layer, pixel queries only); Ch 7 [[Decoupled Context and Query Sets]] (queries read the context set and themselves) | Ch 6 describes the rejected design in one sentence and the pixel-query-only last layer | para | Jaegle 2022 (Perceiver IO) | done, 2.2.3 and 2.3.4 |
| Window (local) attention | self-attention restricted to non-overlapping windows; cost per window instead of per image | Ch 6 [[Carrier Tokens]] (deviation (i) from FasterViT) | Ch 6 names it as the role that the deformable pixel attention plays in Model C | para | Liu 2021 (Swin); Hatamizadeh 2024 | done, 2.3.4 |
| Relative position bias | a learned bias added to the attention logits as a function of the displacement between query and key, read from a table or computed by a small MLP (log-spaced continuous bias of SwinV2) | Ch 6 [[Deformable Pixel Attention]] (Equation (6.2)); Ch 6 [[Carrier Tokens]] (deviation (iv)) | Ch 6 explains the table read at the offset, its learned $9 \times 9$ entries per head, and why the joint attention omits it | eq | Liu 2021 (Swin); Liu 2022 (SwinV2); Xia 2022 | not in Ch 2 (page limit); covered in Ch 6 |
| Absolute positional embedding | adding a function of each token's position to its features so that attention can depend on where tokens are; fixed (sinusoidal) or learned (an MLP of the coordinates) | Ch 6 [[Carrier Tokens]] (Position) | Ch 6 explains the two-layer MLP of $(x, y)$ and that it lets the attention between two drawn pixels depend on their positions | para | Vaswani 2017; Hatamizadeh 2024 | done, 2.2.3 (one sentence) |
| Morphological erosion | shrinking a binary mask by a structuring element (max-pooling of the complement) | Ch 5 [[Tensor Shapes of the Sampler]] | Ch 5 says what it does to the mask | para | — | not in Ch 2 (page limit); covered in Ch 5 |
| Bilinear interpolation | sampling a feature map at a continuous position | Ch 3 Sampling and interpolation; Ch 5 energy upsampling | Ch 3 says what it does | para | — | not in Ch 2 (page limit); covered in Ch 3 |

## 3. Training and optimization
| Topic | What to explain | Needed by | Explained inline | Depth | Candidate source | Status |
|---|---|---|---|---|---|---|
| MSE loss on unit normals | relation $2 - 2\cos\theta$ to the angular error | Ch 3 Training Pipeline | Ch 3 gives it | — | — | covered in Ch 3 |
| Adam and AdamW | first and second moment estimates, bias correction, per-parameter step size, decoupled weight decay | Ch 3 Training Pipeline, Baseline Correction (Table 3.6) | Ch 3 explains the squared-gradient average it needs | eq | Kingma 2015; Loshchilov 2019 | done, Appendix D (Eq. D.2, D.3) |
| Normalization layers | BatchNorm, LayerNorm, GroupNorm: which axes each averages over; why batch statistics fail with tiny batches | Ch 3 Baseline Correction; LayerNorm in ConvNeXt and Transformers | Ch 3 explains GroupNorm vs. BatchNorm for its choice | eq | Ioffe 2015; Ba 2016; Wu 2018 | done: LayerNorm and GroupNorm in 2.2.2, GroupNorm in Appendix D, BatchNorm in Ch 3 |
| Gradient clipping | clipping by global norm | Ch 3 Training Pipeline | Ch 3 states it | para | Pascanu 2013 | not in Ch 2 (page limit); covered in Ch 3 |
| Gradient accumulation | micro-batches summed into one effective batch | Ch 3 Training Pipeline | Ch 3 explains it | — | — | covered in Ch 3 |
| Mixed precision (bfloat16) | reduced-precision forward/backward, why bf16 needs no loss scaling | Ch 3 Training Pipeline | Ch 3 names it | para | Micikevicius 2018 | not in Ch 2 (page limit); named in Ch 3 |
| Learning-rate schedules | warmup, step, cosine, WSD | Ch 3 Training Pipeline | Ch 3 explains WSD and why | — | Hu 2024 | covered in Ch 3 |
| Weight initialization | Xavier uniform | Ch 3 Deviations | Ch 3 names it | para | Glorot 2010 | not in Ch 2 (page limit); named in Ch 3 |

## 4. Sampling and statistics
| Topic | What to explain | Needed by | Explained inline | Depth | Candidate source | Status |
|---|---|---|---|---|---|---|
| Dirichlet distribution | random convex weights | Ch 3 From Objects to Training Samples | Ch 3 uses it | para | — | not in Ch 2 (page limit); used in Ch 3 |
| Hard-example and non-uniform sample selection | drawing training samples more often where the model errs: online hard example mining, PointRend's uncertain-point selection with a uniform share | Ch 5 [[Motivation: From Uniform to Wavelet-Energy Pixel Sampling]] | Ch 5 names both in one sentence | para | Shrivastava 2016; Kirillov 2020; Katharopoulos 2018 | done, 2.3.3 |
| Softmax with temperature | $\tau$ controls concentration | Ch 5 [[Wavelet-Energy Saliency Sampling]] | Ch 5 says what $\tau$ does (Equation (5.3)) | eq | — | not in Ch 2 (page limit); covered in Ch 5 |
| Sampling with and without replacement | multinomial draws; inclusion probabilities not proportional to $p$ when $p$ is peaked | Ch 5 [[Wavelet-Energy Saliency Sampling]] | Ch 5 explains the spill onto low-$p$ pixels in one paragraph | para | — | not in Ch 2 (page limit); covered in Ch 5 |
| Importance sampling and importance weights | unbiased estimate of a uniform mean under a non-uniform draw; weights $1/(n p_i)$; variance | Ch 5 analysis, Ch 7, Ch 9 [[Suggestion for Future Works]] (drawing by the size of the gradient) | Ch 5 derives what it needs (Appendix C) | eq | Owen 2013; Katharopoulos 2018 | done, 2.2.5 (Eq. 2.4) |
| Effective sample size | $1 / \sum p_i^2$ | Ch 5 [[Wavelet-Energy Saliency Sampling]] | Ch 5 defines it (Equation (5.4)) and its reading as a fraction | eq | Kish 1965 | covered in Ch 5 (cites Martino 2017, not Kish) |
| Rank correlation | Spearman's $\rho$; partial rank correlation | Ch 5 [[Where the Energy Is Taken]] | Ch 5 gives the partial correlation (Equation (5.7)) | para | — | not in Ch 2 (page limit); covered in Ch 5 |
| Paired comparison and standard error | paired differences over shared trials | Ch 3 Evaluation Protocol | Ch 3 explains it | — | — | covered in Ch 3 |
| Training datasets of universal photometric stereo | PS-Wild (earlier network) and PS-Mix (SDM-UniPS): scenes, materials, lighting | Ch 3 [[SDM-UniPS]], Ch 8 [[Distance to the Published Results]] | Ch 8 compares PS-Mix with our data (Table 8.3) | para | Ikehata 2022/2023 | done, 2.3.1 (sizes in Table 2.1); Ch 8 compares them |
