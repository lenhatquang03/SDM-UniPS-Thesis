# B1: Wavelet Convolution Backbone

This chapter describes and tests B1, the first of our modifications to SDM-UniPS, marked 1 in Figure 3.5, and answers Question 1 of [[Research Objectives and Conceptual Framework]]: does replacing the depthwise convolutions in the backbone with wavelet convolutions make the predicted normals more accurate? B1 replaces the $7 \times 7$ depthwise convolution in each of the 18 ConvNeXt blocks of the backbone with a wavelet convolution (WTConv) [Finder 2024] and leaves every other part of Model A unchanged. We first explain why, then describe the layer and how it fits into the backbone, and finally compare B1 with Model A.

## Motivation: From Depthwise to Wavelet Convolution

In photometric stereo, the normal of a surface point is read from how its brightness changes, both across the $K$ images and between neighbouring pixels of one image, for example over a curved surface, at the edge of a specular highlight or at the boundary of a cast shadow. The second kind of change is local and therefore sits in the high-frequency components of the image. A backbone that smooths these components away also loses part of the information that the normals depend on.

In a ConvNeXt block, the only layer that looks at neighbouring cells is the $7 \times 7$ depthwise convolution (see [[Scale-invariant Spatial-light Feature Encoder]]). Each channel has a single kernel, which has to gather context from the whole window and keep the fine changes at the same time. A kernel that averages over its window to gather context therefore smooths the fine changes as well. Making the kernel larger does not help either: it widens the window that is averaged, its cost grows with the square of its size, and ConvNeXt stopped at $7 \times 7$ because larger kernels no longer improved its accuracy [Liu 2022].

We therefore replaced the depthwise convolution with WTConv, which splits the feature map into frequency bands and filters each band with its own small kernel. We chose it for two reasons. First, gathering context in the low band no longer smooths the detail bands. Second, it keeps the shape of its input, so every other part of Model A stays as it is and any difference between the two models comes from this one operator. If separating context from detail matters for photometric stereo, B1 should predict more accurate normals than Model A. Note that a better accuracy would support this explanation but would not prove it, since we did not measure what the trained kernels of either model actually filter.

## Wavelet Convolution

We implemented WTConv ourselves, following the design of Finder et al. [Finder 2024] with the Haar wavelet, the simplest wavelet basis. Figure 4.1 shows its four steps for a layer with two levels.

[FIGURE: Figure/fig_wtconv.pdf — One WTConv layer drawn with two levels: Haar transform into the LL, LH, HL and HH sub-bands, one $5 \times 5$ depthwise kernel and gain per sub-band, the cascade on the unfiltered LL band, the inverse transforms, and the full-resolution base convolution.]

**Haar transform.** The Haar transform cuts every channel into non-overlapping $2 \times 2$ blocks and replaces each block with four numbers, one for each of the filters

$$\begin{aligned} f_{LL} &= \frac{1}{2}\begin{pmatrix} 1 & 1 \\ 1 & 1 \end{pmatrix}, & f_{LH} &= \frac{1}{2}\begin{pmatrix} 1 & -1 \\ 1 & -1 \end{pmatrix}, \\ f_{HL} &= \frac{1}{2}\begin{pmatrix} 1 & 1 \\ -1 & -1 \end{pmatrix}, & f_{HH} &= \frac{1}{2}\begin{pmatrix} 1 & -1 \\ -1 & 1 \end{pmatrix}. \end{aligned}$$

In Equation (4.1), the LL output is a scaled average of the block, i.e. its low-frequency content. The LH, HL and HH outputs are differences between the two columns of the block, between its two rows and between its two diagonals. They hold the high-frequency content, which is where the fine shading changes end up. An input of shape $(C, H, W)$ becomes four sub-bands at half the resolution, of shape $(C, 4, H/2, W/2)$. The four filters are fixed and never learned, and since they are orthonormal, the inverse transform gives back the input exactly.

**Filtering the sub-bands.** Each of the $4C$ sub-band channels is filtered by its own $5 \times 5$ depthwise kernel. This is the step where the low and the high frequencies are separated: the LL kernel can average over its window to gather context, while the kernels of the three detail bands are free to keep or sharpen the differences. Each filtered channel is then multiplied by a learned gain that starts at 0.1, so the wavelet part only grows if training finds it useful.

**Cascade.** The split is repeated on the unfiltered LL band, $\ell$ times in total, and each level works at half the resolution of the level above. We call the receptive field of a kernel the width of the window of input cells that one of its outputs depends on. Since one cell of level $i$ stands for $2^i \times 2^i$ cells of the input, a $5 \times 5$ kernel at level $i$ has a receptive field of $5 \cdot 2^i$ cells. For $\ell = 3$, a plain depthwise convolution with the same receptive field would need a $40 \times 40$ kernel with 1600 weights per channel, whereas the WTConv layer uses 325.

**Synthesis.** The levels are folded back with the inverse transform, from the coarsest one to the full resolution. The result is added to the base convolution, a $5 \times 5$ depthwise convolution of the input itself with a gain that starts at 1.0. Writing $\mathrm{WT}$ and $\mathrm{IWT}$ for the Haar transform and its inverse, $L^{(i)}$ and $D^{(i)}$ for the LL band and the three detail bands of level $i$, $\mathrm{DW}_i$ for the $5 \times 5$ depthwise convolution of level $i$ and $s_i$ for its gains, the whole layer computes

$$\begin{aligned} \left[L^{(i)}, D^{(i)}\right] &= \mathrm{WT}\left(L^{(i-1)}\right), \quad L^{(0)} = x, \\ \left[\hat{L}^{(i)}, \hat{D}^{(i)}\right] &= s_i \odot \mathrm{DW}_i\left(\left[L^{(i)}, D^{(i)}\right]\right), \\ Y^{(i)} &= \mathrm{IWT}\left(\left[\hat{L}^{(i)} + Y^{(i+1)}, \hat{D}^{(i)}\right]\right), \quad Y^{(\ell + 1)} = 0, \\ y &= s_0 \odot \mathrm{DW}_0(x) + Y^{(1)}, \end{aligned}$$

for $i = 1, \dots, \ell$, where $x$ is the input, $y$ the output and $\odot$ a per-channel product. The first line of Equation (4.2) is the cascade, the second the filtering, the third the synthesis, and the last the base convolution.

## Backbone Integration

In each of the 18 ConvNeXt blocks, the depthwise convolution was replaced with one WTConv layer, as Figure 4.2 shows. Since the layer returns the shape it receives, the stage feature maps of B1 have the same shapes as those of Model A (Table 3.3), and nothing after the backbone changes.

[FIGURE: Figure/fig_b1_backbone.pdf — The ConvNeXt-T backbone of B1 and one of its blocks, in which the WTConv layer replaces the $7 \times 7$ depthwise convolution of Model A, with the shapes per canonical tensor for a block of stage 1.]

**Number of cascade levels.** A deeper cascade gives a larger receptive field but also smaller sub-bands at its last level. On a very small sub-band, most of the $5 \times 5$ kernel falls on padding and its weights have no effect. We therefore stopped the cascade before its sub-bands became smaller than $4 \times 4$, and used at most three levels. Because the stage feature maps always have the same size, this fixes the number of levels to 3, 3, 2 and 1 in stages 1 to 4. The deepest kernels then have receptive fields of 40, 40, 20 and 10 cells, on maps that are 64, 32, 16 and 8 cells wide. In stage 1, this corresponds to 160 pixels of the canonical tensor, against 28 pixels for the $7 \times 7$ kernel of Model A, and from stage 2 onward, the window is wider than the whole map.

> NOTE: the cap of three levels comes from the code (`derive_wt_levels`, `max_levels=3`); no reason for it is recorded. If there is one (e.g. following Finder et al.), it can be added here.

**Parameters.** A WTConv layer with $\ell$ levels has $(27 + 104\ell)\,C$ parameters, against $50C$ for the $7 \times 7$ depthwise convolution. B1 therefore has 63,835,535 parameters against 62,759,855 for Model A, i.e. 1.7% more. The Haar filters are stored as buffers, which the optimizer never touches. The reference implementation stores them as parameters without a gradient, but the released training mode of SDM-UniPS switches on the gradient of every parameter, so the filters would silently have become trainable.

## Training and Comparison Setup of B1

B1 was trained from scratch, exactly like Model A (see [[Hardware and Shared Settings]]). The architecture is not the only difference between the two runs, however. Since B1 has more parameters, its initialization draws a different number of random values, so the two runs start from different random weights and draw different training pixels, even with the same seed. The second training of the B1 configuration, described in [[Evaluation Protocol]], measures this randomness. We call it B2 ($\tau = 1$, $\lambda = 1$), after the values of its sampler. None of the three runs skipped an optimizer step.

## Results of B1

Table 4.1 compares the three runs on the synthetic splits and on DiLiGenT.

Table: Results of Model A, B1 and B2 ($\tau = 1$, $\lambda = 1$), called B2 here, on the synthetic splits and on DiLiGenT (mean MAE in degrees over 10 objects × 10 trials), with the best value of each row in bold and, in the last two columns, the paired difference on DiLiGenT with its standard error over the 100 trials (negative means more accurate than Model A).

| | Model A | B1 | B2 | B1 $-$ A | B2 $-$ A |
|---|---|---|---|---|---|
| Validation loss | 0.02760 | 0.02733 | **0.02707** | — | — |
| Validation MAE (°) | 6.410 | 6.409 | **6.358** | — | — |
| Test loss | 0.02617 | **0.02560** | 0.02562 | — | — |
| Test MAE (°) | 6.307 | **6.247** | 6.251 | — | — |
| DiLiGenT, $K = 4$ | 12.38 | 12.43 | **12.31** | $+0.057 \pm 0.076$ | $-0.068 \pm 0.085$ |
| DiLiGenT, $K = 8$ | 10.53 | **10.39** | 10.44 | $-0.142 \pm 0.070$ | $-0.094 \pm 0.067$ |
| DiLiGenT, $K = 16$ | 9.78 | **9.54** | 9.61 | $-0.243 \pm 0.069$ | $-0.166 \pm 0.062$ |

**Synthetic splits.** On the test split, the MAE of B1 is 0.060° lower than that of Model A, more than ten times the gap between the two trainings of the B1 configuration (0.004°). The validation split gives a weaker picture: B1 and Model A have the same validation MAE, whereas the two trainings differ by 0.051°. A difference of 0.06° on synthetic data is therefore small, and we base the comparison on DiLiGenT.

**DiLiGenT.** At $K = 16$, B1 is more accurate than Model A by $0.243 \pm 0.069$°, three times the noise threshold, and in 66 of the 100 trials. The second training reproduces the advantage, with $0.166 \pm 0.062$°. At $K = 8$, the advantage of B1 exceeds $\delta$ by a small margin, and at $K = 4$ there is none. The advantage of the B1 configuration therefore grows with the number of images, from none to about 0.2°. Note that $\delta$ was set from the two trainings at $K = 16$. At $K = 4$, they differ by 0.125°, so no difference between B1 and Model A at $K = 4$ should be read as real.

**Per object.** Figure 4.3 breaks the difference at $K = 16$ down into the ten objects. Both trainings of the B1 configuration are more accurate than Model A on Ball, Buddha, Goblet and Reading, and less accurate on Bear and Pot1, by more than $\delta$ in each case. On Cat, Harvest and Pot2, they disagree: on Pot2, for example, B1 is 0.70° more accurate than Model A, but the second training 0.12° less accurate. Per-object differences of this size are therefore mostly noise of training. Ball contributes most to the mean, with 1.32° for B1 and 1.54° for the second training. Without Ball, a check we made after seeing Figure 4.3, the difference is $-0.123 \pm 0.065$° for B1 and only $-0.013$° for the second training. The advantage at $K = 16$ is therefore real on average, but a large part of it comes from a single object.

[FIGURE: Figure/fig_b1_objects.pdf — Paired MAE difference against Model A on each DiLiGenT object at $K = 16$, for B1 and B2 ($\tau = 1$, $\lambda = 1$), with error bars of $\pm$ one paired standard error over the 10 trials and the noise threshold of $\pm 0.08$° shaded (negative means more accurate than Model A).]

**Training cost.** The training of B1 took about 33.7 hours, against about 27.6 hours for Model A. A longer training is expected, because the wavelet transforms run in every block, and the backbone runs $5K$ times per sample.

In short, this chapter asked whether separating context from fine detail in the backbone helps SDM-UniPS predict better normals. Replacing the depthwise convolution with WTConv, and nothing else, made B1 more accurate than Model A on DiLiGenT at $K = 16$, and a second training reproduced this, while the advantage on the synthetic test split is small. Two limits apply. A large part of the advantage comes from one object, Ball, and a better accuracy supports, but does not prove, our explanation, since we did not measure what the trained kernels filter. Since B1 is more accurate than Model A on DiLiGenT, all later variants are built on B1. The next chapter turns to the second marked part of SDM-UniPS, the draw of the training pixels, and guides it by the energy of the wavelet sub-bands that WTConv already computes.
