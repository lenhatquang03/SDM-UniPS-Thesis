# B2: Wavelet-Energy Saliency Sampling

This chapter describes and tests B2, the second of our modifications to SDM-UniPS, marked 2 in Figure 3.5, and answers Question 2 of [[Research Objectives and Conceptual Framework]]: does drawing the training pixels by their wavelet energy, instead of uniformly, make the predicted normals more accurate, and if not, why? B2 keeps the WTConv backbone of B1 and replaces only the rule that chooses the pixels decoded during training: instead of drawing them uniformly, it favours the pixels where the wavelet detail bands of the first WTConv layer have a high energy. We describe the sampler, check before training that the energy points at the shape of the surface, and compare B2 and its variants with B1. Finally, we look for the reason why every variant that draws by the energy is less accurate than B1 on DiLiGenT at $K = 8$ and 16.

## Motivation: From Uniform to Wavelet-Energy Pixel Sampling

During training, SDM-UniPS decodes only $m = 2048$ pixels of each object, drawn uniformly from the pixels inside the mask (see [[Training Pipeline]]), and B1 keeps this strategy. However, the pixels of an object are not equally informative. On a smooth part of the surface, many decoded pixels tell the model nearly the same thing, whereas the pixels near creases, ridges and the boundaries of cast shadows are few, but we expected the model to get them wrong most often.

To spend more of the budget where the shading changes, we replaced the uniform draw with a draw guided by the energy of the wavelet detail bands, which we call Wavelet-Energy Saliency Sampling (WESS). The detail bands are large at an edge, a crease or a shadow boundary (see [[Wavelet Convolution]]), but also at painted texture and specular highlights. We chose this energy for two reasons. First, the first WTConv layer of B1 already computes the detail bands, so the energy needs no new parameters. Second, the sampler is used only during training, so B2 has the same architecture and the same inference as B1.

Drawing training samples more often where a model is likely to be wrong is a common idea, for example mining hard examples for object detectors [Shrivastava 2016] or selecting uncertain points in segmentation [Kirillov 2020] or in normal estimation from a single image [Bae 2021]. Like the point selection of PointRend [Kirillov 2020], WESS keeps a share $\lambda$ of the draw uniform, and a temperature $\tau$ sets how strongly the rest concentrates on the pixels with a high energy.

> NOTE: "Why not the image gradient" is answered by the tap-site screen of the 2026-10-04 report (energy of the raw image follows albedo far more, 0.49 against 0.27, and its net gain is about 16 times smaller than that of the stem energy); it goes in the pre-training check. "Why not the ground-truth curvature", which is available during training, is not discussed in any report. The paragraph above gives the two reasons we can support (the map comes for free from WTConv; B2 stays identical to B1 at inference). Please confirm these, or give the real reason.

If a uniform draw wastes part of its budget, B2 should be more accurate than B1, and most of all on the most curved parts of the surfaces. Two things could work against this: B2 is evaluated on pixels drawn uniformly, unlike in its training, and the drawn pixels attend to each other (see [[Non-local Interaction with Pixel-sampling Transformer]]), so a different draw also changes the context of every pixel. We come back to both in [[Diagnosis of B2]].

## Wavelet-Energy Saliency Sampling

For each training object, WESS turns the detail bands into one probability for every pixel inside the mask. Figure 5.1 shows the steps on three DiLiGenT objects.

[FIGURE: Figure/fig_wess_steps.png — The steps of WESS on the DiLiGenT objects Bear, Pot2 and Ball with the trained stem of B2 ($\tau = 1$, $\lambda = 0.25$): from left to right, one of the $K = 10$ input images, the combined energy map $E$, the rim (orange) and the interior (green), the probabilities $p_i$ on a logarithmic scale (brighter is higher), and the $m$ drawn pixels, coloured by region.]

**Energy map.** For image $k$ of the object, the energy of a cell $(u, v)$ is the length of the vector of all its detail coefficients,

$$E_k(u, v) = \sqrt{\sum_{c=1}^{C} \left( \mathrm{LH}_c(u, v)^2 + \mathrm{HL}_c(u, v)^2 + \mathrm{HH}_c(u, v)^2 \right)},$$

where $C$ is the number of channels of the feature map. The energy of Equation (5.1) grows with the differences inside the $2 \times 2$ block of the cell. A crease or the edge of a cast shadow shows up only under some of the $K$ lights, so the mean over the images would weaken it, while the maximum would let a single specular highlight decide the value of a cell. As a compromise, we took the mean of the two largest values of each cell,

$$E(u, v) = \frac{1}{2} \left( E_{(1)}(u, v) + E_{(2)}(u, v) \right),$$

and upsampled the map $E$ of Equation (5.2) bilinearly to the resolution of the image. Its values at the $N$ pixels inside the mask are the pixel energies $e_1, \dots, e_N$.

**Rim and interior.** The backbone receives each image multiplied by the mask and concatenated with it (see [[Pre-processing]]), so the outline of the object is a sharp step in all input channels, whatever the shape of the surface there. Sampling the outline more often does not need wavelets, so WESS excludes it. The interior $\mathcal{I}$ consists of the $N_I$ pixels whose cells lie completely inside the mask, shrunk further by an erosion of $q$ cells. The rim $\mathcal{B}$ consists of the other $N_B$ pixels inside the mask.

**Probabilities.** The energies of the interior pixels are standardized, $z_i = (e_i - \bar{e}_I) / \sigma_I$, with their mean $\bar{e}_I$ and standard deviation $\sigma_I$ over the interior. This gives the temperature $\tau$ the same meaning at every training step, although the scale of the energy changes. Then, the probabilities are

$$p_i = \begin{cases} \dfrac{1}{N}, & i \in \mathcal{B}, \\[2mm] \dfrac{N_I}{N} \left( \dfrac{\lambda}{N_I} + (1 - \lambda) \dfrac{\exp(z_i / \tau)}{\sum_{j \in \mathcal{I}} \exp(z_j / \tau)} \right), & i \in \mathcal{I}, \end{cases}$$

where $\lambda \in [0, 1]$ is the uniform share. In Equation (5.3), each rim pixel keeps the probability $1/N$ of a uniform draw, and the rest is shared out among the interior pixels: a part $\lambda$ uniformly, and a part $1 - \lambda$ by a softmax of the energies, which concentrates more when $\tau$ is small. The rim is therefore drawn as in B1, and with $\lambda = 1$, so is every pixel. As long as $\lambda > 0$, every pixel keeps $p_i \ge \lambda / N$, so WESS changes how often a pixel is supervised, but never whether it can be supervised at all.

**Drawing the pixels.** Finally, $m$ pixels are drawn without replacement, as in Model A. To describe how concentrated the draw is, we use the effective sample size [Martino 2017]

$$\mathrm{ESS} = \frac{1}{N \sum_{i=1}^{N} p_i^2},$$

The ESS of Equation (5.4) can be read as the share of the object over which the draw effectively spreads, and it is 1 for a uniform draw.

## Sampler Integration

WESS changes no layer of B1. As Figure 5.2 shows, the sampler reads the level-1 sub-bands of the first WTConv layer of stage 1 and returns the indices of the 2048 pixels to decode. The sub-bands are taken raw, before the learned kernels and gains of the layer, and only from the sub-tensors, since the downsized images have lost the very changes that the energy measures.

[FIGURE: Figure/fig_wess_integration.pdf — WESS in B2 for one training sample: a detached copy of the raw level-1 sub-bands of the first WTConv layer of stage 1, on the spatial-splitting path, is turned into the indices of the $m$ decoded pixels, which replace the uniform draw of the sampling and interpolation step; shapes per sample.]

One cell of the merged $64 \times 64$ energy map sits on $8 \times 8$ pixels of the image, but its value comes from pixels spread over $16 \times 16$ pixels. A sub-tensor keeps every other pixel, so the $8 \times 8$ sub-tensor pixels behind one cell lie two pixels apart in the image. The four cells that the merge places side by side therefore describe the same $16 \times 16$ pixels, each through a different quarter of them, and the map locates a change only to within about 16 pixels. WESS thus draws from the neighbourhood of a crease rather than from the crease itself.

The sampler adds no parameter, and no gradient flows through it. It is active only in training, so B2 is evaluated on exactly the same images and pixels as Model A and B1.

### Where the Energy Is Taken

To choose where in B1 the energy is computed, we compared nine candidate places with a probe on the trained B1, before any B2 run of this chapter was trained. The probe draws 2048 pixels with each candidate from the 431 objects of the validation split, with $\tau$ set so that all candidates have the same mean ESS. It scores a draw with the curvature of the surface, measured as the gradient magnitude of the ground-truth normal field,

$$\kappa(u, v) = \sqrt{\sum_{c \in \{x, y, z\}} \left( \partial_u n_c(u, v) \right)^2 + \left( \partial_v n_c(u, v) \right)^2},$$

where the derivatives are central differences. The curvature $\kappa$ of Equation (5.5) is large at creases and sharp bends. The curvature tilt of a draw $S$ compares the mean curvature of the drawn pixels with that of the object,

$$\mathrm{tilt} = \frac{\frac{1}{|S \cap \Omega|} \sum_{i \in S \cap \Omega} \kappa_i}{\frac{1}{|\Omega|} \sum_{i \in \Omega} \kappa_i},$$

where $\Omega$ is the mask eroded by about 4 pixels, so a tilt of 1 in Equation (5.6) means that the drawn pixels are no more curved than the object on average, and a higher tilt is better. The albedo leakage measures how much the energy follows painted texture and other changes of intensity that the curvature does not explain, as the Spearman rank correlation between the energy and the gradient of the mean image with the curvature held fixed; a lower leakage is better. Finally, the MAE gain $\Delta$ is the error of B1 on the drawn pixels minus its error on a uniform draw. The net MAE gain $\Delta_{\mathrm{net}} = \Delta - \Delta_{\mathrm{null}}$ subtracts the gain of a null arm, in which the cells of the energy map are randomly permuted before the draw. A larger net gain is better, since it means that the energy itself points at pixels that B1 gets wrong.

Table: The nine candidate places for the energy map, compared on the trained B1 over the 431 validation objects at the same mean ESS of 0.45 (higher curvature tilt, lower albedo leakage and larger net MAE gain are better).

| Place of the energy | Grid over the image | Curvature tilt | Albedo leakage | Net MAE gain (°) |
|---|---|---|---|---|
| Stage 1, first layer, level 1 (B2) | $64 \times 64$ | 1.244 | 0.267 | $+0.49 \pm 0.05$ |
| Stage 1, third layer, level 1 | $64 \times 64$ | 1.223 | 0.278 | $+0.46 \pm 0.05$ |
| Stage 1, first layer, level 2 | $32 \times 32$ | 1.136 | 0.073 | $+0.27 \pm 0.05$ |
| Stage 1, first layer, level 3 | $16 \times 16$ | 1.051 | $-0.011$ | $+0.07 \pm 0.05$ |
| Stage 1, first layer, levels 1 to 3 | $64 \times 64$ | 1.131 | 0.076 | $+0.29 \pm 0.04$ |
| Input images, level 1 | $256 \times 256$ | 1.069 | 0.746 | $+0.05 \pm 0.03$ |
| Input images, level 2 | $128 \times 128$ | 1.068 | 0.649 | $+0.06 \pm 0.03$ |
| Input images, level 3 | $64 \times 64$ | 1.061 | 0.491 | $+0.03 \pm 0.03$ |
| Input images, levels 1 to 3 | $256 \times 256$ | 1.062 | 0.606 | $+0.07 \pm 0.03$ |

The rule was written before the probe ran: another candidate replaces level 1 of the first layer only if its curvature tilt is higher by at least 0.05, its albedo leakage is no more than 0.05 above that of level 1, and its null arm has a mean curvature tilt within $1 \pm 0.05$. Every null arm was valid and no candidate passed, so we kept level 1 of the first layer. Table 5.1 also shows that the learned stem matters: on the same $64 \times 64$ grid, the energy of the input images finds curved pixels less well and follows painted texture almost twice as much. The coarser levels follow the paint far less, but one of their cells averages a crease with the flat surface around it. The albedo leakage of the chosen place is 0.267 and not zero, however, so part of its curvature tilt may come from paint that happens to lie on curved parts of the surface.

## Pre-training Check of the Energy Map

Before training B2, we used the same probe to check the premise of WESS and to choose $\tau$. These measurements were made on the B1 of the first training round, before the correction of [[Baseline Correction: the Dead Coarse Branch]].

**Premise.** WESS assumes that (i) the energy is high where the surface bends, and (ii) the pixels it points at are harder for the model than the average pixel. Both hold at $\tau = 1$ and $\lambda = 0.25$, tested here without the rim. The rank correlation between the energy and the curvature has a median of +0.46 over the 431 objects and is positive for 98.6% of them, and the MAE gain has a median of +0.79° and is positive for 79.6%. We did not fix thresholds before this probe ran, so these numbers are a favourable exploration rather than a passed test. The probe also showed why the rim is needed: without it, 39.6% of the draw fell within about 4 pixels of the outline, where a uniform draw puts 8.5%.

### Shuffled-energy Control

A concentrated draw might find curved and difficult pixels simply because it is concentrated. To test this, we repeated the probe with the cells of each energy map randomly permuted, which keeps the values of the energy but destroys their location. The allowed bands of seven quantities were written down before the control ran. All six geometric quantities fell inside their bands: the mean correlation between energy and curvature, for example, dropped from +0.43 to $-0.008$, and the curvature tilt to 1.0007. The premise therefore comes from where the energy lies. The MAE gain did not vanish, however. At $\tau = 1$, the shuffled draw still raised the error of B1 by $0.162 \pm 0.037$°, outside its band of $\pm 0.15$°, at an ESS of 0.100, while at $\tau = 2$, with an ESS of 0.614, the increase was $0.059 \pm 0.025$°, inside the band. A concentrated draw therefore costs accuracy wherever it lands, most likely because the drawn pixels give each other a poorer context when they come in clusters. Note that at the same $\tau$, a shuffled map gives a more concentrated draw than the real one (ESS 0.100 against 0.231), because it is no longer smooth.

### Choice of the Temperature

We chose $\tau$ from the probe alone, with the rim in place and $\lambda$ fixed at 0.25. The rule was written before the grid ran: among the values of $\tau$ with an ESS of at least 0.25 and an energy tilt of at least 1.15, choose the one with the largest net MAE gain, preferring the larger $\tau$ when two lie within one standard error. The energy tilt is the mean energy of the drawn interior pixels divided by that of the whole interior.

Table: The temperature grid of the sampler with the rim ($\lambda = 0.25$, $q = 2$) on the first-round B1: means over the 431 validation objects, with the shuffled draw at the same $\tau$ as the null arm.

| $\tau$ | ESS | Energy tilt | $\Delta$ (°) | $\Delta_{\mathrm{null}}$ (°) | $\Delta_{\mathrm{net}}$ (°) | Kept |
|---|---|---|---|---|---|---|
| 0.5 | 0.109 | 2.545 | +0.825 | +0.254 | $+0.571 \pm 0.082$ | no (ESS) |
| 1 | 0.388 | 2.097 | +0.545 | +0.084 | $+0.461 \pm 0.063$ | yes |
| 1.5 | 0.665 | 1.668 | +0.336 | +0.050 | $+0.286 \pm 0.048$ | yes |
| 2 | 0.821 | 1.448 | +0.227 | +0.028 | $+0.198 \pm 0.038$ | yes |
| 3 | 0.935 | 1.260 | +0.120 | +0.003 | $+0.117 \pm 0.034$ | yes |

As Table 5.2 shows, the rule selected $\tau = 1$. In practice the ESS floor decided, since the net gain falls steadily as $\tau$ grows, and the floor of 0.25 was a judgment rather than a derived value. It excluded $\tau = 0.5$, whose net gain is the largest, but which is almost as concentrated as the shuffled draw that made B1 worse by 0.162°. At $\tau = 1$, the drawn interior pixels are 1.20 times as curved as the interior (median over objects). On the corrected B1, $\tau = 1$ gives an ESS of 0.45, still above the floor; we did not repeat the grid.

## Training and Comparison Setup of B2

Every B2 run was trained from scratch, exactly like B1 (see [[Hardware and Shared Settings]]). In the rest of this chapter, B2 without values means the main run with $\tau = 1$ and $\lambda = 0.25$. Three variants change one value each: B2 ($\tau = 2$, $\lambda = 0.25$) concentrates the draw less, B2 ($\tau = 0.5$, $\lambda = 0.25$) concentrates it much more, and B2 ($\tau = 1$, $\lambda = 0$) removes the uniform share of the interior. B2 ($\tau = 1$, $\lambda = 1$) draws uniformly and is the noise reference of Chapter 4. Only B2 ($\tau = 2$, $\lambda = 0.25$) skipped an optimizer step, once. Since B2 is built on B1, every run is compared with B1.

## Results of B2

Table 5.3 gives the results of all B2 runs, ordered by the concentration of their draw. The last run, B2-IW, belongs to [[Diagnosis of B2]].

Table: Results of B1 and the B2 runs: ESS averaged over training, test MAE, and paired MAE difference against B1 on DiLiGenT at each $K$ with its standard error over the 100 trials (positive means less accurate than B1), where a variant is named by the value it changes from the main run, B2 ($\tau = 1$, $\lambda = 0.25$), and the best test MAE is in bold.

| Run | ESS | Test MAE (°) | $K = 4$ (°) | $K = 8$ (°) | $K = 16$ (°) |
|---|---|---|---|---|---|
| B1 | — | 6.247 | — | — | — |
| $\lambda = 1$ | 1.000 | 6.251 | $-0.125 \pm 0.078$ | $+0.048 \pm 0.049$ | $+0.076 \pm 0.049$ |
| $\tau = 2$ | 0.854 | **6.206** | $+0.019 \pm 0.091$ | $+0.198 \pm 0.062$ | $+0.268 \pm 0.049$ |
| B2 | 0.483 | 6.279 | $+0.315 \pm 0.085$ | $+0.367 \pm 0.085$ | $+0.418 \pm 0.078$ |
| $\lambda = 0$ | 0.368 | 6.417 | $+0.193 \pm 0.090$ | $+0.123 \pm 0.083$ | $+0.126 \pm 0.073$ |
| $\tau = 0.5$ | 0.157 | 6.508 | $+0.611 \pm 0.098$ | $+0.682 \pm 0.096$ | $+0.771 \pm 0.096$ |
| B2-IW | 0.472 | 6.414 | $+0.518 \pm 0.095$ | $+0.583 \pm 0.078$ | $+0.536 \pm 0.070$ |

**Synthetic test split.** The test MAE grows as the draw concentrates, and only the mildest variant, B2 ($\tau = 2$, $\lambda = 0.25$), is more accurate than B1, by 0.041°. The main run has a 1.3% lower test loss than B1, but a test MAE 0.032° higher. Since the loss grows roughly with the square of the angular error, this means that B2 makes fewer large errors but more moderate ones. In the main run, the ESS rose from 0.403 in the first epoch to 0.511 in the last, so the draw became less concentrated as the stem trained.

**DiLiGenT.** No run that draws by the energy is more accurate than B1 at any $K$, and the main run is less accurate at every $K$. At $K = 16$, its mean MAE is 9.96° against 9.54° for B1, a difference of five times the noise threshold, and it is worse in 69 of the 100 trials. It is even less accurate than Model A, by $0.176 \pm 0.056$°, so the sampler undoes the advantage that WTConv brought in Chapter 4. The loss grows with the concentration of the draw, up to 0.771° for B2 ($\tau = 0.5$, $\lambda = 0.25$), with one exception: B2 ($\tau = 1$, $\lambda = 0$) is more concentrated than the main run but loses only 0.126°. The mildest variant is also less accurate than B1 at $K = 8$ and 16, so its small advantage on the synthetic test split does not carry over to real objects.

**Per object.** Figure 5.3 breaks the difference at $K = 16$ down into the ten objects. The noise reference itself moves by up to 0.82° on single objects. On Harvest and Pot2, for example, B2 and the reference lose about the same, so these losses are noise of training. On Ball, in contrast, B2 is less accurate by $2.20 \pm 0.09$° while the reference is more accurate by 0.23°, and at $\lambda = 0.25$ this loss grows with the concentration of the draw, from 0.06° at $\tau = 2$ to 3.15° at $\tau = 0.5$. Ball is a smooth sphere without any crease, so its energy is high only at the specular highlights, and the sampler spends almost its whole energy-directed draw there (Figure 5.1). On objects of this kind, WESS follows the highlights, not the shape.

[FIGURE: Figure/fig_b2_objects.pdf — Paired MAE difference against B1 on each DiLiGenT object at $K = 16$, for B2 and for the noise reference B2 ($\tau = 1$, $\lambda = 1$), with error bars of $\pm$ one paired standard error over the 10 trials and the noise threshold of $\pm 0.08$° shaded (positive means less accurate than B1).]

Without Ball, a check we made after seeing Figure 5.3, the main run is still less accurate than B1, by $0.220 \pm 0.055$°, twice the difference of the noise reference on the same nine objects (0.110°). Ball therefore accounts for only about half of its loss. The loss of B2 ($\tau = 1$, $\lambda = 0$), in contrast, comes entirely from Ball ($-0.034 \pm 0.060$° without it). Why this run loses less than the main run, although its draw is more concentrated, remains open.

**Training cost.** The main run took about 34.2 hours, against about 33.7 hours for B1, so the sampler costs little time.

## Diagnosis of B2

This section looks for the reason behind these losses in four steps.

### Accuracy of B2 by Curvature

If WESS worked as intended, B2 would gain most on the most curved pixels. We therefore split the pixels of each DiLiGenT object into ten deciles of the curvature $\kappa$ and compared B2 with B1 within each decile at $K = 16$. The rule was fixed before the probe ran: the claim is supported only if, in the most curved decile, B2 is more accurate than B1 by more than the noise reference is, and by more than two standard errors.

[FIGURE: Figure/fig_b2_deciles.pdf — Paired MAE difference against B1 within each decile of the curvature $\kappa$ of the DiLiGenT objects at $K = 16$, for B2 and for the noise reference B2 ($\tau = 1$, $\lambda = 1$), with error bars of $\pm$ one paired standard error over the 100 trials (positive means less accurate than B1).]

The claim is not supported. As Figure 5.4 shows, B2 and B1 are equally accurate in the most curved decile, where the mean error of B1 is highest (13.5°): $-0.032 \pm 0.024$°, against $-0.167$° for the noise reference. In contrast, in the eight flattest deciles, B2 is less accurate by 0.46° to 0.67°. WESS took supervision away from the flat parts of the surface without gaining anything on the curved ones.

### Training Objective of B2

We now compare what B2 is trained on with what the evaluation measures. For one object, a training step draws $m$ pixels $s_1, \dots, s_m$ with $P(s_k = i) = p_i$, and the loss $L_{\mathrm{B2}}$ is the mean of their pixel losses. Because the drawn pixels attend to each other, the loss of pixel $i$ also depends on the $m - 1$ pixels drawn with it, $S_{-k}$, and we write it $\mathcal{L}_i(i, S_{-k})$. Let $\mathrm{E}_q[\mathcal{L}_i]$ be its average over companions drawn from a distribution $q$: the distribution $p$ of the sampler in training, and the uniform distribution $u$ in evaluation. If the draws were independent, the expected training loss would differ from the evaluation loss $L_{\mathrm{eval}}$ by two terms,

$$\mathrm{E}\left[L_{\mathrm{B2}}\right] - L_{\mathrm{eval}} = \underbrace{\sum_{i=1}^{N} \left(p_i - \frac{1}{N}\right) \mathrm{E}_{p}\left[\mathcal{L}_i\right]}_{(\mathrm{A})} + \underbrace{\frac{1}{N} \sum_{i=1}^{N} \left(\mathrm{E}_{p}\left[\mathcal{L}_i\right] - \mathrm{E}_{u}\left[\mathcal{L}_i\right]\right)}_{(\mathrm{B})},$$

In Equation (5.7), term (A) is the shifted target: training counts the pixels with a high energy more often than the evaluation does. This is the intended effect of WESS, but it costs accuracy if the network gives up the flat pixels to fit the curved ones. Term (B), the sample-set bias, is the change in the loss of every pixel caused by drawing its companions from $p$ instead of uniformly. These are our two hypotheses, and the cost of concentration found in [[Shuffled-energy Control]] is one form of term (B).

Importance weights can tell the two apart. If the loss of each drawn pixel is multiplied by $w_i = 1 / (N p_i)$, a pixel drawn twice as often as in a uniform draw counts half as much, which removes term (A). The weights cannot remove term (B), because they correct how often each pixel is drawn, not with which other pixels it is drawn.

### Importance-weighted B2

To test the shifted target, we trained B2-IW: the main run of B2 with these weights, at most $1/\lambda = 4$, and with the pixels drawn with replacement, so that the draws are independent. The rule, fixed before the run, was: if B2-IW is within 0.08° of B1 on DiLiGenT at $K = 16$, the shifted target caused the loss of B2; if not, the cause lies in the drawn sample set itself. This rule is coarser than the question, however, because B2-IW differs from B2 in more than the removed term.

B2-IW is less accurate than B1 by $0.536 \pm 0.070$° at $K = 16$ (Table 5.3), so by the rule the cause lies in the sample set. It is even less accurate than B2, by $0.203 \pm 0.094$°, $0.216 \pm 0.076$° and $0.117 \pm 0.067$° at $K = 4$, 8 and 16. The result cannot rule out the shifted target completely, however, since the draw with replacement repeats about 2% of its pixels and the weights can add noise to the gradient, and either could cost accuracy on its own. What B2-IW does show is that correcting the target alone does not help as long as the drawn pixels attend to each other.

### Gradient Variance and Sample-set Bias

B2-IW leaves two explanations for why WESS costs accuracy: the importance weights may make the gradient noisier, and term (B) of Equation (5.7) remains. Both act on the gradient that a training step receives, so the last step measures them there, with a probe at fixed weights that involves no training. The probe asks whether the weighted draw of B2-IW, called WESS-IW, gives a less noisy gradient than the uniform draw, the only advantage it can still have once the target is corrected, and whether it shifts the expected gradient, which would measure term (B). For each of 20 validation objects, we drew the 2048 pixels $R = 16$ times with each sampler and computed the gradient $g_r$ of the loss of every draw $r$ with respect to all parameters. The noise of a sampler is

$$V = \frac{1}{R} \sum_{r=1}^{R} \lVert g_r - \bar{g} \rVert^2,$$

where $\bar{g}$ is the mean of the $R$ gradients, and its bias against the uniform draw, with noise $V_{\mathrm{u}}$ and mean gradient $\bar{g}_{\mathrm{u}}$, is

$$D = \frac{\lVert \bar{g} - \bar{g}_{\mathrm{u}} \rVert^2}{\left(V + V_{\mathrm{u}}\right) / R},$$

the distance between the two mean gradients in units of their noise. $D$ is about $R / (R - 1) = 1.07$ when the two samplers have the same expected gradient, and it grows with the squared distance between the two expected gradients.

Table 5.4 gives the noise of Equation (5.8) and the bias of Equation (5.9) for four samplers, with two sets of network weights: those of B1 at the end of its training and those of B2-IW after 19 epochs. A second uniform draw, added after a first run without a measured null, gives the null value of $D$. The rule, fixed before the probe ran, calls WESS-IW a variance-reducing sampler only if its noise is smaller than that of the uniform draw, the noise of the shuffled map is not, and the two differ by more than two standard errors.

> NOTE: The download script (W13 notes) took the B2-IW backup whose epoch is closest to 20; the reason for choosing about 20 is not recorded. The text gives the stage of training it represents (after warmup, at the peak learning rate). Please confirm or give the real reason.

Table: Gradient noise ratio $V / V_{\mathrm{u}}$ (geometric mean over objects) and bias $D$ (median over objects) of four samplers against the uniform draw, on 20 validation objects and with two sets of network weights.

| Sampler | Noise ratio, B1 weights | Noise ratio, B2-IW weights | $D$, B1 weights | $D$, B2-IW weights |
|---|---|---|---|---|
| Second uniform draw (null) | 1.046 | 0.981 | 0.97 | 1.14 |
| Uniform, with replacement | 1.096 | 1.030 | 1.12 | 1.10 |
| WESS-IW | 1.263 | 1.178 | 14.9 | 16.9 |
| WESS-IW, shuffled map | 1.272 | 1.274 | 15.8 | 13.8 |

WESS-IW does not reduce the noise of the gradient, so the rule is not met: its noise is 26% larger than that of the uniform draw with the weights of B1 and 18% larger with those of B2-IW. It does shift the expected gradient. The two uniform controls give a $D$ close to 1.07, whereas both WESS samplers give about 15, above the largest value of the null in all 20 objects. Such a value means that the squared shift is 0.75 to 0.93 times the summed noise of one step gradient of the two samplers, and unlike the noise, the shift does not average out over the steps of training. The shuffled map shifts the gradient as much as the real one, so the shift does not come from the content of the energy map but from drawing non-uniformly while the drawn pixels attend to each other. This is term (B), which the importance weights leave in place.

In short, this chapter asked whether supervising more often the pixels where the observations change most helps SDM-UniPS learn more accurate normals. The premise of WESS holds, since the wavelet energy follows the curvature of the surface. Drawing the training pixels by it, however, made B2 less accurate than B1 on DiLiGenT, by $0.418 \pm 0.078$° at $K = 16$, and no better on the most curved pixels. Importance weights made it worse. What the probe measured directly is that a non-uniform draw shifts the expected gradient as long as every drawn pixel attends to the others, and importance weights cannot correct this. Two limits apply: every configuration with WESS was trained once, and the link between the measured bias and the loss on DiLiGenT is an inference rather than a measurement. The cost of WESS therefore lies not only in the sampler but also in the decoder. The next chapter keeps B1 and changes the third marked part of SDM-UniPS, the pixel-sampling Transformer, so that every drawn pixel also receives context from the whole feature map.
