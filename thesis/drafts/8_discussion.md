# Discussion

The previous chapters judged each change to SDM-UniPS on its own. In this chapter, we look at all thirteen runs together and weigh the gain of each variant against its cost. We then discuss why gains on synthetic data often do not carry over to real objects and why no later variant is clearly more accurate than B1, compare our results with the published SDM-UniPS, and state what limits our conclusions.

## All Variants Side by Side

Table 8.1 compares all runs with Model A, the baseline of this thesis, with the synthetic test MAE and the paired difference from Model A on DiLiGenT (negative means more accurate); the mean MAE of every run is in [[Per-Object DiLiGenT Results]].

Table: Synthetic test MAE (°) of all thirteen runs, and their paired MAE difference (°) from Model A on DiLiGenT at $K = 4$, 8 and 16 $\pm$ one paired standard error over 100 trials, with the lowest value of each column in bold.

| Run | Test | $K = 4$ | $K = 8$ | $K = 16$ |
|---|---|---|---|---|
| Model A | 6.307 | 0 | 0 | 0 |
| B1 | 6.247 | $+0.06 \pm 0.08$ | $-0.14 \pm 0.07$ | $-0.24 \pm 0.07$ |
| B2 ($\tau = 1$, $\lambda = 1$) | 6.251 | $-0.07 \pm 0.08$ | $-0.09 \pm 0.07$ | $-0.17 \pm 0.06$ |
| B2 ($\tau = 2$, $\lambda = 0.25$) | 6.206 | $+0.08 \pm 0.09$ | $+0.06 \pm 0.07$ | $+0.03 \pm 0.05$ |
| B2 | 6.279 | $+0.37 \pm 0.08$ | $+0.23 \pm 0.06$ | $+0.18 \pm 0.06$ |
| B2 ($\tau = 1$, $\lambda = 0$) | 6.417 | $+0.25 \pm 0.08$ | $-0.02 \pm 0.07$ | $-0.12 \pm 0.06$ |
| B2 ($\tau = 0.5$, $\lambda = 0.25$) | 6.508 | $+0.67 \pm 0.09$ | $+0.54 \pm 0.07$ | $+0.53 \pm 0.07$ |
| B2-IW | 6.414 | $+0.58 \pm 0.10$ | $+0.44 \pm 0.08$ | $+0.29 \pm 0.07$ |
| Model C | 6.178 | $\mathbf{-0.21 \pm 0.10}$ | $-0.02 \pm 0.08$ | $+0.01 \pm 0.07$ |
| Model C + WESS | **6.140** | $-0.11 \pm 0.09$ | $-0.04 \pm 0.08$ | $-0.08 \pm 0.08$ |
| Model D | 6.204 | $+0.39 \pm 0.08$ | $+0.19 \pm 0.06$ | $+0.01 \pm 0.06$ |
| Model D + WESS-IW | 6.242 | $-0.19 \pm 0.10$ | $\mathbf{-0.23 \pm 0.09}$ | $\mathbf{-0.26 \pm 0.09}$ |
| Model D + shuffled WESS-IW | 6.286 | $+0.32 \pm 0.08$ | $+0.15 \pm 0.06$ | $+0.03 \pm 0.06$ |

On DiLiGenT, our best runs improve on Model A only a little. Model D + WESS-IW is the only run more accurate than Model A by more than $\delta = 0.08$° at all three values of $K$, and its gain at $K = 16$, 0.26°, is about 3% of the error of Model A; at $K = 4$, its 0.19° is less certain, since the two trainings of the B1 configuration already differ by 0.13° there. B1 reaches nearly the same gain at $K = 16$ with a much simpler change, but is not clearly better than Model A at $K = 4$, while Model C has the largest gain at $K = 4$ and none at $K = 8$ and 16. B2, B2 ($\tau = 0.5$, $\lambda = 0.25$) and B2-IW are less accurate than Model A at every $K$, so drawing by the energy under the decoder of B1 can cost more than WTConv gains. The gains at $K = 16$ also depend strongly on Ball: without it, the difference from Model A shrinks to $-0.02 \pm 0.06$° for Model D + WESS-IW and $-0.12 \pm 0.07$° for B1.

The synthetic test split orders the runs differently: none of its four best runs—Model C + WESS, Model C, Model D and B2 ($\tau = 2$, $\lambda = 0.25$)—is the best on DiLiGenT at $K = 8$ or 16. Figure 8.1 shows this with B1, the model that the later variants were meant to improve, as the reference.

[FIGURE: Figure/fig_all_transfer.pdf — Difference from B1 in synthetic test MAE and in DiLiGenT MAE at (a) $K = 4$ and (b) $K = 16$ for the other twelve runs. Error bars show $\pm$ one paired standard error over 100 trials, and white markers denote runs with importance weights.]

Model D + WESS-IW is the only run that improves on B1 in both panels: its test MAE is practically that of B1 (6.242° against 6.247°), and its mean MAE on DiLiGenT is lower at all three values of $K$, by 0.25°, 0.09° and 0.02°. Only the gain at $K = 4$ is clearly above the noise, and without Ball, a check made after seeing the results, it shrinks to $0.06 \pm 0.06$°. The sampler kept the setting of B2, $\tau = 1$ and $\lambda = 0.25$, without tuning. Under the decoder of B1, the setting mattered (at $K = 16$, $\tau = 2$ reduced the loss of B2 against B1 from 0.42° to 0.27°, and $\lambda = 0$ to 0.13°), so tuning it for Model D + WESS-IW is a simple next step.

The other runs that gain on the synthetic test split lose on DiLiGenT. At $K = 16$, the four runs with the lowest test MAE are more accurate than B1 on it by 0.041° to 0.106°, against 0.004° between the two trainings of B1, yet less accurate on DiLiGenT by 0.16° to 0.27°. At $K = 4$, both runs of Model C are more accurate than B1 on both kinds of data. The split still identified the clearly worse runs, since its three worst, B2 ($\tau = 0.5$, $\lambda = 0.25$), B2 ($\tau = 1$, $\lambda = 0$) and B2-IW, are also less accurate than B1 on DiLiGenT at every $K$, but a small gain on it did not predict a gain on DiLiGenT.

## Cost against Gain

The variants differ in what they add to Model A (62.76M parameters). B1 adds the wavelet transforms of the 18 backbone blocks, 1.7% more parameters (63.84M), which also run at evaluation. B2, B2-IW and Model D keep the parameters of B1 and add work only in training, the energy map and the draw of WESS, or a context set of 2048 pixels. Model C adds its two blocks, 8.2% over Model A (67.89M), in training and at evaluation.

B1 offers the best balance: one layer type replaced, 1.7% more parameters, and almost the whole gain over Model A at $K = 16$. WESS alone is cheap but, under the decoder of B1, has no gain to set against its cost. Model C costs the most, with 4.1M parameters more than B1 that also run at evaluation, and improves on B1 only at $K = 4$, where Model D + WESS-IW is as accurate ($0.02 \pm 0.07$° apart); at $K = 8$ and 16, Model D + WESS-IW is more accurate than Model C, by $0.21 \pm 0.06$° and $0.27 \pm 0.06$°. Model D + WESS-IW costs more than B1 only in training, since at evaluation it is B1 ([[Decoupled Context and Query Sets]]). With few images, we would therefore choose Model D + WESS-IW, although its gain at $K = 4$ comes mostly from Ball; with 16 images, B1 is equally accurate and simpler to train.

## Synthetic against Real Objects

Four runs are more accurate than B1 on the synthetic test split but less accurate on DiLiGenT at $K = 16$: Model C, Model C + WESS, Model D and B2 ($\tau = 2$, $\lambda = 0.25$). We did not measure how the two kinds of data differ, so we cannot prove the cause, but they differ in three known respects.

**Objects.** The pool was split by object (see [[Object Pool and Splits]]), and by file name every shape in 430 of the 431 test objects also appears in the training split, whereas the objects of DiLiGenT come from none of the training datasets. A change that fits the training shapes more closely can lower the test MAE without helping on new objects. This suits Model C, with the largest decoder, less so Model D and B2 ($\tau = 2$, $\lambda = 0.25$), which have the parameters of B1.

**Lighting.** Every input image of hdlong-complexv1 and MerlMix mixes a point, a directional and an environment light, whereas every image of DiLiGenT has a single directional light, with harder shadows and stronger highlights. Reading, with strong self-shadows and highlights (Figure 3.4), fits this: at $K = 16$, the four runs lose 0.34° to 0.62° against B1 on it, while the second training of B1 equals B1. One object cannot confirm it, and PolarPS, about half of the training objects, is not mixed this way.

**Number of images.** Training and the synthetic tests use $K = 10$, DiLiGenT 4, 8 and 16. This alone cannot explain the disagreement, since the four runs lose to B1 on both sides of 10, by 0.10° to 0.33° at $K = 8$ and 0.16° to 0.27° at $K = 16$. It does matter for Model C, perhaps because dense context helps most when a pixel has few observations, which would explain why its gain at $K = 4$ disappears with more images, but not why it turns into a loss.

The disagreement works in both directions. Against B1, Model C lowers the test MAE by 0.069° but raises the error on DiLiGenT by 0.12° and 0.26° at $K = 8$ and 16. Model D + WESS-IW has a test MAE 0.038° higher than Model D, but is more accurate on DiLiGenT by 0.59°, 0.42° and 0.27° at $K = 4$, 8 and 16, so the synthetic split would have picked the model that is worse on real objects. The order of the objects, in contrast, hardly changes: at $K = 16$, the rank correlation between the per-object errors of any two runs is at least 0.90, and the error ranges from 5.8° on Ball to 19.6° on Harvest, while the best and worst runs differ by only 0.79° in the mean. What makes an object difficult is shared by all our models. Two lessons follow for comparing such small changes: test objects should have shapes unseen in training, and a gain on synthetic data should count only once confirmed on real objects.

## Why No Later Variant Clearly Beats B1

Every later variant was built on B1, yet none clearly exceeds it on DiLiGenT at $K = 16$, for two reasons.

**Gains and losses that cancel.** B1 changes only how the backbone filters the images and leaves the training as it was, whereas the later variants change the sampler or the decoder and bring a cost of their own. Under the decoder of B1, the draw of B2 also changes the context of every pixel, which importance weights cannot correct ([[Gradient Variance and Sample-set Bias]]). Model C gains from its context at $K = 4$, loses at $K = 8$ and 16, and only dilutes the sample-set bias of WESS ([[Cost of WESS under the Decoder of Model C]]). The decoupled decoder shows the balance most clearly: at $K = 16$, the decoder alone costs 0.25° against B1 and WESS-IW gains 0.27°, whereas at $K = 4$ the cost is 0.33° and the gain 0.59°. A variant that kept the gain without the cost would clearly beat B1 if the two simply add up, but we observed the gain only under the decoupled decoder.

**Differences close to the noise.** B1 is itself a single training, and its second training is 0.08° less accurate at $K = 16$ and 0.13° more accurate at $K = 4$. Against the average of the two, a check made after seeing the results, Model D + WESS-IW is more accurate by 0.19°, 0.11° and 0.06° at $K = 4$, 8 and 16 (instead of 0.25°, 0.09° and 0.02°), and Model C and Model D remain 0.22° less accurate at $K = 16$, so the conclusion does not depend on the reference.

In our reading, B1 is hard to beat because it brings a small gain without changing how the model is trained. Model D + WESS-IW is the only later variant that makes up for its own cost, and does clearly more only at $K = 4$.

## Distance to the Published Results

All our models are far less accurate on DiLiGenT than the published SDM-UniPS: 7.7°, 6.5° and 6.1° at $K = 4$, 8 and 16 [Ikehata 2023], against 12.38°, 10.53° and 9.78° for Model A, about 1.6 times as much, and 12.18°, 10.30° and 9.52° for our best run, Model D + WESS-IW. Our largest gain over Model A at $K = 16$, 0.26°, is small next to the 3.7° between Model A and the paper.

Our evaluation does not cause this distance. Early in this work, the weights released with the paper [Ikehata 2023, code] reached 6.58° at $K = 8$ and 6.08° at $K = 16$ in our evaluation, on our 100 trials per $K$, and were more accurate than B1 in every trial at $K = 16$. That check decoded pixels in sets of 10,000 instead of 2048, did not run $K = 4$, and did not record our code version, but since it reproduces the paper, the distance comes from the trained models: from the training, from our changes to the network ([[Deviations from the Released Code]] and [[Baseline Correction: the Dead Coarse Branch]]), or, most importantly in our view, from the training data.

Neither the PS-Mix dataset of the paper nor hardware of its size was available to us. The paper trained on 34,921 scenes of PS-Mix, built from 410 3D models with four overlapping ones per sample, lit by an environment, directional or point light, or an environment light with one of the other two, with 3 to 6 images per sample, on four A100 GPUs for about three days. We trained on 3450 objects from hdlong-complexv1, MerlMix and PolarPS, with about 200 3D models by file name and one to three per sample, lit by a mix of three lights or one of the 32 lights of PolarPS, with 10 images per sample, on one RTX 5090 GPU for about 28 hours (Model A). <!-- lint-ok: W02 -->

We did not test which difference matters most, but in the paper, nearly the same network falls from 17.0° to 8.4° on synthetic images under directional light when trained on PS-Mix instead of an earlier dataset that rarely contains such lighting. PS-Mix, like DiLiGenT, has images under a single directional light, which ours lack, in line with the lighting explanation of [[Synthetic against Real Objects]], although this remains an assumption for our models. Our comparisons stay valid, since all models share the data, schedule and evaluation, but they hold at our scale; whether WTConv or WESS-IW would help a model trained like that of the paper, we cannot say.

## Threats to Validity

Five limits concern the comparison as a whole, the most serious first.

**One training per configuration.** Apart from B1, every configuration was trained once, and $\delta$ comes from one pair of trainings at $K = 16$ that already differs by 0.13° at $K = 4$, so a difference slightly above $\delta$ is weak evidence, and the best of thirteen runs likely looks somewhat better than it is. Model D + WESS-IW is a promising variant, not an established improvement over B1.

**Ten real objects.** Our standard errors over the 100 trials describe the variation with the choice of images, not of objects. Over the ten object means, computed after all runs were finished, the gain of B1 over Model A at $K = 16$ is $0.24 \pm 0.22$° instead of $0.24 \pm 0.07$°, too uncertain to say that WTConv would help on other objects, whereas Model D + WESS-IW beats Model D by $0.27 \pm 0.14$°, on nine of the ten objects.

**DiLiGenT guided our decisions.** No model was trained or selected on DiLiGenT, but we built on B1 because it beat Model A there, and trained the shuffled control only after Model D + WESS-IW beat Model D there, so our DiLiGenT results may be slightly optimistic.

**Checks at fixed weights.** The gradient probe did not predict the trained models ([[Pre-training Check of the Decoupled Decoder]]): Model D lost to B1 and WESS-IW helped it, against what the probe found at the weights of B1. We use the probe only to support an explanation.

**Changes that were not separated.** The two blocks of Model C were only tested together ([[Cost of WESS under the Decoder of Model C]]), and the runs with the decoupled decoder were only evaluated along the decoding path of B1 ([[Gain of WESS-IW under the Decoupled Decoder]]).

Taken together, our changes bring small gains over the baseline: WTConv for few extra parameters, and WESS only under the decoupled decoder, where it brings the model back to the accuracy of B1 and beyond it at $K = 4$. These gains are small next to the distance to the published SDM-UniPS, which we attribute mainly to the training data, and a lower error on synthetic data did not reliably mean a lower error on real objects. The next chapter answers our research questions and suggests future work.
