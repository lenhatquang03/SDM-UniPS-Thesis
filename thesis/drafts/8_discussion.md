# Discussion

The previous chapters changed one part of SDM-UniPS after another and judged each change on its own. In this chapter, we look at all thirteen runs together. We first place them side by side and weigh the gain of each variant against its cost. We then discuss two observations that no single chapter could explain: gains on synthetic data often do not carry over to real objects, and none of the later variants is clearly more accurate than B1. Finally, we compare our results with those published for SDM-UniPS, and state what limits our conclusions.

## All Variants Side by Side

The previous chapters compared each new model mainly with the model it was built on, which was Model A for B1 and B1 for all the others. Table 8.1 compares all runs with Model A instead, so that it shows what each change brings over the baseline of this thesis. For each of the thirteen runs, the table gives the MAE on the synthetic test split and the paired difference from Model A on DiLiGenT at $K = 4$, 8 and 16, where a negative difference means that the run is more accurate than Model A. Model A itself has a mean MAE of 12.38°, 10.53° and 9.78° on DiLiGenT at the three values of $K$, and the mean MAE of every other run is given in [[Per-Object DiLiGenT Results]].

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

On DiLiGenT, our best runs improve on Model A, but only by a small amount. Model D + WESS-IW is the only run that is more accurate than Model A by more than the noise threshold $\delta = 0.08$° at all three values of $K$, and its gain at $K = 16$, 0.26°, is about 3% of the error of Model A. At $K = 4$, its gain of 0.19° is less certain, since the two trainings of the B1 configuration already differ by 0.13° there. B1 reaches nearly the same gain at $K = 16$ with a much simpler change, and so does, to a lesser extent, its second training, B2 ($\tau = 1$, $\lambda = 1$), but neither of them is clearly better than Model A at $K = 4$. Model C behaves in the opposite way: it has the largest gain of all runs at $K = 4$ and none at $K = 8$ and 16. At the other end of the table, B2, B2 ($\tau = 0.5$, $\lambda = 0.25$) and B2-IW are less accurate than Model A at every $K$, so drawing the pixels by their energy under the decoder of B1 can cost more than WTConv gains. Note that the gains at $K = 16$ depend strongly on Ball. Without this object, the difference from Model A shrinks to $-0.02 \pm 0.06$° for Model D + WESS-IW and to $-0.12 \pm 0.07$° for B1.

The synthetic test split orders the runs differently. Model C + WESS has the lowest test MAE, followed by Model C, Model D and B2 ($\tau = 2$, $\lambda = 0.25$), and none of these four is the best run on DiLiGenT at $K = 8$ or 16. Figure 8.1 shows this disagreement with B1 as the reference, since B1 is the model that the later variants were meant to improve. A run in the lower left quarter of a panel is more accurate than B1 on both kinds of data, and a run in the upper left quarter is more accurate on the synthetic test split but less accurate on DiLiGenT.

[FIGURE: Figure/fig_all_transfer.pdf — Difference from B1 in synthetic test MAE and in DiLiGenT MAE at (a) $K = 4$ and (b) $K = 16$ for the other twelve runs. Error bars show $\pm$ one paired standard error over 100 trials, and white markers denote runs with importance weights.]

Model D + WESS-IW is the only run that improves on B1 in both panels. Its test MAE is practically that of B1 (6.242° against 6.247°), and it is the only one of the twelve runs whose mean MAE on DiLiGenT is lower than that of B1 at all three values of $K$, by 0.25° at $K = 4$, 0.09° at $K = 8$ and 0.02° at $K = 16$. At $K = 4$, the gain is twice the difference of 0.13° between the two trainings of the B1 configuration, at $K = 8$ it is just above the noise threshold, and at $K = 16$ it is too small to count, so there the two models are equally accurate. The gain at $K = 4$ also comes mostly from Ball: without this object, a check that we made after seeing the results, it shrinks to $0.06 \pm 0.06$°, below the noise threshold. This result was obtained with a single setting of the sampler, $\tau = 1$ and $\lambda = 0.25$, which we took over from B2 without tuning it for the decoupled decoder. Under the decoder of B1, the choice of $\tau$ and $\lambda$ mattered: at $K = 16$, raising $\tau$ from 1 to 2 reduced the loss of B2 against B1 from 0.42° to 0.27°, and setting $\lambda$ to 0 reduced it to 0.13°. Tuning $\tau$ and $\lambda$ for Model D + WESS-IW, with no further change to the model, is therefore a simple next step that could improve on B1 more clearly.

The other runs that gain on the synthetic test split do not keep this gain on DiLiGenT. At $K = 16$, the four runs with the lowest test MAE all lie in the upper left quarter, where the marker of Model D, i.e. the decoupled decoder with a uniform draw, nearly covers that of B2 ($\tau = 2$, $\lambda = 0.25$). Their test MAE is lower than that of B1 by 0.041° to 0.106°, whereas the two trainings of the B1 configuration differ by only about 0.004°, and yet they are less accurate than B1 on DiLiGenT by 0.16° to 0.27°. At $K = 4$, the two runs of Model C are more accurate than B1 on both kinds of data, so for Model C the disagreement appears only when more images are given. The synthetic test split is not useless as a guide, because the three runs with the highest test MAE, B2 ($\tau = 0.5$, $\lambda = 0.25$), B2 ($\tau = 1$, $\lambda = 0$) and B2-IW, are also less accurate than B1 on DiLiGenT at every $K$. In our experiments, it therefore identified the runs that were clearly worse, but a small gain on it did not predict a gain on DiLiGenT.

## Cost against Gain

The gains of Table 8.1 do not all come at the same price. Table 8.2 lists what each variant adds to Model A, separately for training and for evaluation, because some of our changes exist only during training and leave the network that is used afterwards as it was. We compare the variants by their parameters and by the work they add, and not by their training times, which are only approximate (see [[Hardware and Shared Settings]]).

Table: Number of parameters of each variant, with the increase over Model A, and the work that each variant adds to Model A in training and at evaluation.

| Variant | Parameters | Added in training | Added at evaluation |
|---|---|---|---|
| Model A | 62.76M | none | none |
| B1 | 63.84M (+1.7%) | wavelet transforms in the 18 backbone blocks | same as in training |
| B2, B2-IW | 63.84M (+1.7%) | as B1, and the energy map and the draw of WESS | as B1 |
| Model C | 67.89M (+8.2%) | as B1, and the deformable pixel attention and the carrier tokens | same as in training |
| Model D | 63.84M (+1.7%) | as B1, and a context set of 2048 pixels next to the queries | as B1 |

B1 offers the best balance between simplicity and gain. It replaces one layer type in the backbone, adds 1.7% more parameters, and gives almost the whole gain over Model A that we reached at $K = 16$. WESS alone is cheap, but under the decoder of B1 it has no gain to set against its cost, since none of the B2 runs that draw by the energy is more accurate than B1 on DiLiGenT at any $K$.

Model C is the most expensive variant, and on DiLiGenT it improves on B1 only at $K = 4$. Its two new blocks add 4.1M parameters to B1 and also have to run at evaluation. In return, Model C has a lower test MAE than B1, but it is less accurate than B1 on DiLiGenT at $K = 8$ and 16. A similar gain at $K = 4$ can be had for less: there, Model C and Model D + WESS-IW differ by only $0.02 \pm 0.07$°, and at $K = 8$ and 16 Model D + WESS-IW is the more accurate of the two, by $0.21 \pm 0.06$° and $0.27 \pm 0.06$°.

Model D + WESS-IW costs more than B1 only in training. Each training step processes the context set in addition to the queries, but at evaluation the model has the same layers, the same number of parameters and the same decoding path as B1 ([[Parameters and Evaluation Path of Model D]]), so a user of the trained model pays nothing more than for B1. If only a few images of an object are available, we would therefore choose Model D + WESS-IW, although its gain over B1 at $K = 4$ comes mostly from one object, Ball. With 16 images, B1 is equally accurate and simpler to train.

## Synthetic against Real Objects

Four of our runs are more accurate than B1 on the synthetic test split but less accurate than B1 on DiLiGenT at $K = 16$: Model C, Model C + WESS, Model D and B2 ($\tau = 2$, $\lambda = 0.25$). We did not measure how the images of the two kinds of data differ, and no run of ours changes the training data, so we cannot prove where this disagreement comes from. The two kinds of data differ in three known respects, the objects, the lighting and the number of images, and our results speak more for some of them than for others.

**Objects.** The synthetic test split is closer to the training data than its name suggests. The pool was split by object, i.e. by combination of shape and material or by placement (see [[Object Pool and Splits]]), and most shapes occur in several objects. Going by the file names, every shape in 430 of the 431 test objects also appears in the training split, with another material, in another placement or next to other shapes. The test split therefore mostly measures how well a model handles known shapes under new conditions, whereas the ten objects of DiLiGenT are real and come from none of the training datasets. A change that fits the training shapes more closely can lower the test MAE without helping on new objects. This explanation would suit Model C, which has the largest decoder, but it is less obvious for Model D and B2 ($\tau = 2$, $\lambda = 0.25$), which have exactly as many parameters as B1.

**Lighting.** In hdlong-complexv1 and MerlMix, every input image is a mix of a point, a directional and an environment light, so a region that one light leaves dark can still be lit by another. In DiLiGenT, every image is taken under a single directional light, under which we expect harder shadows and stronger highlights. Reading, the object with strong self-shadows and highlights in Figure 3.4, fits this explanation: at $K = 16$, the four runs are less accurate than B1 on it by 0.34° to 0.62°, while the second training of the B1 configuration equals B1. One object is not enough to confirm the explanation, however, and PolarPS, which makes up about half of the training objects, is not mixed in this way.

**Number of images.** All models were trained and tested on synthetic data with $K = 10$ images, and DiLiGenT is evaluated with 4, 8 and 16. This difference alone cannot explain the disagreement, because the four runs are less accurate than B1 on both sides of $K = 10$, by 0.10° to 0.33° at $K = 8$ and by 0.16° to 0.27° at $K = 16$. The number of images does matter for Model C, which is more accurate than B1 at $K = 4$. A possible reason is that the context from the dense feature map helps most when a pixel has few observations of its own, and adds little once more images are given. This would explain why the gain disappears as $K$ grows, but not why it turns into a loss.

Model C shows the disagreement in one direction: compared with B1, it lowers the test MAE by 0.069° but raises the error on the real objects by 0.12° at $K = 8$ and 0.26° at $K = 16$. The disagreement also works in the other direction. Model D + WESS-IW has a test MAE 0.038° higher than Model D, which draws its pixels uniformly, but on DiLiGenT it is more accurate than Model D by 0.59° at $K = 4$, 0.42° at $K = 8$ and 0.27° at $K = 16$. Had we chosen between these two models by the synthetic test split, we would have kept the one that is less accurate on real objects.

In contrast to the order of the models, the order of the objects hardly changes from one run to another. At $K = 16$, the rank correlation between the per-object errors of any two of the thirteen runs is at least 0.90. Averaged over the runs, the error ranges from 5.8° on Ball to 19.6° on Harvest, whereas the mean errors of the best and the worst run differ by only 0.79°. What makes an object difficult is therefore largely shared by all our models, and none of our changes to the backbone, the sampler or the decoder removed it. For a future comparison of such small changes, we would draw two lessons: the test objects should have shapes that do not occur in training, and a gain on synthetic data should count only once it is confirmed on real objects.

## Why No Later Variant Clearly Beats B1

B1 was the first of our changes, and every later variant was built on it. Nevertheless, only Model D + WESS-IW reaches its accuracy on DiLiGenT at $K = 16$, and none of the variants clearly exceeds it there. Our results point to two reasons: what the later variants gain is offset by what they lose elsewhere, and the differences that remain are about as small as the noise of training.

**Gains and losses that cancel.** B1 changes only how the backbone filters the images. Its pixels are still drawn uniformly and decoded together in training as they are at evaluation, so the change does not disturb how the model is trained. The later variants change the sampler or the decoder, and most of them bring a cost of their own. B2 draws more pixels where the energy is high, but under the decoder of B1 such a draw also changes the context of every pixel, which importance weights cannot correct ([[Gradient Variance and Sample-set Bias]]). Model C gives every pixel more context, and gains from it at $K = 4$, but loses at $K = 8$ and 16, for reasons that we could only narrow down in [[Synthetic against Real Objects]]. Model C also does not remove the sample-set bias that WESS causes. Its drawn pixels still attend to each other, so the added context can only dilute the influence of the draw, not take it away ([[Scope of the Verdict]]).

The decoupled decoder shows the balance most clearly, because we trained it with and without WESS-IW. At $K = 16$, the decoder alone makes the model less accurate than B1 by 0.25°, and WESS-IW then makes it more accurate by 0.27°, so almost nothing is left of the gain. At $K = 4$, the loss is 0.33° and the gain 0.59°, so Model D + WESS-IW is ahead of B1 by 0.25°. The gain of WESS-IW thus shrinks faster with the number of images than the loss of the decoder. A variant that kept the gain of WESS-IW without the loss of the decoupled decoder would be clearly more accurate than B1 if the two effects simply add up, but we do not know whether they can be separated, since we observed this gain only under the decoupled decoder.

**Differences close to the noise.** B1 is itself a single training, and its result contains some luck. The second training of the same configuration, B2 ($\tau = 1$, $\lambda = 1$), is less accurate than B1 by 0.08° at $K = 16$ and more accurate by 0.13° at $K = 4$. To see how much our conclusion depends on this, we also compared the later variants with the average of the two trainings, a check that we made after seeing the results. Model D + WESS-IW is then more accurate by 0.19°, 0.11° and 0.06° at $K = 4$, 8 and 16, instead of 0.25°, 0.09° and 0.02°. It remains ahead at every $K$, but its gain at $K = 16$ is still below the noise threshold. Model C and Model D remain less accurate at $K = 16$, by 0.22° each. The conclusion therefore does not depend on which of the two trainings we take as the reference.

In our reading, B1 is hard to beat not because WTConv brings a large gain, but because it brings a small one without changing how the model is trained. Model D + WESS-IW is the only later variant that makes up for its own cost, and it does noticeably more than that only at $K = 4$.

## Distance to the Published Results

All our models are far less accurate on DiLiGenT than the results published for SDM-UniPS. The paper [Ikehata 2023] reports a mean MAE of 7.7°, 6.5° and 6.1° at $K = 4$, 8 and 16, whereas Model A reaches 12.38°, 10.53° and 9.78°, about 1.6 times as much, and the best of our runs, Model D + WESS-IW, reaches 12.18°, 10.30° and 9.52°. The largest gain that we report over Model A at $K = 16$, 0.26°, is small next to the distance of 3.7° between Model A and the paper.

Our evaluation does not cause this distance. At an early stage of this work, we ran the weights released with the paper [Ikehata 2023, code] through our own evaluation, to check that our inference pipeline works as expected. They reached 6.58° at $K = 8$ and 6.08° at $K = 16$, close to the published values. The evaluation used the same 100 trials per $K$ as our runs, and at $K = 16$ the released weights are more accurate than B1 in every one of them. Two details of this check differ from our other evaluations: the pixels were decoded in sets of 10,000 instead of 2048, and $K = 4$ was not run. We also did not record the exact version of our code. Since the check reproduces the published results, however, the distance has to come from the trained models and not from how they are measured. Besides the training itself and our changes to the network ([[Deviations from the Released Code]] and [[Baseline Correction: the Dead Coarse Branch]]), it must come from the training data, which we consider the most important of the three and discuss next.

Table 8.3 compares the training of the paper with ours. Only the trained weights were published with the code, and neither the PS-Mix dataset of the paper nor hardware of the same size was available to us, so we trained on other datasets and on a smaller scale.

Table: Training of SDM-UniPS as reported in the paper [Ikehata 2023] and in this thesis.

| | Paper | This thesis |
|---|---|---|
| Data | PS-Mix, 34,921 scenes | hdlong-complexv1, MerlMix and PolarPS, 3450 objects <!-- lint-ok: W02 --> |
| 3D models | 410, four overlapping ones per sample | about 200 by file name, one to three per sample |
| Lighting | environment, directional or point light, or environment light with one of the other two | mix of a point, a directional and an environment light, or one of the 32 lights of PolarPS |
| Images | 3 to 6 per sample, chosen at random | 10 per sample |
| Hardware | four A100 GPUs, about three days | one RTX 5090 GPU, about 28 hours (Model A) |

We did not test which of these differences matters most, but the paper itself suggests that the training data matter a great deal. It compares the earlier universal network, trained on an earlier dataset, with a baseline that is nearly the same network but trained on PS-Mix. On synthetic test images under directional light, the error falls from 17.0° to 8.4°, and the author names the bias of the earlier dataset, which rarely contains such lighting, as one of the main reasons for the weakness of the earlier network. PS-Mix contains images under a single directional light, like those of DiLiGenT, whereas the images from hdlong-complexv1 and MerlMix always mix three lights. This agrees with the lighting explanation of [[Synthetic against Real Objects]], but it remains an assumption for our models.

For the conclusions of this thesis, the distance has two consequences. The comparisons between our models stay valid, because all of them share the same data, schedule and evaluation. However, they hold for models trained on our scale. Whether WTConv or WESS-IW would bring the same gain to a model that is trained like that of the paper, and that already makes much smaller errors, we cannot say.

## Threats to Validity

Five limits concern our comparison as a whole, the most serious ones first.

**One training per configuration.** Apart from B1, every configuration was trained once. The noise threshold $\delta = 0.08$° comes from a single pair of trainings at $K = 16$, and the same pair already differs by 0.13° at $K = 4$, so a difference slightly above $\delta$ is weak evidence. In addition, the best of thirteen runs is likely to look somewhat better than it is. Model D + WESS-IW should therefore be read as a promising variant and not as an established improvement over B1.

**Ten real objects.** DiLiGenT has only ten objects, and the standard errors in this thesis are computed over the 100 trials. They describe how much a difference varies with the choice of images, but not with the choice of objects. After all runs were finished, we therefore also computed the standard error over the mean differences of the ten objects. At $K = 16$, the gain of B1 over Model A is then $0.24 \pm 0.22$° instead of $0.24 \pm 0.07$°, so ten objects are too few to say that WTConv would help on other objects as well. The gain of WESS-IW under the decoupled decoder is more robust: Model D + WESS-IW is more accurate than Model D by $0.27 \pm 0.14$°, and on nine of the ten objects.

**DiLiGenT guided our decisions.** No model was trained on DiLiGenT, and no weights were selected with it. However, we built the later variants on B1 because B1 was more accurate than Model A on DiLiGenT, and we trained the shuffled control only after Model D + WESS-IW had turned out better than Model D there. Our results on DiLiGenT may therefore be slightly optimistic.

**Checks at fixed weights.** The gradient probe did not predict the results of the trained models. At the weights of B1, a uniform draw gave the same expected gradient under both decoders, and WESS-IW did not reduce the gradient noise ([[Pre-training Check of the Decoupled Decoder]]). Nevertheless, Model D was less accurate than B1 after training, and WESS-IW helped it. We therefore use the probe only to support an explanation.

**Changes that were not separated.** The two blocks of Model C were only tested together ([[Scope of the Verdict]]), and the runs with the decoupled decoder were only evaluated along the decoding path of B1 ([[Scope of the Gain and Placement Rules]]).

Taken together, our changes bring small gains over the baseline. WTConv gives one for few extra parameters, and WESS clearly helps only under the decoupled decoder, where it brings the model back to the accuracy of B1 and beyond it at $K = 4$. These gains are small next to the distance to the published SDM-UniPS, which we attribute mainly to the training data, and a lower error on synthetic data did not reliably mean a lower error on real objects. The next chapter closes the thesis with the answers to our research questions and suggestions for future work.
