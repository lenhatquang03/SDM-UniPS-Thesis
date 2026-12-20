# C: Carrier Tokens and Deformable Attention <!-- lint-ok: E02 -->

This chapter describes and tests Model C, the third of our modifications to SDM-UniPS, marked 3 in Figure 3.5, and answers Question 3 of [[Research Objectives and Conceptual Framework]]: does context from the dense feature map, read through deformable attention and carrier tokens, make the predicted normals more accurate, and does it reduce the cost of WESS? Model C keeps B1 and changes only the pixel-sampling Transformer. We describe the two added blocks, compare Model C with B1, and test whether WESS costs less under Model C than under B1.

## Motivation: Dense Context for the Drawn Pixels

In B1, a decoded pixel receives spatial context from two sources only (see [[Non-local Interaction with Pixel-sampling Transformer]]): the GLC interpolated at its own position, which covers a few pixels, and the other $m - 1$ drawn pixels, to which it attends. Everything a pixel learns about the rest of the object therefore comes from wherever the other drawn pixels landed. With a uniform draw, they are spread over the object. With WESS, many of them gather around a few creases and highlights, and Chapter 5 found that such a concentrated draw costs accuracy (see [[Shuffled-energy Control]] and [[Results of B2]]).

To give every drawn pixel context that does not depend on the draw, Model C adds two blocks that read the dense GLC, which covers every pixel of the object whatever the draw. A deformable attention block [Xia 2022] lets each drawn pixel read, in each of the $K$ GLC maps, a few points near its own position at learned offsets. Carrier tokens [Hatamizadeh 2024] pool the GLC of fixed windows of the object into a few tokens, which join the drawn pixels in the spatial-axis communication, so that the context of every pixel also covers the parts of the object that the draw missed. We chose deformable attention because its cost does not grow with the area it can reach, and carrier tokens because a few dozen of them can summarize a whole image.

Note that Model C keeps the drawn pixels attending to each other. A first design let them attend only to the carriers, as in the decoder of Perceiver IO [Jaegle 2022]. We rejected it because we wanted Model C to dilute the clusters of a concentrated draw, not to remove the pixel-to-pixel interaction of SDM-UniPS. In hindsight, this was a mistake on our part. We designed Model C before the probe of [[Gradient Variance and Sample-set Bias]] had measured the sample-set bias, and we saw the cost of a concentrated draw as a matter of poor context. As long as the drawn pixels attend to each other, however, the loss of every pixel depends on which other pixels were drawn with it, and a non-uniform draw shifts the expected gradient through term (B) of Equation (5.7). Model C can therefore make term (B) smaller, but it cannot remove it. Chapter 7 returns to the rejected design with a decoder built for that purpose.

The question of this chapter has two parts. If context from the dense feature map matters, Model C trained with the uniform draw of B1 should predict more accurate normals than B1. If the cost of WESS comes from the context that a concentrated draw gives each pixel, the cost should shrink under Model C, which we test by also training Model C with WESS. Note that Model C adds two blocks at once and none of our runs separates them, so any difference belongs to the two blocks together.

## Deformable Pixel Attention and Carrier Tokens

The deformable pixel attention changes the GLC feature that each drawn pixel takes from each image, before the light-axis aggregation, and the carrier tokens change the spatial-axis communication, after it. Each image $k$ has one GLC map $F_k$ of $C$ channels.

### Deformable Pixel Attention

The block lets every drawn pixel read a few points of the GLC map of the same image, near its own position. It follows the deformable attention of DAT [Xia 2022] with one change. In DAT, all queries share one grid of reference points, whereas our queries are the drawn pixels, which change at every step, so we made each pixel its own reference point, as in the decoder of Deformable DETR [Zhu 2021]. We call the result deformable pixel attention. To read several places at once, the block splits the $C$ channels of the map into $G$ groups and lets each group read the map at its own $P$ points, all within a reach of $s$ cells of the pixel, so that the pixel reads $G \times P$ points in total. It runs once for every pair of a drawn pixel $i$ and an image $k$, in the four steps of Figure 6.1.

[FIGURE: Figure/fig_c_deformable.pdf — Deformable pixel attention for one drawn pixel $i$ and one image $k$: the offset network predicts $G \times P$ offsets within $s$ cells of the pixel, each group of channels is read at its own points to form $P$ keys, the query made from the observation and the interpolated feature attends to them, and the result is added to the feature of the pixel; drawn here with $G = 2$ groups of $P = 3$ points.]

**Offsets.** A small convolutional network turns $F_k$ into an offset field, which is read at the position of the pixel and gives one offset for each of $P$ points in each of $G$ groups of channels. With $r_{ikgj}$ the value read for point $j$ of group $g$, the offset is

$$\Delta_{ikgj} = s \tanh\left(r_{ikgj}\right),$$

in cells of the map. Equation (6.1) keeps every point within $s$ cells of the pixel, so $s$ is a ceiling on the reach, and shorter offsets can still be learned.

**Keys.** The $C$ channels of $F_k$ are split into $G$ groups of $C / G$ channels, and group $g$ reads its own channels, by bilinear interpolation, at its own $P$ points $p_i + \Delta_{ikgj}$. Key token $j$ is then the concatenation of the $G$ groups' readings at their point $j$, which gives $P$ tokens $z_{ik1}, \dots, z_{ikP}$ of $C$ values each, as in DAT: the groups decide where each part of the channels is read.

**Attention.** The query is computed from the pixel itself, $q = W_Q \, \mathrm{LN}\left([o_{ik}, f_{ik}]\right)$, where $o_{ik}$ is its raw observation, which is sharper than the interpolated GLC feature $f_{ik}$. The keys $k_{hj}$ and values $v_{hj}$ are projections of the key tokens. With $M$ heads of $C / M$ channels, head $h$ gives key $j$ the weight

$$a_{hj} = \mathrm{softmax}_j\left(\frac{q_h^\top k_{hj}}{\sqrt{C / M}} + b_h\left(\Delta_{ik\,g(h)\,j}\right)\right),$$

where $b_h$ is a learned relative position bias, read at the offset of the key, and $g(h)$ is the group whose offsets head $h$ uses. The output is the sum of the values weighted by Equation (6.2), with the heads concatenated and projected back to $C$ channels.

**Residual and MLP.** The output, and then an MLP, are added to the feature of the pixel. The block therefore only adds context, and every later step receives a tensor of the same shape as in B1.

### Carrier Tokens

The carrier tokens follow the hierarchical attention of FasterViT [Hatamizadeh 2024], in which a few tokens, each summarizing one window of the image, are attended to together with the local tokens. In Model C, the local tokens are the drawn pixels, and the carriers summarize fixed windows of the object, taken from the dense GLC and not from the drawn pixels, as Figure 6.2 shows.

[FIGURE: Figure/fig_c_carriers.pdf — Carrier tokens: on the left, the fixed grid of windows on the DiLiGenT object Bear, with one carrier at the centroid of the foreground pixels of every window that contains the object, and the pixels of one WESS draw; on the right, how the carriers are built from the GLC maps and how one layer of hierarchical attention combines them with the pixel vectors.]

**Windows and pooling.** The image is divided into a fixed grid of $g \times g$ windows, laid over both the GLC map and the image. For image $k$, a $3 \times 3$ convolution is applied to $F_k$, which keeps its size. In each window $w$, the cells $x$ of the convolved map are then averaged, each weighted by its share $\mu_x$ of foreground pixels, i.e. the share of the image pixels covered by the cell that lie inside the mask,

$$c_{wk} = \frac{\sum_{x \in w} \mu_x \left(\mathrm{Conv}_{3 \times 3} \, F_k\right)_x}{\sum_{x \in w} \mu_x}.$$

The weights in Equation (6.3) are needed because the GLC of a background cell is not zero, so a plain average would mix it into every window on the outline of the object. The observations are not convolved; they are averaged over the foreground pixels of the window, at the resolution of the image. A window without foreground is dropped, so an object has $T \le g^2$ carriers.

**Light-axis aggregation and position.** The carriers pass through the same light-axis aggregation as the drawn pixels, with the same weights, so they live in the same space. Since the spatial-axis communication of SDM-UniPS has no positional encoding, Model C adds to every pixel vector and every carrier the output of a two-layer MLP of its position. The position of a carrier is the centroid of the foreground pixels of its window.

**Hierarchical attention.** The spatial-axis communication of B1 is replaced by $L$ layers. With $X^{(l)}$ the vectors of the $m$ pixels drawn by the sampler and $\Gamma^{(l)}$ the $T$ carriers after layer $l$, each layer computes

$$\tilde{\Gamma}^{(l)} = \mathcal{T}_l^{\mathrm{c}}\left(\Gamma^{(l-1)}\right), \qquad \left[X^{(l)}; \Gamma^{(l)}\right] = \mathcal{T}_l^{\mathrm{j}}\left(\left[X^{(l-1)}; \tilde{\Gamma}^{(l)}\right]\right),$$

where $\mathcal{T}_l^{\mathrm{c}}$ and $\mathcal{T}_l^{\mathrm{j}}$ are Transformer blocks like those of the spatial-axis communication. In Equation (6.4), the carriers first exchange information among themselves, and then the pixels and the carriers attend to each other in one joint sequence. The pixel vectors of the last layer go to the prediction head of B1. Note that the carriers also attend to the drawn pixels, so the carriers of the next layer depend on the draw.

Unlike in FasterViT, every pixel attends to all carriers and to all other drawn pixels, not only to the tokens of its own window. FasterViT can restrict the attention because its window attention provides the neighbourhood, a role that the deformable pixel attention plays in Model C. Keeping the drawn pixels in one attention also made Model C differ from B1 by an addition rather than a removal, but it is the choice that keeps the sample-set bias (see [[Motivation: Dense Context for the Drawn Pixels]]). Three smaller parts of FasterViT were changed as well: we did not add the carriers back to the local tokens, we replaced its plain average with the weights of Equation (6.3), and we left out its relative position bias, which would cost far more memory for pixels at arbitrary positions.

## Decoder Integration

Figure 6.3 shows where the two blocks sit in the pixel-sampling Transformer of B1. The deformable pixel attention sits between the interpolation of the GLC and the light-axis aggregation, and the carriers join the drawn pixels after the aggregation. The block reads the GLC map of each image, the only dense map in the decoder. This keeps the keys and the query in the same space and lets the offsets differ from one image to the next. We expected this to let the block follow a shadow that moves with the light, but did not measure whether it does.

[FIGURE: Figure/fig_c_decoder.pdf — The pixel-sampling Transformer of Model C (marker 3), with the shapes for one training sample: the blocks added to B1 are outlined in dashed red; the deformable pixel attention reads the offset field and the GLC of each image, and the carriers pass through the light-axis aggregation of the drawn pixels, with the same weights, before the hierarchical attention.]

**Settings.** The deformable pixel attention uses $G = 4$ groups of $P = 4$ points, 8 heads and a reach of $s = 4$ cells, i.e. 16 pixels. This is the localization of the WESS energy map (see [[Sampler Integration]]), so a pixel that WESS draws next to a crease can read the other side of it. The carriers come from $8 \times 8 = 64$ windows, of which about 35 contain the object. With 2048 drawn pixels, the ratio of drawn pixels to carriers, $32 : 1$, lies between the two ratios of local tokens to carriers that FasterViT [Hatamizadeh 2024] reports: about $12 : 1$ in its models, which use windows of $7 \times 7 = 49$ tokens with $2 \times 2 = 4$ carriers each, and $49 : 1$ in its ablation with a single carrier per window. With 256 carriers, the ratio would be $8 : 1$, more carriers per local token than in the models of FasterViT. We used $L = 2$ layers, as many as the blocks of the spatial-axis communication of B1. None of these values was compared with an alternative, so they are reasoned choices, not tuned ones.

**Evaluation and parameters.** On DiLiGenT, where every pixel is decoded in sets of 2048, the offset field and the first carriers are computed once per trial, while both layers of the hierarchical attention run again for every set, so that one set cannot influence the next. Model C adds 4,055,310 parameters, more than half of them in the carrier self-attention, and has 67,890,845 parameters against 63,835,535 for B1, i.e. 6.4% more.

## Training and Comparison Setup of Model C

We trained Model C twice, from scratch and exactly like B1 (see [[Hardware and Shared Settings]]). The first run, which we call Model C, draws its pixels uniformly, through the code of the B2 sampler with $\lambda = 1$. The second, Model C + WESS, uses the sampler of the main B2 run without importance weights, since these made B2 worse (see [[Importance-weighted B2]]). With B1 and B2, the four runs form a $2 \times 2$ design of decoder and sampler. The first part of the question compares Model C with B1. For the second part, the cost of WESS is B2 minus B1 under the decoder of B1, and Model C + WESS minus Model C under that of Model C. The change of the cost of WESS,

$$\left[(\text{Model C + WESS}) - \text{Model C}\right] - \left[\text{B2} - \text{B1}\right],$$

is computed trial by trial on DiLiGenT, separately at $K = 4$, 8 and 16, and a negative value means that WESS costs less under Model C than under B1. The rule below and its checks use the value at $K = 16$. Note that Equation (6.5) combines four runs, each trained once, so its noise of training is larger than $\delta = 0.08$°. During training, the gradients of the new blocks stayed above zero at every logged step, so no new block stopped learning, and the sampler of Model C + WESS behaved like that of B2.

## Results of Model C

Table 6.1 compares Model C and Model C + WESS with B1. This section asks whether the added context helps on its own.

Table: Results of B1, Model C and Model C + WESS on the synthetic splits and on DiLiGenT (mean over 10 objects × 10 trials), with every MAE in degrees, the best value of each row in bold and, in the last two columns, the paired difference of Model C against B1 and the change of the cost of WESS of Equation (6.5), with their standard errors over the 100 trials (negative means more accurate, or a smaller cost).

| | B1 | Model C | Model C + WESS | Model C $-$ B1 | Change of the cost of WESS, Equation (6.5) |
|---|---|---|---|---|---|
| Validation loss | 0.02733 | 0.02651 | **0.02579** | — | — |
| Validation MAE | 6.409 | **6.286** | 6.293 | — | — |
| Test loss | 0.02560 | 0.02484 | **0.02395** | — | — |
| Test MAE | 6.247 | 6.178 | **6.140** | — | — |
| DiLiGenT, $K = 4$ | 12.43 | **12.16** | 12.27 | $-0.272 \pm 0.101$ | $-0.210 \pm 0.106$ |
| DiLiGenT, $K = 8$ | **10.39** | 10.51 | 10.49 | $+0.119 \pm 0.076$ | $-0.388 \pm 0.091$ |
| DiLiGenT, $K = 16$ | **9.54** | 9.79 | 9.70 | $+0.256 \pm 0.069$ | $-0.514 \pm 0.082$ |

**Synthetic splits.** Model C is more accurate than B1 on all four numbers. Its test MAE is 0.069° lower, more than ten times the difference between the two trainings of B1 (0.004°), and the largest gain on synthetic data of any change so far.

**DiLiGenT.** Model C is less accurate than B1 at $K = 8$ and 16, by $0.256 \pm 0.069$° at $K = 16$, three times the noise threshold. It is more accurate only at $K = 4$, by $0.272 \pm 0.101$°, where the two trainings of B1 already differ by 0.125°, so this gain is about twice the noise of training at that $K$. The difference therefore grows with the number of images, the opposite of the trend of B1 against Model A. At $K = 16$, Model C is as accurate as Model A ($+0.014 \pm 0.070$°), so it gives back the whole advantage that WTConv brought.

**Per object.** Figure 6.4 breaks the difference at $K = 16$ down into the ten objects. Model C is less accurate than B1 on Goblet, Buddha and Reading, by 0.80°, 0.69° and 0.40°, where the noise reference is as accurate as B1 or more accurate, and on Harvest, by 1.39°, of which the noise reference shows 0.81°. It is more accurate on Pot1 and Ball, by 0.95° and 0.51°. Unlike in Chapters 4 and 5, Ball does not drive the mean: without it, a check we made after seeing Figure 6.4, Model C is still less accurate than B1 by $0.341 \pm 0.071$°. We did not examine what the objects on which Model C loses have in common.

[FIGURE: Figure/fig_c_objects.pdf — Paired MAE difference against B1 on each DiLiGenT object at $K = 16$, for Model C and for the noise reference B2 ($\tau = 1$, $\lambda = 1$), with error bars of $\pm$ one paired standard error over the 10 trials and the noise threshold of $\pm 0.08$° shaded (positive means less accurate than B1).]

**Training cost.** The two runs of Model C took about 54.7 and 45.1 hours on different rented machines, against about 33.7 hours for B1.

## Cost of WESS under the Decoder of Model C

Before the training of Model C + WESS had finished, we wrote down the rule for the second part of the question: if the change of the cost of WESS, Equation (6.5), is below $-0.08$° at $K = 16$, Model C relieves the cost of WESS. Under B1, WESS cost $0.418 \pm 0.078$° at $K = 16$ (Table 5.3). Under Model C, it costs nothing, since Model C + WESS is even slightly more accurate than Model C, by $0.096 \pm 0.043$°. The change, $-0.514 \pm 0.082$° (Table 6.1), is more than six times the threshold, so the rule is met, and it has the same sign at every $K$. At $K = 4$ and 8, WESS costs $+0.105 \pm 0.076$° and $-0.021 \pm 0.065$° under Model C. Model C + WESS is also the most accurate run on the synthetic test split. On DiLiGenT, however, it is still less accurate than B1 at $K = 8$ and 16, by $0.098 \pm 0.072$° and $0.160 \pm 0.068$°, and more accurate only at $K = 4$, by $0.167 \pm 0.078$°. WESS therefore no longer harms Model C, but it does not make Model C better than B1 on real objects.

Three checks made after seeing the result narrow the verdict. First, recomputing the change of the cost of WESS at $K = 16$ with the second training of B1 in place of B1 gives $-0.438 \pm 0.081$°, so the result does not depend on the particular training of B1. Second, per object at $K = 16$, WESS costs less under Model C than under B1 on seven of the ten objects, but by more than $\delta$ on only five, and three objects carry most of the change: Ball ($-2.31$°), Harvest ($-1.34$°) and Pot2 ($-0.92$°). On Ball, WESS cost 2.20° under B1 and costs nothing under Model C ($-0.11$°). Without these three objects, the change at $K = 16$ is only $-0.080 \pm 0.047$°, at the noise threshold. Third, Harvest and Pot2 are the objects on which the trainings are least reliable: the two trainings of B1 differ there by about 0.8°, and Model C, trained once, cannot be checked in the same way.

The verdict is therefore narrower than the rule. Equation (6.5) combines four runs trained once, so if each carries a noise of training of about $\delta$, the noise of the change is about $2 \times 0.076 \approx 0.15$°. The run of Model C sat on the poor side of B1 at $K = 16$, and if this run was unlucky, the cost of WESS under Model C looks smaller than it is. Finally, the rule measures accuracy, not the sample-set bias, which we did not probe under Model C. What the four runs support is that the cost of WESS depends on the decoder, as the diagnosis of Chapter 5 led us to expect, but not that the cost is gone for every object or for every training of Model C.

In short, this chapter asked whether context from the dense feature map makes the predicted normals more accurate, and whether it reduces the cost of WESS. Model C is more accurate than B1 on the synthetic test split but less accurate on DiLiGenT at $K = 8$ and 16, by $0.256 \pm 0.069$° at $K = 16$. Under Model C, the cost of WESS changes by $-0.514 \pm 0.082$° and the rule is met, but most of the change comes from three objects. Apart from B1, every configuration was trained once, the two blocks were never tested separately, and their settings were reasoned rather than tuned. Finally, the drawn pixels of Model C still attend to each other, so Model C can at most make term (B) of Equation (5.7) smaller. The next chapter therefore returns to the design that we rejected for Model C and builds a decoder in which the drawn pixels no longer attend to each other.
