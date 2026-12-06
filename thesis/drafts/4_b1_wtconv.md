# B1: Wavelet Convolution Backbone

This chapter describes and tests B1, the first of our modifications to SDM-UniPS, marked 1 in Figure 3.5. B1 replaces the $7 \times 7$ depthwise convolution in each of the 18 ConvNeXt blocks of the backbone with a wavelet convolution (WTConv) [Finder 2024] and leaves every other part of Model A unchanged. We first explain why the depthwise convolution is worth replacing, and then describe how a WTConv layer works at a high level. Next, we fit the layer into the backbone with the real tensor shapes, explain the number of cascade levels of each stage and the parameter count, and describe how B1 was trained and compared with Model A. Finally, we report the results on the synthetic test split and on DiLiGenT, where a second training of the B1 configuration serves as the noise reference, together with the training cost. In short, B1 is more accurate than Model A on DiLiGenT at $K = 16$ by more than the noise of training, and the second B1's training reproduces this.

## Motivation: From Depthwise to Wavelet Convolution

In photometric stereo, the normal of a surface point is read from how its brightness changes. Since SDM-UniPS knows neither the light directions nor the material of the object, it has two sources of such changes: how the same pixel changes across the $K$ images, and how the intensity changes between neighbouring pixels of one image, for example the gradual shading over a curved surface, the edge of a specular highlight or the boundary of a cast shadow. The second kind is local and therefore sits in the high-frequency components of the image. As a result, a backbone that smooths these components away also loses part of the information that the normals depend on.

In the ConvNeXt-T backbone of SDM-UniPS, the only layer that looks at neighbouring cells is the $7 \times 7$ depthwise convolution at the start of each of its 18 blocks (see [[Scale-invariant Spatial-light Feature Encoder]]). Each channel has a single $7 \times 7$ kernel, whose 49 weights have to gather context from the whole window and keep the fine changes at the same time, because the same weights are applied to every frequency in the window. A kernel that averages over its window to gather context therefore smooths the fine changes as well. Making the kernel larger does not help either: it widens the window that is averaged, its cost grows with the square of its size, and ConvNeXt stopped at $7 \times 7$ because larger kernels no longer improved its accuracy [Liu 2022].

To get around this, we replaced the depthwise convolution of every block with a wavelet convolution (WTConv) [Finder 2024], and call the resulting model B1. WTConv first splits the feature map into frequency bands with the Haar wavelet transform, then filters each band with its own small kernel, and repeats the split on a half-resolution copy of the map to cover a larger area. We chose it for two reasons. First, the low and the high frequencies are filtered by different kernels, so gathering context in the low band no longer smooths the detail bands. Second, it was designed as a drop-in replacement for depthwise convolutions, with the same input and output shapes, so every other part of Model A stays exactly as it is and any difference between the two models comes from this one operator.

This chapter therefore asks whether gathering context and keeping fine detail can be separated in the backbone, and whether SDM-UniPS predicts better normals when they are. In Model A, a kernel can only cover a larger area by averaging more of the detail away. In B1, the context is gathered in the low band while the detail bands are filtered on their own, so if this separation matters for photometric stereo, B1 should predict more accurate normals than Model A, on the synthetic test split and on the real objects of DiLiGenT. Note that a better accuracy would support this explanation but would not prove it, since we did not measure what the trained kernels of either model actually filter.

## Wavelet Convolution

We implemented WTConv ourselves, following the design of Finder et al. [Finder 2024] with the Haar wavelet, the simplest wavelet basis. Like the depthwise convolution it replaces, a WTConv layer keeps the shape of its input. Inside the layer, the input goes through four steps: (i) the Haar transform splits it into four sub-bands at half the resolution, (ii) every sub-band is filtered by its own small kernel, (iii) the low-frequency sub-band is split again, down to $\ell$ levels, and (iv) the levels are folded back with the inverse transform and added to a full-resolution convolution of the input. Figure 4.1 shows these steps for a layer with two levels. The steps below use symbols only for generality; [[Tensor Shapes in a Stage-1 Layer]] gives them concrete values, step by step, for one layer of the backbone, together with its number of parameters.

[FIGURE: Figure/fig_wtconv.pdf — One WTConv layer drawn with two levels: Haar transform into the LL, LH, HL and HH sub-bands, one $5 \times 5$ depthwise kernel and gain per sub-band, the cascade on the unfiltered LL band, the inverse transforms, and the full-resolution base convolution.]

**Haar transform.** *Input:* $(C, H, W)$. *Output:* $(C, 4, H/2, W/2)$.

The Haar transform cuts every channel into non-overlapping $2 \times 2$ blocks and replaces each block with four numbers, one for each of the filters

$$\begin{aligned} f_{LL} &= \frac{1}{2}\begin{pmatrix} 1 & 1 \\ 1 & 1 \end{pmatrix}, & f_{LH} &= \frac{1}{2}\begin{pmatrix} 1 & -1 \\ 1 & -1 \end{pmatrix}, \\ f_{HL} &= \frac{1}{2}\begin{pmatrix} 1 & 1 \\ -1 & -1 \end{pmatrix}, & f_{HH} &= \frac{1}{2}\begin{pmatrix} 1 & -1 \\ -1 & 1 \end{pmatrix}. \end{aligned}$$

The LL output is a scaled average of the block, i.e. its low-frequency content. In contrast, the LH, HL and HH outputs are differences between the left and the right column of the block, between its top and bottom row, and between its two diagonals respectively. They hold the high-frequency content in three directions, which is where the shading changes of [[Motivation: From Depthwise to Wavelet Convolution]] end up. In practice, the Haar transform is simply an ordinary 2D convolution whose kernels are the four Haar filters above. Each channel is convolved with the four $2 \times 2$ kernels separately, and the stride of 2 moves the kernels by a whole block at a time, so the blocks do not overlap. Without padding, the stride of 2 halves the resolution of the output sub-bands. A $(C, H, W)$ input therefore becomes four sub-bands of shape $(C, H/2, W/2)$, stacked as $(C, 4, H/2, W/2)$. Unlike the kernels of every other convolution in the network, these four kernels are fixed and never learned, which keeps the split into frequency bands the same throughout training. Since the four filters are orthonormal, the transform loses nothing: the transposed convolution with the same kernels and stride, the inverse transform, gives back the input exactly.

**Filtering the sub-bands.** *Input:* $(C, 4, H/2, W/2)$. *Output:* $(C, 4, H/2, W/2)$.

Each of the $4C$ sub-band channels is filtered by its own $5 \times 5$ depthwise kernel, so within one channel of the input, the LL, LH, HL and HH bands get four different kernels. This is the step where the low and the high frequencies are separated: the LL kernel can average over its window to gather context, while the kernels of the three detail bands are free to keep or sharpen the differences. Each filtered sub-band channel is then multiplied by a learned gain, which starts at 0.1. As a result, at the start of training the layer behaves almost like its base convolution, described below, and the wavelet part only grows if training finds it useful.

**Cascade.** *Input:* the LL band of level $i - 1$, $(C, H/2^{i-1}, W/2^{i-1})$. *Output:* the sub-bands of level $i$, $(C, 4, H/2^i, W/2^i)$.

The split is repeated on the LL band, $\ell$ times in total, and each level works at half the resolution of the level above. Note that each level splits the LL band *before* it is filtered, i.e. the raw low-frequency content of the input itself, so every level sees the input in its own frequency range [Finder 2024]. We call the receptive field of a kernel the width of the window of input cells that one of its outputs depends on, counted in cells of the layer's input: it is $k$ cells for a plain $k \times k$ kernel. Since one cell of level $i$ stands for a block of $2^i \times 2^i$ cells of the input, a $5 \times 5$ kernel at level $i$ has a receptive field of $5 \cdot 2^i$ cells. If we were to use a plain depthwise convolution instead of WTConv and wanted the same receptive field as level $\ell$, its kernel would have to be $5 \cdot 2^\ell$ cells wide, i.e. it would need $(5 \cdot 2^\ell)^2$ weights per channel. A WTConv layer with $\ell$ levels obtains this receptive field with $25 + 100\ell$ weights per channel: 25 for the base convolution, described below, and $4 \times 25$ for the four sub-band kernels of each level. For $\ell = 3$, for example, the plain depthwise convolution would need a $40 \times 40$ kernel with 1600 weights per channel, whereas the WTConv layer uses 325.

**Synthesis.** *Input:* the filtered sub-bands of all levels and the layer input. *Output:* $(C, H, W)$.

The levels are folded back from the coarsest one. The inverse transform turns the four filtered sub-bands of level $\ell$ into one map at the resolution of level $\ell - 1$, this map is added to the filtered LL band of level $\ell - 1$, and the sum is inverse-transformed together with the filtered detail bands of that level, and so on up to the full resolution. Finally, the result is added to the base convolution: a $5 \times 5$ depthwise convolution of the input itself at full resolution, with a bias and a learned gain that starts at 1.0. This way, if all wavelet gains were zero, the layer would simply be a plain $5 \times 5$ depthwise convolution, i.e. a smaller kernel than the $7 \times 7$ of Model A.

Writing $\mathrm{WT}$ and $\mathrm{IWT}$ for the Haar transform and its inverse, $L^{(i)}$ and $D^{(i)}$ for the LL band and the three detail bands of level $i$, $\mathrm{DW}_i$ for the $5 \times 5$ depthwise convolution of level $i$ and $s_i$ for its gains, the whole layer computes

$$\begin{aligned} \left[L^{(i)}, D^{(i)}\right] &= \mathrm{WT}\left(L^{(i-1)}\right), \quad L^{(0)} = x, \\ \left[\hat{L}^{(i)}, \hat{D}^{(i)}\right] &= s_i \odot \mathrm{DW}_i\left(\left[L^{(i)}, D^{(i)}\right]\right), \\ Y^{(i)} &= \mathrm{IWT}\left(\left[\hat{L}^{(i)} + Y^{(i+1)}, \hat{D}^{(i)}\right]\right), \quad Y^{(\ell + 1)} = 0, \\ y &= s_0 \odot \mathrm{DW}_0(x) + Y^{(1)}, \end{aligned}$$

for $i = 1, \dots, \ell$, where $x$ is the input, $y$ the output and $\odot$ a per-channel product. The first line is the cascade on the unfiltered LL band, the second the filtering of all four sub-bands, the third the synthesis, and the last the base convolution.

**Parameters.** The base convolution has $25C$ weights, $C$ biases and $C$ gains, and every level adds $4 \times 25C$ weights and $4C$ gains. A WTConv layer with $\ell$ levels therefore has $(27 + 104\ell)\,C$ parameters, against $50C$ for the $7 \times 7$ depthwise convolution of Model A with its bias. With $\ell = 3$ this is $339C$, almost seven times as many.

## Backbone Integration

We fitted WTConv into the backbone as a drop-in replacement for the original $7 \times 7$ depthwise convolution: in each of the 18 ConvNeXt blocks, the depthwise convolution was replaced with one WTConv layer, and nothing else in the block or in the rest of the network was changed. Figure 4.2 shows where the layer sits in the backbone and in a block, with the real tensor shapes.

[FIGURE: Figure/fig_b1_backbone.pdf — The ConvNeXt-T backbone of B1 and one of its blocks, in which the WTConv layer replaces the $7 \times 7$ depthwise convolution of Model A, with the shapes per canonical tensor for a block of stage 1.]

### Tensor Shapes in a Stage-1 Layer

We now give the steps of [[Wavelet Convolution]] concrete values for one WTConv layer of stage 1, for one sample on the spatial-splitting path. This layer has $C = 96$, $H = W = 64$ and $\ell = 3$ cascade levels, a number chosen in [[Number of Cascade Levels per Stage]]. Figure 4.1 draws two of its three levels. On the downsampling path, $4K$ becomes $K$ in every shape and nothing else changes, and the layers of the other stages have the shapes listed in Table 4.1.

*Input:* $(4K, 96, 64, 64)$, the output of the stem. *Output:* $(4K, 96, 64, 64)$, the input of the LayerNorm of the same block.

Since WTConv returns the shape it receives, the four stage feature maps of B1 have the same shapes as those of Model A (Table 3.4), and every component after the backbone receives tensors of the same shapes as before.

**Haar transform.** *Input:* $(4K, 96, 64, 64)$. *Output:* $(4K, 96, 4, 32, 32)$.

The transform is one convolution with $4 \times 96 = 384$ output channels, in which each of the 96 channels is convolved with the four Haar kernels with a stride of 2. Its result, of shape $(4K, 384, 32, 32)$, is reshaped to $(4K, 96, 4, 32, 32)$, so that the four sub-bands of each channel sit together, as in the green $2 \times 2$ grid of level 1 in Figure 4.1.

**Filtering the sub-bands.** *Input:* $(4K, 96, 4, 32, 32)$. *Output:* $(4K, 96, 4, 32, 32)$.

The sub-bands are viewed again as $(4K, 384, 32, 32)$, filtered by 384 separate $5 \times 5$ kernels and multiplied by 384 gains, which gives the orange grid of level 1 in Figure 4.1.

**Cascade.** *Input:* the unfiltered LL band of level 1, $(4K, 96, 32, 32)$. *Output:* the sub-bands $(4K, 96, 4, 16, 16)$ of level 2 and $(4K, 96, 4, 8, 8)$ of level 3.

The unfiltered LL band of level 1 is split into the sub-bands of level 2, $(4K, 96, 4, 16, 16)$, which form the lower row of Figure 4.1. The unfiltered LL band of level 2, $(4K, 96, 16, 16)$, is then split once more into the sub-bands of level 3, $(4K, 96, 4, 8, 8)$ in a similar fashion. The sub-bands of both levels are filtered in the same way as those of level 1 and keep their shapes.

**Synthesis.** *Input:* the filtered sub-bands of all levels and the layer input. *Output:* $(4K, 96, 64, 64)$.

The inverse transform turns the filtered sub-bands of level 3, $(4K, 96, 4, 8, 8)$, into a map of shape $(4K, 96, 16, 16)$, which is added to the filtered LL band of level 2. Together with the filtered detail bands of level 2, of shape $(4K, 96, 3, 16, 16)$, the sum forms $(4K, 96, 4, 16, 16)$ again and is inverse-transformed to $(4K, 96, 32, 32)$. The same step at level 1, the right part of Figure 4.1, gives $(4K, 96, 64, 64)$. Finally, the base convolution, the upper path of Figure 4.1, turns the layer input into a map of the same shape, and the two maps are added. The sum is the output of the layer, which goes to the LayerNorm of the block (Figure 4.2).

**Parameters.** This stage-1 layer has $(27 + 104 \times 3) \times 96 = 32{,}544$ parameters, whereas the $7 \times 7$ depthwise convolution it replaces has $50 \times 96 = 4800$. Over the whole backbone, the difference between a WTConv layer and the $7 \times 7$ depthwise convolution, $(27 + 104\ell)\,C - 50C$ per block with the numbers of cascade levels of Table 4.1, adds up to 83,232 parameters in stage 1, 166,464 in stage 2, 639,360 in stage 3 and 186,624 in stage 4, i.e. 1,075,680 in total. Stage 3 contributes most because it has nine blocks. B1 therefore has 63,835,535 parameters against 62,759,855 for Model A, 1.7% more, as reported by the training logs of the two runs.

### Number of Cascade Levels per Stage

Since the backbone always receives $256 \times 256$ canonical tensors, the stage feature maps always have the same size, from $64 \times 64$ cells in stage 1 down to $8 \times 8$ cells in stage 4 (Table 3.4). The number of cascade levels $\ell$ of each stage could therefore be fixed when the network is built. Each cascade level halves the size of the sub-bands, so a deeper cascade gives a larger receptive field but also smaller sub-bands at its last level. A small sub-band wastes the $5 \times 5$ kernel that filters it, because the kernel window is centred on one cell and extends two cells on each side, and every position of the window outside the sub-band falls on zero padding. On a $4 \times 4$ sub-band, the window still covers between 9 and 16 real values, whereas on a $1 \times 1$ sub-band only 1, so that 24 of its 25 weights never affect the output. We therefore stopped the cascade before its sub-bands became smaller than $4 \times 4$, and used at most three levels. This rule gives the number of cascade levels of each stage: (i) in stage 1, three levels give sub-bands of $32 \times 32$, $16 \times 16$ and $8 \times 8$, so $\ell = 3$, the maximum; (ii) in stage 2, three levels give $16 \times 16$, $8 \times 8$ and $4 \times 4$, so $\ell = 3$; (iii) in stage 3, two levels give $8 \times 8$ and $4 \times 4$, while a third level would give $2 \times 2$, so $\ell = 2$; and (iv) in stage 4, one level gives $4 \times 4$, while a second level would give $2 \times 2$, so $\ell = 1$. This is why the four stages of B1 use 3, 3, 2 and 1 cascade levels (Table 4.1). Since the sizes stay even at every level, the padding that WTConv applies to maps of odd size never occurs in our setting.

> NOTE: the cap of three levels comes from the code (`derive_wt_levels`, `max_levels=3`); no reason for it is recorded. If there is one (e.g. following Finder et al.), it can be added here.

Table: Cascade levels and shapes of the WTConv layer in each stage, per canonical tensor, with the receptive field of its deepest-level kernel and the width of the map in cells of the stage feature map.

| Stage | Input and output | Cascade levels $\ell$ | Last-level sub-bands | Receptive field (cells) | Map width (cells) |
|---|---|---|---|---|---|
| 1 | $(96, 64, 64)$ | 3 | $(96, 4, 8, 8)$ | 40 | 64 |
| 2 | $(192, 32, 32)$ | 3 | $(192, 4, 4, 4)$ | 40 | 32 |
| 3 | $(384, 16, 16)$ | 2 | $(384, 4, 4, 4)$ | 20 | 16 |
| 4 | $(768, 8, 8)$ | 1 | $(768, 4, 4, 4)$ | 10 | 8 |

In Table 4.1, the receptive field is that of the $5 \times 5$ kernel at the deepest level $\ell$ of that stage's WTConv layer, i.e. $5 \cdot 2^\ell$ cells (see [[Wavelet Convolution]]). This kernel has the widest window of the layer, since the base convolution and the shallower levels have receptive fields of only 5, 10 and 20 cells. Both the receptive field and the map width are counted in cells of the stage feature map. Note that from stage 2 onward, the receptive field at the deepest cascade level extends beyond the width of the map, allowing these layers to gather context from the entire map, whereas the $7 \times 7$ kernel of Model A covers almost the entire map only in stage 4. Strictly, this holds for the cells near the centre of the map. Since the window of a kernel is centred on its cell, a cell near the border sees only part of the map. The numbers in Table 4.1 describe a single WTConv layer. The backbone as a whole sees a larger area, because it stacks 18 blocks and its later stages work on coarser maps. A cell can also be converted to pixels of the $256 \times 256$ canonical tensor with the cell sizes of Table 3.4, which range from $4 \times 4$ pixels in stage 1 to $32 \times 32$ pixels in stage 4. In stage 1, for example, the deepest-level kernel of B1 covers $40 \times 4 = 160$ pixels of the canonical tensor, whereas the $7 \times 7$ kernel of Model A covers only $7 \times 4 = 28$ pixels.

### Fixed Haar Filters

The Haar filters must stay fixed during training (see [[Wavelet Convolution]]). In PyTorch, a tensor that belongs to a layer is either a parameter, which the optimizer updates, or a buffer, which it never touches. The reference implementation of WTConv stores the filters as parameters whose gradient is switched off. In our pipeline this is not safe, because the code that puts the network into training mode, inherited from the released code [Ikehata 2023, code], switches on the gradient of every parameter. The filters would then silently become trainable, AdamW would change them, and the split into frequency bands would drift during training without any error. We therefore stored the Haar filters as buffers.

## Training and Comparison Setup of B1

B1 was trained exactly like Model A, with the pipeline of [[Training Pipeline]] and the settings pinned in [[Hardware and Shared Settings]], on the same RTX 5090. Both runs used the same object pool and split, whose fingerprint `dca709407e0adb11` is recorded in the configuration of each run, the same random seed (42) and the same schedule of 151 epochs with the decay starting at step 56,592. B1 was trained from scratch, i.e. it did not start from any weights of Model A. To make sure that the schedules really matched, we compared the learning rate of the two runs at every one of the 6493 logged optimizer steps and found no difference. Neither run skipped an optimizer step.

The architecture is not the only difference between the two runs. Since B1 has more parameters than Model A, its initialization draws a different number of values from the random number generator, so the two runs start from different random weights and draw different training pixels from the first step on, even with the same seed. The pixels come from the same uniform distribution in both runs, but they are a different sample. A small difference between Model A and B1 can therefore come from this randomness rather than from WTConv.

To measure how large this randomness is, we trained the configuration of B1 a second time, as described in [[Evaluation Protocol]]: through the code path of the B2 sampler with its mixture weight set to $\lambda = 1$, where the draw is uniform again, with the same architecture, pool, seed and schedule as B1. We refer to this run as B2 ($\tau = 1$, $\lambda = 1$), after the values of its sampler; with $\lambda = 1$, the temperature $\tau$ has no effect on the draw. Its learning rate also matches that of Model A at all 6493 logged steps, and it skipped no step either. B2 ($\tau = 1$, $\lambda = 1$) differs from B1 only in its random draws, so the difference between the two is the noise of training the same model twice, which set the threshold $\delta = 0.08$° on DiLiGenT.

All three runs were evaluated as described in [[Evaluation Protocol]]: on the test split with five fixed renders per object, and on DiLiGenT with the same 100 trials at each $K \in \{4, 8, 16\}$. On DiLiGenT, we compare B1 with Model A trial by trial and report the mean paired difference with its standard error, and we treat a difference smaller than $\delta$ as noise.

## Results of B1

This section compares B1 with Model A on the synthetic test split and on DiLiGenT, and uses B2 ($\tau = 1$, $\lambda = 1$), the second training of the B1 configuration, to judge which differences exceed the noise of training. It ends with the cost of the change.

### Results of B1 on the Synthetic Test Split

On the synthetic splits, WTConv makes SDM-UniPS slightly more accurate on the test split, but not on the validation split. Table 4.2 lists the validation loss of the selected weights, the validation MAE and the test results of the three runs. On the test split, B1 has a lower MAE than Model A, 6.247° against 6.307°, i.e. 0.060° less, and a 2.2% lower test loss. The two trainings of the B1 configuration, B1 and B2 ($\tau = 1$, $\lambda = 1$), differ by only 0.004° in test MAE, so the gap between B1 and Model A on the test split is about 13 times the gap between two trainings of the same model. The validation split gives a weaker picture. B1 and Model A have the same validation MAE, 6.409° and 6.410°, and B1 has only a 1.0% lower validation loss, whereas B1 and B2 ($\tau = 1$, $\lambda = 1$) differ by 0.051° in validation MAE. A difference of 0.06° on synthetic data is therefore small, and we do not base the comparison on it; as stated in [[Evaluation Protocol]], DiLiGenT is the main comparison.

Table: Validation and test results of Model A, B1 and B2 ($\tau = 1$, $\lambda = 1$) on the synthetic splits, with the best value of each column in bold.

| Model | Validation loss | Validation MAE (°) | Test loss | Test MAE (°) |
|---|---|---|---|---|
| Model A | 0.02760 | 6.410 | 0.02617 | 6.307 |
| B1 | 0.02733 | 6.409 | **0.02560** | **6.247** |
| B2 ($\tau = 1$, $\lambda = 1$) | **0.02707** | **6.358** | 0.02562 | 6.251 |

### Results of B1 on DiLiGenT

On DiLiGenT, WTConv makes SDM-UniPS more accurate at $K = 8$ and 16, and changes nothing at $K = 4$. Table 4.3 gives the mean MAE of the three runs on DiLiGenT at $K = 4$, 8 and 16, and the paired difference of B1 and of B2 ($\tau = 1$, $\lambda = 1$) against Model A over the 100 shared trials. At $K = 16$, B1 predicts the normals of DiLiGenT with a mean MAE of 9.54°, against 9.78° for Model A. The paired difference, $-0.243 \pm 0.069$°, is three times the noise threshold $\delta = 0.08$° and 3.5 standard errors from zero, and B1 is more accurate than Model A in 66 of the 100 trials. B2 ($\tau = 1$, $\lambda = 1$) is also more accurate than Model A at $K = 16$, by $0.166 \pm 0.062$°, so the advantage at $K = 16$ is reproduced by the second training. At $K = 8$, B1 is more accurate than Model A by $0.142 \pm 0.070$°, which exceeds $\delta$ by a small margin, and B2 ($\tau = 1$, $\lambda = 1$) by $0.094 \pm 0.067$°. At $K = 4$, the paired difference of B1 is $+0.057 \pm 0.076$°, i.e. slightly worse than Model A but within $\delta$, and that of B2 ($\tau = 1$, $\lambda = 1$) is $-0.068 \pm 0.085$°. The advantage of the B1 configuration therefore grows with the number of images, from none at $K = 4$ to about 0.2° at $K = 16$.

Table: Mean MAE (°) on DiLiGenT over 10 objects × 10 trials, and the paired difference against Model A with its standard error over the 100 trials, where B2 is B2 ($\tau = 1$, $\lambda = 1$) and a negative difference means more accurate than Model A.

| $K$ | Model A | B1 | B2 | B1 $-$ Model A | B2 $-$ Model A |
|---|---|---|---|---|---|
| 4 | 12.38 | 12.43 | **12.31** | $+0.057 \pm 0.076$ | $-0.068 \pm 0.085$ |
| 8 | 10.53 | **10.39** | 10.44 | $-0.142 \pm 0.070$ | $-0.094 \pm 0.067$ |
| 16 | 9.78 | **9.54** | 9.61 | $-0.243 \pm 0.069$ | $-0.166 \pm 0.062$ |

Note that the noise threshold was set from the two trainings at $K = 16$, where B1 and B2 ($\tau = 1$, $\lambda = 1$) differ by 0.076°. At $K = 4$, the same two trainings differ by 0.125°, more than $\delta$, so at $K = 4$ the noise of training is larger than 0.08°, and no difference between B1 and Model A at $K = 4$ should be read as real.

### Per-object Results of B1 on DiLiGenT

Per object, WTConv makes SDM-UniPS more accurate on four objects and less accurate on two in both trainings, and much of its average gain comes from one object, Ball. Figure 4.3 breaks the paired difference at $K = 16$ down into the ten objects. The objects do not all move in the same direction. B1 is more accurate than Model A on six objects and less accurate on two, Bear ($+0.71$°) and Pot1 ($+0.83$°). Only part of this pattern is reproduced by B2 ($\tau = 1$, $\lambda = 1$). Both trainings of the B1 configuration are more accurate than Model A on Ball, Buddha, Goblet and Reading, and less accurate on Bear and Pot1, by more than $\delta$ in each case. On Cat, Harvest and Pot2, in contrast, the two trainings disagree: on Pot2, for example, B1 is 0.70° more accurate than Model A, whereas B2 ($\tau = 1$, $\lambda = 1$) is 0.12° less accurate. Per-object differences of this size are therefore mostly noise of training and not an effect of WTConv.

[FIGURE: Figure/fig_b1_objects.pdf — Paired MAE difference against Model A on each DiLiGenT object at $K = 16$, for B1 and B2 ($\tau = 1$, $\lambda = 1$), with error bars of $\pm$ one paired standard error over the 10 trials and the noise threshold of $\pm 0.08$° shaded (negative means more accurate than Model A).]

Ball contributes most to the mean. On Ball, B1 is 1.32° more accurate than Model A and B2 ($\tau = 1$, $\lambda = 1$) 1.54°, both far beyond $\delta$. Without Ball, a check we made after seeing Figure 4.3, the paired difference at $K = 16$ is $-0.123 \pm 0.065$° for B1 and only $-0.013$° for B2 ($\tau = 1$, $\lambda = 1$). The advantage of the B1 configuration over Model A at $K = 16$ is therefore real on average, but a large part of it comes from a single object.

### Training Cost of B1

WTConv makes SDM-UniPS more expensive to train. B1 has 1.7% more parameters than Model A ([[Tensor Shapes in a Stage-1 Layer]]), but it takes 21.9% longer to train. On the same RTX 5090 and over the same 151 epochs, B1 took 33.7 hours, against 27.6 hours for Model A, i.e. about 13.3 minutes per epoch against 10.9 minutes, including the validation pass. The cost comes from the wavelet transforms, which run at every level of every WTConv layer, and from the backbone itself, which runs $5K$ times per sample (see [[Scale-invariant Spatial-light Feature Encoder]]), so every extra operation in a block is repeated $5K$ times. B2 ($\tau = 1$, $\lambda = 1$) took 33.5 hours, almost the same as B1.

In short, this chapter asked whether separating context from fine detail in the backbone helps SDM-UniPS predict better normals. Replacing the depthwise convolution with WTConv, and nothing else, made B1 more accurate than Model A on DiLiGenT at $K = 16$, by $0.243 \pm 0.069$°, three times the noise threshold, and a second training of the same configuration reproduced the advantage with $0.166 \pm 0.062$°. The advantage grows with the number of images, from none at $K = 4$ to about 0.2° at $K = 16$, while on the synthetic test split B1 is ahead of Model A by only 0.06°. Two limits apply to this result. First, a large part of the advantage at $K = 16$ comes from one object, Ball, and the per-object differences on several other objects are not reproduced by the second training. Second, a better accuracy supports, but does not prove, the explanation of [[Motivation: From Depthwise to Wavelet Convolution]], since we did not measure what the trained kernels filter. B1 also costs 1.7% more parameters and 21.9% more training time. Since B1 is more accurate than Model A on DiLiGenT, we build the next variant on B1 instead of Model A. The next chapter keeps the WTConv backbone of B1 and turns to the second marked part of SDM-UniPS, the sampler that chooses the pixels decoded during training, which B2 replaces with a draw guided by the energy of the wavelet sub-bands that WTConv already computes.
