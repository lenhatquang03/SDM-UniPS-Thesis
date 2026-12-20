# Baseline and Experimental Framework

> NOTE: 3.2 says what SDM-UniPS does (paper view); 3.3 says what this thesis built or changed and only points back to 3.2. Each fact once.

This chapter describes what all models of this thesis share, so that each later chapter changes one part of the model it starts from and nothing else. It covers the datasets, SDM-UniPS itself, our training pipeline with the correction that leads to our baseline, Model A, and the evaluation.

## Datasets

We used three synthetic datasets, hdlong-complexv1, MerlMix and PolarPS, for training, validation and testing. The real dataset DiLiGenT [Shi et al., DiLiGenT; Main dataset from the DiLiGenT website] served as a common benchmark for comparing the models. All four contain different objects under various lights, each with a ground-truth normal map, and Table 3.1 summarizes them.

Table: Overview of the four datasets used in this thesis.

| Dataset | Type | Objects | Views per object | Lights per view | Image format | GT |
|---|---|---|---|---|---|---|
| MerlMix | Synthetic | 886 | 10 | 50 (20 directional + 20 point + 10 environment) | EXR | normals |
| hdlong-complexv1 | Synthetic | 1198 | 3 | 50 (20 directional + 20 point + 10 environment) | EXR | normals |
| PolarPS | Synthetic | 2228 | 1 | 32 | EXR | normals |
| DiLiGenT | Real | 10 | 1 | 96 (directional) | PNG | normals |

### hdlong-complexv1 and MerlMix

These two datasets have the same layout. Every object is a shape with one material, seen from several cameras that differ only slightly in viewpoint. The material is a texture image in hdlong-complexv1 and a measured BRDF from the MERL database [Matusik 2003] in MerlMix. For every camera, there are 50 renders, the object mask and the normal map in the camera frame, which serves as our only ground truth. Figure 3.1 and Figure 3.2 show one object from each dataset.

[FIGURE: Figure/fig_data_hdlong.png — The object mannequin-head-001@1K-Leopard_skin-diffuse from hdlong-complexv1, seen from three cameras: mask, ground-truth normal in the camera frame, and one render under each light type.]

[FIGURE: Figure/fig_data_merlmix.png — The object KitchenPot@gold-metallic-paint3 from MerlMix, seen from three cameras: mask, ground-truth normal in the camera frame, and one render under each light type.]

### PolarPS

Every object of PolarPS is a pair of shapes in a certain placement, where each shape has its own material, and is rendered under 32 lights. Figure 3.3 shows one pair in two placements: only the location of the bottle changes between the two normal maps. PolarPS does not provide object masks, but they can be derived from the ground-truth normal maps.

[FIGURE: Figure/fig_data_polarps.png — The object pair blob05@bottle-050 from PolarPS in two placements: ground-truth normal and renders under four of the 32 lights.]

### DiLiGenT

DiLiGenT contains 10 real objects, each captured under 96 calibrated directional lights, with an object mask and a ground-truth normal map. Figure 3.4 shows four of them. Ball has the simplest shape and serves as a reference. Harvest has the largest error of the ten objects for every model in this thesis, and with 16 images per object, two trainings of the same model differ most on Harvest and Pot2. Reading adds strong self-shadows and specular highlights.

[FIGURE: Figure/fig_data_diligent.png — Four DiLiGenT objects (Ball, Harvest, Pot2, Reading): an input image under the most frontal light and the ground-truth normal map, cropped to the object.]

### From Objects to Training Samples

The images of hdlong-complexv1 and MerlMix have a resolution of 256 × 256 pixels, those of PolarPS 512 × 512 and those of DiLiGenT 612 × 512. We made 512 × 512 the common input resolution for training. One training sample is one object with $K = 10$ images, which were re-drawn every epoch.

For hdlong-complexv1 and MerlMix, we first picked a camera at random. Each of the 10 images was then generated as a random Dirichlet-weighted mix of one point-light, one directional-light and one environment-light render, each divided by its average light intensity, and was masked and upsampled to the common resolution. For PolarPS, we drew 10 of the 32 lights at random, and derived the mask by thresholding the magnitude of the ground-truth normals at 0.5.

As a training-only augmentation, each sample was flipped horizontally and, independently, vertically, each with a probability of 50%. A flip is applied to all images, the mask and the normals together, so that a pixel still shows the same surface point in every image. Each image was further divided by a value drawn at random between the mean and the maximum of its foreground intensities.

### Object Pool and Splits

All models were trained and evaluated on a common pool of 4312 objects. It was split at the object level into training, validation and test sets with a ratio of 8:1:1, as listed in Table 3.2. PolarPS was split separately from the other two datasets, which were split together, so its share is almost the same in every set.

Table: Number of objects from each dataset in the training, validation and test sets.

| Dataset | Training | Validation | Test | Total |
|---|---|---|---|---|
| hdlong-complexv1 | 975 | 108 | 115 | 1198 |
| MerlMix | 693 | 100 | 93 | 886 |
| PolarPS | 1782 | 223 | 223 | 2228 |
| **Total** | **3450** | **431** | **431** | **4312** |

No object is in more than one set, but the same shape can be, with another material or in another placement: going by the file names, every shape in 430 of the 431 test objects also occurs in the training set (see [[Synthetic against Real Objects]]). DiLiGenT was never used for training or for choosing the weights of a model.

## SDM-UniPS

Given $K$ images of an object, taken by a fixed orthographic camera under $K$ unknown lighting conditions, and optionally an object mask, SDM-UniPS [Ikehata 2023] predicts the normal map of the object without any assumption about its shape, its material or the light sources. As Figure 3.5 shows, the encoder turns every image into a feature map that already knows about all other lighting conditions. The pixel-sampling Transformer reads these feature maps at a set of sampled pixels and lets the pixels exchange information, and the prediction head turns the result into one normal per pixel. The red numbers mark the components that this thesis changes. We describe the network for one sample of $K$ images with $512 \times 512$ pixels.

[FIGURE: Figure/fig_sdmunips_overview.pdf — Overview of SDM-UniPS, adapted from [Ikehata 2023], with the tensor shape of one sample after each component. Red numbers mark the components changed in this thesis: (1) the depthwise convolutions of the backbone (Chapter 4), (2) the training pixel sampler (Chapter 5), (3) the pixel-sampling Transformer (Chapters 6 and 7), (4) the fusion head ([[Baseline Correction: the Dead Coarse Branch]]).]

### Pre-processing

The images are brought to a square resolution $R$ that is divisible by 32, and each image is divided by a value between the mean and the maximum of its intensities. Our samples already arrive in this form, with $R = 512$. Each image is then multiplied by the mask and concatenated with it as a fourth channel.

### Scale-invariant Spatial-light Feature Encoder

The encoder produces, for each image, a feature map that describes the object under that light while taking the other $K - 1$ lights into account. It receives a tensor of shape $(K, 4, 512, 512)$ and returns one of shape $(K, 256, 128, 128)$, in the five steps of Figure 3.6. The building blocks themselves are introduced in [[Background and Literature Review]].

[FIGURE: Figure/fig_sdmunips_encoder.pdf — The scale-invariant spatial-light feature encoder for one sample at $R = 512$: splitting into sub-tensors and downsizing, the four stage feature maps of the ConvNeXt-T backbone, light-axis communication, UPerNet fusion, and the merge into the global lighting context.]

**Splitting and downsizing.** The backbone always works at the same canonical resolution $G = 256$. If it saw the full image, the tensor shapes would differ between training and testing, and if it only saw a downsized image, the details that the normals depend on would be lost. Therefore, each image is turned into two kinds of $256 \times 256$ tensors, which we call canonical tensors. On the downsampling path, the image is downsized by bilinear interpolation. On the spatial-splitting path, it is split into $P^2 = 4$ sub-tensors, with $P = R / G = 2$: pixel $(u, v)$ of sub-tensor $(i, j)$ is pixel $(Pu + i, Pv + j)$ of the image, for $i, j \in \{0, \dots, P - 1\}$. As Figure 3.7 shows, the four sub-tensors together still hold every pixel exactly once. The backbone therefore runs $5K$ times per sample, on $4K$ sub-tensors and $K$ downsized images.

[FIGURE: Figure/fig_sdmunips_split.pdf — Splitting with $P = 2$, shown on an 8 × 8 toy image: each pixel of a 2 × 2 block goes to a different sub-tensor, so the four 4 × 4 sub-tensors together keep every pixel, while downsizing blends each block into one pixel.]

**Backbone.** The backbone is ConvNeXt-T [Liu 2022]. Its stem, a $4 \times 4$ convolution with stride 4, is followed by four stages of 3, 3, 9 and 3 ConvNeXt blocks, and between two stages a convolution halves the spatial size and doubles the number of channels. The output of stage $s$ is called the stage-$s$ feature map $B^{(s)}$, and Table 3.3 lists the four of them. $B^{(1)}$ is fine but shallow: it knows where the edges and the texture are, but not what they mean. $B^{(4)}$ is coarse but deep, i.e. semantically rich but spatially vague. The $7 \times 7$ depthwise convolution inside every block is the component that Chapter 4 replaces (marker 1).

Table: The four stage feature maps of the ConvNeXt-T backbone, with the number of light-axis Transformer blocks that each of them goes through.

| Stage feature map | Shape per canonical tensor | Area of the 256 × 256 input per cell | Light-axis Transformer blocks |
|---|---|---|---|
| $B^{(1)}$ | $(96, 64, 64)$ | 4 × 4 pixels | 0 |
| $B^{(2)}$ | $(192, 32, 32)$ | 8 × 8 pixels | 2 |
| $B^{(3)}$ | $(384, 16, 16)$ | 16 × 16 pixels | 3 |
| $B^{(4)}$ | $(768, 8, 8)$ | 32 × 32 pixels | 5 |

**Light-axis communication.** Up to this point, every image has been processed on its own. Photometric stereo, however, relies on how the same surface point looks under different lights. As shown in Figure 3.8, each stage feature map is therefore reshaped so that every cell becomes a short sequence of $K$ tokens, one per image, where each token holds the features of that cell under one light. The four sub-tensors of $B^{(2)}$, for example, have $4 \cdot 32 \cdot 32 = 4096$ cells, i.e. 4096 sequences of $K$ tokens. Self-attention then runs along each sequence, and the result is reshaped back. The deep stage feature maps, which carry the meaning, go through more Transformer blocks than the shallow ones (Table 3.3). Since attention accepts any number of tokens in any order, the same network works for any $K$.

[FIGURE: Figure/fig_sdmunips_lightaxis.pdf — Light-axis communication: the stage feature maps of the $K$ images are reshaped so that each cell becomes a sequence of $K$ tokens, a Transformer runs along each sequence, and the result is reshaped back to the same shape.]

**Fusion.** A UPerNet head [Xiao 2018] fuses the four stage feature maps of each canonical tensor into one map with 256 channels and $64 \times 64$ cells, as shown in Figure 3.9. $B^{(1)}$, $B^{(2)}$ and $B^{(3)}$ each go through a lateral $1 \times 1$ convolution followed by a ReLU. $B^{(4)}$, whose cells already describe large parts of the object, goes through a pyramid pooling module (PPM) [Zhao 2017] instead. The PPM averages it over grids from $1 \times 1$ to $6 \times 6$ cells, which adds global context, and a $3 \times 3$ convolution followed by a ReLU, called the bottleneck, reduces the result to 256 channels. A feature pyramid network [Lin 2017] then upsamples each map and adds it to the next finer one, and the four resulting maps are concatenated and reduced to 256 channels.

This data flow carries a risk. The coarse branch, i.e. stage 4 of the backbone, its five light-axis Transformer blocks and the PPM, reaches the output only through the bottleneck and its ReLU, whereas stages 1 to 3 have their own lateral convolutions. [[Baseline Correction: the Dead Coarse Branch]] describes the failure that this caused in our runs, and our fix (marker 4).

[FIGURE: Figure/fig_sdmunips_fusion.pdf — Data flow of the UPerNet fusion head for one tensor: lateral convolutions for $B^{(1)}$–$B^{(3)}$, the pyramid pooling module and the bottleneck for $B^{(4)}$, the top-down path, and the final concatenation. The bottleneck ReLU is the only path from the coarse branch to the output.]

**Merging.** Finally, the splitting is undone: cell $(u, v)$ of the fused map of sub-tensor $(i, j)$ is put back at position $(Pu + i, Pv + j)$, which gives one map of $128 \times 128$ cells per image. Because the sub-tensors never interact with each other inside the encoder, this map can show block artifacts. To reduce them, the fused map of the downsized image is upsampled and added to it. The result is the global lighting context (GLC), one 256-channel feature map per image. The paper also applies a depthwise Gaussian filter to the GLC when $P$ is larger than 4, which is not the case here.

### Non-local Interaction with Pixel-sampling Transformer

Decoding the GLC with a CNN at full resolution would be expensive and could blur details. Instead, SDM-UniPS decodes a set of $m = 2048$ sampled pixels at a time, in the steps of Figure 3.10.

[FIGURE: Figure/fig_sdmunips_decoder.pdf — The pixel-sampling Transformer and the prediction head for one sample: pixel sampling, feature interpolation, light-axis aggregation with PMA, spatial-axis communication and the normal prediction MLP, with the tensor shape after each step.]

**Sampling and interpolation.** During training, the $m$ pixels are drawn at random from the mask at the full resolution; this draw is the component that Chapter 5 changes (marker 2). For each pixel and each of the $K$ images, the RGB value of the pixel, called the raw observation, is concatenated with the GLC, bilinearly interpolated at the position of the pixel. The raw observation keeps the exact intensity of the pixel, while the GLC brings the context of its neighbourhood and of the other lights.

**Light-axis aggregation.** Each pixel now has $K$ feature vectors, one per image. Its normal, however, does not depend on the light, so the $K$ vectors are aggregated into one, in a way that works for any number and any order of the images. As Figure 3.11 shows, a first Transformer along the light axis refines the GLC features, the raw observations are concatenated again, and a second one lifts the features to 384 channels. Then, pooling by multi-head attention (PMA) [Lee 2019], whose only query is a learned seed vector $S$, collapses the $K$ tokens of each pixel into one vector of 384 channels.

[FIGURE: Figure/fig_sdmunips_aggregation.pdf — Light-axis aggregation for one pixel: two light-axis Transformers refine its $K$ tokens, with the raw observations concatenated again in between, and PMA pools the $K$ tokens into one vector through the attention weights of a learned seed; shapes are given for all $m$ sampled pixels.]

**Spatial-axis communication.** So far, every pixel has been decoded on its own. In the last step, the 2048 vectors go through a Transformer along the spatial axis as one sequence, so that every pixel attends to all the others. No positional encoding is added, so pixels exchange information based on what their features look like, not on where they are, and pixels of the same material or of similar shape can help each other even when they are far apart. Note that this also makes the loss of each pixel depend on which other pixels were drawn with it, a property that becomes central in Chapter 5. This Transformer, together with the light-axis aggregation, is the part that Chapters 6 and 7 change (marker 3).

### Normal Prediction Head

The prediction head is a two-layer MLP that maps the 384-dimensional vector of each pixel to the three components of the normal in the camera frame, which are then divided by their length. During training, the loss is computed on the 2048 drawn pixels only. At test time, all pixels inside the mask are decoded in sets of $m$ regardless of the sampling strategy, and the predictions are put back at their positions to form the full normal map.

## Implementation Details

The released code [Ikehata 2023, code] contains the network and the inference code, but no training code, so we wrote everything needed for training ourselves. In the rest of this thesis, the baseline is called Model A: the SDM-UniPS architecture of [[SDM-UniPS]], with the small deviations and the one correction described in this section. B1 is built directly on Model A, and B2, Model C and the decoupled decoder are built on B1, whose backbone they keep.

### Training Pipeline

**One training step.** For every object in the mini-batch, the network draws $m = 2048$ pixels from the mask and decodes only those. The rule that decides which pixels are drawn is what we call the sampling strategy (or sampling scheme): it concerns only the decoded pixels, never the $K$ images of the object. Model A draws the pixels uniformly at random without replacement, and Chapters 5 and 7 change this rule. The loss is that of the paper, the mean squared error between the predicted unit normal $\hat{n}_i$ and the ground-truth normal $n_i$ over the drawn pixels,

$$\mathcal{L} = \frac{1}{m} \sum_{i=1}^{m} \lVert \hat{n}_i - n_i \rVert^2,$$

Since both vectors have unit length, $\lVert \hat{n}_i - n_i \rVert^2 = 2 - 2 \cos \theta_i$, where $\theta_i$ is the angular error of pixel $i$, so the loss in Equation (3.1) grows with the angular errors. The optimizer (AdamW [Loshchilov 2019]), the learning rate, the weight decay and the batch size of 8 are those of the paper. Since 8 objects do not fit in the memory of our GPU, the gradients of 4 micro-batches of 2 objects are accumulated before each optimizer step. One epoch over the 3450 training objects takes 432 optimizer steps.

**Learning-rate schedule.** Instead of the step schedule of the paper, we used the warmup-stable-decay (WSD) schedule [Hu 2024]. The learning rate rises linearly during the first 5 epochs, stays at its peak for most of the run, and finally decays along a cosine curve to 1% of the peak. A step or cosine schedule whose length does not match the run costs final accuracy [Hoffmann 2022], whereas a WSD run can be extended as long as its decay has not begun. The decay of Model A was triggered automatically, once the validation loss had not improved by more than 0.5% for ten consecutive epochs. This happened at step 56,592, and the run ended at step 65,232, i.e. after 151 epochs. Every other model was trained on exactly this schedule.

**Model selection.** After every epoch, the model is evaluated on the validation split, and the weights with the lowest validation loss are kept as the result of the run. The test split is evaluated only once, after the last epoch, on the selected weights.

**Safety guards.** An optimizer step is skipped if its gradient contains NaN or infinite values, or if its gradient norm is more than 100 times the median of the last 200 applied steps. The run stops if too many steps are skipped, since such a model would otherwise look like one that has merely stopped improving. Model A did not skip a single step.

### Deviations from the Released Code

Apart from the correction in [[Baseline Correction: the Dead Coarse Branch]], three parts of the released network behave differently in our code. First, the released code applies the Gaussian filter to the GLC for every value of $P$, which at our resolution blurred the GLC to remove block artifacts that hardly exist with four sub-tensors. We follow the paper and apply it only when $P > 4$, i.e. never during training or on DiLiGenT. Second, the released code leaves the seed vector $S$ of PMA uninitialized. This is harmless when trained weights are loaded, but it produced NaN gradients in our first runs, so we use the Xavier uniform initialization, as the original Set Transformer does [Lee 2019]. Third, the derivative of the length $\lVert n \rVert$ by which the predicted normal is divided is infinite at zero, which also produced NaN values. We divide by $\sqrt{\lVert n \rVert^2 + 10^{-12}}$ instead, which gives the same result for any normal vector but keeps the gradient finite.

### Baseline Correction: the Dead Coarse Branch

The reference UPerNet head places a normalization layer between every convolution and its activation [MMSegmentation 2020], but the released SDM-UniPS does not. Nothing therefore keeps the input of the bottleneck ReLU (Figure 3.9) centred. If the weights drift so that this input is negative everywhere, the ReLU outputs zero for every input, a state known as a dead ReLU. From then on, no gradient flows back into the coarse branch, and about 35M of the 62.8M parameters of the network stop learning, while the rest keeps training as if the branch did not exist.

**What we observed.** This happened in our first round of trainings, which used the released head and covered Model A, B1 (Chapter 4) and B2 (Chapter 5). The B2 runs differ in the temperature $\tau$, where a smaller $\tau$ concentrates the draw more strongly on pixels with a high wavelet energy, and in the share $\lambda$ of the draw that stays uniform. AdamW keeps a running average of the squared gradient of every parameter, which decays towards zero when a parameter stops receiving gradient. Table 3.4 lists this average for the parts of the coarse branch. In two of the B2 runs the branch was dead, and the bottleneck ReLU was active at exactly 0% of its positions. One more variant was dying, and even our first Model A had only a weak coarse branch. The branch died both under the most concentrated draw ($\tau = 0.5$) and under one of the flattest ($\lambda = 0.5$), while B1, which draws its pixels uniformly like Model A, kept it alive. The problem therefore belongs to the baseline and not to any variant.

Table: Largest mean squared-gradient average of AdamW in each part of the coarse branch, relative to the median over all parameter tensors, in checkpoints trained with the released head.

| Run (epoch of checkpoint) | Stage 4 | Light-axis blocks of $B^{(4)}$ | PPM | Bottleneck | Coarse branch |
|---|---|---|---|---|---|
| B1 (83) | 125 | 5.58 | 10.7 | 9.03 | alive |
| Model A (83) | $2.4 \times 10^{-5}$ | $6.3 \times 10^{-4}$ | $2.3 \times 10^{-4}$ | $1.0 \times 10^{-2}$ | weak |
| B2, $\tau = 2$ (36) | $5.0 \times 10^{-7}$ | $1.9 \times 10^{-5}$ | $4.1 \times 10^{-6}$ | $8.2 \times 10^{-5}$ | dying |
| B2, $\lambda = 0.5$ (83) | $6.5 \times 10^{-15}$ | $4.6 \times 10^{-12}$ | $1.6 \times 10^{-12}$ | $2.0 \times 10^{-10}$ | dead |
| B2, $\tau = 0.5$ (58) | $1.2 \times 10^{-12}$ | $2.1 \times 10^{-11}$ | $8.7 \times 10^{-12}$ | $4.4 \times 10^{-10}$ | dead |

A dead branch does not necessarily break a run, but reviving one can. The B2 variant with $\tau = 0.5$ trained normally for 60 epochs, and then, within a few steps of epoch 61, its gradient norm jumped from about 2.5 to 300 and kept growing to $4 \times 10^{17}$, while the validation MAE froze at 44.2°. In the collapsed weights, the largest gradients sat in the light-axis blocks of $B^{(4)}$, which had received exactly zero gradient before. A likely explanation, consistent with these measurements but not observed directly, is that the branch came back to life while its squared-gradient average was still almost zero, so AdamW, which divides each update by the square root of that average, took very large steps in the branch all at once.

**The fix.** We inserted a GroupNorm layer [Wu 2018] with 32 groups before each of the 12 ReLUs of the fusion head, as in the original head, which adds 6144 parameters. A ReLU is dead when all of its inputs are negative, so that nothing passes through it in either direction. GroupNorm prevents this by subtracting the mean of each group of channels before the ReLU. If the weights drift and push all values of a group down, their mean moves down with them, and the subtraction removes this common shift. Some values of a group always lie above its mean, so they become positive, pass the ReLU and carry gradient back into the coarse branch. GroupNorm does not make a dead branch impossible, because it also learns an offset for each channel, but these offsets would have to silence all 256 channels.

We chose GroupNorm over BatchNorm, whose statistics would come from a mini-batch of only 2 objects. We also added the guard against large gradient norms of [[Training Pipeline]], which would have stopped the collapse above at its first step, and a log of the gradient norm of each of the 13 parts of the network. In the retrained Model A, all 13 parts received a non-zero gradient at every one of the 6493 logged steps.

**Consequences.** From here on, Model A denotes SDM-UniPS with this normalized fusion head. Model A, B1 and the B2 variants were retrained after the fix, while all later variants were trained only once, already with the corrected head. No result of the first round is compared with those reported here. Whether the correction alone improves the accuracy of the baseline was not tested; its purpose is to make sure that every model trains with all of its parameters.

### Hardware and Shared Settings

Each of the thirteen runs compared in this thesis was trained on a single NVIDIA RTX 5090 GPU (32 GB). We rented the GPU anew for each architecture, so the runs did not all use the same machine, and the training times in this thesis are only approximate. Model A took about 27.6 hours. Apart from what each chapter changes, all settings were the same for every run, including the split, the random seed, the schedule and the evaluation data (see [[Hyperparameters]]).

## Evaluation Protocol

Every model is evaluated on the held-out synthetic objects and on DiLiGenT, as summarized in Table 3.5. Both use the mean angular error (MAE) between the predicted normal $\hat{n}_i$ and the ground-truth normal $n_i$, in degrees. Over $N$ evaluated pixels, Equation (3.2) gives

$$\mathrm{MAE} = \frac{1}{N} \sum_{i=1}^{N} \arccos\left(\hat{n}_i \cdot n_i\right) \cdot \frac{180}{\pi}.$$

Table: The three evaluation sets and what each is used for.

| Set | Objects | Renders or trials per object | Pixels scored | Used for |
|---|---|---|---|---|
| Validation | 431 synthetic | 1 fixed render | 2048 fixed pixels per render | choosing the best weights of a run (after every epoch) |
| Test | 431 synthetic | 5 fixed renders | 2048 fixed pixels per render | synthetic accuracy (once, after the last epoch) |
| DiLiGenT | 10 real | 10 trials for each $K \in \{4, 8, 16\}$ | every pixel inside the mask | the main comparison between models |

**Synthetic evaluation.** Two kinds of randomness could make the evaluation of one model differ from that of another, and both are removed. First, the camera, the lights and the light mix of every render are seeded by the index of the object, the flips are switched off, and each image is divided by its maximum, as at test time. Second, the scored pixels are drawn once, uniformly over the mask and outside the network, with a seed fixed per object. Two models are therefore always scored on the same images and pixels, and a variant whose sampler favours certain pixels cannot obtain a better score simply by being evaluated on easier ones.

**DiLiGenT.** For each object and each $K \in \{4, 8, 16\}$, we draw 10 random subsets of $K$ of its 96 images, called trials, and the reported MAE is the mean over the 10 objects × 10 trials. Every pixel inside the mask is decoded, in sets of 2048 that attend to each other, so the grouping of the pixels slightly changes the prediction. Both the subset of images and the grouping are seeded per trial, so every model sees exactly the same 100 subsets and groupings at each $K$. As in the released code, the MAE is computed against the mask derived from the ground-truth normal map at the original 612 × 512 resolution, and the images are not divided by the light intensities provided with the dataset. Because of this mask, our numbers are not directly comparable to papers that use the mask file of the dataset.

**Comparing two models.** For each of the 100 (object, trial) pairs, we take the difference of the MAE of two models, and report the mean difference together with its paired standard error, i.e. their standard deviation divided by $\sqrt{100}$. This standard error only describes the variation over the image subsets, and not that between two trainings of the same model, which is usually larger. To measure the latter, we trained the configuration of B1 twice, once directly and once through the code path of the B2 sampler with $\lambda = 1$, where the draw is uniform again but uses different random pixels. The two trainings differ by 0.076° on DiLiGenT at $K = 16$ and by about 0.004° in test MAE. We therefore treat a difference on DiLiGenT smaller than $\delta = 0.08$° as noise, whatever its standard error.

In short, all models are trained on the same objects with the same pipeline and schedule, and evaluated on the same images and pixels, so that, apart from the noise of training, a difference between two models can only come from what one of them changes. The fusion head was already corrected in this chapter, because a dead coarse branch could silently freeze more than half of the parameters. The next chapter turns to the depthwise convolutions of the backbone.