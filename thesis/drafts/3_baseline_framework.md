# Baseline and Experimental Framework

> NOTE: 3.2 says what SDM-UniPS does (paper view); 3.3 says what this thesis built or changed and only points back to 3.2. Each fact once.

This chapter lays the common ground for every experiment in the thesis. Before any modification can be tested, we have to fix what the models learn from, what the baseline does, how it is trained and how its results are measured, so that each of the later chapters changes one part of the model it starts from and nothing else. We first describe the four datasets: three synthetic ones for training, validation and testing, and DiLiGenT as the real-world benchmark. We then walk through SDM-UniPS with the tensor shapes of one sample, and mark the components that the later chapters change. Next, we describe the training pipeline we built for the inference-only release, the deviations from the released code and the correction of its fusion head, which together define our baseline, Model A. Finally, we describe the evaluation protocol that every model goes through.

## Datasets

For our experiments, we made use of three synthetic datasets: hdlong-complexv1, MerlMix, and PolarPS for the training, validation, and testing phases. The 'DiLiGenT' photometric stereo dataset [Shi et al., DiLiGenT; Main dataset from the DiLiGenT website] was used separately as a common benchmark for comparing different model variants.

All four datasets share the same core contents: different objects under various lighting conditions, each with a ground-truth normal map. Beyond that, hdlong-complexv1 and MerlMix also provide several views per object and the lighting statistics, while DiLiGenT provides the calibrated light directions and intensities. Table 3.1 summarizes the four datasets.

Table: Overview of the four datasets used in this thesis.

| Dataset | Type | Objects | Views per object | Lights per view | Image format | GT |
|---|---|---|---|---|---|---|
| MerlMix | Synthetic | 886 | 10 | 50 (20 directional + 20 point + 10 environment) | EXR | normals |
| hdlong-complexv1 | Synthetic | 1198 | 3 | 50 (20 directional + 20 point + 10 environment) | EXR | normals |
| PolarPS | Synthetic | 2228 | 1 | 32 | EXR | normals |
| DiLiGenT | Real | 10 | 1 | 96 (directional) | PNG | normals |

### hdlong-complexv1 and MerlMix

The datasets also differ in their hierarchical structure. MerlMix and hdlong-complexv1 have the same layout:
```
<dataset_root>/
└── <object>@<material>/              # one directory per object
    ├── cams.config                   # camera parameters
    ├── dir_lights.config             # directional light parameters
    ├── point_lights.config           # point light parameters
    ├── env_lights.config             # environment light parameters
    ├── light_means.config            # light normalization statistics
    ├── object.config                 # object / material description
    ├── cam_00001/
    │   ├── binary_mask.exr           # foreground object mask
    │   ├── depth_map.exr             # per-pixel depth
    │   ├── global_normal.exr         # surface normals, world frame
    │   ├── local_normal.exr          # surface normals, camera frame
    │   ├── dir_light_00001.exr       # renders under directional lights
    │   ├── ...                       #   (00001 – 00020)
    │   ├── dir_light_00020.exr
    │   ├── point_light_00001.exr     # renders under point lights
    │   ├── ...                       #   (00001 – 00020)
    │   ├── point_light_00020.exr
    │   ├── env_light_00001.exr       # renders under environment lights
    │   ├── ...                       #   (00001 – 00010)
    │   └── env_light_00010.exr
    ├── cam_00002/
    └── ...
```

where each object is named with its surface material, for example `3DPastry003_HQ-4K-JPG@beige-fabric` in MerlMix and `CaveCrystal01@1K-Leopard_skin-diffuse` in hdlong-complexv1.

Figure 3.1 and Figure 3.2 show one object from each dataset, `mannequin-head-001@1K-Leopard_skin-diffuse` from hdlong-complexv1 and `KitchenPot@gold-metallic-paint3` from MerlMix, seen from three of their cameras. The leopard-skin texture and the gold paint are visible in every render, which confirms that the part of the name after `@` is the material: a texture image in hdlong-complexv1 and a measured reflectance (BRDF) from the MERL database [Matusik 2003] in MerlMix. The cameras of one object differ only slightly in viewpoint.

[FIGURE: Figure/fig_data_hdlong.png — The object mannequin-head-001@1K-Leopard_skin-diffuse from hdlong-complexv1, seen from three cameras: mask, ground-truth normal in the camera frame, and one render under each light type.]

[FIGURE: Figure/fig_data_merlmix.png — The object KitchenPot@gold-metallic-paint3 from MerlMix, seen from three cameras: mask, ground-truth normal in the camera frame, and one render under each light type.]

All camera sub-directories hold EXR files of different roles, as listed in Table 3.2.

Table: Files in each camera sub-directory of hdlong-complexv1 and MerlMix.

| Type | Files | Count |
|---|---|---|
| Directional-light renders | `dir_light_00001.exr` – `dir_light_00020.exr` | 20 |
| Point-light renders | `point_light_00001.exr` – `point_light_00020.exr` | 20 |
| Environment-light renders | `env_light_00001.exr` – `env_light_00010.exr` | 10 |
| Ground-truth geometry | `global_normal.exr`, `local_normal.exr`, `depth_map.exr` | 3 |
| Mask | `binary_mask.exr` | 1 |
| **Total** | | **54** |

To create the input images, we applied the mask over a random convex combination of the directional-light, point-light, and environment-light image components, each first divided by its light mean in `light_means.config`. The file `local_normal.exr` serves as our only ground truth.

### PolarPS

In contrast, PolarPS keeps the lighting images under three levels: object pair → placement → material pair.

```
PolarPS/
└── <objA>@<objB>/                                        # object pair
    └── <objA>_x_<xA>_y_<yA>@<objB>_x_<xB>_y_<yB>/        # placement of the pair
        ├── normal.exr                                    # ground-truth normal map
        └── <materialA>#<materialB>/                      # material assignment
            ├── light-01/
            │   └── S0.exr                                # render under light 01
            ├── light-02/
            │   └── S0.exr
            ├── ...
            └── light-32/
                └── S0.exr
```

Figure 3.3 shows how these names are built, using the object pair `blob05@bottle-050` in two of its placements. The placement directory records the position of each object (`_x_<x>_y_<y>`), so only the location of the bottle changes between the two ground-truth normal maps. The material directory gives the material of each object, separated by `#`: in the first placement the blob is `woodparquet_85_basecolor-1K` and the bottle is `Wallpaper002B_1K-JPG_Color`. A material name can itself join two textures with `@AND@`, `@OR@` or `@XOR@`, as in the second placement (`leather_white_rough_4k@XOR@4K-plaster_10-diffuse#concrete_wall_001_diff_4k@AND@aerial_beach_01_nor_dx_4k`).

[FIGURE: Figure/fig_data_polarps.png — The object pair blob05@bottle-050 from PolarPS in two placements: ground-truth normal and renders under four of the 32 lights.]

PolarPS does not provide us with any object mask. However, it can be re-discovered from the ground-truth normal map `normal.exr`. As a result, there is little pre-processing to be done with PolarPS.

### DiLiGenT

DiLiGenT is the only real-world photometric stereo dataset used here [Shi et al., DiLiGenT; Main dataset from the DiLiGenT website]. It contains 10 objects, each captured under 96 calibrated directional lights.

```
DiLiGenT/
├── pmsData/                      # benchmark data (used for evaluation)
│   ├── ballPNG/
│   ├── bearPNG/
│   ├── buddhaPNG/
│   ├── catPNG/
│   ├── cowPNG/
│   ├── gobletPNG/
│   ├── harvestPNG/
│   ├── pot1PNG/
│   ├── pot2PNG/
│   └── readingPNG/
├── estNormalNonLambert/          # normals estimated by published calibrated methods
├── estNormalUncalib/             # normals estimated by published uncalibrated methods
├── sampleCodeBaseline/           # reference baseline code
└── sampleCodeEvalNormal/         # reference normal-error evaluation code
```

The thesis scope only requires us to focus on per-object contents (`pmsData/<object>PNG/`), which Table 3.3 lists.

Table: Files in each object directory of DiLiGenT (`pmsData/<object>PNG/`).

| File | Description | Count |
|---|---|---|
| `001.png` – `096.png` | Images, one per light | 96 |
| `filenames.txt` | Image filename list, in light order | 1 |
| `light_directions.txt` | One light direction per line (96 rows × 3) | 1 |
| `light_intensities.txt` | One RGB light intensity per line (96 rows × 3) | 1 |
| `mask.png` | Foreground object mask | 1 |
| `Normal_gt.mat` | Ground-truth normal map (MATLAB) | 1 |
| `Normal_gt.png` | Ground-truth normal map (visualization) | 1 |
| `normal.txt` | Ground-truth normals in text form | 1 |

In short, the inputs are the images and the foreground object mask, while the output is a normal map that is compared against `Normal_gt.png`.

Figure 3.4 shows four of the ten objects. Ball has the simplest shape and serves as a reference. Harvest has the largest error of the ten objects for every model in this thesis, and with 16 images per object, two trainings of the same model differ most on Harvest and Pot2. Reading adds strong self-shadows and specular highlights.

[FIGURE: Figure/fig_data_diligent.png — Four DiLiGenT objects (Ball, Harvest, Pot2, Reading): an input image under the most frontal light and the ground-truth normal map, cropped to the object.]

### From Objects to Training Samples

The raw images from hdlong-complexv1 and MerlMix have a resolution of 256 × 256 pixels. PolarPS's resolution is higher, at 512 × 512 pixels, and DiLiGenT's is 612 × 512 pixels. To avoid unnecessary technical decisions later on, we decided to make 512 × 512 the common input resolution for training.

Note that the training sample granularity is per object, not per image. Each object sample was rendered as $K = 10$ images, which were re-drawn every epoch.

For hdlong-complexv1 and MerlMix, we first randomly picked a camera. Then, for each of the $K = 10$ images, the object's view was generated as a random Dirichlet-weighted mix of one point-, one directional-, and one environment-light render. Each render was first normalized by its corresponding average light intensity in `light_means.config`, then masked, and upsampled to the common input resolution.

For PolarPS, we simply drew $K = 10$ of the 32 lights at random. The object mask was derived through the binarization of the ground-truth normals with a magnitude threshold of 0.5.

Finally, as a training-only augmentation, each object sample was given a 50/50 chance of being flipped horizontally and, independently, a 50/50 chance of being flipped vertically. Each of the two flips is applied to all $K$ images, the mask and the ground-truth normals of the object together, so that a pixel still shows the same surface point in every image. Each image was further divided by a scalar value randomly drawn between the average and maximum foreground intensities.

### Object Pool and Splits

To ensure fair comparisons, all models were trained and evaluated on a common pool of objects. The pool consists of 1198 hdlong-complexv1, 886 MerlMix, and 2228 PolarPS objects, making up a total of 4312 objects. It was split into the training, validation, and test sets at the object level with a size ratio of 8:1:1, respectively. The partition was made to respect the pool's object ratio across the three data sources. Note that no object is in more than one set, but the same shape can be, with another material or in another placement: going by the file names, every shape in 430 of the 431 test objects also occurs in the training set (see [[Synthetic against Real Objects]]).

DiLiGenT was never used for training or for checkpoint selection, which relied on the validation loss. Instead, it served to compare the trained models with each other.

## SDM-UniPS

A solid understanding of the SDM-UniPS baseline model [Ikehata 2023] is a prerequisite for any meaningful improvement. As such, this section is dedicated to a step-by-step walkthrough of the baseline model with concrete tensor shapes. Visualizations are only provided for complicated model components. SDM-UniPS tackles universal photometric stereo in the following manner: given $K$ images of an object, taken by a fixed orthographic camera under $K$ unknown lighting conditions, and optionally an object mask, it predicts the normal map of the object without any assumption about its shape, material or the light sources. We follow the same logic flow as the original paper: pre-processing, then the Scale-invariant Spatial-light Feature Encoder, the Non-local Interaction with Pixel-sampling Transformer, and finally the Normal Prediction head. Figure 3.5 shows how these four components connect. In short, the encoder turns every image into a feature map that already knows about all other lighting conditions, the pixel-sampling Transformer reads these feature maps at a set of sampled pixels and lets the pixels exchange information, and the prediction head turns the result into one normal per pixel. The red numbers in Figure 3.5 mark the components that later chapters change.

[FIGURE: Figure/fig_sdmunips_overview.pdf — Overview of SDM-UniPS, adapted from [Ikehata 2023], with the tensor shape of one sample after each component. Red numbers mark the components changed in this thesis: (1) the depthwise convolutions of the backbone (Chapter 4), (2) the training pixel sampler (Chapter 5), (3) the pixel-sampling Transformer (Chapters 6 and 7), (4) the fusion head ([[Baseline Correction: the Dead Coarse Branch]]).]

At each forward pass, the model receives a mini-batch of training samples to make use of GPU parallelism. Since the samples are processed independently of each other, every change in the data dimensions happens at the sample level. Because of this, we can follow the transformation journey of a single sample instead of a whole batch. For simplicity, we take the sample tensor shape of $(3, 512, 512, K)$ as the initial input. Here, each sample represents an object, consisting of $K$ colour images with a resolution of 512 × 512 pixels, together with its mask of shape $(1, 512, 512)$.

### Pre-processing

In the paper, the images are first resized or cropped to a square resolution $R$ that is divisible by 32, because the backbone downsamples by a factor of 32 in total, and each image is divided by a value drawn between the mean and the maximum of its intensities. Our samples already arrive in this form ($R = 512$, see [[From Objects to Training Samples]]), so the only step left is to attach the mask. Each image is multiplied by the mask and then concatenated with it along the channel axis. Note that from here on the encoder treats each of the $K$ images as a separate item, so the $K$ axis moves to the front and the sample becomes a tensor of shape $(K, 4, 512, 512)$.

### Scale-invariant Spatial-light Feature Encoder

The goal of the encoder is to produce, for each image, a feature map that describes the object under that light while taking the other $K - 1$ lights into account. It does so in five steps, shown in Figure 3.6. First, an image undergoes two downsizing path: spatial-splitting and downsampling, which results in tensors of a coarser resolution. Second, the ConvNeXt-T backbone extracts four stage feature maps from each of them. Third, Transformer blocks let the $K$ images communicate within these stage feature maps. Fourth, a fusion head merges the four stage feature maps into one. Finally, the results of all tensors of an image are merged into its global lighting context. The building blocks themselves (the ConvNeXt block, the Transformer block, UPerNet and PMA) are introduced in [[Background and Literature Review]]; here we follow what they do to the shape of one sample. Whenever a layer changes the spatial size, the new size follows Equation (3.1), the usual formula for a convolution with kernel size $k$, stride $s$ and padding $p$,

$$H_{out} = \left\lfloor \frac{H_{in} + 2p - k}{s} \right\rfloor + 1,$$

and the same holds for the width. All other layers keep the spatial size.

[FIGURE: Figure/fig_sdmunips_encoder.pdf — The scale-invariant spatial-light feature encoder for one sample at $R = 512$: splitting into sub-tensors and downsizing, the four stage feature maps of the ConvNeXt-T backbone, light-axis communication, UPerNet fusion, and the merge into the global lighting context.]

**Splitting and downsizing.** *Input:* $(K, 4, 512, 512)$. *Output:* sub-tensors of shape $(4K, 4, 256, 256)$ and downsized images of shape $(K, 4, 256, 256)$.

The backbone always works at the same canonical resolution $G = 256$, no matter the input resolution. The reason is practical: if the backbone saw the full image, the tensor shapes would differ between training and testing, and if it only saw a downsized image, the details that the normals depend on would be lost. Therefore, each $512 \times 512$ input is turned into two kinds of $256 \times 256$ tensors. The first kind is simply the image downsized to $256 \times 256$ by bilinear interpolation, which blends neighbouring pixels and therefore loses the finest details. The second kind are the sub-tensors, which keep every pixel. With $P = R / G = 2$, the input is split into $P^2 = 4$ sub-tensors as shown in Figure 3.7: if we number the four pixels of every $2 \times 2$ block from 1 to 4, sub-tensor 1 collects all the pixels numbered 1, sub-tensor 2 all the pixels numbered 2, and so on. Written as a formula, pixel $(u, v)$ of sub-tensor $(i, j)$ is pixel $(Pu + i, Pv + j)$ of the input, for $i, j \in \{0, \dots, P - 1\}$. Each sub-tensor therefore looks like a slightly shifted, half-resolution copy of the whole object, and together the four of them still hold every input pixel exactly once. For all $K$ images, this gives a tensor of shape $(4K, 4, 256, 256)$. As a result, the backbone runs $5K$ times per sample, once for each sub-tensor and once for each downsized image, and both kinds go through exactly the same layers.

[FIGURE: Figure/fig_sdmunips_split.pdf — Splitting with $P = 2$, shown on an 8 × 8 toy image: each pixel of a 2 × 2 block goes to a different sub-tensor, so the four 4 × 4 sub-tensors together keep every pixel, while downsizing blends each block into one pixel.]

**Backbone.** *Input:* $5K$ canonical tensors of shape $(4, 256, 256)$, i.e. all the $256 \times 256$ tensors made from the input sample in the previous step: the $4K$ sub-tensors of the spatial-splitting path and the $K$ downsized images of the downsampling path. *Output:* four stage feature maps $B^{(1)}, \dots, B^{(4)}$ per canonical tensor, whose shapes are listed in Table 3.4.

The backbone is ConvNeXt-T [Liu 2022], which has a stem and four stages. The stem is a $4 \times 4$ convolution with stride 4 and no padding, so a $256 \times 256$ input becomes $\lfloor (256 - 4)/4 \rfloor + 1 = 64$ cells wide with 96 channels. Each stage is a stack of ConvNeXt blocks (3, 3, 9 and 3 blocks), which keep the shape, and between two stages a $2 \times 2$ convolution with stride 2 halves the spatial size and doubles the number of channels. The output of stage $s$ is called the stage-$s$ feature map $B^{(s)}$, and Table 3.4 lists the four of them. Inside every block, a $7 \times 7$ depthwise convolution mixes information spatially before two $1 \times 1$ layers mix the channels; this depthwise convolution is the component that Chapter 4 replaces (marker 1).

Table: The four stage feature maps of the ConvNeXt-T backbone for one sample (sub-tensor path and downsized path).

| Stage feature map | Shape per input | Sub-tensor path | Downsized path | Area of the 256 × 256 input per cell |
|---|---|---|---|---|
| $B^{(1)}$ | $(96, 64, 64)$ | $(4K, 96, 64, 64)$ | $(K, 96, 64, 64)$ | 4 × 4 pixels |
| $B^{(2)}$ | $(192, 32, 32)$ | $(4K, 192, 32, 32)$ | $(K, 192, 32, 32)$ | 8 × 8 pixels |
| $B^{(3)}$ | $(384, 16, 16)$ | $(4K, 384, 16, 16)$ | $(K, 384, 16, 16)$ | 16 × 16 pixels |
| $B^{(4)}$ | $(768, 8, 8)$ | $(4K, 768, 8, 8)$ | $(K, 768, 8, 8)$ | 32 × 32 pixels |

The four stage feature maps describe the image in very different ways. $B^{(1)}$ is fine but shallow: each of its cells summarizes a $4 \times 4$ patch after only a few layers, so it knows where the edges and the texture are, but not what they mean. $B^{(4)}$ is coarse but deep: each cell summarizes a $32 \times 32$ patch after all four stages, so it is semantically rich but spatially vague. $B^{(2)}$ and $B^{(3)}$ lie between the two ends of the spectrum. The rest of the encoder exists to combine these four feature maps.

**Light-axis communication.** *Input:* the stage feature maps $B^{(2)}$, $B^{(3)}$ and $B^{(4)}$ of all $K$ images. *Output:* the same three stage feature maps, with the same shapes. $B^{(1)}$ passes through unchanged.

Up to this point, every image has been processed on its own. Photometric stereo, however, relies on how the same surface point looks under different lights. Therefore, the stage feature maps of the $K$ images are fed to Transformer blocks that work along the light axis. As shown in Figure 3.8, each stage feature map is flattened into its cells, so that every cell becomes a short sequence of $K$ tokens, one per image. Each token holds the $C$-dimensional feature vector of that cell under a specific light. Self-attention then runs along each sequence. For a sequence $Z \in \mathbb{R}^{L \times C}$ of $L$ tokens with $C$ channels, one attention head computes

$$\mathrm{Attn}(Z) = \mathrm{softmax}\!\left(\frac{(Z W_Q)(Z W_K)^\top}{\sqrt{C}}\right) Z W_V,$$

where $W_Q$, $W_K$ and $W_V$ are learned $C \times C$ matrices. The output of Equation (3.2) has the same shape $L \times C$ as the input, and so does the whole Transformer block, so every stage feature map can be reshaped back after the attention. Table 3.5 lists the shapes for the sub-tensor path; for the downsized path, the number of sequences is four times smaller.

[FIGURE: Figure/fig_sdmunips_lightaxis.pdf — Light-axis communication: the stage feature maps of the $K$ images are reshaped so that each cell becomes a sequence of $K$ tokens, a Transformer runs along each sequence, and the result is reshaped back to the same shape.]

Table: Light-axis communication on the sub-tensor path: the stage feature maps before and after reshaping into sequences of $K$ tokens.

| Stage feature map | Shape | As sequences of $K$ tokens | Transformer blocks |
|---|---|---|---|
| $B^{(1)}$ | $(4K, 96, 64, 64)$ | — | 0 |
| $B^{(2)}$ | $(4K, 192, 32, 32)$ | $(4096, K, 192)$ | 2 |
| $B^{(3)}$ | $(4K, 384, 16, 16)$ | $(1024, K, 384)$ | 3 |
| $B^{(4)}$ | $(4K, 768, 8, 8)$ | $(256, K, 768)$ | 5 |

The number of Transformer blocks grows with depth, so that the deep stage feature maps, which carry the meaning, communicate more than the shallow ones. Since attention does not depend on the number or the order of its tokens, the same network works for any $K$.

**Fusion.** *Input:* the four stage feature maps of each canonical tensor, after light-axis communication. *Output:* one fused feature map of shape $(256, 64, 64)$ per canonical tensor.

A UPerNet head [Xiao 2018] fuses the four stage feature maps into one. Its data flow, shown in Figure 3.9, treats $B^{(4)}$ differently from the other three. $B^{(1)}$, $B^{(2)}$ and $B^{(3)}$ each go through a lateral $1 \times 1$ convolution, followed by a ReLU, that reduces them to 256 channels, giving lateral maps of shapes $(256, 64, 64)$, $(256, 32, 32)$ and $(256, 16, 16)$. $B^{(4)}$ instead goes through a pyramid pooling module (PPM) [Zhao 2017]. The PPM average-pools $B^{(4)}$ into grids of $1 \times 1$, $2 \times 2$, $3 \times 3$ and $6 \times 6$ cells, reduces each pooled map to 256 channels with a $1 \times 1$ convolution, and upsamples it back to $8 \times 8$. The four pooled maps are concatenated with $B^{(4)}$ itself into $768 + 4 \times 256 = 1792$ channels, and a $3 \times 3$ convolution followed by a ReLU, called the bottleneck, reduces the result to $(256, 8, 8)$.

The reason for this special treatment is that $B^{(4)}$ is the only stage feature map whose cells already describe large parts of the object. Pooling it into grids that range from the whole object ($1 \times 1$) down to sixths of it ($6 \times 6$) gives every cell a summary of the object at several sizes, i.e. a global context, which PSPNet [Zhao 2017] showed to be useful for scene parsing. In SDM-UniPS, this is the place where information about the whole object, such as how the shading changes under a given light, enters the feature maps. <!-- lint-ok: W02 -->

Then, a feature pyramid network [Lin 2017] builds a top-down path: starting from the bottleneck output, each map is upsampled by a factor of 2 and added to the lateral map of the next finer stage, from $8 \times 8$ to $16 \times 16$, $32 \times 32$ and finally $64 \times 64$. The three finer results each go through a $3 \times 3$ convolution, all four maps are upsampled to $64 \times 64$ and concatenated into $(1024, 64, 64)$, and a last $3 \times 3$ convolution brings them back to $(256, 64, 64)$. The fused map therefore combines the global context of the deep stages with the detail of the shallow ones.

This data flow carries a risk. Stages 1 to 3 reach the output through their own lateral convolutions, but the whole coarse branch, i.e. stage 4 of the backbone, its five light-axis Transformer blocks and the PPM, reaches the output only through the bottleneck and its ReLU. If that ReLU outputs zero for every input, a state known as a dead ReLU, no gradient flows back into the coarse branch, and about 35M of the 62.8M parameters of the network stop learning while the rest of the network keeps training on stages 1 to 3 alone. Nothing in the released code [Ikehata 2023, code], which has no normalization before this ReLU, prevents it. We observed this failure in our own runs, and [[Baseline Correction: the Dead Coarse Branch]] describes it together with our fix (marker 4).

[FIGURE: Figure/fig_sdmunips_fusion.pdf — Data flow of the UPerNet fusion head for one tensor: lateral convolutions for $B^{(1)}$–$B^{(3)}$, the pyramid pooling module and the bottleneck for $B^{(4)}$, the top-down path, and the final concatenation. The bottleneck ReLU is the only path from the coarse branch to the output.]

**Merging.** *Input:* fused maps of shape $(4K, 256, 64, 64)$ from the sub-tensors of the spatial-splitting path and $(K, 256, 64, 64)$ from the downsized images of the downsampling path. *Output:* the global lighting context of shape $(K, 256, 128, 128)$.

Finally, the splitting is undone: cell $(u, v)$ of the fused map of sub-tensor $(i, j)$ is put back at position $(Pu + i, Pv + j)$, which turns the four $64 \times 64$ maps of each image into one map of shape $(256, 128, 128)$. Because the four sub-tensors of the spatial-splitting path never interact with each other inside the encoder (the light-axis Transformers only let the $K$ images of the same sub-tensor and cell communicate), this map can show block artifacts. To reduce them, the fused map of the downsized image is upsampled bilinearly to $128 \times 128$ and added to it. The result is the global lighting context (GLC) of shape $(K, 256, 128, 128)$: one 256-channel feature map per image at a quarter of the input resolution. The paper also applies a depthwise Gaussian filter to the GLC when $P$ is larger than 4, which is not the case at $R = 512$.

### Non-local Interaction with Pixel-sampling Transformer

Decoding the GLC with a CNN at full resolution would be expensive and could blur details. Instead, SDM-UniPS decodes a set of $m$ sampled pixels at a time, with $m = 2048$. The steps are shown in Figure 3.10.

[FIGURE: Figure/fig_sdmunips_decoder.pdf — The pixel-sampling Transformer and the prediction head for one sample: pixel sampling, feature interpolation, light-axis aggregation with PMA, spatial-axis communication and the normal prediction MLP, with the tensor shape after each step.]

**Sampling and interpolation.** *Input:* the GLC $(K, 256, 128, 128)$ and the images $(K, 3, 512, 512)$. *Output:* $(2048, K, 259)$.

First, $m = 2048$ pixel positions are drawn at random from the mask at the full resolution of $512 \times 512$; this draw is the component that Chapter 5 changes (marker 2). For each sampled pixel, two things are gathered from each of the $K$ images. The first is the raw observation, the RGB value of the pixel, which gives a tensor of shape $(2048, K, 3)$. The second is the GLC, bilinearly interpolated at the position of the pixel, of shape $(2048, K, 256)$; the interpolation is needed because the GLC resolution is $(128 \times 128)$, four times coarser than the image's $(512 \times 512)$. The two are concatenated into a tensor of shape $(2048, K, 259)$. The raw observation keeps the exact intensity of the pixel, while the GLC brings the context of its neighbourhood and of the other lights.

**Light-axis aggregation.** *Input:* $(2048, K, 259)$. *Output:* $(2048, 384)$.

Each pixel now has $K$ feature vectors, and each of them describes the pixel under a different lighting condition. The normal of the pixel, however, does not depend on the light, so the $K$ vectors must be aggregated to remove the dependence. The aggregation must also work for any number of images and must not depend on their order, because $K$ changes from one object to the next and the images come in no particular order. Figure 3.11 shows the steps for one pixel. A first Transformer along the light axis refines the interpolated GLC features into 256 channels, the raw observations are concatenated again, giving $(2048, K, 259)$ once more, and a second Transformer along the light axis lifts the features to 384 channels. Then, pooling by multi-head attention (PMA) [Lee 2019] collapses the $K$ tokens of each pixel into one. With the $K$ tokens of a pixel stacked into $Z \in \mathbb{R}^{K \times C}$ and a learned seed vector $S \in \mathbb{R}^{1 \times C}$, one head of PMA computes

$$\mathrm{PMA}(Z) = \mathrm{softmax}\!\left(\frac{(S W_Q)(Z W_K)^\top}{\sqrt{C}}\right) Z W_V,$$

i.e. the same attention as in Equation (3.2), except that the single seed is the only query. The attention weights form a $1 \times K$ row, so the output is a $1 \times C$ weighted combination of the $K$ tokens, with $C = 384$, whatever the value of $K$. The output of the aggregation therefore has the shape $(2048, 384)$, one vector per pixel.

[FIGURE: Figure/fig_sdmunips_aggregation.pdf — Light-axis aggregation for one pixel: two light-axis Transformers refine its $K$ tokens, with the raw observations concatenated again in between, and PMA pools the $K$ tokens into one vector through the attention weights of a learned seed; shapes are given for all $m$ sampled pixels.]

**Spatial-axis communication.** *Input:* $(2048, 384)$. *Output:* $(2048, 384)$.

So far, every pixel has been decoded on its own. In the last step, the 2048 vectors of the sample set, viewed as one sequence of shape $(1, 2048, 384)$, go through a Transformer along the spatial axis, so that every pixel attends to all the others. No positional encoding is added, which means that pixels exchange information based on what their features look like, not on where they are. Pixels of the same material or of similar shape can therefore help each other even when they are far apart, which is the non-local interaction in the name of the component. Note that this also makes the loss of each pixel depend on which other pixels were drawn with it, a property that becomes central in Chapter 5. This Transformer, together with the light-axis aggregation, is the part that Chapters 6 and 7 change (marker 3).

### Normal Prediction Head

*Input:* $(2048, 384)$. *Output:* $(2048, 3)$.

The prediction head is a two-layer MLP that maps each 384-dimensional vector to 192 channels, applies a ReLU, and outputs three values $(n_x, n_y, n_z)$: the $x$, $y$ and $z$ components of the surface normal in the camera frame. Since a normal is a unit direction vector, the three values are divided by their length, $\hat{n} = n / \lVert n \rVert$. The output of shape $(2048, 3)$ therefore holds one unit normal per sampled pixel. During training, the loss is computed on these 2048 pixels only. At test time, all pixels inside the mask are decoded in sets of $m$ regardless of the sampling strategy, and the predictions are put back at their positions to form the full normal map of shape $(3, 512, 512)$.

For completeness, the paper trains the network on its own PS-Mix dataset (34,921 scenes of four objects each) with the MSE loss between the predicted and the ground-truth normals, AdamW with a learning rate of 0.0001, a weight decay of 0.05 and a batch size of 8, and a step schedule that multiplies the learning rate by 0.8 every ten epochs [Ikehata 2023]. Only the trained weights and the inference code were released, so the training pipeline described in [[Training Pipeline]] is our own. <!-- lint-ok: W02 -->

## Implementation Details

The released SDM-UniPS code [Ikehata 2023, code] can only run a trained model: it contains the network and the inference code, but no training code. Everything needed to train the baseline and its variants was therefore written by us, and while doing so we changed a few parts of the released network. In the rest of this thesis, the baseline is called Model A: the SDM-UniPS architecture of [[SDM-UniPS]], with the small deviations and the one correction described in this section. Every variant of the later chapters is built on Model A: B1 directly, and B2, Model C and the decoupled decoder through B1, whose backbone they keep. This section describes, in order, the training pipeline we built, the small deviations from the released code, the correction of the fusion head that completes the definition of Model A, and the hardware and settings. Note that these are the fundamental building blocks that all models in this thesis were built upon.

### Training Pipeline

The training samples are built as described in [[From Objects to Training Samples]], so this subsection covers what happens to a mini-batch once it reaches the network, and how the whole run is scheduled.

**One training step.** For every object in the mini-batch, the network draws $m = 2048$ pixels from the pixels inside the mask, and decodes only those. The rule that decides which pixels are drawn is what we call the sampling strategy (or sampling scheme) in this thesis: it concerns only the decoded pixels, never the $K$ images of the object. Model A draws the pixels uniformly at random without replacement (see [[SDM-UniPS]]), and Chapter 5 and Chapter 7 change this rule. The loss is the mean squared error between the predicted unit normal $\hat{n}_i$ and the ground-truth normal $n_i$ over the drawn pixels,

$$\mathcal{L} = \frac{1}{m} \sum_{i=1}^{m} \lVert \hat{n}_i - n_i \rVert^2,$$

which is the loss of the paper. Since both vectors have unit length, $\lVert \hat{n}_i - n_i \rVert^2 = 2 - 2 \cos \theta_i$, where $\theta_i$ is the angular error of pixel $i$, so the loss in Equation (3.4) is positively correlated with the angular errors. We used AdamW [Loshchilov 2019] with a peak learning rate of $10^{-4}$ and a weight decay of 0.05, as in the paper. The paper's batch size of 8 does not fit in the memory of our GPU, so we processed micro-batches of 2 objects and accumulated the gradients of 4 of them before each optimizer step, which gives the same effective batch size of 8. Before every step, the gradient is clipped to a global norm of 1.0, and the forward and backward passes run in bfloat16 mixed precision. The training dataset consists of 3450 objects where hdlong-complexv1 and MerlMix contribute 1668 objects while the other 1782 objects come from PolarPS. One epoch over the training split takes $\lceil \frac{3450}{8} \rceil = 432$ optimizer steps.

**Learning-rate schedule.** Instead of the paper's step schedule, which multiplies the learning rate by 0.8 every ten epochs, we used the warmup-stable-decay (WSD) scheduler [Hu 2024]. The learning rate rises linearly during the first 5 epochs, stays at its peak for most of the run, and finally decays along a cosine curve to 1% of the peak. We chose it for a practical reason, which came up while we were building the resume mechanism of the pipeline. Before a run starts, we have to guess its number of epochs without knowing when, or whether, the model will reach the accuracy we need. If the model is still improving when that number is reached, we want to stop the run and continue it with more epochs. A cosine or step schedule does not allow this, because its learning rate at every step depends on the total number of steps: changing the number of epochs midway changes the learning rate that every step already taken should have had, and a schedule whose length does not match the run costs final accuracy [Hoffmann 2022]. A WSD schedule, in contrast, does not depend on the end of the run until its decay begins. As long as the run is still in the stable phase, which covers most of it, we can stop it, extend it and resume it without changing any learning rate already used, and only the start of the decay has to be decided.

Model A was trained with the decay triggered automatically, once the validation loss had not improved by more than 0.5% for ten consecutive epochs (after at least 40 epochs). This happened at step 56,592, and the decay then ran for 8640 steps until step 65,232, i.e. 151 epochs in total. Every other model was trained on exactly this schedule for fair comparison.

**Model selection.** After every epoch, the model is evaluated on the validation split, and the weights with the lowest validation loss are kept as the result of the run. Two things in a validation pass could change from one pass or one model to the next: the $K$ images rendered for each object (camera, lights and light mix) and the pixels that are decoded and scored. Both are fixed, as described in [[Evaluation Protocol]]: every validation object is rendered identically in every pass, and its scored pixels are drawn once, uniformly and outside the network, so that the choice of the best weights depends neither on the random renders nor on the sampling strategy of the model. The test split is evaluated only once, after the last epoch, on the selected weights.

**Safety guards.** A run takes more than a day, so we added three guards that keep a broken step from ruining it. First, an optimizer step whose gradient contains NaN or infinite values is skipped instead of being applied, because clipping cannot repair it. Second, a step whose gradient norm is finite but more than 100 times the median of the last 200 applied steps is skipped as well; this guard came with the correction in [[Baseline Correction: the Dead Coarse Branch]]. Third, the run stops if 20 steps in a row, or more than 30% of the last 200 steps, are skipped, since a model that never updates its weights would otherwise look like one that has merely stopped improving. Model A did not skip a single step. In addition, pixels of the HDR renders that hold infinite or NaN values are set to zero when the images are loaded. Runs can also be interrupted and resumed without changing their learning-rate schedule: a checkpoint with the weights, the state of the optimizer and the position in the schedule is saved after every epoch, and every five epochs it is copied to a remote repository, in case the machine is lost.

### Deviations from the Released Code

Apart from the correction in [[Baseline Correction: the Dead Coarse Branch]], three parts of the released network behave differently in our code.

**Gaussian smoothing of the GLC.** The paper applies a depthwise Gaussian filter to the GLC only when $P$ is larger than 4 (see [[SDM-UniPS]]), but the released code applies it for every value of $P$. At our training resolution ($P = 2$), this blurred the GLC from which every sampled pixel is interpolated, in order to remove block artifacts that hardly exist with four sub-tensors. We followed the paper and apply the filter only when $P > 4$, which means that it never fires during training or on DiLiGenT. The kernel size of the released code was kept, so the case $P > 4$ is unchanged.

**Initialization of the PMA seed.** The released code creates the learned seed vector $S$ of PMA without initializing its memory. This is harmless when trained weights are loaded, because the loading overwrites $S$, but a model trained from scratch starts from whatever values happen to be in memory, and in our first runs these produced NaN gradients. We initialize $S$ with the Xavier uniform initialization, as the original Set Transformer does [Lee 2019].

**Normalization of the predicted normal.** The released code turns the output $n$ of the prediction head into a unit vector with PyTorch's L2 normalization (`F.normalize` with $p = 2$), which computes $n / \max(\lVert n \rVert_2, 10^{-12})$. The square root inside $\lVert n \rVert_2$ has an infinite derivative at zero, so for a predicted vector of almost zero length the gradient becomes undefined, and during training it produced NaN values. We divide by $\sqrt{\lVert n \rVert^2 + 10^{-12}}$ instead, which gives the same result for any normal vector and keeps the gradient finite everywhere.

### Baseline Correction: the Dead Coarse Branch

As shown in [[SDM-UniPS]], the coarse branch of the encoder, i.e. stage 4 of the backbone, the light-axis Transformer blocks of $B^{(4)}$ and the PPM, reaches the output of the fusion head only through the bottleneck convolution and its ReLU (Figure 3.9). The released head follows each of its convolutions directly with a ReLU. The referenced UPerNet head, in contrast, places a normalization layer between every convolution and its activation [MMSegmentation 2020]. Without that normalization, nothing keeps the input of the bottleneck ReLU centred, and if the weights drift so that this input is negative everywhere, the ReLU outputs zero for every input. From then on, no gradient flows back into the coarse branch, about 35M of the 62.8M parameters of the network stop learning, and the rest of the network keeps training as if the branch did not exist.

**What we observed.** This happened in our first round of trainings, which used the released head and covered Model A and the first two variants. B1 (Chapter 4) replaces the depthwise convolutions of the backbone with wavelet convolutions. B2 (Chapter 5) changes the sampling strategy: instead of drawing the decoded pixels uniformly, it favours pixels with a high wavelet energy, with a temperature $\tau$ that sets how strongly the draw concentrates on those pixels (smaller $\tau$, more concentrated) and a mixture weight $\lambda$ that keeps a share of the draw uniform; the B2 runs below differ only in $\tau$ and $\lambda$. The clearest sign is in the optimizer state: AdamW keeps a running average of the squared gradient of every parameter, which decays towards zero when a parameter stops receiving gradient. Table 3.6 lists this average for the parts of the coarse branch in several checkpoints of that round, relative to the median over all parameter tensors of the network. In two of the B2 runs the branch was dead, with values below $10^{-6}$ of the median, and the bottleneck ReLU was active at exactly 0% of its positions. One more variant was dying, and even our first Model A had only a weak coarse branch. Whether the branch died did not follow the sampling strategy of the decoded pixels: it died both under the most concentrated draw ($\tau = 0.5$) and under one of the flattest ($\lambda = 0.5$), while B1, which draws its pixels uniformly like Model A, kept it alive. The problem therefore belongs to the baseline and not to any variant.

Table: Largest mean squared-gradient average of AdamW in each part of the coarse branch, relative to the median over all parameter tensors, in checkpoints trained with the released head.

| Run (epoch of checkpoint) | Stage 4 | Light-axis blocks of $B^{(4)}$ | PPM | Bottleneck | Coarse branch |
|---|---|---|---|---|---|
| B1 (83) | 125 | 5.58 | 10.7 | 9.03 | alive |
| Model A (83) | $2.4 \times 10^{-5}$ | $6.3 \times 10^{-4}$ | $2.3 \times 10^{-4}$ | $1.0 \times 10^{-2}$ | weak |
| B2, $\tau = 2$ (36) | $5.0 \times 10^{-7}$ | $1.9 \times 10^{-5}$ | $4.1 \times 10^{-6}$ | $8.2 \times 10^{-5}$ | dying |
| B2, $\lambda = 0.5$ (83) | $6.5 \times 10^{-15}$ | $4.6 \times 10^{-12}$ | $1.6 \times 10^{-12}$ | $2.0 \times 10^{-10}$ | dead |
| B2, $\tau = 0.5$ (58) | $1.2 \times 10^{-12}$ | $2.1 \times 10^{-11}$ | $8.7 \times 10^{-12}$ | $4.4 \times 10^{-10}$ | dead |

A dead branch does not necessarily break a run, but reviving one can. The B2 variant with $\tau = 0.5$ trained normally for 60 epochs, and then, within a few steps of epoch 61, its gradient norm jumped from about 2.5 to 300 and kept growing to $4 \times 10^{17}$, while the validation MAE froze at 44.2°. In the collapsed weights, the largest gradients of the whole network sat in the light-axis blocks of $B^{(4)}$, which had received exactly zero gradient before. A likely explanation, consistent with these measurements but not observed directly, is that the branch came back to life while its squared-gradient average was still almost zero, so AdamW, which divides each update by the square root of that average, took very large steps in the branch all at once; [[Derivations for the Dead Coarse Branch]] gives the calculation. Since the gradient norms stayed finite, clipping scaled them down and the steps were applied; no guard of the pipeline at that time could stop it.

**The fix.** We inserted a GroupNorm layer [Wu 2018] with 32 groups between every convolution and ReLU of the fusion head, i.e. `GroupNorm(32, 256)` before each of its 12 ReLUs, which restores the design of the original head. GroupNorm subtracts the mean of each group of channels on every forward pass, so however far the weights drift, the values entering a ReLU stay centred around zero. We chose it over the more common BatchNorm because BatchNorm computes its statistics over the mini-batch, which here holds only 2 objects and mixes the images of different objects and lights, whereas GroupNorm computes them within each image separately. The fix adds 6144 parameters. Together with it, we added the explosion guard of [[Training Pipeline]], which would have stopped the collapse above at its first step, and a log of the gradient norm of each of the 13 parts of the network, which warns as soon as one of them receives exactly zero gradient. In the retrained Model A, all 13 parts received a non-zero gradient at every one of the 6493 logged steps.

**Consequences.** From here on, Model A denotes SDM-UniPS with this normalized fusion head, not the unmodified released architecture. Because the head has new parameters, no checkpoint of the first round can be loaded into the corrected network. Every model of that round, i.e. Model A, B1 and the B2 variants, was therefore retrained after the fix, while all later variants were trained only once, already with the corrected head. No result of the first round is compared with the results reported here. Whether the correction alone improves the accuracy of the baseline was not tested; its purpose is to make sure that every model trains with all of its parameters.

### Hardware and Shared Settings

Each of the thirteen runs compared in this thesis was trained on a single NVIDIA RTX 5090 GPU (32 GB), using Python 3.11 and PyTorch 2.7 or later built for CUDA 12.8 or later, the first versions that support this GPU (the released code was tested with PyTorch 2.0 and CUDA 11.8). We rented the GPU anew for each architecture that we tested, so the runs did not all use the same machine, and the training times given in this thesis are only approximate. Model A took about 27.6 hours for its 151 epochs, i.e. about 11 minutes per epoch including the validation pass.

To make sure that the models differ only in what each chapter changes, that is, a model component or the sampling strategy of the decoded pixels, the following settings were pinned for every run: the object pool and its split (the same list of objects, identified by a fingerprint of the list, see [[Object Pool and Splits]]), the random seed (42), the schedule of [[Training Pipeline]] (151 epochs, decay from step 56,592), the effective batch size of 8, the number of sampled pixels $m = 2048$, $K = 10$ images per object, and the fixed validation and test data of [[Evaluation Protocol]]. The complete list of hyperparameters is given in [[Hyperparameters]].

## Evaluation Protocol

Every model is evaluated in the same way, on synthetic data from the held-out splits and on real data from DiLiGenT. Both use the mean angular error (MAE) between the predicted normal $\hat{n}_i$ and the ground-truth normal $n_i$, in degrees, averaged over the $N$ evaluated pixels as in Equation (3.5):

$$\mathrm{MAE} = \frac{1}{N} \sum_{i=1}^{N} \arccos\left(\hat{n}_i \cdot n_i\right) \cdot \frac{180}{\pi}.$$

Table 3.7 summarizes the three evaluation sets. The rest of this section explains how each of them is kept identical for every model, and how we decide whether two models really differ, apart from the random noise.

Table: The three evaluation sets and what each is used for.

| Set | Objects | Renders or trials per object | Pixels scored | Used for |
|---|---|---|---|---|
| Validation | 431 synthetic | 1 fixed render | 2048 fixed pixels per render | choosing the best weights of a run (after every epoch) |
| Test | 431 synthetic | 5 fixed renders | 2048 fixed pixels per render | synthetic accuracy (once, after the last epoch) |
| DiLiGenT | 10 real | 10 trials for each $K \in \{4, 8, 16\}$ | every pixel inside the mask | the main comparison between models |

**Synthetic evaluation.** The validation and test splits contain 431 objects each (208 from hdlong-complexv1 and MerlMix and 223 from PolarPS). Two kinds of randomness could make the evaluation of one model differ from that of another, and both are removed. The first is the rendering of the object: as described in [[From Objects to Training Samples]], every training sample picks a camera, $K = 10$ lights and a random light mix. For evaluation, these choices are seeded by the index of the object, so that every object is rendered identically in every epoch and for every model; the flips and the random scale are switched off, and each image is divided by its maximum, as at test time. The validation split uses one such render per object, and the test split five different but fixed renders, whose MAE is averaged. The second is the choice of the scored pixels. During training, each model decodes the pixels drawn by its own sampling strategy, which differs between variants. For evaluation, the 2048 scored pixels of each render are instead drawn once, uniformly over the mask and outside the network, with a seed fixed per object, and passed to the model. As a result, two models are always scored on exactly the same images and the same pixels, and a variant whose sampler favours certain pixels during training cannot obtain a better score simply by being evaluated on easier pixels.

**DiLiGenT.** The real-world evaluation runs every model through the released inference path on the 10 objects of DiLiGenT. For each object and each number of images $K \in \{4, 8, 16\}$, we draw 10 random subsets of $K$ of its 96 images, called trials, and every pixel inside the mask is predicted. The reported MAE at a given $K$ is the mean over the 10 objects × 10 trials. Two random choices are seeded per trial, from a base seed (2024), the object, $K$ and the trial number. The first is the subset of $K$ images. The second is the order in which the pixels are grouped into sets of 2048 for decoding, which matters because the spatial-axis Transformer lets the pixels of one set attend to each other, so a different grouping gives a slightly different prediction. Every model therefore sees exactly the same 100 image subsets and pixel groupings at each $K$. We followed the evaluation of the released code in two respects: the MAE is computed against the mask derived from the ground-truth normal map at the original 612 × 512 resolution, and the images are not divided by the light intensities provided with the dataset, since SDM-UniPS does not use calibrated lights. Because of the first choice, our numbers are not directly comparable to papers that use the mask file of the dataset.

**Comparing two models.** Since the trials are shared, two models are compared trial by trial: for each of the 100 (object, trial) pairs we take the difference of their MAE, and report the mean difference together with its paired standard error, i.e. the standard deviation of the 100 differences divided by $\sqrt{100}$. This standard error only describes the variation over the image subsets, and not the variation between two trainings of the same model, which is usually larger. To measure the latter, we trained the configuration of B1 twice, once directly and once through the code path of the B2 sampler with its mixture weight set to $\lambda = 1$, where the draw becomes uniform again and has exactly the distribution of B1, but goes through different code and therefore uses different random pixels. The two trainings differ by 0.076° on DiLiGenT at $K = 16$ and by about 0.004° in test MAE. We therefore treat a difference on DiLiGenT smaller than $\delta = 0.08$° as noise, whatever its standard error.

In short, this chapter fixed everything that the models of the following chapters share. All of them learn from the same pool of 4312 synthetic objects with the same split, are trained with the same pipeline and schedule, and are evaluated on identical synthetic renders and pixels and on the same 100 DiLiGenT trials at each $K$, so that, apart from the noise of training, a difference between two models can only come from what one of them changes. The walkthrough of SDM-UniPS marked four such parts. The fourth, the fusion head, was already corrected in this chapter, because a dead coarse branch could silently freeze more than half of the parameters of the network, and the corrected network became our baseline, Model A. The next chapter turns to the first marked part, the depthwise convolutions that produce the stage feature maps of the backbone.
