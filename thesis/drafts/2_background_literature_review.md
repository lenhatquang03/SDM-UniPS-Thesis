# Background and Literature Review

This chapter defines the task and introduces the concepts that the later chapters rely on. It then reviews earlier work on photometric stereo, wavelets, pixel sampling and attention, and ends with what this work leaves open and which of these gaps we address.

## Scope of Research

Photometric stereo estimates the surface normals of an object from several images taken by a fixed camera under changing light [Woodham 1980]. A pixel shows the same surface point in every image, and only its brightness changes, depending on the orientation of the surface at that point. This makes it possible to estimate one normal per pixel, i.e. a normal map.

Ikehata distinguishes three settings [Ikehata 2022]. In the *calibrated* setting, the light of every image is measured beforehand. In the *uncalibrated* setting, it is unknown but has to follow an assumed model, often a single light source in a dark room. In the *universal* setting, which this thesis deals with, the light is unknown and no model is assumed. Note that "universal" refers only to the light, since objects such as mirrors or transparent objects still have to be excluded [Ikehata 2022].

Our models receive the images of one object together with its mask, and they predict only the normal map, not the depth, the material or the light sources. As in SDM-UniPS [Ikehata 2023], the camera is assumed to be orthographic, i.e. all viewing rays are parallel, which is a good approximation when the object is small compared with its distance to the camera [Woodham 1980]. Methods that combine several views of an object, or that are designed for a calibrated light source close to it, are outside our scope. We also do not design a new network, but change three parts of SDM-UniPS, as already described in [[Possible Improvements]].

## Background

### Image Formation and Surface Normals

A surface normal is the unit vector $n$ that is perpendicular to the surface at a point. In Figure 2.1(a), the light reaches the point from the direction $l$, and the camera sees it from the direction $v$. For a single distant light source of intensity $e$, the observed brightness of the point is [Chen 2019]

$$I = e \, \rho(n, l, v) \, \max(n^\top l, 0).$$

The last factor is the cosine of the angle $\theta$ between the normal and the light, set to zero where the surface is turned away from the light. The factor $\rho$ is the bidirectional reflectance distribution function (BRDF) of the material, which describes how strongly it reflects the light from $l$ towards $v$. Such functions were measured for many real materials in the MERL database [Matusik 2003].

[FIGURE: Figure/fig_photometric_stereo.pdf — Principle of photometric stereo: (a) the normal $n$, the light direction $l$ and the view direction $v$ at a surface point; (b) the object Cat of DiLiGenT [Shi et al. 2016] under four of its lights, and its ground-truth normal map.]

The simplest material is a Lambertian one, which looks equally bright from every viewing direction. Its BRDF is a constant, called the albedo, and three images under known lights that do not lie in one plane are enough to solve Equation (2.1) for the normal and the albedo [Woodham 1980]. Most real materials are not Lambertian, however. A polished metal, for example, has specular highlights, i.e. bright spots that also depend on the view direction.

Equation (2.1) also treats every point on its own and assumes a single light. On a real object, one part of the surface can block the light of another part, which gives a cast shadow, or reflect light onto it, which is called inter-reflection [Ikehata 2018]. In the universal setting, neither the number nor the directions of the lights are known. The equation can then no longer be solved directly, so universal methods learn the relation between images and normals from data. The images still hold the evidence: the features of a network trained to estimate unknown lights were found to resemble attached shadows (the regions turned away from the light), shading and specular highlights [Chen 2020], all of which depend on the normal.

A normal map stores the normal $n = (n_x, n_y, n_z)$ of every pixel in the frame of the camera, where $x$ points to the right, $y$ upwards and $z$ towards the camera. To show it as a colour image, as in Figure 2.1(b), the components are mapped from $[-1, 1]$ to $[0, 1]$ by $(n + 1)/2$ and used as red, green and blue.

### Convolutional Building Blocks

The backbone of SDM-UniPS is the convolutional network ConvNeXt [Liu 2022], which relies on depthwise separable convolutions [Chollet 2017]. An ordinary convolution mixes neighbouring positions and channels at the same time. Here, a depthwise convolution first filters every channel with a single $k \times k$ kernel, and a pointwise convolution, i.e. one with a $1 \times 1$ kernel, then mixes the channels at every position. With $C$ input and $C$ output channels, this needs $k^2 C + C^2$ weights instead of $k^2 C^2$.

A ConvNeXt block starts with a $7 \times 7$ depthwise convolution and a LayerNorm [Ba 2016], which brings the channels of each position to zero mean and unit variance and then applies a learned gain and offset. Two pointwise convolutions, with a GELU (a smoother variant of the ReLU) between them, expand the number of channels by a factor of 4 and reduce it again. The result is multiplied by a learned scale per channel and added to the input of the block (the residual connection). Figure 4.2 draws the block, with the wavelet convolution of Chapter 4 in the place of the depthwise convolution.

The early stages of such a backbone give fine feature maps, and the late stages give coarse but semantically richer ones. UPerNet [Xiao 2018], the fusion head of SDM-UniPS, combines them in two steps. A pyramid pooling module [Zhao 2017] averages the coarsest map over regions of several sizes to add global context, and a feature pyramid network [Lin 2017] then upsamples the maps and adds each to the next finer one (see Figure 3.9). The reference code of UPerNet places a normalization layer between each convolution and its ReLU [MMSegmentation 2020], which the released SDM-UniPS omits. We add a GroupNorm [Wu 2018] there, which normalizes each group of channels of an image, for the reason given in [[Baseline Correction: the Dead Coarse Branch]].

### Attention and Transformers

A convolution combines a fixed window of positions with weights that are the same everywhere. In contrast, attention combines a set of feature vectors, called tokens, with weights that are computed from the tokens themselves [Vaswani 2017]. Let $X \in \mathbb{R}^{m \times C}$ be $m$ tokens that gather information, and $Y \in \mathbb{R}^{L \times C}$ the $L$ tokens they read from. With three learned matrices, attention turns $X$ into queries $X W_Q$, and $Y$ into keys $Y W_K$ and values $Y W_V$, and computes

$$\mathrm{Attn}(X, Y) = \mathrm{softmax}\!\left(\frac{(X W_Q)(Y W_K)^\top}{\sqrt{d}}\right) Y W_V,$$

where $d$ is the number of channels of a query. Each row of the softmax sums to 1 and says how much one query takes from each of the $L$ tokens. Multi-head attention computes Equation (2.2) several times in parallel, with different matrices and fewer channels, and combines the results with a last matrix.

[FIGURE: Figure/fig_transformer_block.pdf — (a) The Transformer block with normalization before each part, adapted from [Dosovitskiy 2021] and drawn with separate tokens $X$ and $Y$; (b) the tokens that one query (yellow) reads in self-attention, where $Y = X$, and in cross-attention.]

A Transformer block, shown in Figure 2.2(a), consists of multi-head attention and a small MLP that is applied to every token separately, each with a residual connection. The original Transformer normalizes after each part [Vaswani 2017], whereas the Vision Transformer applies a LayerNorm before it [Dosovitskiy 2021]. SDM-UniPS follows the second form, up to small details of its implementation. Figure 2.2(b) shows the two cases of attention we need. In self-attention, the two sets are the same, so the tokens read from each other. In cross-attention, the tokens of $X$ read from a different set and do not see each other. The drawn pixels of SDM-UniPS use self-attention, which Chapter 7 replaces with a form of cross-attention.

Attention accepts any number of tokens and does not depend on their order [Lee 2019], which suits photometric stereo, where the number of images varies and their order has no meaning. When the position of a token does matter, it is added to the features as a positional embedding [Vaswani 2017]. The cost of attention grows with the product $m L$ of the two set sizes. Attention can also reduce a set to a single vector: in pooling by multi-head attention (PMA) [Lee 2019], the only query is a learned vector, called a seed, so PMA learns which tokens to take into account, unlike the mean or the maximum.

### Wavelet Transform

One level of the wavelet transform splits an image into four sub-bands at half the resolution [Mallat 1989]: an approximation with the low frequencies, and the details that it has lost, i.e. the high frequencies in the horizontal direction, in the vertical direction and in both. Applying the transform again to the approximation gives the details at the next coarser scale. Two properties make it useful for us. First, each coefficient also belongs to a place in the image, so a large detail coefficient tells where the image changes. Second, the image can be rebuilt from its sub-bands, so no information is lost. We use the Haar wavelet, the simplest one, whose filters are given in [[Wavelet Convolution]].

### Importance Sampling

Suppose that a training loss is the mean of the losses $\mathcal{L}_i$ of $N$ pixels, but that only some of the pixels are drawn at each step. If pixel $i$ is drawn with a probability $p_i$ instead of uniformly, the pixels with a large $p_i$ count too often. Importance sampling corrects this by multiplying the loss of a drawn pixel by the weight $1/(N p_i)$ [Katharopoulos 2018]. For a single draw, the expected value is then

$$\mathrm{E}_{i \sim p}\!\left[\frac{1}{N p_i} \, \mathcal{L}_i\right] = \sum_{i=1}^{N} p_i \, \frac{1}{N p_i} \, \mathcal{L}_i = \frac{1}{N} \sum_{i=1}^{N} \mathcal{L}_i,$$

i.e. that of the uniform draw, as long as every $p_i$ is larger than zero. The probabilities then only change the noise of the gradient, which is smallest when $p_i$ is proportional to the length of the gradient of pixel $i$ [Katharopoulos 2018]. Note that Equation (2.3) assumes that the loss of a pixel does not depend on which other pixels are drawn. In SDM-UniPS this is not the case, because the drawn pixels attend to each other, and Chapter 5 examines the consequences.

## Related Works

### From Calibrated to Universal Photometric Stereo

The first learning-based methods are calibrated. DPSN [Santo 2017] maps the brightness values of one pixel to its normal, but it only works with the set of lights it was trained with. PS-FCN [Chen 2018] accepts any number of images in any order, because it keeps the maximum of each feature over the images. CNN-PS [Ikehata 2018] arranges the brightness values of one pixel in a map of fixed size, but its accuracy drops considerably with fewer than about 10 images [Ikehata 2021]. PS-Transformer [Ikehata 2021] uses self-attention between the images, which is better suited to few images than a fixed operation such as the maximum. Among the uncalibrated methods, SDPS-Net [Chen 2019] first estimates every light and then predicts the normals, but it still describes the light of an image by one direction and one intensity.

Universal methods drop the light model, and Table 2.1 lists the networks we compare here. UniPS [Ikehata 2022] replaces the physical light parameters with features that an encoder extracts from all images together, and a decoder then predicts the normal of each pixel on its own. SDM-UniPS [Ikehata 2023] names three weaknesses of UniPS: the encoder loses detail because it only sees downsampled images, the decoder cannot use information from other pixels, and the training data has too little variety. It answers them with an encoder that also splits the images, a decoder in which 2048 randomly drawn pixels attend to each other, and the larger dataset PS-Mix.

Table: Universal photometric stereo networks, with the number of rendered image sets they were trained on and the mean MAE on DiLiGenT with all 96 images.

| Network | Encoder | Decoder | Training sets | MAE (°) |
|---|---|---|---|---|
| UniPS [Ikehata 2022] | Downsampled images | Each pixel on its own | 10,099 | 14.7 |
| SDM-UniPS [Ikehata 2023] | Split and downsampled images, ConvNeXt | Random pixels that attend to each other | 34,921 | 5.80 |
| Uni MS-PS [Hardy 2024] | Transformer at several scales | All pixels, transposed convolutions | 100,000 | 5.38 |
| LINO-UniPS [Chen 2026] | Vision Transformer, light tokens, wavelet branch | As in SDM-UniPS | 100,000 | 4.75 |
| GeoUniPS [Tam 2026] | Adds a frozen 3D reconstruction model | Random pixels, two scales | 60,297 + PS-Mix | 4.65 |

Three networks followed SDM-UniPS. Uni MS-PS [Hardy 2024] refines the normal map from a low to the full resolution and predicts all pixels without drawing any, but it is much slower [Chen 2026]. LINO-UniPS [Chen 2026] adds learned tokens that collect the information about the light, and wavelets that preserve detail. GeoUniPS [Tam 2026] adds features of a 3D reconstruction model trained on real images, which helps most when there are few images. The MAE of UniPS in Table 2.1 is taken from [Ikehata 2023], and the other four from [Tam 2026].

These networks differ in their architecture and in their training data at the same time, so Table 2.1 does not show which of the two made them better. When Uni MS-PS and LINO-UniPS were trained on PS-Mix, the data of SDM-UniPS, the three networks reached 5.75°, 5.60° and 5.80° [Chen 2026]. Much of the progress since SDM-UniPS therefore seems to come from the data. All models of this thesis are trained on the same data, so a difference between two of them cannot come from it.

### Frequency and Wavelet Methods

Photometric stereo networks tend to blur fine structures such as edges and wrinkles, which Ju et al. attribute partly to the smoothing effect of convolutions [Ju 2020]. LINO-UniPS [Chen 2026] applies the wavelet transform to the input images, next to a branch with downsampled images, and the inverse transform when the features are upsampled. In its ablation on synthetic data, this branch reduced the MAE from 5.58° to 5.15°. The wavelets stand before and after its Vision Transformer, however, and not inside it.

Other work changes the convolution itself. RepLKNet [Ding 2022] enlarges the depthwise kernels up to $31 \times 31$ to cover a larger area, but the number of weights grows with the square of the kernel size. WTConv [Finder 2024] applies small kernels to the sub-bands of a wavelet transform, so that the number of weights grows only logarithmically with the size of the area, and it can replace a depthwise convolution without any other change to the network. Its authors aim at a large receptive field and a better response to low frequencies, and they tested it on classification, segmentation and detection. Whether it also helps a task that depends on fine changes of brightness, such as photometric stereo, is not known from their work.

### Non-uniform Sampling of Training Pixels

Many training samples teach a network little because it already predicts them well. Online hard example mining [Shrivastava 2016] therefore trains an object detector on the image regions with the highest current loss. PointRend [Kirillov 2020] draws most training points of a segmentation mask where the prediction is uncertain and the rest uniformly. A mild preference for uncertain points improved the accuracy, whereas a strong one was worse than a uniform draw. Bae et al. [Bae 2021] also obtained the best result with such a mixture when they estimated normals from a single image. In the last two methods, a small MLP predicts each point from its own features, so the choice of the other points does not change its prediction. None of the three corrects the loss for the non-uniform choice, since a stronger emphasis on difficult samples is their purpose. Katharopoulos and Fleuret [Katharopoulos 2018] do correct it, with the importance weights of [[Importance Sampling]], for whole training samples instead of pixels.

In photometric stereo, difficult regions have been emphasized through the loss instead. Attention-PSN [Ju 2020] learns a weight per pixel that strengthens a detail-preserving term at edges and wrinkles, and LINO-UniPS [Chen 2026] multiplies the error of each pixel by a factor that grows with the predicted gradient of the normals. Such weights can only act on pixels that are decoded, and among 2048 random pixels, a small crease may contribute only a few.

### Attention with Limited Cost

Self-attention between all positions of a feature map is expensive, because its cost grows with the square of their number. FasterViT [Hatamizadeh 2024] therefore restricts attention to small windows and summarizes each window in a few carrier tokens, which attend to each other and carry information between the windows. Deformable attention instead learns where to look: in Deformable DETR [Zhu 2021], each query reads a few points around a reference position, at offsets predicted from the query, and DAT [Xia 2022] uses one set of shifted points for all queries. In Perceiver IO [Jaegle 2022], a small set of latent vectors reads the input, and every output query reads only these vectors, so the outputs do not depend on each other.

These methods start from a complete feature map or input. The decoder of SDM-UniPS instead lets only the 2048 drawn pixels attend to each other. This keeps the memory constant for any image size and avoids the over-smoothing of local operations [Ikehata 2023], but within the decoder, a pixel learns about the rest of the object only from the pixels that happen to be drawn with it.

## Summary and Research Gap

Universal photometric stereo has advanced quickly since SDM-UniPS, through better encoders and more training data. We do not compete with the newest networks in accuracy, but use SDM-UniPS as a common basis and study three of its parts, for each of which the literature leaves a question open.

**The convolutions of the backbone.** LINO-UniPS uses wavelets around its Vision Transformer, and WTConv places them inside the convolutions of a backbone, but for recognition tasks only. To our knowledge, nobody has replaced the convolutions inside the backbone of a universal photometric stereo network with wavelet convolutions and measured the effect of this change alone. Chapter 4 does this.

**The draw of the training pixels.** SDM-UniPS, LINO-UniPS and GeoUniPS all train on randomly drawn pixels, and, to our knowledge, photometric stereo networks have not emphasized difficult regions through the draw itself. Methods for other tasks do, but they predict every point on its own [Kirillov 2020], [Bae 2021]. In SDM-UniPS, the drawn pixels attend to each other, so it is not clear whether the benefit of such a draw carries over. Chapter 5 tests this with a draw guided by the wavelet energy.

**The context of the drawn pixels.** Deformable attention and carrier tokens could give a drawn pixel context that does not depend on the draw, but we found no work that uses them in such a decoder. Chapter 6 adds both. Chapter 7 then takes up a question that arose from our own results: what changes when the drawn pixels no longer attend to each other.

In short, this chapter defined the task, introduced the concepts we need, and showed where our three changes stand in relation to earlier work. The building blocks themselves are not ours. What we contribute is their adaptation to SDM-UniPS and a controlled test of each change, whether or not it improves the accuracy. Such a test needs a common basis, so the next chapter describes what all our models share.