# Background and Literature Review

This chapter places the thesis in its field. We first define the task and what we leave out, and then introduce the concepts that the later chapters rely on: how an image depends on the surface normals, the convolutional and attention layers of SDM-UniPS, the wavelet transform and importance sampling. Next, we review the photometric stereo networks that led to SDM-UniPS and followed it, together with the work on wavelets, pixel sampling and attention that our changes build on. Finally, we summarize what this work leaves open and which of these gaps we address.

## Scope of Research

Photometric stereo estimates the surface normals of an object from several images taken by a fixed camera under changing light [Woodham 1980]. Because neither the camera nor the object moves, a pixel shows the same surface point in every image, and only its brightness changes. How the brightness changes depends on the orientation of the surface at that point, which makes it possible to estimate one normal per pixel, i.e. a normal map with the same resolution as the images.

The methods differ in what they need to know about the light, and Ikehata distinguishes three settings [Ikehata 2022]. In the *calibrated* setting, the light of every image is measured beforehand, for example its direction and its intensity. In the *uncalibrated* setting, the light is unknown, but it still has to follow an assumed model, often a single light source in a dark room. In the *universal* setting, the light is unknown and no model is assumed, so the images may be taken under lamps, daylight or a mixture of both. This thesis deals with the universal setting. Note that the word "universal" refers only to the light and not to the material, since objects such as mirrors or transparent objects still have to be excluded [Ikehata 2022].

Our models receive the images of one object together with its mask, and they predict only the normal map. We neither integrate the normals into a depth map nor estimate the material of the object or the light sources. As in SDM-UniPS [Ikehata 2023], the camera is assumed to be orthographic, which means that all viewing rays are parallel. For a real camera, this is an approximation that holds when the object is small compared with its distance to the camera [Woodham 1980]. Methods that combine several views of an object, or that are designed for a calibrated light source close to it, are outside our scope.

We also do not design a new network from scratch. We start from SDM-UniPS and change three of its parts: the convolutions of its backbone, the way the training pixels are drawn, and the part of the decoder in which the drawn pixels exchange information. The literature we review follows from this choice. Besides the development of photometric stereo up to the universal networks, we cover wavelets in convolutional networks, the non-uniform sampling of training pixels, and attention mechanisms that gather context at a limited cost.

## Background

This section introduces the concepts that the following chapters build on. We keep to the general ideas, and each later chapter adds the details it needs.

### Image Formation and Surface Normals

A surface normal is the unit vector $n$ that is perpendicular to the surface at a point. Photometric stereo can estimate it because the brightness of the point depends on it. Figure 2.1(a) shows the directions involved: the light reaches the point from the direction $l$, and the camera sees it from the direction $v$. For a single distant light source of intensity $e$, the observed brightness of the point is [Chen 2019]

$$I = e \, \rho(n, l, v) \, \max(n^\top l, 0).$$

The last factor is the cosine of the angle $\theta$ between the normal and the light, set to zero where the surface is turned away from the light. The factor $\rho$ is the bidirectional reflectance distribution function (BRDF) of the material, which describes how strongly the material reflects the light from $l$ towards $v$.

[FIGURE: Figure/fig_photometric_stereo.pdf — Principle of photometric stereo: (a) the normal $n$, the light direction $l$ and the view direction $v$ at a surface point; (b) the object Cat of DiLiGenT [Shi et al. 2016] under four of its lights, and its ground-truth normal map.]

The simplest material is a Lambertian one, which looks equally bright from every viewing direction. Its BRDF is a constant, called the albedo. In this case, three images under known lights that do not lie in one plane are enough: Equation (2.1) gives three linear equations per pixel, from which both the normal and the albedo follow [Woodham 1980]. Most real materials are not Lambertian, however. A polished metal, for example, has specular highlights, i.e. bright spots that also depend on the view direction. For the MERL database, the BRDFs of more than 130 real materials were measured, among them metals, plastics, painted surfaces and cloth [Matusik 2003].

Equation (2.1) also treats every point on its own and assumes a single light. On a real object, one part of the surface can block the light of another part, which gives a cast shadow, or reflect light onto it, which is called inter-reflection [Ikehata 2018]. Under several lamps or under daylight, the contributions of all light sources add up, and neither their number nor their directions are known in the universal setting. The equation can then no longer be solved directly, so universal methods learn the relation between images and normals from data. The images still hold the evidence: the features of a network trained to estimate unknown lights were found to resemble attached shadows (the regions turned away from the light), shading and specular highlights [Chen 2020], all of which depend on the normal.

A normal map stores the normal $n = (n_x, n_y, n_z)$ of every pixel in the frame of the camera, where $x$ points to the right, $y$ upwards and $z$ towards the camera. To show it as a colour image, the three components are mapped from $[-1, 1]$ to $[0, 1]$ by $(n + 1)/2$ and used as red, green and blue. A surface that faces the camera therefore appears light blue, as in Figure 2.1(b).

### Convolutional Building Blocks

The backbone of SDM-UniPS is the convolutional network ConvNeXt, which relies on depthwise convolutions. An ordinary convolution with $C$ input and $C$ output channels has one $k \times k$ kernel for every pair of channels, i.e. $k^2 C^2$ weights, and mixes neighbouring positions and channels at the same time. A depthwise separable convolution does this in two steps [Chollet 2017]. First, a depthwise convolution filters every channel $c$ of the input $x$ with a single kernel $w_c$,

$$y_c(u, v) = \sum_{i, j} w_c(i, j) \, x_c(u + i, v + j),$$

where $(u, v)$ is a position and $(i, j)$ runs over the $k \times k$ window around it. Equation (2.2) mixes positions but not channels. Then, a pointwise convolution, i.e. a convolution with a $1 \times 1$ kernel, mixes the channels at every position. The two steps need $k^2 C + C^2$ weights together. For $k = 7$ and $C = 96$, the size of the first stage of the backbone, this is 13,920 weights instead of 451,584.

A ConvNeXt block [Liu 2022] starts with a $7 \times 7$ depthwise convolution. A LayerNorm follows, and then two pointwise convolutions with a GELU, a smoother variant of the ReLU, between them. The first pointwise convolution expands the number of channels by a factor of 4, and the second one reduces it again. Finally, the result is multiplied by a learned scale per channel and added to the input of the block (the residual connection). LayerNorm [Ba 2016] brings the $C$ channels of each position to zero mean and unit variance and then applies a learned gain and offset. It needs no statistics over a batch. Figure 4.2 draws the block, with the wavelet convolution of Chapter 4 in the place of the depthwise convolution.

The early stages of such a backbone give fine feature maps, and the late stages give coarse but semantically richer ones. UPerNet [Xiao 2018], the fusion head of SDM-UniPS, combines them with two earlier ideas. The pyramid pooling module [Zhao 2017] averages the coarsest map over regions of several sizes, up to the whole image, and gives these averages back to every cell as global context. The feature pyramid network [Lin 2017] then upsamples the coarsest map and adds it to the next finer one, and so on up to the finest (see Figure 3.9). The reference code of UPerNet places a normalization layer between each convolution and its ReLU [MMSegmentation 2020], which the released SDM-UniPS omits. We add a GroupNorm [Wu 2018] there, which brings each group of channels of an image to zero mean and unit variance, for the reason given in [[Baseline Correction: the Dead Coarse Branch]].

### Attention and Transformers

A convolution combines a fixed window of positions with weights that are the same everywhere. In contrast, attention combines a set of feature vectors, called tokens, with weights that are computed from the tokens themselves [Vaswani 2017]. Let $X \in \mathbb{R}^{m \times C}$ be $m$ tokens that gather information, and $Y \in \mathbb{R}^{L \times C}$ the $L$ tokens they read from. Three learned matrices turn $X$ into queries $X W_Q$, and $Y$ into keys $Y W_K$ and values $Y W_V$, and attention computes

$$\mathrm{Attn}(X, Y) = \mathrm{softmax}\!\left(\frac{(X W_Q)(Y W_K)^\top}{\sqrt{d}}\right) Y W_V,$$

where $d$ is the number of channels of a query. The softmax gives an $m \times L$ matrix of weights. Row $i$ of this matrix sums to 1 and says how much query $i$ takes from each of the $L$ tokens. Dividing by $\sqrt{d}$ keeps the softmax from saturating. In multi-head attention, Equation (2.3) is computed several times in parallel, each time with different matrices and fewer channels, and a last matrix combines the results.

[FIGURE: Figure/fig_transformer_block.pdf — (a) The Transformer block with normalization before each part, adapted from [Dosovitskiy 2021] and drawn with separate tokens $X$ and $Y$; (b) the tokens that one query (yellow) reads in self-attention, where $Y = X$, and in cross-attention.]

Figure 2.2(b) shows the two cases we need. In self-attention, the two sets are the same, so the tokens read from each other. In cross-attention, the tokens of $X$ read from a different set and do not see each other. The drawn pixels of SDM-UniPS use self-attention, which Chapter 7 replaces with a form of cross-attention.

A Transformer block, shown in Figure 2.2(a), consists of multi-head attention followed by a small MLP that is applied to every token separately. Each of the two parts has a residual connection. The original Transformer normalizes after each part [Vaswani 2017], whereas the Vision Transformer applies a LayerNorm before it [Dosovitskiy 2021]. SDM-UniPS follows the second form, up to small details of its implementation.

Attention accepts any number of tokens, and it does not depend on their order: if the tokens of a set are permuted, the outputs of self-attention are permuted in the same way [Lee 2019]. Both properties suit photometric stereo, where the number of images varies and their order has no meaning. When the position of a token does matter, it has to be added to the features as a positional embedding [Vaswani 2017]. The cost of attention, however, grows with the product $m L$ of the two set sizes.

Attention can also reduce a set to a single vector. In pooling by multi-head attention (PMA) [Lee 2019], the only query is a learned vector, called a seed, that reads from all tokens of the set. Unlike the mean or the maximum, PMA learns which tokens to take into account.

### Wavelet Transform

The wavelet transform splits an image into an approximation at half the resolution and the details that this approximation has lost [Mallat 1989]. One level of the transform gives four sub-bands: one with the low frequencies, i.e. the approximation, and three with the high frequencies in the horizontal direction, in the vertical direction and in both. Applying the transform again to the approximation gives the details at the next coarser scale. Two properties make the transform useful for us. First, each coefficient belongs to a frequency band and also to a place in the image, so a large detail coefficient tells where the image changes. Second, no information is lost, because the image can be rebuilt from its sub-bands. We use the Haar wavelet, the simplest one, whose filters are given in [[Wavelet Convolution]].

### Importance Sampling

Suppose that a training loss is the mean of the losses $\mathcal{L}_i$ of $N$ pixels, but that only some of the pixels are drawn at each step. If they are drawn uniformly, the mean of their losses equals the mean over all $N$ pixels on average. If pixel $i$ is drawn with a probability $p_i$ instead, the pixels with a large $p_i$ count too often. Importance sampling corrects this by multiplying the loss of a drawn pixel by the weight $1/(N p_i)$ [Katharopoulos 2018]. For a single draw, the expected value is then

$$\mathrm{E}_{i \sim p}\!\left[\frac{1}{N p_i} \, \mathcal{L}_i\right] = \sum_{i=1}^{N} p_i \, \frac{1}{N p_i} \, \mathcal{L}_i = \frac{1}{N} \sum_{i=1}^{N} \mathcal{L}_i,$$

i.e. the loss of the uniform draw, as long as every $p_i$ is larger than zero. The probabilities then only change the noise of the gradient, which is smallest when $p_i$ is proportional to the length of the gradient of pixel $i$ [Katharopoulos 2018]. Note that Equation (2.4) assumes that the loss of a pixel does not depend on which other pixels are drawn. In SDM-UniPS the drawn pixels attend to each other, so this is not the case, and Chapter 5 examines the consequences.

## Related Works

### From Calibrated to Universal Photometric Stereo

The first learning-based methods are calibrated. DPSN [Santo 2017] is a fully connected network that maps the brightness values of one pixel to its normal, but it only works with the set of lights it was trained with. Two ideas removed this restriction. PS-FCN [Chen 2018] extracts features from every image with a shared convolutional network and keeps the maximum of each feature over the images. It therefore accepts any number of images in any order, and its convolutions also use the neighbourhood of a pixel. CNN-PS [Ikehata 2018] arranges the brightness values of one pixel in a map of fixed size and applies a convolutional network to this map. Such maps describe a pixel well when there are many images, but the accuracy drops considerably with fewer than about 10 [Ikehata 2021]. PS-Transformer [Ikehata 2021] therefore lets the images exchange information through self-attention, which is better suited to few images than a fixed operation such as the maximum.

Uncalibrated methods remove the need to measure the lights. SDPS-Net [Chen 2019] first estimates the direction and the intensity of every light and then predicts the normals from the images and these estimates. GCNet [Chen 2020] improves the estimation of the lights. It makes a first estimate of the lights and of the normals, computes the shading of the object from both, and then estimates the lights a second time with the normals and the shading as additional inputs. Both still describe the light of an image by one direction and one intensity. GCNet accordingly worked well under directional light in the tests of Ikehata, but had problems with other kinds of light [Ikehata 2022].

Universal methods drop the light model, and Table 2.1 lists the networks we compare here. UniPS [Ikehata 2022] replaces the physical light parameters with features, the global lighting contexts, which an encoder extracts from all images together. A decoder then predicts the normal of each pixel on its own. SDM-UniPS [Ikehata 2023] names three weaknesses of UniPS: the encoder loses detail because it only sees downsampled images, the decoder cannot use information from other pixels, and the training data has too little variety. It answers them with an encoder that splits the images instead of only shrinking them, a decoder in which 2048 randomly drawn pixels attend to each other, and the larger dataset PS-Mix. Its error on DiLiGenT is less than half that of UniPS. Chapter 3 describes SDM-UniPS in detail.

Table: Universal photometric stereo networks, with the number of rendered image sets they were trained on and the mean MAE on DiLiGenT with all 96 images.

| Network | Encoder | Decoder | Training sets | MAE (°) |
|---|---|---|---|---|
| UniPS [Ikehata 2022] | Downsampled images | Each pixel on its own | 10,099 | 14.7 |
| SDM-UniPS [Ikehata 2023] | Split and downsampled images, ConvNeXt | Random pixels that attend to each other | 34,921 | 5.80 |
| Uni MS-PS [Hardy 2024] | Transformer at several scales | All pixels, transposed convolutions | 100,000 | 5.38 |
| LINO-UniPS [Chen 2026] | Vision Transformer, light tokens, wavelet branch | As in SDM-UniPS | 100,000 | 4.75 |
| GeoUniPS [Tam 2026] | Adds a frozen 3D reconstruction model | Random pixels, two scales | 60,297 + PS-Mix | 4.65 |

Three networks followed SDM-UniPS. Uni MS-PS [Hardy 2024] refines the normal map from a low to the full resolution and predicts all pixels without drawing any, but it is much slower: for 16 images of DiLiGenT, Chen et al. measured 35.3 s, against 1.8 s for SDM-UniPS [Chen 2026]. LINO-UniPS [Chen 2026] adds learned tokens that collect the information about the light, so that the remaining features describe the surface, and wavelets that preserve detail. GeoUniPS [Tam 2026] adds features of a 3D reconstruction model trained on real images, which helps most when there are few images. The MAE of UniPS in Table 2.1 is taken from [Ikehata 2023], and the other four from [Tam 2026].

These networks differ in their architecture and in their training data at the same time, so the last column of Table 2.1 does not show which of the two made them better. When Uni MS-PS and LINO-UniPS were trained on PS-Mix, the data of SDM-UniPS, the three networks reached 5.75°, 5.60° and 5.80° [Chen 2026]. Much of the progress since SDM-UniPS therefore seems to come from the data. In this thesis, all models are trained on the same data, so a difference between two of them cannot come from the data.

### Frequency and Wavelet Methods

Photometric stereo networks tend to blur fine structures such as edges and wrinkles, which Ju et al. attribute partly to the smoothing effect of convolutions [Ju 2020]. One answer from image restoration is to change how a network reduces the resolution. MWCNN [Liu 2018] replaces the pooling layers of a U-Net with the wavelet transform and the upsampling layers with its inverse, so that no information is lost when the resolution is reduced. LINO-UniPS brings a similar idea to universal photometric stereo [Chen 2026]. It applies the wavelet transform to the input images, next to a branch with downsampled images, and the inverse transform when the features are upsampled. In its ablation on synthetic data, this branch reduced the MAE from 5.58° to 5.15°. The wavelets stand before and after its Vision Transformer, however, and not inside it.

A second line of work changes the convolution itself. RepLKNet [Ding 2022] enlarges the depthwise kernels up to $31 \times 31$ to cover a larger area, but the number of weights grows with the square of the kernel size. WTConv [Finder 2024] reaches a large area with small kernels that are applied to the sub-bands of a wavelet transform, so that the number of weights grows only logarithmically with the size of the area. It can replace a depthwise convolution without any other change to the network. Its authors aim at a large receptive field and a better response to low frequencies, and they tested it on classification, segmentation and detection. Whether it also helps a task that depends on fine changes of brightness, such as photometric stereo, is not known from their work.

### Non-uniform Sampling of Training Pixels

Many training samples teach a network little because it already predicts them well. Online hard example mining [Shrivastava 2016] therefore trains an object detector on the image regions with the highest current loss. PointRend [Kirillov 2020] applies the idea to single points of a segmentation mask: it draws most training points where the prediction is uncertain and the rest uniformly. A mild preference for uncertain points improved the accuracy, whereas a strong one was worse than a uniform draw. Bae et al. use the same principle to estimate normals from a single image, where large planar surfaces would otherwise dominate the training, and they also obtained the best result with a mixture of uncertain and uniformly drawn pixels [Bae 2021]. In both methods, a small MLP predicts each point from its own features, so the choice of the other points does not change its prediction. None of the three methods corrects the loss for the non-uniform choice, since a stronger emphasis on difficult samples is their purpose. Katharopoulos and Fleuret do correct it, with the importance weights of [[Importance Sampling]], for whole training samples instead of pixels [Katharopoulos 2018].

In photometric stereo, difficult regions have been emphasized through the loss instead. Attention-PSN [Ju 2020] learns a weight per pixel that strengthens a detail-preserving term of the loss at edges and wrinkles. LINO-UniPS multiplies the error of each pixel by a factor that grows with the predicted gradient of the normals [Chen 2026]. Such weights can only act on pixels that are decoded. In a network that decodes 2048 random pixels per training step, a small crease may contribute only a few pixels, however large their weights are.

### Attention with Limited Cost

Self-attention between all positions of a feature map is expensive, because its cost grows with the square of their number. Several methods limit what a position reads. The Swin Transformer [Liu 2021] restricts attention to small windows and shifts them from layer to layer, which makes the cost linear in the image size, but the shifting becomes less effective for large images [Hatamizadeh 2024]. FasterViT [Hatamizadeh 2024] keeps the windows and summarizes each of them in a few carrier tokens, which attend to each other and carry information between the windows. Deformable attention instead learns where to look. In Deformable DETR [Zhu 2021], each query reads a few points around a reference position, at offsets predicted from the query. DAT [Xia 2022] uses one set of shifted points for all queries, so that the points follow the content of the image, unlike fixed windows. Perceiver IO [Jaegle 2022] separates the input from the output: a small set of latent vectors reads the input, and every output query reads only these vectors, so the outputs do not depend on each other.

These methods were developed mainly for recognition tasks, or in the case of Perceiver IO for many kinds of data, and they start from a complete feature map or input. The decoder of SDM-UniPS limits the cost differently, by letting only the 2048 drawn pixels attend to each other. This keeps the memory constant for any image size and avoids the over-smoothing of local operations [Ikehata 2023]. The price is that, within the decoder, a pixel learns about the rest of the object only from the pixels that happen to be drawn with it.

## Summary and Research Gap

Universal photometric stereo has advanced quickly since SDM-UniPS, through better encoders and through more training data. We do not compete with the newest networks in accuracy. We use SDM-UniPS as a common basis and study three of its parts, for each of which the literature leaves a question open.

**The convolutions of the backbone.** Wavelets are not new to universal photometric stereo, since LINO-UniPS uses them around its Vision Transformer to preserve detail [Chen 2026]. WTConv, in turn, places them inside the convolutions of a backbone, but was tested on recognition tasks only [Finder 2024]. To our knowledge, nobody has replaced the convolutions inside the backbone of a universal photometric stereo network with wavelet convolutions and measured the effect of this change alone. Chapter 4 does this.

**The draw of the training pixels.** SDM-UniPS, LINO-UniPS and GeoUniPS all train on randomly drawn pixels. Photometric stereo networks have emphasized difficult regions through the weights of the loss, but, to our knowledge, not through the draw itself. Methods for other tasks do draw non-uniformly, but they predict every point on its own [Kirillov 2020], [Bae 2021]. In SDM-UniPS, the drawn pixels attend to each other, so it is not clear whether the benefit of such a draw carries over. Chapter 5 tests this with a draw guided by the wavelet energy.

**The context of the drawn pixels.** In the decoder of SDM-UniPS, a drawn pixel reads the dense feature map only at its own position, and everything else it learns there comes from the other drawn pixels. Deformable attention and carrier tokens could give it context that does not depend on the draw, but we found no work that uses them in such a decoder. Chapter 6 adds both. Chapter 7 then takes up a question that arose from our own results: what changes when the drawn pixels no longer attend to each other.

In short, this chapter defined the task, introduced the concepts we need, and showed where our three changes stand in relation to earlier work. The building blocks themselves are not ours. What we contribute is their adaptation to SDM-UniPS and a controlled test of each change, whether or not it improves the accuracy. Such a test needs a common basis, so the next chapter describes SDM-UniPS, the data, the training and the evaluation that all our models share.
