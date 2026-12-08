# Hyperparameters

This appendix collects the settings of every run in this thesis in one place. Table A.1 gives the training settings that all runs share, Table A.2 the architecture of Model A together with what each later model replaces or adds, Table A.3 what distinguishes each of the thirteen runs, and Table A.4 the evaluation settings. The settings themselves are explained where they are first used, in Chapter 3 for the shared ones and in Chapters 4 to 7 for those of each change, and every table names the section in which a setting is explained; this appendix only gathers them.

## Shared Training Settings

Every run was trained with the settings of Table A.1, on an RTX 5090 (see [[Hardware and Shared Settings]]). The loss, the optimizer and the effective batch size are those of the paper, with two departures explained in [[Training Pipeline]]: gradient accumulation in place of a batch of 8 objects, and a WSD schedule in place of the step schedule of the paper. Two more settings differ from the paper (Table 8.3): the training data, 3450 objects from hdlong-complexv1, MerlMix and PolarPS instead of the 34,921 scenes of PS-Mix, and the number of images per training sample, 10 instead of 3 to 6. <!-- lint-ok: W02 -->

Table: Training settings shared by every run of the thesis, with the section that explains each of them.

| Setting | Value | Explained in |
|---|---|---|
| Training objects | 3450 (1668 from hdlong-complexv1 and MerlMix, 1782 from PolarPS); pool fingerprint `dca709407e0adb11` | [[Object Pool and Splits]] |
| Random seed | 42 | [[Hardware and Shared Settings]] |
| Images per object | $K = 10$ | [[From Objects to Training Samples]] |
| Resolutions | training $R = 512$, canonical $G = 256$, so $P = 2$ | [[Scale-invariant Spatial-light Feature Encoder]] |
| Augmentation | horizontal and vertical flips of the whole sample, each with probability 0.5, independently; each image divided by a scalar drawn uniformly between its mean and maximum foreground intensity | [[From Objects to Training Samples]] |
| Decoded pixels per object | $m = 2048$ | [[Training Pipeline]] |
| Loss | mean of $\lVert \hat{n}_i - n_i \rVert^2$ over the decoded pixels | [[Training Pipeline]] |
| Batch | 2 objects per micro-batch, gradients of 4 micro-batches accumulated, effective batch 8 | [[Training Pipeline]] |
| Optimizer | AdamW, $\beta_1 = 0.9$, $\beta_2 = 0.999$, peak learning rate $10^{-4}$, weight decay 0.05 | [[Training Pipeline]] |
| Schedule | WSD: linear warmup over 5 epochs, constant at $10^{-4}$, cosine decay to 1% of the peak from step 56,592 to step 65,232 | [[Training Pipeline]] |
| Length | 151 epochs of 432 optimizer steps | [[Training Pipeline]] |
| Gradient clipping | global norm 1.0 | [[Training Pipeline]] |
| Precision | bfloat16 mixed precision | [[Training Pipeline]] |
| Skipped steps | non-finite gradient, or a norm above 100 times the median of the last 200 applied steps; the run stops after 20 skips in a row or more than 30% of the last 200 steps | [[Training Pipeline]] |
| Model selection | weights with the lowest validation loss, checked after every epoch; no early stopping | [[Evaluation Protocol]] |

Model A is the only run whose schedule was not set in advance. It was launched for 200 epochs with the decay triggered automatically once the validation loss had not improved by more than 0.5% for ten consecutive epochs, after at least 40 epochs; the trigger fired at step 56,592 and shortened the run to 151 epochs. Every later run was given this schedule explicitly, so all thirteen runs have the same learning rate at every step.

## Architecture Settings

Table A.2 lists the architecture of Model A as described in [[SDM-UniPS]] and, below it, what B1, Model C and the decoupled decoder change. B2 and its variants use the architecture of B1 unchanged, since WESS changes only which pixels are drawn in training.

Table: Architecture settings of Model A and the changes of the later models, with the section that explains each of them.

| Part | Setting | Explained in |
|---|---|---|
| Backbone | ConvNeXt-T: stem and 4 stages of 3, 3, 9 and 3 blocks with 96, 192, 384 and 768 channels; $7 \times 7$ depthwise convolutions | [[Scale-invariant Spatial-light Feature Encoder]] |
| Light-axis communication in the encoder | 0, 2, 3 and 5 Transformer blocks after stages 1 to 4, each as wide as its stage (192, 384 or 768 channels, with a feed-forward layer of the same width), 8 heads | [[Scale-invariant Spatial-light Feature Encoder]] |
| Fusion head | UPerNet with PPM, 256 channels; GroupNorm with 32 groups before each of its 12 ReLUs | [[Baseline Correction: the Dead Coarse Branch]] |
| GLC | 256 channels at a quarter of the resolution, $128 \times 128$ at $R = 512$; Gaussian smoothing only when $P > 4$, i.e. never at $R = 512$ | [[Deviations from the Released Code]] |
| Light-axis aggregation | first Transformer: 2 blocks of 256 channels; second Transformer: 3 blocks of 384 channels; PMA with one learned seed | [[Non-local Interaction with Pixel-sampling Transformer]] |
| Spatial-axis communication | $L = 2$ Transformer blocks of 384 channels | [[Non-local Interaction with Pixel-sampling Transformer]] |
| Transformer blocks of the decoder | 8 heads, feed-forward width 1024; attention dropout 0.1 in every Transformer block (training only) | [[Non-local Interaction with Pixel-sampling Transformer]] |
| Prediction head | MLP $384 \to 192 \to 3$ with a ReLU, followed by L2 normalization | [[Normal Prediction Head]] |
| Parameters of Model A | 62,759,855 | [[Tensor Shapes in a Stage-1 Layer]] |
| B1: depthwise convolutions | WTConv with the Haar basis, $5 \times 5$ kernels, 3, 3, 2 and 1 cascade levels in stages 1 to 4; 63,835,535 parameters | [[Wavelet Convolution]]; [[Number of Cascade Levels per Stage]] |
| Model C: deformable pixel attention | reach $s = 4$ GLC cells, $G = 4$ groups of $P = 4$ points, 8 heads of 32 channels, MLP $256 \to 1024 \to 256$ | [[Deformable Pixel Attention]] |
| Model C: carrier tokens | $8 \times 8$ windows, at most 64 carriers (empty windows dropped), position MLP $2 \to 512 \to 384$, $L = 2$ layers of hierarchical attention; 67,890,845 parameters | [[Carrier Tokens]] |
| Decoupled decoder | context set of $m_U = 2048$ pixels drawn uniformly without replacement; no new parameters (63,835,535, as B1); training only | [[Decoupled Context and Query Sets]] |

Note that $P$ has two meanings in this thesis, as in the papers it comes from: in Chapter 3 it is the ratio $R / G$ of the training and canonical resolutions, and in Chapter 6 the number of points read per group by the deformable pixel attention. Table A.2 names both explicitly.

## Settings of Each Run

Table A.3 lists the thirteen trained runs in the order of Chapters 3 to 7, with the model each of them trains and the rule by which it draws the $m = 2048$ decoded pixels in training. Everything not listed is the same for all runs.

Table: The thirteen trained runs, with the chapter that reports each of them, its model and its training draw.

| Run | Chapter | Model | Training draw |
|---|---|---|---|
| Model A | 3 | Model A | uniform, without replacement |
| B1 | 4 | B1 | uniform, without replacement |
| B2 ($\tau = 1$, $\lambda = 1$) | 4, 5 | B1 | WESS code with $\lambda = 1$, i.e. uniform |
| B2 ($\tau = 2$, $\lambda = 0.25$) | 5 | B1 | WESS, $\tau = 2$, $\lambda = 0.25$ |
| B2 | 5 | B1 | WESS, $\tau = 1$, $\lambda = 0.25$ |
| B2 ($\tau = 1$, $\lambda = 0$) | 5 | B1 | WESS, $\tau = 1$, $\lambda = 0$ |
| B2 ($\tau = 0.5$, $\lambda = 0.25$) | 5 | B1 | WESS, $\tau = 0.5$, $\lambda = 0.25$ |
| B2-IW | 5 | B1 | WESS, $\tau = 1$, $\lambda = 0.25$, with replacement and importance weights |
| Model C | 6 | Model C | WESS code with $\lambda = 1$, i.e. uniform |
| Model C + WESS | 6 | Model C | WESS, $\tau = 1$, $\lambda = 0.25$ |
| Model D | 7 | B1 with the decoupled decoder | queries by the WESS code with $\lambda = 1$, i.e. uniform |
| Model D + WESS-IW | 7 | B1 with the decoupled decoder | queries by WESS, $\tau = 1$, $\lambda = 0.25$, with replacement and importance weights |
| Model D + shuffled WESS-IW | 7 | B1 with the decoupled decoder | as Model D + WESS-IW, with the energy map permuted at every draw and its temperature matched to the ESS of the real map |

Every draw by WESS uses the settings of [[Wavelet-Energy Saliency Sampling]] apart from $\tau$ and $\lambda$: the energy of the raw level-1 sub-bands of the first WTConv layer of stage 1, reduced over the $K$ images by the mean of the top 2, a rim of $q = 2$ cells excluded from the reweighting, and a uniform draw for any object whose interior holds fewer than 256 pixels. Without importance weights, WESS draws without replacement, and the importance weights are those of Equation (5.13), at most $1/\lambda = 4$.

## Evaluation Settings

Table A.4 gives the settings of the three evaluation sets of [[Evaluation Protocol]]. They are the same for every run, and none of them depends on the sampler or the decoder used in training.

Table: Evaluation settings of the validation split, the test split and DiLiGenT.

| Setting | Validation | Test | DiLiGenT |
|---|---|---|---|
| Objects | 431 synthetic | 431 synthetic | 10 real |
| Renders or trials | 1 fixed render per object | 5 fixed renders per object | 10 trials per object and $K$ |
| Images per object | 10 | 10 | $K = 4$, 8 and 16 of the 96, drawn with the seed 2024 |
| Pixels scored | 2048 fixed pixels, drawn uniformly outside the network | 2048 fixed pixels, drawn uniformly outside the network | every pixel inside the mask, decoded in sets of 2048 |
| Used for | selecting the weights of a run, after every epoch | one evaluation of the selected weights, after the last epoch | the main comparison, paired trial by trial, with $\delta = 0.08$° |
