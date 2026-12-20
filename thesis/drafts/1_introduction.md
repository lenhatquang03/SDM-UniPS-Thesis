# Introduction

This chapter introduces the problem and names three places where SDM-UniPS, the network we start from, could be improved. From these places follow the four questions that the thesis answers, and we then list our contributions and the remaining chapters.

## Problem Statement

This thesis deals with estimating the surface normals of an object from photographs, i.e. the direction in which the surface faces at every pixel. Photometric stereo [Woodham 1980] recovers this normal map from several images that a fixed camera takes of the object under different lights. We study its universal form [Ikehata 2022], in which nothing is known about the lights: the input is a set of images together with the mask of the object, and the output is the normal map. Normal maps show the small details of a surface, which can help, for example, to make detailed 3D models of old and valuable objects [Mélou 2022].

However, the normals are harder to estimate when the lights are unknown. Universal methods therefore learn the relation between images and normals from rendered objects, whose normals are known. SDM-UniPS [Ikehata 2023], one of these methods (see [[Related Works]]), already recovers very detailed normal maps, but the problem is not solved. On the benchmark DiLiGenT [Shi et al. 2016], its average error is 5.8° when all 96 images of an object are used, with 1.5° for the simplest object, a ball, and 10.2° for the most difficult one [Ikehata 2023], and the errors are larger when fewer images are available. In this thesis, we look for changes to SDM-UniPS that make its normals more accurate.

## Possible Improvements

SDM-UniPS consists of an encoder and a decoder. The encoder turns every image into a feature map with a convolutional network, called the backbone, and lets the images exchange information. The decoder predicts the normals of single pixels. During training, these are 2048 pixels drawn at random and exchange information through attention.

We see three places for improvement in SDM-UniPS. The first is the backbone. Its depthwise convolutions have one small kernel for each channel, which has to collect information from the neighbourhood of a point and keep the fine changes of brightness. A kernel that averages over its neighbourhood smooths these fine changes away, although the normals depend on them. The second place is the choice of the training pixels. They are drawn uniformly, so if a large part of the object is smooth, creases and other small details receive only a few of them. These details matter, because in our own experiments the errors are largest on the most curved parts of the objects (see [[Accuracy of B2 by Curvature]]). The third place is the decoder. A drawn pixel reads the feature map only at its own position and learns about the rest of the object only from the other drawn pixels, so how much it learns depends on where these pixels happen to lie.

There is also a practical problem. The network, its trained weights and the code to run it were released, but not the code to train it, and without training code we cannot change the network and measure whether the change helps.

## Research Objectives and Conceptual Framework

The aim of this thesis is to make the normals predicted by SDM-UniPS more accurate, and to understand why a change helps or does not help. We wrote our own training code, used it to train a baseline, called Model A, and then changed the three parts named above. All models are trained with the same settings on the same synthetic objects, and tested on the same other synthetic objects and the ten real objects of DiLiGenT. A difference between two models therefore comes from the change between them or from the randomness of training, which we also measured. Figure 1.1 shows how the models build on each other. The thesis answers four questions, one for each of Chapters 4 to 7.

[FIGURE: Figure/fig_model_overview.pdf — The main models of this thesis, with what each of them changes and the question and chapter it belongs to.]

**Question 1.** Does replacing the depthwise convolutions in the backbone of SDM-UniPS with wavelet convolutions make the predicted normals more accurate? A wavelet convolution [Finder 2024] filters the coarse and the fine content of a feature map separately. The model with this change is called B1, and all later models build on it.

**Question 2.** Does drawing the training pixels by their wavelet energy, instead of uniformly, make the predicted normals more accurate, and if not, why? The wavelet energy is large where the input changes quickly, for example at a crease. We call this draw Wavelet-Energy Saliency Sampling (WESS), the frequency-aware saliency sampling in the title of this thesis, and the model trained with it B2.

**Question 3.** Does context from the dense feature map, read through deformable attention and carrier tokens, make the predicted normals more accurate, and does it reduce the cost of WESS? This cost is the accuracy that a model loses when it is trained with WESS instead of a uniform draw. Deformable attention [Xia 2022] lets a pixel read several points around its own position, and carrier tokens [Hatamizadeh 2024] are a small set of vectors that summarize the whole object. The model with both is called Model C.

**Question 4.** When the drawn pixels no longer attend to each other, does WESS with importance weights beat a uniform draw, and does the gain come from where the energy map places the draw? This question was not planned from the start, but arose from the answer to the second one. Our decoupled decoder uses two separate sets of pixels, one that gives the information and one for the loss. Importance weights correct the loss for drawing some pixels more often than others, and WESS with these weights is called WESS-IW. The models with this decoder are Model D, which draws uniformly, and Model D + WESS-IW.

## Contributions

This thesis makes five contributions. First, we provide a training pipeline for SDM-UniPS and an evaluation in which all models see the same images and are scored on the same pixels, and used them for thirteen training runs. Second, we found that a part of the released network with more than half of all parameters can stop learning without any visible sign. We explain how this happens and correct it with normalization layers. Third, we show that wavelet convolutions make SDM-UniPS slightly more accurate on real objects: with 16 images per object, the average error on DiLiGenT is 0.24° lower than that of Model A. A large part of this gain comes from one object, and there is no gain with 4 images.

Fourth, we propose WESS and show that it does not help in the original decoder: because the drawn pixels attend to each other, a non-uniform draw shifts the gradients that the network learns from. We measured this shift, and found out that importance weights do not remove it. Fifth, we propose two decoders that deal with this dependence. Model C adds information that does not depend on the draw. It is more accurate than B1 with 4 images but less accurate with 8 and 16, and WESS no longer costs accuracy on average with 16 images. With the decoupled decoder, WESS-IW is more accurate than a uniform draw, by 0.42° with 8 images and 0.27° with 16. However, Model D + WESS-IW is only as accurate as B1 with 16 images, so we call it a promising variant and not an established improvement.

These gains are small, and most models were trained only once. All our models are also less accurate than the published SDM-UniPS, which was trained on much more data. The contribution of this thesis is therefore not a new best result, but a controlled comparison that shows which changes help, which do not, and what we could find out about the reasons.

## Organization of Thesis

Chapter 2 introduces the concepts that the later chapters need and reviews earlier work. Chapter 3 describes what all our models share: the datasets, SDM-UniPS, our training pipeline with the correction that leads to Model A, and the evaluation. Chapters 4 to 7 answer the four questions in turn. Chapter 4 compares B1 with Model A, Chapter 5 describes WESS and looks for the reason why B2 is less accurate than B1, Chapter 6 trains Model C with a uniform draw and with WESS, and Chapter 7 introduces the decoupled decoder and tests WESS-IW with it. Chapter 8 compares all models and discusses the limits of our conclusions. Chapter 9 summarizes the answers and suggests future work. The appendices contain the hyperparameters and the results for each object.

In short, this chapter introduced universal photometric stereo, the three parts of SDM-UniPS that we want to improve, and our four questions. The next chapter explains the concepts behind our models and shows how they relate to earlier work.
