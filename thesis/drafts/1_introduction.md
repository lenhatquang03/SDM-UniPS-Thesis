# Introduction

This chapter introduces the problem that this thesis works on and what we do about it. We first explain the task and why it is useful and difficult. We then describe the existing methods briefly and name three places where SDM-UniPS, the network we start from, could be improved. From these places follow the four questions that the thesis answers. Finally, we list our contributions and give an overview of the remaining chapters.

## Problem Statement

This thesis deals with estimating the surface normals of an object from photographs. A surface normal is the direction in which the surface faces at a point, and a normal map gives this direction for every pixel of an image. Photometric stereo [Woodham 1980] recovers the normal map from several images that a fixed camera takes of the object under different lights. We study its universal form [Ikehata 2022], in which nothing is known about the lights: the input is a set of images together with the mask of the object, and the output is the normal map.

Normal maps are useful because they show the small details of a surface. For example, photometric stereo can help to make detailed 3D models of old and valuable objects [Mélou 2022].

The original form of photometric stereo needs to know the direction of the light in every image. Measuring the lights is not always practical. One way is to place a white sphere next to the object, but this is difficult if the object is precious or fragile. Another way is a dome with calibrated lights, but a large object does not fit inside it [Mélou 2022]. A universal method needs neither the sphere nor the dome. The object can stay where it is, and any clear change of light between the images can be used, for example a lamp that is moved by hand.

However, the normals are harder to estimate when the lights are unknown. The brightness of a pixel depends on the normal, the material and the light at the same time, and only the images are given. A dark pixel, for instance, may belong to a part of the surface that faces away from the light, to a cast shadow or to a dark material. Universal methods therefore learn from rendered objects, whose normals are known, how to tell these cases apart. SDM-UniPS [Ikehata 2023], one of these methods, already recovers very detailed normal maps, but the problem is not solved. On the benchmark DiLiGenT [Shi et al. 2016], its average error is 5.8° when all 96 images of an object are used [Ikehata 2023]. The error is only 1.5° for the simplest object, a ball, but 10.2° for the most difficult one. The errors are larger when fewer images are available. In this thesis, we look for changes to SDM-UniPS that make its normals more accurate.

## Existing Methods and Possible Improvements

Photometric stereo methods differ in what they know about the lights. Calibrated methods, such as PS-FCN [Chen 2018], are given the direction of the light in every image, so somebody has to measure it first. Uncalibrated methods, such as SDPS-Net [Chen 2019], estimate the lights themselves, but they assume that every image has a single distant light. Universal methods make no such assumption. The first of them was UniPS [Ikehata 2022]. SDM-UniPS [Ikehata 2023] improved on it and reduced the average error on DiLiGenT from 14.7° to 5.8°.

SDM-UniPS consists of an encoder and a decoder. The encoder turns every image into a feature map. It uses a convolutional network, called the backbone, and lets the images exchange information. The decoder then predicts the normals of single pixels. During training, it does not predict all pixels of an object, but 2048 pixels that are drawn at random. These pixels exchange information through attention, so each of them can use what the others have seen. Newer networks, such as LINO-UniPS [Chen 2026] and GeoUniPS [Tam 2026], reach lower errors with stronger encoders and more training data, but they also decode randomly drawn pixels. [[Related Works]] describes these methods in more detail.

We see three places for improvement in SDM-UniPS. The first is the backbone. Its depthwise convolutions have one small kernel for each channel. The same kernel has to collect information from the neighbourhood of a point and keep the fine changes of brightness. A kernel that averages over its neighbourhood smooths these fine changes away, although the normals depend on them.

The second place is the choice of the training pixels. The 2048 pixels are drawn uniformly, so every pixel of the object has the same chance. If a large part of the object is smooth, most of them fall on regions where neighbouring pixels have almost the same normal. Creases and other small details then receive only a few pixels. These details matter, because in our own experiments the errors are largest on the most curved parts of the objects (see [[Accuracy of B2 by Curvature]]).

The third place is the decoder. A drawn pixel reads the feature map only at its own position. Within the decoder, it learns about the rest of the object only from the other drawn pixels. How much it learns therefore depends on where these pixels happen to lie.

There is also a practical problem. The authors of SDM-UniPS released the network, its trained weights and the code to run it, but not the code to train it. Without training code, we cannot change the network and measure whether the change helps.

## Research Objectives and Conceptual Framework

The aim of this thesis is to make the normals predicted by SDM-UniPS more accurate, and to understand why a change helps or does not help. We wrote our own training code and used it to train a baseline, called Model A. We then changed the three parts of SDM-UniPS named above. All models are trained on the same synthetic objects with the same settings. They are then tested on other synthetic objects, also the same for every model, and on the ten real objects of DiLiGenT. A difference between two models therefore comes from the change between them or from the randomness of training, which we also measured. Figure 1.1 shows how the models build on each other.

[FIGURE: Figure/fig_model_overview.pdf — The main models of this thesis, with what each of them changes and the question and chapter it belongs to.]

The thesis answers four questions, one for each of Chapters 4 to 7.

**Question 1.** Does replacing the depthwise convolutions in the backbone of SDM-UniPS with wavelet convolutions make the predicted normals more accurate? A wavelet convolution [Finder 2024] first separates the coarse and the fine content of a feature map and then filters each with its own kernels. Collecting information from a larger area should then no longer smooth away the fine changes. The model with this change is called B1, and all later models build on it.

**Question 2.** Does drawing the training pixels by their wavelet energy, instead of uniformly, make the predicted normals more accurate, and if not, why? The wavelet energy is large where the input changes quickly, for example at a crease. It comes from the wavelet transform that B1 already computes. We call this way of drawing pixels Wavelet-Energy Saliency Sampling (WESS), and the model trained with it B2. WESS is the frequency-aware saliency sampling in the title of this thesis.

**Question 3.** Does context from the dense feature map, read through deformable attention and carrier tokens, make the predicted normals more accurate, and does it reduce the cost of WESS? Here, the cost of WESS is the accuracy that a model loses when it is trained with WESS instead of a uniform draw. Deformable attention [Xia 2022] lets a pixel read several points of the feature map around its own position. Carrier tokens [Hatamizadeh 2024] are a small set of vectors that summarize the whole object. The model with both is called Model C.

**Question 4.** When the drawn pixels no longer attend to each other, does WESS with importance weights beat a uniform draw, and does the gain come from where the energy map places the draw? This question was not planned from the start, but arose from the answer to the second one. In SDM-UniPS, the drawn pixels attend to each other, so a different draw also changes the information that each pixel receives. Our decoupled decoder avoids this with two separate sets of pixels: one gives the information, and the other is used for the loss. Importance weights correct the loss for drawing some pixels more often than others, and WESS with these weights is called WESS-IW. The models with this decoder are Model D, which draws uniformly, and Model D + WESS-IW.

## Contributions

This thesis makes five contributions.

First, we provide a training pipeline for SDM-UniPS, for which no training code was released, and an evaluation in which all models see the same images and are scored on the same pixels. We used them for the thirteen training runs that this thesis compares.

Second, we found a problem in the released network. A part of it with more than half of all parameters can stop learning without any visible sign. We explain how this happens and correct it with normalization layers.

Third, we show that wavelet convolutions in the backbone make SDM-UniPS slightly more accurate on real objects. With 16 images per object, the average error on DiLiGenT is 0.24° lower than that of Model A. A large part of this gain comes from one object, and there is no gain with 4 images.

Fourth, we propose WESS and show that it does not help in the original decoder: B2 is less accurate than B1, by 0.42° with 16 images. We also looked for the reason. Because the drawn pixels attend to each other, a non-uniform draw shifts the gradients that the network learns from. We measured this shift, and importance weights do not remove it.

Fifth, we propose two decoders that deal with this dependence in different ways. Model C adds information that does not depend on the draw. It is more accurate than B1 with 4 images but less accurate with 8 and 16, and WESS no longer costs accuracy on average with 16 images. The decoupled decoder separates the two sets of pixels. With it, WESS-IW is more accurate than a uniform draw, by 0.42° with 8 images and 0.27° with 16. However, Model D + WESS-IW is only as accurate as B1 with 16 images, so we call it a promising variant and not an established improvement.

These gains are small, and most models were trained only once. All our models are also less accurate than the published SDM-UniPS, which was trained on much more data. The contribution of this thesis is therefore not a new best result, but a controlled comparison that shows which changes help, which do not, and what we could find out about the reasons.

## Organization of Thesis

The remainder of this thesis is organized as follows.

Chapter 2 defines the scope of the thesis and introduces the concepts that the later chapters need. It then reviews photometric stereo networks, together with earlier work on wavelets, pixel sampling and attention, and ends with the research gap.

Chapter 3 describes what all our models share. It presents the datasets, explains SDM-UniPS step by step, and describes our training pipeline and the correction that leads to Model A. It also explains how we evaluate a model and when we consider a difference between two models to be larger than the noise of training.

Chapter 4 answers the first question. It explains the wavelet convolution, shows how it fits into the backbone, and compares B1 with Model A.

Chapter 5 answers the second question. It describes how WESS turns the wavelet energy into a draw, and checks before training that the energy points at the curved parts of a surface. It then reports the results of B2 and looks for the reason why B2 is less accurate than B1.

Chapter 6 answers the third question. It adds deformable attention and carrier tokens to the decoder and trains the resulting Model C with a uniform draw and with WESS.

Chapter 7 answers the fourth question. It introduces the decoupled decoder and compares a uniform draw, WESS-IW, and a control that is as concentrated as WESS-IW but placed at random.

Chapter 8 compares all models with each other. It discusses their cost, the difference between synthetic and real objects, the distance to the published results, and the limits of our conclusions.

Chapter 9 summarizes the answers to the four questions and suggests future work. The appendices contain the hyperparameters, the results for each object, and the derivations behind Chapters 3 and 5.

In short, this chapter introduced universal photometric stereo, the three parts of SDM-UniPS that we want to improve, and the four questions that we ask about them. Before we turn to our own models, the next chapter explains the concepts they need and shows how they relate to earlier work.
