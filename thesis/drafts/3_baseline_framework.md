# Baseline and Experimental Framework

> NOTE: 3.2 says what SDM-UniPS does (paper view); 3.3 says what this thesis built or changed and only points back to 3.2. Each fact once.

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

where each object is named with its surface texture, for example `3DPastry003_HQ-4K-JPG@beige-fabric` in MerlMix and `CaveCrystal01@1K-Leopard_skin-diffuse` in hdlong-complexv1.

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

A representative example is shown below:
```
PolarPS/blob05@wooden-bedside-003/
  blob05_x_-16_y_297@wooden-bedside-003_x_-34_y_142/
    Metal042A_1K-JPG_Color#marble_35_basecolor-1K/
      light-01/S0.exr
```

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

### From Objects to Training Samples

The raw images from hdlong-complexv1 and MerlMix have a resolution of 256 x 256 pixels. PolarPS's resolution is higher, at 512 x 512 pixels, and DiLiGenT's is 612 x 512 pixels. To avoid unnecessary technical decisions later on, we decided to make 512 x 512 the common input size for training.

Note that the training sample granularity is per object, and not per image. Each object sample was rendered as K = 10 images, which were re-drawn every epoch.

For hdlong-complexv1 and MerlMix, we first randomly picked a camera. Then, for each of the K = 10 images, the object's view was generated as a random Dirichlet-weighted mix of one point-, one directional-, and one environment-light render. Each render was first normalized by its corresponding average light intensity in `light_means.config`, then masked, and upsampled to the common input size.

For PolarPS, we simply drew K = 10 of the 32 lights at random. The object mask was derived through the binarization of the ground-truth normals with a magnitude threshold of 0.5.

Finally, as a training-only augmentation, each of the K images was given a 50/50 chance of being flipped horizontally and, independently, a 50/50 chance of being flipped vertically. Each image was further divided by a scalar value randomly drawn between the average and maximum foreground intensities.

### Object Pool and Splits

To ensure fair comparisons, all models were trained and evaluated on a common pool of objects. The pool consists of 1198 hdlong-complexv1, 886 MerlMix, and 2228 PolarPS objects, making up a total of 4312 objects. It was split into the training, validation, and test sets at the object level with a size ratio of 8:1:1, respectively. The partition was made to respect the pool's object ratio across the three data sources.

DiLiGenT was never used for training or for checkpoint selection, which relied on the validation loss. Instead, it only provided the final comparison.

## SDM-UniPS

## Implementation Details

### Training Pipeline

### Deviations from the Released Code

### Baseline Correction: the Dead Coarse Branch

### Hardware and Shared Settings

## Evaluation Protocol

