# Per-Object DiLiGenT Results

This appendix lists the mean MAE of every trained run on each DiLiGenT object, at the three numbers of images used throughout the thesis. The chapters report DiLiGenT mainly as the mean over the ten objects and as paired differences, and they break the differences down by object only at $K = 16$ and only for the runs they compare (Figure 4.3, Figure 5.5, Figure 6.4, Figure 7.3 and Figure 7.4). The tables below give the per-object values behind these figures for all thirteen runs, so that any comparison in the thesis can be followed object by object; they are also the reference for the comparison of all variants in [[Discussion]].

Every value is the mean MAE over the 10 trials of one object, as defined in [[Evaluation Protocol]]. Each trial draws $K$ of the 96 images of the object with the seed 2024, and every run sees the same draws, so two values in the same column are paired trial by trial. The last column is the mean over the ten objects, which is the mean MAE reported in the chapters, and the lowest value of each column is printed in bold. The runs are listed in the order of Chapters 3 to 7, and [[Settings of Each Run]] gives what each of them changes. A per-object value rests on 10 trials only, and the two trainings of B1, B1 and B2 ($\tau = 1$, $\lambda = 1$), differ by up to about 0.8° on single objects at $K = 16$ (Figure 5.5), so a difference between two runs on one object should be read against the difference between these two rows.

Table B.1 and Table B.2 give the results at $K = 4$, split into two tables to fit the page. Harvest is the most difficult object for every run, with errors between 22.35° and 23.68°, and Ball is the object on which the runs differ most, from 7.44° for Model C to 12.00° for B2 ($\tau = 0.5$, $\lambda = 0.25$).

Table: Mean MAE (°) of every run on Ball, Bear, Buddha, Cat and Cow at $K = 4$, over 10 trials per object, with the lowest value of each column in bold.

| Run | Ball | Bear | Buddha | Cat | Cow |
|---|---|---|---|---|---|
| Model A | 9.87 | **8.10** | 13.28 | 8.74 | 11.68 |
| B1 | 9.47 | 9.13 | 13.16 | 8.69 | 11.70 |
| B2 ($\tau = 1$, $\lambda = 1$) | 7.97 | 8.47 | **12.94** | 8.74 | 12.09 |
| B2 ($\tau = 2$, $\lambda = 0.25$) | 7.99 | 8.75 | 13.21 | 8.99 | 12.66 |
| B2 | 10.88 | 8.97 | 13.33 | 9.46 | 11.31 |
| B2 ($\tau = 1$, $\lambda = 0$) | 11.12 | 8.51 | 13.11 | 8.35 | 11.39 |
| B2 ($\tau = 0.5$, $\lambda = 0.25$) | 12.00 | 9.23 | 13.65 | 9.80 | 11.52 |
| B2-IW | 11.98 | 8.95 | 13.22 | 8.55 | 12.66 |
| Model C | **7.44** | 8.73 | 13.32 | 8.58 | 11.71 |
| Model C + WESS | 8.63 | 9.05 | 13.43 | 9.37 | **10.93** |
| Model D | 8.98 | 8.61 | 13.46 | 8.72 | 12.34 |
| Model D + WESS-IW | 7.47 | 8.55 | 13.04 | **8.18** | 12.20 |
| Model D + shuffled WESS-IW | 9.25 | 8.72 | 13.17 | 8.69 | 12.55 |

Table: Mean MAE (°) of every run on Goblet, Harvest, Pot1, Pot2 and Reading at $K = 4$, over 10 trials per object, and the mean over all ten objects, with the lowest value of each column in bold.

| Run | Goblet | Harvest | Pot1 | Pot2 | Reading | Mean |
|---|---|---|---|---|---|---|
| Model A | 13.05 | 22.97 | 9.96 | 11.26 | 14.86 | 12.38 |
| B1 | 12.82 | 22.60 | 10.93 | 11.07 | 14.79 | 12.43 |
| B2 ($\tau = 1$, $\lambda = 1$) | 12.89 | 23.02 | 10.34 | 11.53 | 15.10 | 12.31 |
| B2 ($\tau = 2$, $\lambda = 0.25$) | 12.85 | 23.28 | 9.93 | 11.71 | 15.17 | 12.45 |
| B2 | 13.29 | 23.06 | 10.18 | 11.51 | 15.51 | 12.75 |
| B2 ($\tau = 1$, $\lambda = 0$) | 13.98 | 22.79 | 10.88 | **10.94** | 15.21 | 12.63 |
| B2 ($\tau = 0.5$, $\lambda = 0.25$) | 14.22 | 23.15 | 10.71 | 11.32 | 14.85 | 13.05 |
| B2-IW | 13.81 | **22.35** | 10.98 | 11.77 | 15.26 | 12.95 |
| Model C | 12.76 | 23.51 | **9.32** | 11.07 | 15.20 | **12.16** |
| Model C + WESS | **12.57** | 22.65 | 9.87 | 10.98 | 15.19 | 12.27 |
| Model D | 13.30 | 23.52 | 11.34 | 12.07 | 15.34 | 12.77 |
| Model D + WESS-IW | 13.06 | 22.87 | 10.23 | 11.44 | **14.78** | 12.18 |
| Model D + shuffled WESS-IW | 13.46 | 23.68 | 10.47 | 11.61 | 15.34 | 12.69 |

Table B.3 and Table B.4 give the results at $K = 8$. With twice as many images, every run is more accurate on every object, but Harvest remains the most difficult, at 19.77° to 21.10°, and Ball again separates the runs most, from 4.99° for Model D + WESS-IW to 8.98° for B2 ($\tau = 0.5$, $\lambda = 0.25$).

Table: Mean MAE (°) of every run on Ball, Bear, Buddha, Cat and Cow at $K = 8$, over 10 trials per object, with the lowest value of each column in bold.

| Run | Ball | Bear | Buddha | Cat | Cow |
|---|---|---|---|---|---|
| Model A | 7.33 | **6.50** | 11.34 | 8.18 | 10.30 |
| B1 | 6.24 | 7.33 | 11.21 | 8.14 | 10.53 |
| B2 ($\tau = 1$, $\lambda = 1$) | 5.83 | 6.92 | 10.88 | 8.52 | 10.64 |
| B2 ($\tau = 2$, $\lambda = 0.25$) | 5.83 | 7.12 | 11.21 | 8.35 | 10.92 |
| B2 | 8.36 | 7.14 | 10.91 | 8.61 | 9.91 |
| B2 ($\tau = 1$, $\lambda = 0$) | 7.87 | 7.03 | **10.81** | **7.34** | 9.82 |
| B2 ($\tau = 0.5$, $\lambda = 0.25$) | 8.98 | 7.33 | 11.58 | 9.05 | 10.14 |
| B2-IW | 8.60 | 7.33 | 11.44 | 8.07 | 11.59 |
| Model C | 5.30 | 7.21 | 11.61 | 7.86 | 10.60 |
| Model C + WESS | 5.72 | 7.54 | 11.43 | 8.81 | **9.57** |
| Model D | 6.34 | 7.11 | 11.35 | 8.29 | 10.77 |
| Model D + WESS-IW | **4.99** | 6.95 | 11.05 | 7.67 | 11.03 |
| Model D + shuffled WESS-IW | 6.61 | 7.16 | 10.95 | 8.06 | 11.02 |

Table: Mean MAE (°) of every run on Goblet, Harvest, Pot1, Pot2 and Reading at $K = 8$, over 10 trials per object, and the mean over all ten objects, with the lowest value of each column in bold.

| Run | Goblet | Harvest | Pot1 | Pot2 | Reading | Mean |
|---|---|---|---|---|---|---|
| Model A | 10.81 | 20.61 | 9.11 | 9.16 | 11.97 | 10.53 |
| B1 | **10.53** | **19.77** | 10.00 | 8.69 | 11.46 | 10.39 |
| B2 ($\tau = 1$, $\lambda = 1$) | 10.57 | 20.45 | 9.70 | 9.29 | 11.56 | 10.44 |
| B2 ($\tau = 2$, $\lambda = 0.25$) | 10.59 | 20.88 | 9.47 | 9.43 | 12.04 | 10.59 |
| B2 | 10.76 | 20.55 | 9.86 | 9.42 | 12.04 | 10.76 |
| B2 ($\tau = 1$, $\lambda = 0$) | 11.52 | 20.47 | 10.08 | **8.46** | 11.69 | 10.51 |
| B2 ($\tau = 0.5$, $\lambda = 0.25$) | 11.79 | 21.07 | 10.01 | 9.42 | **11.33** | 11.07 |
| B2-IW | 11.50 | 20.01 | 10.21 | 9.31 | 11.66 | 10.97 |
| Model C | 11.26 | 21.10 | **9.02** | 9.10 | 12.01 | 10.51 |
| Model C + WESS | 11.01 | 20.48 | 9.13 | 9.11 | 12.05 | 10.49 |
| Model D | 11.39 | 20.40 | 10.08 | 9.44 | 12.05 | 10.72 |
| Model D + WESS-IW | 11.08 | 19.81 | 9.74 | 9.11 | 11.56 | **10.30** |
| Model D + shuffled WESS-IW | 10.99 | 20.60 | 9.98 | 9.60 | 11.87 | 10.68 |

Table B.5 and Table B.6 give the results at $K = 16$, the value of $K$ on which most decisions of Chapters 4 to 7 rest. Ball spans 3.95° (Model D + WESS-IW) to 8.24° (B2 with $\tau = 0.5$, $\lambda = 0.25$), more than any other object, which is why several mean differences of the thesis depend on Ball and why the chapters report them with and without it. Harvest spans only 18.85° to 20.24°, but it is the object with the largest error for every run.

Table: Mean MAE (°) of every run on Ball, Bear, Buddha, Cat and Cow at $K = 16$, over 10 trials per object, with the lowest value of each column in bold.

| Run | Ball | Bear | Buddha | Cat | Cow |
|---|---|---|---|---|---|
| Model A | 6.41 | **5.78** | 10.80 | 7.49 | 8.59 |
| B1 | 5.09 | 6.49 | 10.46 | 7.46 | 8.67 |
| B2 ($\tau = 1$, $\lambda = 1$) | 4.86 | 6.08 | 10.12 | 7.84 | 8.72 |
| B2 ($\tau = 2$, $\lambda = 0.25$) | 5.16 | 6.33 | 10.75 | 7.74 | 9.08 |
| B2 | 7.29 | 6.40 | 10.22 | 8.09 | 8.09 |
| B2 ($\tau = 1$, $\lambda = 0$) | 6.66 | 6.42 | 10.04 | **6.69** | 7.89 |
| B2 ($\tau = 0.5$, $\lambda = 0.25$) | 8.24 | 6.66 | 11.03 | 8.37 | 8.50 |
| B2-IW | 7.30 | 6.70 | 10.77 | 7.46 | 9.54 |
| Model C | 4.59 | 6.59 | 11.15 | 7.49 | 8.54 |
| Model C + WESS | 4.48 | 6.75 | 10.86 | 8.20 | **7.87** |
| Model D | 5.23 | 6.35 | 10.54 | 7.76 | 8.46 |
| Model D + WESS-IW | **3.95** | 6.24 | 10.22 | 7.22 | 8.92 |
| Model D + shuffled WESS-IW | 5.60 | 6.40 | **9.99** | 7.40 | 8.96 |

Table: Mean MAE (°) of every run on Goblet, Harvest, Pot1, Pot2 and Reading at $K = 16$, over 10 trials per object, and the mean over all ten objects, with the lowest value of each column in bold.

| Run | Goblet | Harvest | Pot1 | Pot2 | Reading | Mean |
|---|---|---|---|---|---|---|
| Model A | 10.22 | 19.89 | 9.02 | 8.68 | 10.93 | 9.78 |
| B1 | 9.89 | **18.85** | 9.85 | **7.98** | 10.64 | 9.54 |
| B2 ($\tau = 1$, $\lambda = 1$) | **9.82** | 19.66 | 9.61 | 8.80 | 10.64 | 9.61 |
| B2 ($\tau = 2$, $\lambda = 0.25$) | 9.89 | 19.92 | 9.31 | 8.75 | 11.15 | 9.81 |
| B2 | 10.09 | 19.59 | 9.78 | 8.80 | 11.22 | 9.96 |
| B2 ($\tau = 1$, $\lambda = 0$) | 10.54 | 19.66 | 9.95 | 8.00 | 10.79 | 9.66 |
| B2 ($\tau = 0.5$, $\lambda = 0.25$) | 10.95 | 20.22 | 9.91 | 8.68 | **10.53** | 10.31 |
| B2-IW | 10.79 | 18.98 | 9.91 | 8.69 | 10.60 | 10.07 |
| Model C | 10.69 | 20.24 | **8.89** | 8.74 | 11.04 | 9.79 |
| Model C + WESS | 10.41 | 19.63 | **8.89** | 8.63 | 11.27 | 9.70 |
| Model D | 10.82 | 19.16 | 9.77 | 8.85 | 10.98 | 9.79 |
| Model D + WESS-IW | 10.55 | 18.90 | 9.77 | 8.55 | 10.90 | **9.52** |
| Model D + shuffled WESS-IW | 10.22 | 19.81 | 9.71 | 9.01 | 11.02 | 9.81 |
