# Derivations for the Sampling Objective

This appendix collects the derivations that Chapter 5 relies on but that are not needed to follow its argument: why a shuffled energy map gives a more concentrated draw than the real one, which training loss each sampler optimizes in expectation, when importance weights reduce the noise of the gradient, and what the bias statistic of the variance probe estimates.

## Concentration of a Shuffled Energy Map

The shuffled-energy controls of this thesis permute the cells of an energy map and then draw from it with the sampler of [[Wavelet-Energy Saliency Sampling]]. A permutation keeps the values of the cells, but at the same temperature $\tau$ the shuffled draw comes out more concentrated than the real one; in [[Shuffled-energy Control]], for example, its ESS is 0.100 against 0.231 at $\tau = 1$. This section shows where the difference comes from: the bilinear upsampling that turns the energy map into pixel energies keeps the mean of the map, but it reduces the standard deviation of a map whose neighbouring cells are unrelated far more than that of a smooth map, so the standardization of Equation (5.3) enlarges the peaks of the shuffled map.

**Setting.** Let $E_j$ be the energy of cell $j$ of the map, and $\mu$, $\sigma^2$ the mean and the variance of the cells. The map is upsampled by a factor $s = 8$, from $64 \times 64$ cells to $512 \times 512$ pixels, with bilinear interpolation and `align_corners=False`, as in `wess.py`. The energy of pixel $x$ is then a convex combination of the four nearest cells,

$$e(x) = \sum_j w_j(x)\, E_j, \qquad w_j(x) \ge 0, \qquad \sum_j w_j(x) = 1.$$

The weights separate into the two axes, $w_j(x) = a(d_u)\, a(d_v)$: along one axis, a pixel at a distance $d$ (in cells) from the centre of its nearest cell gives that cell the weight $1 - d$ and the next cell the weight $d$. With $s = 8$, pixel $i$ of an axis lies at $(i + 0.5)/8 - 0.5$ in cell units, so $d$ takes the values $1/16$, $3/16$, $5/16$ and $7/16$, each for 2 of the 8 pixels of a cell. Note that the weights depend only on the position of the pixel, not on the energy, so they are the same for the real and the shuffled map.

**The mean is kept.** With the weights of Equation (C.1), along one axis, each cell receives a total weight of $2(15 + 13 + 11 + 9)/16 = 6$ from its own 8 pixels and $(1 + 3 + 5 + 7)/16 = 1$ from the 4 nearest pixels of each of its two neighbours, i.e. $6 + 2 = 8 = s$. Over the two axes, each cell therefore receives a total weight of $s^2 = 64$, exactly its number of pixels, and the mean of the pixel energies equals the mean of the cells, up to the cells at the border of the region.

**The standard deviation shrinks.** Since the weights are fixed, the variance of a pixel energy is

$$\mathrm{Var}\left(e(x)\right) = \sigma^2 \sum_j \sum_k w_j(x)\, w_k(x)\, \rho_{jk},$$

where $\rho_{jk}$ is the correlation between cells $j$ and $k$. After a permutation, two different cells are practically uncorrelated, $\rho_{jk} = -1/(N - 1)$ for $N$ cells, so only the terms $j = k$ remain, and

$$\sum_j w_j(x)^2 = \left[ (1 - d_u)^2 + d_u^2 \right] \left[ (1 - d_v)^2 + d_v^2 \right].$$

Along one axis, the factor $(1 - d)^2 + d^2$ of Equation (C.3) equals $226/256$, $178/256$, $146/256$ and $130/256$ for the four values of $d$, with a mean of $680/1024 = 0.664$. The two axes are independent, so the mean over the pixels is $0.664^2 = 0.441$, and the standard deviation of the upsampled shuffled map is $\sqrt{0.441} = 0.664$ times that of its cells. In a smooth map, in contrast, the four cells around a pixel have almost the same energy, $\rho_{jk} \approx 1$, so Equation (C.2) gives $\mathrm{Var}(e(x)) \approx \sigma^2$ and the standard deviation hardly changes. For any map with $\rho_{jk} \ge 0$, the ratio lies between 0.664 and 1.

**The peaks are kept.** The pixel closest to the centre of a cell has $d = 1/16$ along both axes, so it gives its cell the weight $(15/16)^2 = 0.879$. A single cell of high energy $v$ among ordinary cells, as is typical after a permutation, therefore produces the pixel energy $e \approx 0.879\, v + 0.121\, \mu$, and its standardized value is

$$z \approx \frac{0.879}{0.664} \cdot \frac{v - \mu}{\sigma} = 1.32 \cdot \frac{v - \mu}{\sigma}.$$

In the smooth real map, by contrast with Equation (C.4), the neighbours of a high cell are high too, so $e \approx v$ and $z \approx (v - \mu)/(r \sigma)$ with a ratio $r$ close to 1.

**Consequence for the draw.** The softmax of Equation (5.3) depends on $z / \tau$, so multiplying the standardized energies by a factor $c$ has the same effect as dividing $\tau$ by $c$. At the same $\tau$, the shuffled map therefore behaves like the real map at a temperature about 1.3 times smaller, i.e. it is more concentrated and has a lower ESS. Conversely, a shuffled draw that should match the concentration of the real draw needs a temperature about $1.32\, r$ times larger, about 1.2 to 1.3 times for the values of $r$ below. This is only an estimate, since the ESS depends on the whole distribution of $z$ and not only on its peaks.

**Numerical check.** We upsampled $64 \times 64$ random fields with the same call as the sampler and compared the standard deviation of the pixels with that of the cells, away from the border, averaged over 20 fields (script `figures_src/appc_upsampling_check.py`, seed 0). Fields of independent cells give a ratio of 0.663, against 0.664 from the derivation; fields smoothed by a $3 \times 3$, $5 \times 5$ and $9 \times 9$ box filter give 0.887, 0.931 and 0.960, close to 1 and closer the smoother the field. A single cell of value 1 among zeros upsamples to a largest value of 0.8789, which is $(15/16)^2$.

**Limits.** The derivation covers the upsampling only. A permutation of the whole map also moves cells of the outline, where the energy is very high, and of the background, where it is close to zero, into the interior, which changes the mean and the variance of the interior energies in a way the derivation does not model.

## Expected Training Loss under a Non-uniform Draw

This section derives the expected training loss of the three samplers compared in [[Training Objective of B2]]: the uniform draw of B1, the unweighted draw of B2 and the importance-weighted draw of B2-IW. It follows the derivations of our progress reports and makes their assumptions explicit.

**Setting.** For one object, let $N$ be the number of pixels inside the mask and $m$ the number of draws per step. A draw is a sequence $S = (s_1, \dots, s_m)$ of pixels, each drawn with the probability $p_i$ of Equation (5.3); for the uniform draw, $p_i = 1/N$. Because of the spatial-axis communication, the loss of pixel $i$ depends on the other pixels decoded with it, so we write it as $\mathcal{L}_i(i, T)$, the loss of pixel $i$ when it is decoded together with the set $T$. Each $s_k$ is a random pixel index, and $p_i = P(s_k = i)$ is the probability that one draw lands on pixel $i$, the same for every $k$; all expectations below are over the draw, for a given object, a given render of its $K$ images and given network weights. We first assume that the draws are made with replacement, so that $s_1, \dots, s_m$ are independent; the effect of drawing without replacement is discussed at the end. Write $S_{-k}$ for the draws other than $s_k$, and

$$\mathrm{E}_{q}\left[\mathcal{L}_i\right] = \mathrm{E}_{S_{-k} \sim q}\left[\mathcal{L}_i(i, S_{-k})\right]$$

for the expected loss of pixel $i$ when its companions are drawn from a distribution $q$, either $p$ or the uniform distribution $u$.

**Evaluation.** The scored pixels of the validation and test splits are drawn uniformly, and on DiLiGenT all pixels inside the mask are decoded in sets of $m$ formed after a uniform shuffle. Every scored pixel therefore has uniformly drawn companions, and the quantity that evaluation estimates is

$$L_{\mathrm{eval}} = \frac{1}{N} \sum_{i=1}^{N} \mathrm{E}_{u}\left[\mathcal{L}_i\right].$$

**Unweighted draw (B1, B2).** The training loss of a step is the mean over the drawn pixels, $\frac{1}{m} \sum_k \mathcal{L}_{s_k}(s_k, S_{-k})$. All $m$ terms have the same distribution, so its expectation equals that of the first term. Conditioning on $s_1 = i$, which has the probability $p_i$, and using that $S_{-1}$ is independent of $s_1$, the notation of Equation (C.5) gives

$$\mathrm{E}\left[L_p\right] = \sum_{i=1}^{N} p_i\, \mathrm{E}_{p}\left[\mathcal{L}_i\right].$$

For the uniform draw this is exactly $L_{\mathrm{eval}}$. For a non-uniform $p$, subtracting Equation (C.6) and adding and subtracting $\frac{1}{N} \sum_i \mathrm{E}_{p}[\mathcal{L}_i]$ gives

$$\mathrm{E}\left[L_p\right] - L_{\mathrm{eval}} = \underbrace{\sum_{i=1}^{N} \left(p_i - \frac{1}{N}\right) \mathrm{E}_{p}\left[\mathcal{L}_i\right]}_{(\mathrm{A})\ \text{shifted target}} + \underbrace{\frac{1}{N} \sum_{i=1}^{N} \left( \mathrm{E}_{p}\left[\mathcal{L}_i\right] - \mathrm{E}_{u}\left[\mathcal{L}_i\right] \right)}_{(\mathrm{B})\ \text{sample-set bias}}.$$

Term (A) weights each pixel by how much more often than uniformly it is drawn, which is the intended effect of WESS. Term (B) is the change in the loss of each pixel caused by drawing its companions from $p$ instead of $u$.

**Importance-weighted draw (B2-IW).** B2-IW multiplies the loss of each drawn pixel by $w_i = 1/(N p_i)$. Over one draw, the expected weight is $\sum_i p_i\, w_i = \sum_i 1/N = 1$, and since every interior pixel keeps $p_i \ge \lambda / N$ and every rim pixel $p_i = 1/N$, no weight exceeds $1/\lambda$. Repeating the conditioning step with the weights,

$$\mathrm{E}\left[L_{\mathrm{IW}}\right] = \sum_{i=1}^{N} p_i\, \frac{1}{N p_i}\, \mathrm{E}_{p}\left[\mathcal{L}_i\right] = \frac{1}{N} \sum_{i=1}^{N} \mathrm{E}_{p}\left[\mathcal{L}_i\right],$$

so $\mathrm{E}[L_{\mathrm{IW}}] - L_{\mathrm{eval}}$ is exactly term (B) of Equation (C.8). The weights remove the shifted target (A), but they cannot remove (B), because they correct how often each pixel is drawn, not with which other pixels it is drawn. Only when the loss of a pixel does not depend on its companions, $\mathcal{L}_i(i, T) = \mathcal{L}_i$, does (B) vanish and the weighted loss estimate $L_{\mathrm{eval}}$ without bias.

**Gradients.** The draw only selects indices, so within a step the probabilities, counts and weights are constants with respect to the network weights $\theta$. The expected gradient of each training loss is therefore the gradient of its expected value, and Equations (C.7) to (C.9) hold for the expected gradients as well.

**Drawing without replacement.** B2 draws without replacement, as Model A does. A pixel can then be drawn at most once, so its probability of being in the draw is no longer $m\, p_i$ when $p$ is concentrated, and Equation (C.7) holds only approximately. This is why B2-IW draws with replacement: the weights of Equation (C.9) cancel $p_i$ exactly only for independent draws.

## Variance of the Importance-weighted Gradient

Importance weights keep the expected gradient of Equation (C.9), but they change its noise. This section shows when they reduce it and when they increase it. For simplicity, we ignore the dependence of a pixel's loss on its companions and write $g_i$ for the gradient of the loss of pixel $i$ with respect to the network weights, so that the gradient that evaluation targets is $\mu = \frac{1}{N} \sum_i g_i$.

**One draw.** A single draw $s$ contributes the weighted gradient $w_s\, g_s$, with $w_i = 1/(N p_i)$. Its mean is $\sum_i p_i\, w_i\, g_i = \frac{1}{N} \sum_i g_i = \mu$, and its mean squared length is

$$\mathrm{E}\left[\lVert w_s\, g_s \rVert^2\right] = \sum_{i=1}^{N} p_i\, \frac{\lVert g_i \rVert^2}{N^2 p_i^2} = \frac{1}{N} \sum_{i=1}^{N} w_i\, \lVert g_i \rVert^2.$$

By Equation (C.10), the noise of one draw, i.e. the expected squared distance of $w_s\, g_s$ from $\mu$, is therefore $\frac{1}{N} \sum_i w_i \lVert g_i \rVert^2 - \lVert \mu \rVert^2$. For the uniform draw, every $w_i = 1$, and the noise is $\frac{1}{N} \sum_i \lVert g_i \rVert^2 - \lVert \mu \rVert^2$. The difference between the two is

$$\mathrm{noise}_{\mathrm{IW}} - \mathrm{noise}_{\mathrm{u}} = \frac{1}{N} \sum_{i=1}^{N} \left(w_i - 1\right) \lVert g_i \rVert^2,$$

and with $m$ independent draws per step both noises are divided by $m$, so the sign of Equation (C.11) decides.

**Reading.** A pixel that the sampler draws more often than a uniform draw has $w_i < 1$ and lowers the noise in proportion to the squared length of its gradient; a pixel that it draws less often has $w_i > 1$, up to $1/\lambda$, and raises the noise in the same way. The weighted draw is therefore less noisy than the uniform draw only if the pixels it favours are the ones with the largest gradients, and the noise is smallest when $p_i$ is proportional to $\lVert g_i \rVert$, the classical result of importance sampling [Katharopoulos 2018]. If the probabilities follow something else, such as the wavelet energy, a pixel with a large gradient but a low energy is drawn rarely and, when it is drawn, counts up to $1/\lambda = 4$ times, which makes the weighted gradient noisier than the uniform one.

## Expected Value of the Bias Statistic

The bias $D$ of Equation (5.15) is simple to compute but hard to read. This section derives what it estimates. Each sampler gives $R$ independent gradients $g_1, \dots, g_R$ of one step, with mean $\mu$ and covariance $\Sigma$ for the sampler and $\mu_{\mathrm{u}}$ and $\Sigma_{\mathrm{u}}$ for the uniform draw; $\bar{g}$ and $\bar{g}_{\mathrm{u}}$ are the means of the $R$ gradients, and $\delta = \mu - \mu_{\mathrm{u}}$ is the true shift of the expected gradient.

**Numerator.** The observed gap is the true shift plus two estimation errors, $\bar{g} - \bar{g}_{\mathrm{u}} = \delta + (\bar{g} - \mu) - (\bar{g}_{\mathrm{u}} - \mu_{\mathrm{u}})$. The errors have zero mean and the two samplers are drawn independently, so the cross terms vanish, and since $\mathrm{E}\lVert \bar{g} - \mu \rVert^2 = \mathrm{tr}\,\Sigma / R$,

$$\mathrm{E}\left[\lVert \bar{g} - \bar{g}_{\mathrm{u}} \rVert^2\right] = \lVert \delta \rVert^2 + N_0, \qquad N_0 = \frac{\mathrm{tr}\,\Sigma + \mathrm{tr}\,\Sigma_{\mathrm{u}}}{R}.$$

The term $N_0$ is the noise floor, the part of the numerator that is present even when the two samplers have the same expected gradient.

**Denominator.** For each coordinate $x$ of the gradient, $\sum_r (x_r - \mu)^2 = \sum_r (x_r - \bar{x})^2 + R\,(\bar{x} - \mu)^2$, whose expectation gives $\mathrm{E}\left[\sum_r (x_r - \bar{x})^2\right] = (R - 1)\,\sigma^2$. Summed over the coordinates, the noise $V$ of Equation (5.14) has $\mathrm{E}[V] = \frac{R - 1}{R}\, \mathrm{tr}\,\Sigma$, and likewise for $V_{\mathrm{u}}$, so the denominator of $D$ has the expectation $\frac{R - 1}{R}\, N_0$.

**What $D$ estimates.** Dividing Equation (C.12) by this expectation gives

$$D \approx \frac{R}{R - 1} \left( 1 + \frac{\lVert \delta \rVert^2}{N_0} \right).$$

Without a shift, $D \approx R/(R - 1)$, i.e. 1.07 for $R = 16$, which the null of the second uniform draw confirms (median 0.97 and 1.14). A larger $D$ measures the squared shift in units of the noise floor at $R$ draws. Since $N_0$ shrinks as $1/R$, the same shift gives a larger $D$ with more draws; the quantity that does not depend on $R$ is

$$\frac{\lVert \delta \rVert^2}{\mathrm{tr}\,\Sigma + \mathrm{tr}\,\Sigma_{\mathrm{u}}} = \frac{1}{R} \left( \frac{R - 1}{R}\, D - 1 \right),$$

the squared shift relative to the summed noise of a single gradient of each sampler. Equation (C.14) follows by solving Equation (C.13) for the shift. Note that Equation (C.13) approximates the expectation of a ratio by a ratio of expectations, which is accurate when the denominator varies little between repetitions, as it does here, where the noise is spread over 63.8M coordinates.
