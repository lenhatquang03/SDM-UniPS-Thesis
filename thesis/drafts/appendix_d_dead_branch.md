# Derivations for the Dead Coarse Branch

This appendix works through the calculations behind [[Baseline Correction: the Dead Coarse Branch]]: why a ReLU whose input is negative everywhere stops the whole coarse branch from learning, what AdamW does with the parameters of such a branch, why its updates are unusually large if the gradient returns, and why a GroupNorm before the ReLU makes the problem far less likely.

## Zero Gradient behind a Dead ReLU

Let $z_i$ be the values that enter the bottleneck ReLU, where $i$ runs over the 256 channels and the $8 \times 8$ cells, and let $y_i = \max(z_i, 0)$ be its outputs. By the chain rule, the gradient of the loss $\mathcal{L}$ with respect to a parameter $\theta$ of the coarse branch, i.e. of the bottleneck convolution or of any layer before it that reaches the loss only through it, is

$$\frac{\partial \mathcal{L}}{\partial \theta} = \sum_i \frac{\partial \mathcal{L}}{\partial y_i} \, \mathbf{1}[z_i > 0] \, \frac{\partial z_i}{\partial \theta},$$

where $\mathbf{1}[z_i > 0]$ is 1 if $z_i$ is positive and 0 otherwise. If $z_i \le 0$ for every $i$ and every image, all terms of Equation (D.1) are zero, whatever the loss is. This differs from the usual vanishing gradient, which becomes smaller from layer to layer but not exactly zero: here the gradient is cut off at one layer. The branch cannot learn its way out either, because its own parameters, which could make some $z_i$ positive again, receive no gradient. The rest of the network still learns, since the finer feature maps reach the loss along their own paths.

## AdamW with a Zero Gradient

For a single parameter $\theta$ with the gradient $g_t$ at step $t$, AdamW [Loshchilov 2019] keeps a running average $m_t$ of the gradient and a running average $v_t$ of its square,

$$m_t = \beta_1 m_{t-1} + (1 - \beta_1) \, g_t, \qquad v_t = \beta_2 v_{t-1} + (1 - \beta_2) \, g_t^2,$$

and updates the parameter by

$$\theta_t = \theta_{t-1} - \eta \left( \frac{m_t}{\sqrt{v_t} + \epsilon} + \omega \, \theta_{t-1} \right),$$

where $\eta$ is the learning rate and $\omega = 0.05$ the weight decay. We used the default values $\beta_1 = 0.9$, $\beta_2 = 0.999$ and $\epsilon = 10^{-8}$. AdamW also divides $m_t$ by $1 - \beta_1^t$ and $v_t$ by $1 - \beta_2^t$, which we leave out because both factors are practically 1 after several thousand steps.

Suppose that the branch dies after step $t_0$. With $g_t = 0$, Equation (D.2) only shrinks the two averages, and after $n$ dead steps

$$m_{t_0 + n} = 0.9^n \, m_{t_0}, \qquad v_{t_0 + n} = 0.999^n \, v_{t_0}.$$

Because, by Equation (D.4), $m$ shrinks much faster than $\sqrt{v}$, the first term of the update in Equation (D.3) disappears within a few dozen steps, and only the weight decay still changes the parameters. The average $v$ records how long the branch has been dead. It falls to $10^{-6}$ of its old value after $\ln(10^{-6}) / \ln(0.999) \approx 13{,}800$ steps, i.e. about 32 epochs of 432 steps. This is why the very small values of the dead branches in Table 3.6, at most $4.4 \times 10^{-10}$ of the median, point to many thousands of steps without a gradient.

## Update Size after a Revival

Now suppose that some $z_i$ becomes positive again after a long dead phase, for example because the stages before the branch have kept changing. Both averages start from almost zero. If the gradient keeps the same value $g$ in the first $k$ steps after the revival, Equation (D.2) gives $m = (1 - 0.9^k) \, g$ and $v = (1 - 0.999^k) \, g^2$. As long as $\sqrt{v}$ is much larger than $\epsilon$, the update without the weight decay then has the size $\eta \, r_k$ with

$$r_k = \frac{|m|}{\sqrt{v}} = \frac{1 - 0.9^k}{\sqrt{1 - 0.999^k}}.$$

The gradient $g$ cancels, so the size of the update depends only on the number of steps since the revival: $r_1 = 3.16$, $r_2 = 4.25$ and $r_3 = 4.95$, with a maximum of 6.57 at $k = 12$. After that, $r_k$ falls slowly towards 1, and it is still 3.24 at $k = 100$. For comparison, consider a parameter that has been trained for a long time and whose gradients are independent with mean zero and variance $s^2$. Its $v$ is close to $s^2$, and the variance of its $m$ is $s^2 (1 - \beta_1) / (1 + \beta_1) = 0.0526 \, s^2$, so the typical value of $|m| / \sqrt{v}$ is $\sqrt{0.0526} = 0.23$. In this comparison, the updates of a revived parameter are about 14 times larger at the first step and about 29 times larger at the twelfth, and they all go in the same direction.

Two further points make this dangerous. First, all parameters of the branch that receive a gradient again make such updates at the same time. Second, gradient clipping does not help, because it multiplies all gradients by one common factor. If this factor is the same in each of the $k$ steps, it cancels in Equation (D.5) just as $g$ does.

This calculation assumes a constant gradient. If the gradient changes its sign from step to step, the updates are smaller. We also did not record the averages of AdamW while the B2 run with $\tau = 0.5$ collapsed, so we cannot show that its updates had this size. The measurements before and after the collapse are consistent with the calculation, however. At epoch 58, the mean of $v$ in the light-axis blocks of $B^{(4)}$ was $2.3 \times 10^{-20}$, against a median of $1.1 \times 10^{-9}$ over the whole network, and the bottleneck ReLU was active at none of its positions. At epoch 61, it was active at 24.3% of them, and the largest gradients of the network were in those light-axis blocks. What made the ReLU active again is not known.

## Effect of GroupNorm

GroupNorm [Wu 2018] splits the 256 channels into 32 groups of 8. For every image and every group $G$, which holds $8 \times 8 \times 8 = 512$ values in the bottleneck, it computes the mean $\mu_G$ and the variance $\sigma_G^2$ and replaces each value $z_i$ of the group by

$$\tilde{z}_i = \gamma_c \, \hat{z}_i + \beta_c, \qquad \hat{z}_i = \frac{z_i - \mu_G}{\sqrt{\sigma_G^2 + \epsilon'}},$$

where $\epsilon' = 10^{-5}$ is a small constant, and $\gamma_c$ and $\beta_c$ are a learned scale and a learned offset of channel $c$, with the initial values 1 and 0. In Equation (D.6), the normalized values $\hat{z}_i$ of a group sum to zero, so unless all 512 values are equal, some of them are positive. With the initial scale and offset, the ReLU therefore lets a part of every group through, however negative the $z_i$ are. For example, the eight values $-0.8$, $-0.3$, $-1.2$, $-0.5$, $-0.1$, $-0.6$, $-0.4$ and $-0.9$ would all be set to zero by the ReLU. Their mean is $-0.6$ and their standard deviation is 0.33, and after the normalization four of them are positive: 0.90, 0.30, 1.51 and 0.60.

GroupNorm does not make a dead branch impossible. A learned offset $\beta_c$ can become so negative that channel $c$ is never active. To cut off the branch, however, this would have to happen in all 256 channels, whereas without the normalization a common shift of the $z_i$ is enough. We therefore kept the log of the gradient norms described in [[Baseline Correction: the Dead Coarse Branch]], which would show such a case.
