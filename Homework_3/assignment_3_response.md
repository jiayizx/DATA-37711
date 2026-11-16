# Homework 3

Code and data: <https://github.com/jiayizx/DATA-37711/tree/main/Homework_3>

## Problem 1
### (a) The model $Y \mid X \sim \mathrm{Poi}(\exp(f(X)))$
**i. Why Poisson.** 

$Y$ takes values in $\{0, 1, 2, \dots\}$, and Poisson can only produce the same kinds of values that Y can take. In addition, Poisson is the standard model for counting independent events that happen at some average rate. Also, Poisson has only one parameter, so boosting only needs to predict one quantity.

**ii. Why $\exp$.** 

The Poisson mean must be positive, but a sum of regression trees $f(X) = \sum_j \lambda_j h_j(X)$ can be any real number. The $\exp ()$ maps $\mathbb{R}$ to $(0, \infty)$, which turns any real $f$ into a valid mean $\mu(X) = e^{f(X)}$, so the boosting procedure can add trees without any constraint. 
Also, writing the Poisson pmf in exponential family form, the natural parameter is log r. Setting f(x) = log r gives r = exp(f(x)), so exp is the canonical link for Poisson. This makes the loss and gradient clean: L = exp(f) − Y·f and dL/df = exp(f) − Y.

### (b) Loss function
The Poisson probability mass function with rate r is 
$P(Y=y)= \dfrac{r^{y} e^{-r}}{y!}$

The problem tells us $r = exp(f(x)) = e^{f(x)}$, which turns out to be

$$P(Y = y \mid X = x) = \dfrac{e^{y f(x)} \exp(-e^{f(x)})}{y!}$$

Take the log, which turn the multiplication to sum, using $\log\big(\exp(f)^{y}\big) = y\,f$ and $\log\big(e^{-\exp(f)}\big) = -\exp(f)$:

$$\log P(Y=y \mid x) = y\,f(x) - \exp(f(x)) - \log(y!).$$

We want a loss to minimize, so we flip the sign of the log-likelihood:

$$-\log P(Y=y \mid x) = \exp(f(x)) - y\,f(x) + \log(y!).$$

Drop terms that do not depend on $f$.
The term $\log(y!)$ depends only on the data, so it affects neither the optimal $f$ nor the gradient. Dropping it gives the loss:

$$\boxed{L(Y, f(x)) = \exp(f(x)) - Y\,f(x)}$$

### (c) Gradient

From (b), the loss for one data point is

$$L(f(x), Y) = e^{f(x)} - Y\, f(x)$$

Treat $f(x)$ as a single variable and differentiate. Here $Y$ is a fixed observed count.

$$\frac{dL}{df(x)} = e^{f(x)} - Y$$

$e^{f(x)}$ is the model's predicted rate (its predicted mean count), so the gradient is **(predicted rate) − (observed count)**, the Poisson analogue of the squared-error residual.
- If $e^{f(x)} > Y$, the gradient is positive, so decreasing $f(x)$ lowers the loss.
- If $e^{f(x)} < Y$, the gradient is negative, so increasing $f(x)$ lowers the loss.
- If $e^{f(x)} = Y$, the gradient is zero.

### (d) Choosing each $h_j$
Boosting is gradient descent in function space. Start with a constant, e.g. $f_0 = \log(\bar y)$. At round $j$, with current model $f$:

1. **Compute pseudo-residuals** (negative gradient from (c)) for each training point:
$$r_i = -\frac{dL}{df(x_i)} = y_i - e^{f(x_i)}$$

2. **Fit the tree** $h_j$ to the pairs $(x_i, r_i)$ by least squares:
$$h_j = \arg\min_{h} \sum_{i=1}^n \bigl(r_i - h(x_i)\bigr)^2$$
So $h_j$ approximates the direction of steepest descent of the loss.

3. **Choose the step size** $\lambda_j$, either a small fixed learning rate or a line search:
$$\lambda_j = \arg\min_{\lambda} \sum_{i=1}^n L\bigl(f(x_i) + \lambda h_j(x_i),\, y_i\bigr)$$

4. **Update** the model:
$$f \leftarrow f + \lambda_j h_j$$

Repeat until the desired number of trees is reached or the loss stops improving.


## Problem 2
### (a) 
**Setup.** We train $k$ models $f_1,\dots,f_k$ on the training set, one per hyperparameter choice. We then evaluate them on a test set of $l$ i.i.d. examples and pick the one with the lowest test error. Assume the loss is in $[0,1]$.

**Claim.** With probability at least $1-\delta$, the chosen model $\hat f$ satisfies

$$\left|\hat R_{\text{test}}(\hat f) - R(\hat f)\right| \le \sqrt{\frac{\ln(2k/\delta)}{2l}}.$$

**Proof.**

1. For a single fixed model $f_j$, the test losses are $l$ i.i.d. variables in $[0,1]$ with mean $R(f_j)$. By Hoeffding,
$$\Pr\left(|\hat R_{\text{test}}(f_j) - R(f_j)| > \varepsilon\right) \le 2e^{-2l\varepsilon^2}.$$

2. We can't apply this to $\hat f$ directly, since $\hat f$ was chosen using the test set. So we apply a union bound over all $k$ models:
$$\Pr\left(\text{some } f_j \text{ has } |\hat R_{\text{test}}(f_j) - R(f_j)| > \varepsilon\right) \le 2k\,e^{-2l\varepsilon^2}.$$

3. Set the right side equal to $\delta$ and solve: $\varepsilon = \sqrt{\ln(2k/\delta)/(2l)}$. With probability at least $1-\delta$ all $k$ models are within $\varepsilon$, so the chosen one $\hat f$ is too. $\blacksquare$

The bound does not depend on $n$, because the training set only determines which $k$ models we compare.

### (b)
If the same test set is used both to pick the best of $k$ models and to report its error, the reported error is optimistically biased. The selected model is the minimum of $k$ noisy estimates:

$$\mathbb{E}\left[\min_j \hat R_{\text{test}}(f_j)\right] \le \min_j \mathbb{E}\left[\hat R_{\text{test}}(f_j)\right] = \min_j R(f_j).$$

So $\hat R_{\text{test}}(\hat f)$ is on average below the true risk of the best model, and the selection step has partly fit the noise in the test set.

**When $k$ is large relative to $l$.** The bound from (a), $\sqrt{\ln(2k/\delta)/(2l)}$, becomes large, so the guarantee is weak. Intuitively, with many candidates and few test points, some model will look good purely by chance. Even if all $k$ models have the same true risk, the best-looking one will appear better than it really is, by roughly $\sigma\sqrt{2\ln k}$, where $\sigma$ is the standard deviation of a single test estimate.

In the extreme case, if the hyperparameters can produce every possible labeling of the $l$ test points ($k \approx 2^l$ in binary classification), some model gets 0 test error even though its true error is 50%.

### (c)
We use the 4,898 white wines, split at random into 3,428 train, 490 validation, and 980 test. We compare `KNeighborsRegressor` (features standardized on the train set) and `RandomForestRegressor`. Each grid has more settings than the 490 validation points:

- **KNN, 600 settings:** `n_neighbors` 1–100 × `weights` {uniform, distance} × Minkowski `p` {1, 1.5, 2}.
- **Random forest, 560 settings:** `n_estimators` {50, 150} × `max_depth` {4, 6, 8, 10, 12, 15, 20, None} × `max_features` {1, 2, 3, 4, 6, 8, 11} × `min_samples_leaf` {1, 2, 4, 8, 16}.

| Model | Selected parameters | Val MSE | Test MSE | Best test MSE in grid |
|---|---|---|---|---|
| Predict train mean | — | 0.809 | 0.815 | — |
| KNN | $k = 16$, distance weights, $p = 1$ | 0.400 | **0.461** | 0.451 |
| Random forest | 150 trees, unlimited depth, `max_features`=1, `min_samples_leaf`=1 | 0.380 | **0.443** | 0.443 |

![Validation vs. test MSE for every grid setting](figures/p2c_val_vs_test.png)

**Validation risk vs. test risk.** For the selected model, the validation risk is lower than the test risk: 0.400 vs. 0.461 for KNN and 0.380 vs. 0.443 for the forest. This is expected. We chose the setting with the smallest validation MSE, so its validation MSE is the minimum of many noisy estimates and is biased downward, as in (b). The test set played no part in the choice, so the test MSE is an unbiased estimate of the selected model's true risk. That makes test MSE the number to report. The two risks still agree closely in ranking: across all settings their correlation is 0.99. So the validation set is reliable for choosing among settings, even though it overstates how well the chosen one performs.


## Problem 3
### (a) dset0
![dset0 boosting curves](figures/p3a_dset0.png)

| Trees | Train acc | Test acc | Train log-loss | Test log-loss |
|---|---|---|---|---|
| 1 | 0.574 | 0.574 | 0.653 | 0.663 |
| 10 | 0.840 | 0.735 | 0.500 | 0.573 |
| 100 | 0.994 | 0.828 | 0.147 | **0.399** |
| 300 | 1.000 | **0.829** | 0.028 | 0.435 |
| 1000 | 1.000 | 0.825 | 0.000 | 0.802 |

Test accuracy rises steadily up to about 100 trees and then stays flat (about 0.83) all the way to 1000 trees, even though training accuracy has reached 100%. Extra trees mostly enlarge the margins of points that are already correct rather than moving the boundary, so accuracy does not overfit. Test log-loss does rise after about 130 trees, because the predicted probabilities become overconfident. Logistic regression reaches only 0.64, so the signal is strongly nonlinear.

### (b) dset1
![dset1 boosting curves](figures/p3b_dset1.png)

| Trees | Train acc | Test acc | Train log-loss | Test log-loss |
|---|---|---|---|---|
| 1 | 0.744 | 0.715 | 0.639 | 0.647 |
| 10 | 0.876 | 0.789 | 0.408 | 0.473 |
| 100 | 0.988 | **0.809** | 0.117 | **0.401** |
| 300 | 1.000 | 0.803 | 0.023 | 0.515 |
| 1000 | 1.000 | 0.800 | 0.000 | 1.010 |

A few trees already capture most of the signal. Test accuracy peaks early (0.818 at about 60 trees) and then declines as more trees are added, while test log-loss more than doubles (0.38 → 1.01). This is ordinary overfitting. Boosting never beats logistic regression (0.822).

### (c) Why they differ
Both datasets have about 17% label noise: every model we tried tops out near 0.83, and learning curves level off by $n \approx 200$. What differs is **how complex the true boundary is**:

- **dset0** has a complex, nonlinear boundary that uses all five features. Each small tree adds a little real structure, so more trees keep reducing bias.
- **dset1** has a simple, nearly linear boundary (mainly $x_1$, $x_2$). Boosting learns it within a few dozen trees. After that, all that is left in the residuals is label noise, so extra trees fit the noise and test performance degrades.

So whether boosting overfits depends on how much learnable signal remains relative to the noise. With a simple signal and noisy labels, the number of trees must be chosen by validation or early stopping.
