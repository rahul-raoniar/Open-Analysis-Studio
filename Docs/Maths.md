# Maths notes

The equations behind the models with random effects and the time series models, one section per model. Sections 8 and 9 name the methods behind the plots and the hypothesis tests, and section 37 those of the Distribution Fitter.

- An equation number in brackets after a source, such as "eq. (5)", is that paper's own number.
- The scripts in [Validation/maths](../Validation/maths) check the derivatives, symbolically with SymPy and
  numerically with `numDeriv` in R.

| Section | State |
| --- | --- |
| [1. Binary logit and probit with a random intercept](#1-binary-logit-and-probit-with-a-random-intercept) | In the app |
| [2. Random intercept for counts, ordered categories and durations](#2-random-intercept-for-counts-ordered-categories-and-durations) | In the app |
| [3. Random intercept and slopes](#3-random-intercept-and-slopes) | In the app |
| [4. Linear regression with a random intercept and slopes](#4-linear-regression-with-a-random-intercept-and-slopes) | In the app |
| [5. Random parameters](#5-random-parameters) | In the app |
| [6. Correlated random parameters](#6-correlated-random-parameters) | In the app |
| [7. Multinomial logit with random parameters](#7-multinomial-logit-with-random-parameters) | In the app |
| [8. Plots](#8-plots) | In the app |
| [9. Hypothesis tests](#9-hypothesis-tests) | In the app |
| [10. More random coefficients](#10-more-random-coefficients) | In the app |
| [11. Multinomial logit with random intercepts and slopes](#11-multinomial-logit-with-random-intercepts-and-slopes) | In the app |
| [12. Multinomial probit](#12-multinomial-probit) | In the app |
| [13. Zero-inflated counts with random intercepts](#13-zero-inflated-counts-with-random-intercepts) | In the app |
| [14. Conway–Maxwell–Poisson counts with a random intercept](#14-conwaymaxwellpoisson-counts-with-a-random-intercept) | In the app |
| [15. Zero-inflated counts with random slopes](#15-zero-inflated-counts-with-random-slopes) | In the app |
| [16. Zero-inflated counts with random parameters](#16-zero-inflated-counts-with-random-parameters) | In the app |
| [17. Conway–Maxwell–Poisson counts with random slopes](#17-conwaymaxwellpoisson-counts-with-random-slopes) | In the app |
| [18. Conway–Maxwell–Poisson counts with random parameters](#18-conwaymaxwellpoisson-counts-with-random-parameters) | In the app |
| [19. Negative binomial–Lindley counts with random effects and random parameters](#19-negative-binomiallindley-counts-with-random-effects-and-random-parameters) | In the app |
| [20. The Cox model with a random intercept (shared frailty)](#20-the-cox-model-with-a-random-intercept-shared-frailty) | In the app |
| [21. Linear regression with random parameters](#21-linear-regression-with-random-parameters) | In the app |
| [22. Time series: regression with ARIMA errors](#22-time-series-regression-with-arima-errors) | In the app |
| [23. Time series: exponential smoothing](#23-time-series-exponential-smoothing) | In the app |
| [24. Time series: regression with Newey–West errors](#24-time-series-regression-with-neweywest-errors) | In the app |
| [25. Time series: ARDL and error correction](#25-time-series-ardl-and-error-correction) | In the app |
| [26. Checks of proportional hazards and parallel lines](#26-checks-of-proportional-hazards-and-parallel-lines) | In the app |
| [27. Volatility](#27-volatility) | In the app |
| [28. Several series together](#28-several-series-together) | In the app |
| [29. Structural models](#29-structural-models) | In the app |
| [30. Regimes and counts over time](#30-regimes-and-counts-over-time) | In the app |
| [31. Interaction terms](#31-interaction-terms) | In the app |
| [32. Standard errors for related rows](#32-standard-errors-for-related-rows) | In the app |
| [33. Interrupted time series](#33-interrupted-time-series) | In the app |
| [34. Difference-in-differences](#34-difference-in-differences) | In the app |
| [35. Counts before and after, with a comparison group](#35-counts-before-and-after-with-a-comparison-group) | In the app |
| [36. Empirical Bayes before and after](#36-empirical-bayes-before-and-after) | In the app |
| [37. Distributions of one variable](#37-distributions-of-one-variable) | In the app |

## 1. Binary logit and probit with a random intercept

### Model

Rows $i = 1, \dots, n_j$ belong to groups $j = 1, \dots, J$, such as sites or drivers. All rows of a group share one
random term.

$$\eta_{ij} = x_{ij}'b + o_{ij} + \sigma v_j, \qquad v_j \sim N(0, 1) \text{ independently} \tag{1}$$

$$P(y_{ij} = 1 \mid v_j) = F(\eta_{ij}), \qquad F(\eta) = \frac{1}{1 + e^{-\eta}} \text{ (logit)}, \quad F(\eta) = \Phi(\eta) \text{ (probit)} \tag{2}$$

| Symbol | Meaning |
| --- | --- |
| $y_{ij}$ | 1 if the event happened in row $i$ of group $j$, otherwise 0 |
| $x_{ij}$, $b$ | Explanatory variables, including the constant, and their coefficients |
| $o_{ij}$ | Offset, a known number added to the index. Always 0 in binary models |
| $\eta_{ij}$ | The index |
| $v_j$ | Standard normal term of group $j$, so the group's intercept is moved by $\sigma v_j$ |
| $\sigma \ge 0$ | Standard deviation between groups |
| $F$, $f = F'$ | The link's distribution function and density. $\Phi$ and $\varphi$ are those of the standard normal |
| $J$, $n_j$, $n$ | Number of groups, rows in group $j$, and all rows |

Given $v_j$ the rows of a group are independent. Since $v_j$ is not observed, it is integrated out. With
$\ell(y, \eta) = \log P(y \mid \eta)$, a group contributes

$$L_j = \int_{-\infty}^{\infty} \varphi(v) \prod_{i=1}^{n_j} e^{\ell(y_{ij},\, x_{ij}'b + o_{ij} + \sigma v)} \, dv \tag{3}$$

$$\log L = \sum_{j=1}^{J} \log L_j \tag{4}$$

**Source.** Rabe-Hesketh, Skrondal & Pickles (2002): the index is their eq. (1) and the likelihood of a group their
eq. (5), which also has a standard normal variable under the integral.

### One row

With $q = 2y - 1$ (1 or −1) and $z = q\eta$, both links give $\ell = \log F(z)$, because both distributions are
symmetric.

$$\text{Logit:} \quad \ell' = \frac{q}{1 + e^{z}} = y - F(\eta), \qquad \ell'' = -F(\eta)\,(1 - F(\eta)) \tag{5}$$

$$\text{Probit:} \quad \ell' = q\,m, \qquad \ell'' = -m\,(m + z), \qquad m = \frac{\varphi(z)}{\Phi(z)} \tag{6}$$

Primes are derivatives in $\eta$. `BinaryLink.derivatives` returns $-\ell''$, while `RowDerivatives` needs $\ell''$, so
`BinaryRows` changes the sign. Both links have $\ell'' < 0$ everywhere.

### Parameters

$$\theta = (b,\; r,\; \lambda), \qquad \sigma = e^{\lambda} \tag{7}$$

$r$ are the extra parameters some row models have, such as cut-points. Binary models have none, but the same
engine will serve models with one or more, so the derivatives include them. The order is $b$, $r$, $\lambda$.

Estimation uses $\lambda$. Results show $\hat\sigma = e^{\hat\lambda}$ with standard error
$\hat\sigma \cdot \mathrm{se}(\hat\lambda)$ and 95% limits $\exp(\hat\lambda \pm 1.96\, \mathrm{se}(\hat\lambda))$. $\sigma$ counts as one
parameter in AIC and BIC. BIC uses the number of rows $n$, as the app does for its other models.

### Gradient and Hessian

Write $E_j[\cdot]$ for the average over $v$ given the group's data:

$$E_j[g] = \frac{1}{L_j}\int g(v)\, \varphi(v) \prod_i e^{\ell_{ij}(v)} dv \tag{8}$$

With $u = \sigma v$ and $\ell', \ell''$ taken at $\eta_{ij}$, note that $\partial u / \partial \lambda = u$. The score of the
group for a given $v$ is

$$s_b = \sum_i \ell'_{ij} x_{ij}, \qquad s_r = \sum_i \frac{\partial \ell_{ij}}{\partial r}, \qquad s_\lambda = u \sum_i \ell'_{ij} \tag{9}$$

$$\frac{\partial \log L_j}{\partial \theta} = E_j[s] \tag{10}$$

and its second derivatives for a given $v$ are

$$h_{bb} = \sum_i \ell''_{ij} x_{ij} x_{ij}', \qquad h_{b\lambda} = u \sum_i \ell''_{ij} x_{ij}, \qquad
h_{\lambda\lambda} = u^2 \sum_i \ell''_{ij} + u \sum_i \ell'_{ij} \tag{11}$$

$$\frac{\partial^2 \log L_j}{\partial \theta\, \partial \theta'} = E_j[h] + E_j[s s'] - E_j[s]\, E_j[s]' \tag{12}$$

$$h_{br} = \sum_i x_{ij} \frac{\partial^2 \ell_{ij}}{\partial \eta\, \partial r'}, \qquad
h_{rr} = \sum_i \frac{\partial^2 \ell_{ij}}{\partial r\, \partial r'}, \qquad
h_{r\lambda} = u \sum_i \frac{\partial^2 \ell_{ij}}{\partial \eta\, \partial r} \tag{13}$$

**Source.** Louis (1982): eq. (10) is the first line of his eq. (3.1), and eq. (12) is minus his eq. (3.2), with
$v$ as the missing data.

Standard errors come from the inverse of minus the Hessian of (4), the observed information. The covariances
between $b$ and $\lambda$ are kept. The app's linear mixed model sets them to zero, which is right there but not here.

### Integration

The logarithm of the integrand is $G(v) = \log\varphi(v) + \sum_i \ell_{ij}(v)$. As $\ell'' < 0$, $G$ is strictly concave,
so it has one peak.

1. **Mode.** Solve $G'(v) = -v + \sigma\sum_i \ell'_{ij}(v) = 0$. $G'$ falls steadily, so the root lies between 0 and $G'(0)$.
   Newton steps are used, and halving when a step leaves that range.
2. **Width.** $w = \left(1 - \sigma^2 \sum_i \ell''_{ij}\right)^{-1/2}$ at the mode $\hat v$. The mode and this width are what Liu &
   Pierce (1994, p. 625, just before their eq. (5)) use to place Gauss–Hermite points.
3. **Sum.** Use the trapezoidal rule instead of Gauss–Hermite points, as the negative binomial–Lindley model does:

$$\log L_j \approx \log h + \log \sum_{k} e^{G(\hat v + k h)} \tag{14}$$

   with $k$ running both ways until $G$ is 40 below its largest value, where terms are smaller than $10^{-17}$ of it.
   The sum subtracts the largest $G$ first, so nothing overflows.
4. **Step.** Start at $h = \min(w, 1/\sigma)$ and halve until $\log L_j$ changes by less than $10^{-8}$. Halving reuses the
   points already computed.

**Why this is accurate.** For a function analytic within a distance $a$ of the real line, the error of the rule is at
most $2M/(e^{2\pi a/h} - 1)$ (Trefethen & Weideman, 2014, Theorem 5.1, eq. (5.6)). Halving $h$ therefore roughly squares the
relative error, so once two sums agree to $10^{-8}$ the finer one is close to the limit of double precision.

**Why the step is halved until it settles.** The negative binomial–Lindley model takes its step from the
curvature at the peak alone. That is not safe here. With a large $\sigma$ the integrand has edges much sharper than its
peak suggests. In trials with $\sigma$ from 0.01 to 40 and groups of 1 to 400 rows:

| Rule for the step | Largest error in one group |
| --- | --- |
| $h = w/2$ | 0.06 |
| $h = \min(w, 1/\sigma)/2$ | $2 \times 10^{-5}$ (relative) |
| Halving until two sums agree to $10^{-8}$, with groups up to 3,000 rows | $1 \times 10^{-15}$ (relative) |

With $\sigma$ between 0.3 and 3 the last rule typically needed about 40 to 70 points. The averages in (10) and (12) use
the same points; their largest relative errors in these trials were $8 \times 10^{-11}$ and $4 \times 10^{-9}$.

### When σ is zero

At $\sigma = 0$ the integral disappears and the model **is the ordinary binary logit or probit**. The derivative in $\lambda$ is
zero there whatever the data, so $\lambda$ would drift towards $-\infty$. This case is therefore decided directly. Let
$S_j = \sum_i \ell'_{ij}$ and $H_j = \sum_i \ell''_{ij}$ at the ordinary model's estimates. Expanding (3) for small $\sigma$ gives

$$\log L(\sigma) = \log L(0) + \frac{\sigma^2}{2}\, T + O(\sigma^4), \qquad T = \sum_{j=1}^{J} \left(S_j^2 + H_j\right) \tag{15}$$

This is derived here, not taken from a paper.

- If $T > 0$, some $\sigma > 0$ fits better than the ordinary model, and the climb starts from its estimates with
  $\sigma = 0.5$.
- If $T \le 0$, $\sigma = 0$ is at least a local maximum. The climb is still tried, from $\sigma = 0.5$ and $\sigma = 2$. If neither ends above
  the ordinary model (more starts, down to 0.02, are tried when $T > 0$), the user is told that the groups do not differ and which ordinary model to use. A reduced
  model in a likelihood ratio test takes the ordinary model's log-likelihood instead.

**Test of $\sigma = 0$.** $2(\log L - \log L_{\sigma=0})$ is compared with an equal mixture of $\chi^2_0$ and $\chi^2_1$, so the p-value is
half of the usual one (Self & Liang, 1987, Case 5, p. 608, which gives a single random effect as its example). This
is the app's existing boundary test. A confidence interval for $\sigma$ made on the log scale never contains 0, so
the test, not the interval, answers whether the groups differ.

### Limits of what the data can tell

- **Every group has one row.** In probit, $\sigma$ cannot be estimated at all: by (17) only $b/\sqrt{1 + \sigma^2}$ enters the
  likelihood. In logit it rests only on the small difference between two similar curves. Both are refused.
- **Mostly groups of one row.** Only groups with two or more rows carry real information about $\sigma$. The number
  and sizes of the groups are always shown.
- **No group contains both outcomes.** The likelihood then rises for ever as $\sigma$ grows, and $b$ grows with it. The app
  checks for this before the climb and says so.
- **Few groups.** Maximum likelihood tends to give too small a $\sigma$. In a simulation with 8 groups (500 data sets, `oas-study
  simulate`) the average $\hat\sigma$ was 0.61 for a true 0.8 in logit and 0.38 for 0.5 in probit, and the 95% intervals of a
  variable that is constant within groups covered the truth in 88% of the data sets. With 50 or more groups the
  coverage was 92% to 98% for every parameter. The app warns below 20 groups.
- **A variable that is constant within groups**, such as a site's speed limit, can be used. Its effect is learned only
  from differences between groups.

### What is reported

**Intraclass correlation**, on the scale of the unobserved variable behind a yes or no:

$$\rho = \frac{\sigma^2}{\sigma^2 + c}, \qquad c = \frac{\pi^2}{3} \text{ (logit)}, \quad c = 1 \text{ (probit)} \tag{16}$$

because $c$ is the variance of the logistic and of the standard normal distribution (Rodríguez, 2018, slide "Latent
Intra-Class Correlation"; the slides do not number equations). As $\partial\rho/\partial\lambda = 2\rho(1-\rho)$, its limits are (16) at the limits of
$\sigma$.

**Coefficients and odds ratios** hold $v_j$ fixed. $e^{b_k}$ is an odds ratio *within a group*: for the same site or driver.
The odds ratio over all groups together is closer to 1. Results are labelled accordingly.

**Average over groups.** Predictions, fitted values and marginal effects describe a row from a group not yet
seen, so they average over the random intercept:

$$M(\eta) = \int F(\eta + \sigma v)\, \varphi(v)\, dv; \qquad \text{probit: } M(\eta) = \Phi\!\left(\frac{\eta}{\sqrt{1 + \sigma^2}}\right) \tag{17}$$

Here $\eta = x'b + o$. The probit result is in Zeger, Liang & Albert (1988, p. 1054, not numbered). For logit there is no
closed form. They give an approximation there, but the app does not use it and integrates numerically, with the
trapezoidal rule and the same halving. Derivatives $M', M'', M'''$ in $\eta$ put $f, f', f''$ in place of $F$:

$$\text{Logit: } f = F(1-F),\; f' = f(1 - 2F),\; f'' = f(1 - 6f); \qquad
\text{Probit: } f' = -\eta f,\; f'' = (\eta^2 - 1) f \tag{18}$$

The derivatives in $\lambda$ need no new integrals, because the density of $\sigma v$ satisfies the heat equation:

$$\frac{\partial M}{\partial \lambda} = \sigma^2 M'', \qquad \frac{\partial M'}{\partial \lambda} = \sigma^2 M''' \tag{19}$$

**Average marginal effects**, with delta-method standard errors that include $\lambda$. For a numeric variable $k$:

$$A_k = \frac{b_k}{n}\sum_i M'(\eta_i), \quad
\frac{\partial A_k}{\partial b_m} = \frac{1}{n}\sum_i \left[ b_k M''(\eta_i)\, x_{im} + 1_{m=k} M'(\eta_i) \right], \quad
\frac{\partial A_k}{\partial \lambda} = \frac{b_k \sigma^2}{n}\sum_i M'''(\eta_i) \tag{20}$$

For a category the effect is the average of $M(\eta_i^1) - M(\eta_i^0)$, with every row moved from the reference to the
category, and its derivatives are the differences of $M' x$ and of $\sigma^2 M''$.

**Prediction.** For new values $x$ the limits are set on the link's scale and transformed back, so they stay between 0
and 1:

$$\zeta = F^{-1}(M(\eta)), \qquad \frac{\partial \zeta}{\partial b} = \frac{M'(\eta)\, x}{f(\zeta)}, \qquad
\frac{\partial \zeta}{\partial \lambda} = \frac{\sigma^2 M''(\eta)}{f(\zeta)} \tag{21}$$

At $\sigma = 0$, $\zeta = \eta$ and this is the interval the ordinary model already uses.

**Other results.** The model with only a constant, and the models without one variable, keep the random intercept and
the same groups. $M$ rises with $\eta$, so the area under the ROC curve ranks rows by $x'b$ and measures the
explanatory variables alone. McFadden's R² is not shown, because there is no single agreed null model. Group effects
are the averages $\sigma E_j[v]$.

### Differences from published descriptions and from other software

| Here | Elsewhere | Why |
| --- | --- | --- |
| Trapezoidal rule, halved until it settles | Gauss–Hermite points: ordinary, or adaptive as in Liu & Pierce | Its error is checked in every group, so there is no number of points to choose |
| Points placed by the mode and curvature | Rabe-Hesketh et al. use the mean and variance of $v$ given the data | The mode is found first. Both lead to the same integral |
| $\lambda = \log\sigma$ | `lme4` estimates $\sigma$ itself | Keeps $\sigma$ positive. The maximum is the same |
| Group effects are averages | `lme4` reports modes | They differ slightly for small groups |

### Checks

| Script | What it compares |
| --- | --- |
| [random_intercept.py](../Validation/maths/random_intercept.py) | 38 identities, by SymPy: rows (5), (6) and (18); gradient and Hessian (9) to (13) for unknown row functions with two extra parameters; (15) to (17) and (19) |
| [random_intercept.R](../Validation/maths/random_intercept.R) | 27 comparisons with `numDeriv`: the gradient and Hessian for logit, probit and, to test the extra parameters, ordered logit, at $\sigma$ = 0.2, 1 and 3; (15); (17); and the derivatives behind (19) to (21) |

SymPy checks (9) to (13) for a group of two rows and two integration points, which contains every kind of term. The R
script covers larger groups. These scripts check the equations. The app's code is checked by its unit tests, by
`Validation/run.sh`, which compares it with separate programs in R and Python, and by `Validation/packages.R`, which
compares it with `lme4`.

### References

- Liu, Q., & Pierce, D. A. (1994). A note on Gauss–Hermite quadrature. *Biometrika*, 81(3), 624–629.
- Louis, T. A. (1982). Finding the observed information matrix when using the EM algorithm. *Journal of the Royal
  Statistical Society, Series B*, 44(2), 226–233.
- Rabe-Hesketh, S., Skrondal, A., & Pickles, A. (2002). Reliable estimation of generalized linear mixed models using
  adaptive quadrature. *The Stata Journal*, 2(1), 1–21.
- Rodríguez, G. (2018). *Multilevel Models* (Pop 510 lecture slides). Princeton University.
  https://grodri.github.io/multilevel/
- Self, S. G., & Liang, K.-Y. (1987). Asymptotic properties of maximum likelihood estimators and likelihood ratio tests
  under nonstandard conditions. *Journal of the American Statistical Association*, 82(398), 605–610.
- Trefethen, L. N., & Weideman, J. A. C. (2014). The exponentially convergent trapezoidal rule. *SIAM Review*, 56(3),
  385–458.
- Zeger, S. L., Liang, K.-Y., & Albert, P. S. (1988). Models for longitudinal data: a generalized estimating equation
  approach. *Biometrics*, 44(4), 1049–1060.

## 2. Random intercept for counts, ordered categories and durations

This section extends section 1 to nine more models: Poisson, negative binomial, Poisson–Lindley, ordered logit, ordered
probit, exponential, Weibull, log-normal and log-logistic. The index (1), the likelihood (3) and (4), the
parameters (7), the gradient and Hessian (8) to (13), the integration (14) and the test of $\sigma = 0$ carry over
unchanged. They were written for any row model with one index and extra parameters $r$. What is new is each row's
log-likelihood $\ell$ and its derivatives, the limits of what the data can tell, and what is reported.

**Sources of the model with a random intercept**

| Models | Source | Difference here |
| --- | --- | --- |
| Poisson, negative binomial | Booth, Casella, Friedl & Hobert (2003): the distribution is their eq. (1.1), the mean given the random effect their eq. (1.2). The likelihood is on their p. 182, not numbered | Their $\alpha$ is $1/\alpha$ here. Poisson is the limit $\alpha \to 0$ |
| Poisson–Lindley | Sankaran (1970): the distribution is his eq. (2), its mean is on p. 146, not numbered | He has no variables and no random effects. The random intercept is added here in the same way as for the other counts |
| Ordered logit and probit | Hedeker & Gibbons (1994): eq. (1) for the unobserved variable, eq. (2) for a group given the random effect | They fix the first cut-point at 0 and keep a constant. Here all cut-points are free and there is no constant |
| Exponential, Weibull, log-normal, log-logistic | Lambert, Collett, Kimber & Johnson (2004): the group effect is in their eq. (3), the likelihood with censoring is their eq. (4) | They give the effect on time a mean of 1. Here the effect on log time has a mean of 0. This changes only the constant, by $\sigma^2/2$ |

### Counts

$\mu = e^{\eta}$ is the expected count given $v_j$. The offset $o_{ij}$ is the logarithm of the exposure.

**Poisson**

$$\ell = y\eta - \mu - \log y!, \qquad \ell' = y - \mu, \qquad \ell'' = -\mu \tag{22}$$

**Negative binomial**, with variance $\mu + \alpha\mu^2$ within a group and the extra parameter $r = \log\alpha$. Write $d = 1 + \alpha\mu$:

$$\ell = \sum_{k=0}^{y-1}\log(1 + \alpha k) - \log y! + y\eta - \left(y + \tfrac{1}{\alpha}\right)\log d \tag{23}$$

$$\ell' = \frac{y - \mu}{d}, \qquad \ell'' = -\frac{\mu(1 + \alpha y)}{d^2}, \qquad
\frac{\partial^2\ell}{\partial\eta\,\partial r} = -\frac{\alpha\mu(y - \mu)}{d^2} \tag{24}$$

$$\frac{\partial\ell}{\partial r} = \sum_{k<y}\frac{\alpha k}{1 + \alpha k} + \frac{\log d}{\alpha} - \frac{(1 + \alpha y)\mu}{d} \tag{25}$$

$$\frac{\partial^2\ell}{\partial r^2} = \sum_{k<y}\frac{\alpha k}{(1 + \alpha k)^2} + \frac{\mu}{d} - \frac{\log d}{\alpha} - \frac{\alpha\mu(y - \mu)}{d^2} \tag{26}$$

**Poisson–Lindley.** $\theta > 0$ is found for each row from its mean:

$$\ell = 2\log\theta + \log(y + \theta + 2) - (y + 3)\log(1 + \theta), \qquad \mu = \frac{\theta + 2}{\theta(\theta + 1)} \tag{27}$$

With $m_1 = \frac{1}{\theta+2} - \frac{1}{\theta} - \frac{1}{\theta+1}$ and $m_2 = \frac{1}{\theta^2} + \frac{1}{(\theta+1)^2} - \frac{1}{(\theta+2)^2}$,
the first and second derivatives of $\eta$ in $\theta$, the chain rule gives

$$\ell' = \frac{\ell_\theta}{m_1}, \qquad \ell'' = \frac{\ell_{\theta\theta}}{m_1^2} - \frac{\ell_\theta\, m_2}{m_1^3} \tag{28}$$

$$\ell_\theta = \frac{2}{\theta} + \frac{1}{y+\theta+2} - \frac{y+3}{1+\theta}, \qquad
\ell_{\theta\theta} = -\frac{2}{\theta^2} - \frac{1}{(y+\theta+2)^2} + \frac{y+3}{(1+\theta)^2} \tag{29}$$

There is no extra parameter.

### Ordered categories

The categories are $c = 1, \dots, C$ and the extra parameters $r$ are the cut-points $\kappa_1 < \dots < \kappa_{C-1}$, with
$\kappa_0 = -\infty$ and $\kappa_C = \infty$. The index has no constant. $F$ is the logistic or standard normal
distribution function.

$$\ell = \log P, \qquad P = F(t) - F(s), \qquad t = \kappa_y - \eta, \quad s = \kappa_{y-1} - \eta \tag{30}$$

With $a = f(t)/P$ and $b = -f(s)/P$, and $a' = f'(t)/P - a^2$, $b' = -f'(s)/P - b^2$:

$$\frac{\partial\ell}{\partial\kappa_y} = a, \qquad \frac{\partial\ell}{\partial\kappa_{y-1}} = b, \qquad
\ell' = -(a + b), \qquad \ell'' = a' + b' - 2ab \tag{31}$$

$$\frac{\partial^2\ell}{\partial\kappa_y^2} = a', \quad \frac{\partial^2\ell}{\partial\kappa_{y-1}^2} = b', \quad
\frac{\partial^2\ell}{\partial\kappa_y\partial\kappa_{y-1}} = -ab, \quad
\frac{\partial^2\ell}{\partial\eta\,\partial\kappa_y} = ab - a', \quad
\frac{\partial^2\ell}{\partial\eta\,\partial\kappa_{y-1}} = ab - b' \tag{32}$$

Terms of an infinite cut-point are zero.

**Far tails.** The integral visits values of $v$ far from the data, where $P$ is too small for a computer number and (31)
becomes 0/0. There, $\log P$ and the ratios are computed from logarithms, such as
$\log P = \log F(t) + \log\left(1 - e^{\log F(s) - \log F(t)}\right)$ in the lower tail. The ordinary models keep their present code, so
their results do not change.

### Durations

$$\log t_{ij} = \eta_{ij} + \frac{W_{ij}}{p} = x_{ij}'b + \sigma v_j + \frac{W_{ij}}{p} \tag{33}$$

The distribution of $W$ names the model, and $p = 1$ in the exponential. The extra parameter of the other three is $r = \log p$. With $z = p(\log t - \eta)$, and $e = 1$ if
the duration ended or $e = 0$ if it is censored:

$$\ell = e\left[\log g(z) + \log p - \log t\right] + (1 - e)\log G(z) \tag{34}$$

| Model | Density $g(z)$ of $W$ | $G(z) = P(W > z)$ | $\mathrm{Var}(W)$ |
| --- | --- | --- | --- |
| Exponential, Weibull | $e^{z - e^z}$ | $e^{-e^z}$ | $\pi^2/6$ |
| Log-normal | $\varphi(z)$ | $\Phi(-z)$ | $1$ |
| Log-logistic | $e^z/(1 + e^z)^2$ | $1/(1 + e^z)$ | $\pi^2/3$ |

Let $D_1$ and $D_2$ be the first and second derivatives in $z$ of $\log g$ if $e = 1$ and of $\log G$ if $e = 0$:

| Model | $D_1$, ended | $D_2$, ended | $D_1$, censored | $D_2$, censored |
| --- | --- | --- | --- | --- |
| Exponential, Weibull | $1 - e^z$ | $-e^z$ | $-e^z$ | $-e^z$ |
| Log-normal | $-z$ | $-1$ | $-\lambda_z$ | $-\lambda_z(\lambda_z - z)$ |
| Log-logistic | $1 - 2q$ | $-2q(1-q)$ | $-q$ | $-q(1-q)$ |

where $\lambda_z = \varphi(z)/\Phi(-z)$ and $q = e^z/(1 + e^z)$. Then

$$\ell' = -pD_1, \qquad \ell'' = p^2 D_2, \qquad \frac{\partial\ell}{\partial r} = zD_1 + e \tag{35}$$

$$\frac{\partial^2\ell}{\partial\eta\,\partial r} = -p(D_1 + zD_2), \qquad \frac{\partial^2\ell}{\partial r^2} = zD_1 + z^2 D_2 \tag{36}$$

**What the random intercept means here.** It is a *shared frailty on the log-time scale*: every duration in group $j$ is
multiplied by $e^{\sigma v_j}$, so a group above 0 has longer durations throughout. In the Weibull model it also multiplies the hazard, by
$e^{-p\sigma v_j}$, so within a group the hazards are proportional. Censoring must not depend on $v_j$.

### Integration

**One peak.** Section 1 relies on $\ell'' < 0$, so that $G(v)$ is strictly concave and has a single peak. This holds for all nine models:

- Poisson and negative binomial: (22) and (24) are negative for every $y \ge 0$.
- Poisson–Lindley: (28) is a ratio of polynomials in $\theta$ and $y$ whose coefficients all have the same sign, once common factors are taken out.
  The script shows this. It is derived here, not taken from a paper.
- Ordered and duration models: $\log P$, $\log g$ and $\log G$ are concave when $\log f$ is (Pratt, 1981, p. 104, for his model
  (2.1) and for exact and censored values). He lists the normal, logistic and extreme-value distributions.

**The rule for the step** stays as in section 1. It was tried again on 45,000 random groups of 1 to 400 rows, 5,000 for each
model, with $\sigma$ from 0.01 to 40, means up to 1,000 and more, $\alpha$ from 0.01 to 10 and $p$ from 0.3 to 30:

| | Largest error in one group |
| --- | --- |
| Without halving the step | 0.01 |
| Halving until two sums agree to $10^{-8}$ | $7 \times 10^{-9}$, in groups with very large counts, whose log-likelihood terms run to $10^{7}$ and more, where this is the limit of double precision. Where the terms stay below $10^{6}$: $3.3 \times 10^{-10}$ |

Typically 47 to 79 points were needed. The limit of 6,000 points per group was passed in 13 of the 45,000, all of them durations with $\sigma$ above 130 times
$1/p$. The search then steps back, as in section 1.

**One change.** When counts are very large, $10^{-8}$ can be finer than rounding allows, and the sums would never agree.
The tolerance becomes the larger of $10^{-8}$ and $10^{-14}$ times the size of the terms in $G$. It leaves the binary models as they
are.

### When σ is zero

The model is then the ordinary model of the same family, and (15) holds with $S_j$ and $H_j$ taken at that model's
estimates of $b$ and $r$. The extra parameters add no term, because the ordinary model's log-likelihood is already flat in them at its maximum. For
Poisson, $T = \sum_j \left[(\sum_i (y_{ij} - \mu_{ij}))^2 - \sum_i \mu_{ij}\right]$.

The climb starts from the ordinary estimates, as in section 1. For durations the starting values of $\sigma$ are taken in units of
$1/p$, because log durations can be spread much more or much less than 1.

### Limits of what the data can tell

- **Every group has one row.** All nine are refused, as in section 1. In the log-normal model only $\sigma^2 + 1/p^2$ enters the likelihood, and in the ordered
  probit only $b$ and $\kappa$ divided by $\sqrt{1 + \sigma^2}$, so $\sigma$ cannot be estimated at all. For Poisson it can: that is
  the Poisson–log-normal model, in which the term varies between rows, not groups. It belongs with the random
  parameters models.
- **Negative binomial without overdispersion inside the groups.** The random intercept may explain all of it. Then $\alpha \to 0$, and the user
  is told to use Poisson with the same random intercept.
- **Ordered: every group has a single category.** The likelihood rises for ever as $\sigma$, $b$ and the
  cut-points grow together. This is checked before the climb, as for binary models.
- **Durations without variation inside the groups.** If in every group the ended durations are equal, none is censored later than
  that, and at least one group has two or more, then $p \to \infty$ and the likelihood has no maximum (not in the
  exponential, where $p = 1$). This is checked before the climb. If the variables explain the
  durations within groups exactly, the climb finds no finite maximum and says so.
- **Few groups.** The warning below 20 groups stays. The simulation study for each model will show whether 20 is right for it.

### What is reported

**Coefficients.** Whether $e^{b_k}$ also describes all groups together depends on the model:

| Model | $e^{b_k}$ is | Over all groups together |
| --- | --- | --- |
| Poisson, negative binomial, Poisson–Lindley | Ratio of expected counts within a group | The same ratio, by (37) |
| Ordered logit | Odds ratio within a group | Closer to 1 |
| Ordered probit | Not shown, only $b_k$ | $b_k$ is divided by $\sqrt{1 + \sigma^2}$ |
| Durations | Ratio of durations within a group | The same ratio, because (33) only shifts $\log t$ |

**Expected counts, averaged over the groups.** The average of $e^{\sigma v}$ is $e^{\sigma^2/2}$, so

$$M(\eta) = e^{\eta + \sigma^2/2} = M' = M'' = M''' \tag{37}$$

The derivative in $\lambda$ is $\sigma^2 M$, in agreement with (19), and average marginal effects follow (20). Confidence limits of a prediction are set on
the log scale: $\zeta = \eta + \sigma^2/2$, with derivatives $x$ in $b$ and $\sigma^2$ in $\lambda$. The chart of observed and expected
counts averages the probability of each count over $v$, with the rule used for (17).

**Probabilities of ordered categories, averaged over the groups.** With $M$ from (17), and because $v$ is symmetric,

$$P(y = c) = M(\kappa_c - \eta) - M(\kappa_{c-1} - \eta) \tag{38}$$

$$\frac{\partial P(y = c)}{\partial\lambda} = \sigma^2\left[M''(\kappa_c - \eta) - M''(\kappa_{c-1} - \eta)\right] \tag{39}$$

The derivatives in $b$ and $\kappa$ are those of the ordinary model with $M'$ in place of $f$. Limits are set on the scale of the
probability, as the ordinary ordered models already do.

**Median duration, over all groups.** The ordinary models predict a median, so this one does too, for a row from a group not yet seen. The
median $m$ of (33) lies a fixed distance above the index:

$$\log m = \eta + \delta, \qquad \int G\big(p(\delta - \sigma v)\big)\,\varphi(v)\,dv = \tfrac12 \tag{40}$$

In the log-normal and log-logistic models $\delta = 0$ by symmetry. In the exponential and Weibull models (40) is solved
numerically. With $z_v = p(\delta - \sigma v)$ and $A[\cdot]$ the average over $v \sim N(0,1)$ weighted by $g(z_v)$,

$$\frac{\partial\delta}{\partial\lambda} = \sigma A[v], \qquad \frac{\partial\delta}{\partial r} = -\frac{A[z_v]}{p} \tag{41}$$

At $\sigma = 0$ this gives the ordinary $\delta = \log(\log 2)/p$. Limits are set on $\log m$. The fitted survival curve averages $G\big(p(\log t - \eta_i - \sigma v)\big)$ over
$v$ and then over the rows.

**Intraclass correlation.** For the ordered models it is (16). For durations it is the correlation of two log durations from the same group, before
censoring:

$$\rho = \frac{\sigma^2}{\sigma^2 + \mathrm{Var}(W)/p^2}, \qquad
\log\frac{\rho}{1 - \rho} = 2\lambda + 2r - \log\mathrm{Var}(W) \tag{42}$$

Its limits are set on this logit scale, where the variance is $4\left[\mathrm{Var}(\hat\lambda) + \mathrm{Var}(\hat r) + 2\,\mathrm{Cov}(\hat\lambda, \hat r)\right]$. Without an
extra parameter this equals the rule used in section 1. **For counts no intraclass correlation is shown.** The variance of
a count depends on its mean, so there is no single value. $\sigma$ itself is easy to read: a group one standard
deviation above the average has $e^{\sigma}$ times its expected count.

**The three spreads.** $\sigma$ is always the standard deviation *between groups*. The log-normal and log-logistic models also report $1/p$, the scale of the
log durations *within* a group, and the negative binomial reports $\alpha$ *within* a group. The labels will say so.

**Other results.** The likelihood ratio tests, the model with only a constant, the area AIC and BIC cover, and the group effects $\sigma E_j[v]$ are as in section
1. The Pearson dispersion of the Poisson model and McFadden's R² are not shown. The share of correctly predicted categories uses (38).

### Differences from published descriptions and from other software

| Here | Elsewhere | Why |
| --- | --- | --- |
| $\alpha$, variance $\mu + \alpha\mu^2$ | Booth et al. and R use the inverse | As in the app's ordinary negative binomial |
| Random effect with mean 0 on log time | Lambert et al. give $e^{\sigma v}$ a mean of 1 | The coefficients and $\sigma$ are the same, only the constant moves |
| Coefficients of durations act on log time | Hazard-based frailty models act on the log hazard | As in the app's ordinary duration models. For Weibull, multiply $b$ and $\sigma$ by $-p$ and $p$ |
| Group effects are averages | Lambert et al. use modes, their eq. (5) | As in section 1 |
| Durations integrated for any censoring | For log-normal without censoring, the likelihood has a closed form: a linear mixed model for $\log t$ | One engine for all. The closed form is used as a check |

### Checks

| Script | What it compares |
| --- | --- |
| [random_intercept_rows.py](../Validation/maths/random_intercept_rows.py) | 72 identities, by SymPy: rows (22) to (36); the distributions against their sources; the sign of (28); (37); (42) and the variances of $W$ |
| [random_intercept_rows.R](../Validation/maths/random_intercept_rows.R) | 65 comparisons with `numDeriv` and others: gradient and Hessian for each model at two values of $\sigma$; (15); (38) to (41); the closed form of the log-normal; the cases without an estimate; and a published table |

**A published table.** Booth et al. (2003, Table 2) print maximum likelihood estimates of a negative binomial with a random intercept for the
epilepsy data of Thall & Vail (1990, cited in Booth et al., 2003), which R ships as `MASS::epil`. The equations above, maximised in the R script, give every
printed value to within 0.01. The row they label $\sqrt{\sigma_1^2}$ holds the variance $\sigma^2$: 0.22 (0.06) in print, 0.219 (0.059) here, while
$\sigma$ is 0.468. The app gives the same.

**The app.** It is checked by its unit tests, by `Validation/run.sh`, which compares all nine models with separate programs in R and Python,
and by `Validation/real_data.R`, which fits them to seven data sets that come with R packages. There a likelihood written in R is evaluated at
the app's estimates, and the estimates are compared with `lme4` where it can fit the model: directly for the Poisson and the uncensored
log-normal, and for the exponential, Weibull and log-logistic at the app's shape, as Poisson and binomial models with an offset. `glmmTMB`
approximates the integral for the negative binomial, so it agrees less closely. For the ordered models and the Poisson–Lindley no package used
here has the random intercept, so the likelihood written in R is the check.

### References

- Booth, J. G., Casella, G., Friedl, H., & Hobert, J. P. (2003). Negative binomial loglinear mixed models. *Statistical
  Modelling*, 3(3), 179–191.
- Hedeker, D., & Gibbons, R. D. (1994). A random-effects ordinal regression model for multilevel analysis.
  *Biometrics*, 50(4), 933–944.
- Lambert, P., Collett, D., Kimber, A., & Johnson, R. (2004). Parametric accelerated failure time models with random
  effects and an application to kidney transplant survival. *Statistics in Medicine*, 23(20), 3177–3192.
- Pratt, J. W. (1981). Concavity of the log likelihood. *Journal of the American Statistical Association*, 76(373),
  103–106.
- Sankaran, M. (1970). 275. Note: The discrete Poisson–Lindley distribution. *Biometrics*, 26(1), 145–149.

## 3. Random intercept and slopes

In sections 1 and 2 only the intercept differs between groups. Here the effect of a variable can differ too: the effect of speed on
crashes may be stronger at some sites than at others. The section covers the same eleven models. Their row
log-likelihoods $\ell$ and derivatives, (5), (6) and (22) to (36), are used as they are.

**Source.** Rabe-Hesketh, Skrondal & Pickles (2002): the likelihood is their eq. (3), and p. 4 writes the random effects as a Cholesky
factor times independent standard normal terms. Their random coefficient example (pp. 15–16) is reproduced under *Checks*. The
logarithm of the factor's diagonal is the log-Cholesky parametrization of Pinheiro & Bates (1996, section 2.2, p. 291).

### Model

$$\eta_{ij} = x_{ij}'b + o_{ij} + z_{ij}'\Gamma v_j, \qquad v_j \sim N(0, I_d) \text{ independently}, \qquad \Sigma = \Gamma\Gamma' \tag{43}$$

| Symbol | Meaning |
| --- | --- |
| $z_{ij}$ | The $d$ variables with random effects: 1 for the random intercept, if chosen, then each variable with a random slope |
| $d$ | Number of random effects, 1 to 3 |
| $v_j$ | $d$ independent standard normal terms of group $j$ |
| $\Gamma$ | Lower triangular matrix with a positive diagonal, the Cholesky factor of $\Sigma$ |
| $\Gamma v_j$ | How far the intercept and slopes of group $j$ are from the average ones |
| $\Sigma$ | Covariance matrix of the random effects between groups |
| $c_{ij} = \Gamma' z_{ij}$, $s_{ij} = \lvert c_{ij}\rvert$ | The random part is $c_{ij}'v_j$, with variance $s_{ij}^2 = z_{ij}'\Sigma z_{ij}$ |

A variable with a random slope always keeps its coefficient in $b$, which is the average slope. A category variable with $C$ categories has
$C - 1$ slopes and uses as many of the three places.

**Parameters.** For $d = 3$:

$$\Gamma = \begin{pmatrix} e^{\lambda_1} & 0 & 0 \\ \gamma_{21} & e^{\lambda_2} & 0 \\ \gamma_{31} & \gamma_{32} & e^{\lambda_3} \end{pmatrix}, \qquad
\theta = (b,\; r,\; \lambda_1, \gamma_{21}, \lambda_2, \gamma_{31}, \gamma_{32}, \lambda_3) \tag{44}$$

- **Correlated** random effects use all $d(d+1)/2$ entries: 1, 3 or 6 parameters.
- **Independent** random effects have every $\gamma = 0$, so $\Gamma$ is diagonal and $\sigma_k = e^{\lambda_k}$: 1, 2 or 3 parameters.

All of them count in AIC and BIC. With $d = 1$ and $z = 1$ this is section 1.

**Likelihood**, with $\varphi_d$ the density of $N(0, I_d)$:

$$\log L = \sum_{j=1}^{J}\log L_j, \qquad L_j = \int_{\mathbb{R}^d} \varphi_d(v) \prod_{i=1}^{n_j} e^{\ell_{ij}(v)}\, dv \tag{45}$$

### Gradient and Hessian

The index is linear in $b$ and in the entries of $\Gamma$. For a given $v$ its derivatives in all parameters but $r$ form the vector $w_{ij}$, with entries

$$\frac{\partial\eta}{\partial b} = x, \qquad \frac{\partial\eta}{\partial\gamma_{km}} = z_k v_m \;(m < k), \qquad
\frac{\partial\eta}{\partial\lambda_k} = e^{\lambda_k} z_k v_k \tag{46}$$

The only second derivative of the index that is not zero is $\partial^2\eta/\partial\lambda_k^2 = \partial\eta/\partial\lambda_k$. With $w$ taken as 0 in the
places of $r$, and $\partial_r$ as 0 outside them, the score and second derivatives of a group for a given $v$ are

$$s = \sum_i \left(\ell'_{ij} w_{ij} + \partial_r \ell_{ij}\right), \qquad \frac{\partial\log L_j}{\partial\theta} = E_j[s] \tag{47}$$

$$h = \sum_i \left[\ell''_{ij} w_{ij} w_{ij}' + w_{ij}\,\partial_r\ell'_{ij}{}' + \partial_r\ell'_{ij}\, w_{ij}' + \partial^2_{rr}\ell_{ij}\right]
+ \mathrm{diag}(s_\lambda) \tag{48}$$

$$\frac{\partial^2\log L_j}{\partial\theta\,\partial\theta'} = E_j[h] + E_j[ss'] - E_j[s]E_j[s]' \tag{49}$$

$\mathrm{diag}(s_\lambda)$ has the scores of the $\lambda_k$ in their places on the diagonal and 0 elsewhere. $E_j$ is the average over $v$ given the group's data, as
in (8). (47) and (49) are (10) and (12) again, from Louis (1982). For $d = 1$ this is (9), (11) and (13).

### Integration

$G(v) = \log\varphi_d(v) + \sum_i\ell_{ij}(v)$ is strictly concave, because every $\ell'' < 0$ and the index is linear in $v$. It has one peak.

1. **Mode** $\hat v$, by Newton steps, halved whenever $G$ would fall.
2. **Shape.** $N = I_d - \sum_i \ell''_{ij}c_{ij}c_{ij}'$ at the mode is minus the matrix of second derivatives of $G$. Take $K$ with $KK' = N^{-1}$ and put $v = \hat v + Ku$. In terms of
   $u$ the peak is as wide as a standard normal one in every direction. This is the extension to $d$ dimensions of the placing in section 1.
3. **Sum over a square grid** with step $h$, and over the centres of its cells:

$$u = h\,k \quad\text{and}\quad u = h\left(k + \tfrac12\mathbf{1}\right), \quad k \in \mathbb{Z}^d, \qquad
h = 0.9\,\min\!\left(1,\; 1/\max_i \lvert K'c_{ij}\rvert\right) \tag{50}$$

$$L_j \approx S_1 = h^d\lvert K\rvert \sum_{\text{grid}} e^{G}, \qquad L_j \approx \tfrac12(S_1 + S_2), \quad S_2 = h^d\lvert K\rvert\sum_{\text{centres}} e^{G} \tag{51}$$

4. **Check.** If the two values of $\log L_j$ in (51) agree to the tolerance of section 2 ($10^{-8}$, or more for very large counts), the second one is used. If not, $h$ is halved.
5. **Range.** Points where $G$ is 30 below its largest value are left out, terms below $10^{-13}$ of the largest. Along any line $G$ has one peak, and the
   height of that peak itself has one peak from line to line, so the grid is walked outwards from the mode and no part is missed.

**Why the centres of the cells.** Halving $h$ needs $2^d$ times the points, 8 times for $d = 3$. Adding the centres only doubles them. By the Poisson summation formula the
error of the grid is a sum of values of the Fourier transform of the integrand at the points $2\pi m/h$, $m \in \mathbb{Z}^d$. The centres cancel every $m$ whose entries add up to an odd number. The nearest one left is
$\sqrt2$ times as far away, so for an integrand shaped like a normal density the error is about squared. This argument is made here, not taken from a paper.

It was tried on random groups of 1 to 200 rows, binary logit and Poisson, with variables on different scales and any correlation. The reference is a separate, finer grid:

| Standard deviations | Groups | Largest error of $\log L_j$, first grid alone | Largest error, rule above | Typical points, $d$ = 2 / 3 | Stopped at 500,000 points |
| --- | --- | --- | --- | --- | --- |
| 0.02 to 2 | 2,000 | $4 \times 10^{-5}$ | $2 \times 10^{-9}$ | 560 / 7,000 | 3 |
| 0.02 to 6 | 1,600 | $7 \times 10^{-5}$ | $3 \times 10^{-8}$ | 550–770 / 6,600–17,000 | 46 |

**The limit of three.** Each further random effect multiplies the points by 12 or more, so a fourth would need about 100,000 in every group. When a group needs more than 500,000 points the search steps
back, as in section 1, and if the maximum itself lies there, the app says that the model could not be fitted.

One random effect, intercept or slope, keeps the rule of section 1, so its results do not change.

### Starting values

A random slope is measured in units of one over the root mean square of its variable, so that the starting value and the steps do not depend on the variable's units. The climb
starts from the ordinary model with $\sigma_k = 0.5$ in these units (durations: also in units of $1/p$) and from every model with one random effect fewer. Correlated effects also start from the independent ones,
which are a special case of them. The first part of each climb uses a
coarse grid, which is much faster; the result is then found with the accurate one. The best result is kept. A model must fit at least as well as the simpler ones it contains; if not, it is reported as not converged.

### Standard deviations and correlations

With $\gamma_{kk} = e^{\lambda_k}$, $\gamma_{km} = 0$ for $m > k$, and $a_{km} = e^{\lambda_k}$ if $k = m$, otherwise 1 (the chain rule for the diagonal):

$$\sigma_k = \sqrt{\Sigma_{kk}} = \Big(\sum_{m\le k}\gamma_{km}^2\Big)^{1/2}, \qquad
\frac{\partial\log\sigma_k}{\partial\theta_{km}} = a_{km}\frac{\gamma_{km}}{\sigma_k^2} \tag{52}$$

$$\rho_{kl} = \frac{\Sigma_{kl}}{\sigma_k\sigma_l}, \qquad
\frac{\partial\rho_{kl}}{\partial\theta_{km}} = a_{km}\left(\frac{\gamma_{lm}}{\sigma_k\sigma_l} - \rho_{kl}\frac{\gamma_{km}}{\sigma_k^2}\right) \tag{53}$$

and the same with $k$ and $l$ exchanged for the entries of row $l$. $\theta_{km}$ is $\gamma_{km}$, or $\lambda_k$ if $m = k$. Standard errors follow from the delta method. 95% limits are set on $\log\sigma$ and on
$\mathrm{artanh}\,\rho$, whose derivative is $1/(1 - \rho^2)$, and transformed back, so they stay above 0 and between −1 and 1.

### When a variance is zero or a correlation is ±1

**No random effects at all.** With $S_j = \sum_i\ell'_{ij}z_{ij}$ and $H_j = \sum_i\ell''_{ij}z_{ij}z_{ij}'$ at the ordinary model's estimates, a small $\Sigma$ changes the log-likelihood by

$$\log L(\Sigma) - \log L(0) = \tfrac12\,\mathrm{tr}(\Sigma T) + O(\lvert\Sigma\rvert^2), \qquad T = \sum_j\left(S_jS_j' + H_j\right) \tag{54}$$

For $d = 1$ this is (15). Some correlated $\Sigma$ improves the fit if $T$ has a positive eigenvalue, and some independent one if $T$ has a positive diagonal entry.

**One random effect too many.** Let the last diagonal entry of $\Gamma$ be 0. Its random effect then has no variance of its own: either $\sigma_d = 0$ or it is an exact combination of the others. Making the entry $\epsilon$ instead changes the log-likelihood by

$$\frac{\epsilon^2}{2}\sum_j E_j\!\left[\Big(\sum_i\ell'_{ij}z_{ijd}\Big)^2 + \sum_i\ell''_{ij}z_{ijd}^2\right] + O(\epsilon^4) \tag{55}$$

(54) and (55) are derived here, not taken from a paper. When the climb sends a $\lambda_k$ towards $-\infty$, the app sets that entry to exactly 0 and compares. If the entries below it in the same column are not 0, their signs are first reversed and the climb
repeated, because the column may only have needed the other sign. If the log-likelihood does not fall by more than $10^{-6}$, the estimate is **on the boundary**. $\log 0$ has no standard error, so the full model is not shown. The user is told
which of these holds and which simpler model to fit:

| Found | Message suggests |
| --- | --- |
| $\sigma_k = 0$ | Leave out this random slope (or intercept) |
| $\rho = \pm1$, or three effects that overlap completely | Independent random effects, or one fewer |

Short of the boundary, a correlation above 0.95 or below −0.95, or a $\sigma_k$ whose random part is less than 0.01 on the scale of the index, gives a warning with the same advice.

### Tests

$D = 2(\log L - \log L_0)$, where both models use the same groups.

| Question | Compared with | Source |
| --- | --- | --- |
| Does this slope differ between groups? Independent, or no other random effect | Equal mixture of $\chi^2_0$ and $\chi^2_1$ | Stram & Lee (1994), Case 1, p. 1174 |
| The same, correlated with $q$ other random effects | Equal mixture of $\chi^2_q$ and $\chi^2_{q+1}$ | Stram & Lee (1994), Case 3, p. 1175 |
| Does this variable matter at all? Its coefficient and its random slope are removed together | Equal mixture of $\chi^2_{q+1}$ and $\chi^2_{q+2}$, with $q = 0$ if independent | The same reasoning with one more free parameter |
| Do the groups differ at all, or does a category variable matter? Two or more random effects are removed | (64) | Shapiro (1988), eq. (3.2), p. 51 |

Stram & Lee treat the linear mixed model. Their argument rests on the shape of the set of possible $\Sigma$, which is the same here. It needs the random effects that stay to have variances above 0.

In the last case the statistic follows a mixture of $\chi^2_0, \dots, \chi^2_m$, where $m$ is the number of parameters removed. The weights depend on the data. As no part of the mixture lies above $\chi^2_m$,

$$p \le P(\chi^2_m > D) \tag{64}$$

The app reports this bound, as "p at most". It is never too small, but it is cautious. For two correlated random effects against none, in a simulation with a unit information matrix, it gives 0.14 where the exact value is 0.05. Stram & Lee's Case 4 (p. 1175) gives a mixture that ends at a lower
$\chi^2$, on the argument that the covariance of the tested effects does not count. In the same simulation it gives 0.026 where the exact value is 0.05, so it is not used.

### Limits of what the data can tell

- **Every group has one row.** Refused, as in sections 1 and 2.
- **A variable that does not vary within any group**, such as a site's speed limit. Its slope can only show as groups differing more at some values than at others, so the app warns. If
  the intercept is random and correlated with the slope, three numbers describe how the variance changes with the variable, $\Sigma_{11} + 2x\Sigma_{12} + x^2\Sigma_{22}$. A yes/no variable shows only two values
  of it, so they cannot all be estimated and the model is refused. The app also shows how many groups the variable varies in, and warns when they are fewer than 20.
- **No group with more rows than random effects.** The app warns: $\Sigma$ is then learned mostly from comparisons between groups.
- **Where the zero of a variable lies.** Moving it by $\delta$, $\tilde x = x - \delta$, gives the same model with

$$\tilde\Sigma = R\Sigma R', \qquad R = \begin{pmatrix} 1 & \delta \\ 0 & 1 \end{pmatrix} \tag{56}$$

  so with **correlated** effects the fit does not change; only the intercept's variance and the correlation do. With **independent** effects the fit does change, because
  $\tilde\Sigma_{12} = \delta\sigma_2^2$ is not 0. The same holds for the reference category of a category variable. The app therefore proposes correlated effects when there is a random intercept, and explains that independent ones depend on
  where zero is. A slope without a random intercept says that all groups agree at zero, which is seldom meant; the app says so.
- **No group contains both outcomes** (or two categories, or varying durations), with a random intercept: checked before the climb, as in sections 1 and 2. With random slopes the likelihood can also rise for ever when the
  variables separate the outcomes inside every group. The climb then finds no finite maximum and says so.
- **Few groups.** In a simulation of all eleven models (200 data sets for each case, `oas-study slopes`; intercept and slope with a correlation of 0.4) the 95% intervals covered the truth in 90% to 99.5% of the
  data sets with 50 groups, and in 86% to 100% with 10 groups, where the standard deviations were also too small, by 0.01 to 0.08. With 10 groups the estimated correlation was 1 or −1 in up to 40% of
  the data sets (ordered logit), and the app then suggests a simpler model. These figures are for the data sets with an estimate. When the slopes were in fact equal, the test found a difference in 0.5% to 3% of the
  data sets at the 5% level. The warning below 20 groups stays.

### What is reported

**Average slope and spread.** For each random slope: the average $b_k$, the standard deviation $\sigma_k$, and the share of groups in which the effect is positive, $\Phi(b_k/\sigma_k)$, under the model's normal distribution. $e^{b_k}$ is the ratio (odds, counts or
durations) in a group with the average slope, not the average ratio. Group effects are $E_j[\Gamma v]$, and each group's own slope is $b_k + E_j[(\Gamma v)_k]$.

**Intraclass correlation.** Not shown with random slopes. The variance between groups is $s_{ij}^2$, which changes with the variables, so there is no single value.

**Averages over groups need only one integral.** For a row from a group not yet seen, $c'v$ is normal with mean 0 and variance $s^2$. Every average in sections 1 and 2 holds with $\sigma$ replaced by the row's own $s$:

$$M(\eta, s) = \int F(\eta + s v)\,\varphi(v)\,dv, \qquad \frac{\partial M}{\partial(s^2)} = \tfrac12 M'' \tag{57}$$

$$\frac{\partial M}{\partial b} = M' x, \qquad \frac{\partial M}{\partial\theta_{km}} = M''\, a_{km}\, z_k\, c_m \tag{58}$$

The first result is (19) in another form. Primes are derivatives in $\eta$. $M''''$ is needed below and uses

$$\text{Logit: } f''' = f'(1 - 12f), \qquad \text{Probit: } f''' = (3\eta - \eta^3) f \tag{59}$$

**Average marginal effects.** Changing a variable $k$ with a random slope moves the index and also the spread between groups:

$$\frac{\partial M}{\partial x_k} = b_k M' + g_k M'', \qquad g_k = (\Sigma z)_k \tag{60}$$

averaged over the rows. For a variable without a random slope $g_k = 0$. Its derivatives, for the standard errors, with $1_{[\cdot]}$ equal to 1 if the condition holds:

$$\frac{\partial}{\partial b_l}: \;(b_k M'' + g_k M''')\,x_l + 1_{[l = k]}M', \qquad
\frac{\partial}{\partial\theta_{lm}}: \;a_{lm}\left[(b_k M''' + g_k M'''')\,z_l c_m + M''\left(1_{[l = k]}c_m + \gamma_{km}z_l\right)\right] \tag{61}$$

For a category the effect is the average of $M(\eta^1, s^1) - M(\eta^0, s^0)$, where both the index and the spread change, with derivatives from (58).

**Predictions** follow (21) with (58): the limits are set on the link's scale. **Ordered categories** follow (38) with $M(\cdot, s)$, and their derivatives in $\theta_{km}$ are differences of (58).

**Counts.** The expected count over all groups and its effect are

$$M = e^{\eta + s^2/2}, \qquad \frac{\partial M}{\partial x_k} = M(b_k + g_k), \qquad \frac{M(x_k + 1)}{M(x_k)} = e^{\,b_k + g_k + \Sigma_{kk}/2} \tag{62}$$

So for a variable with a random slope $e^{b_k}$ is no longer the ratio over all groups together, as it was in section 2. For the other variables it still is.

**Durations.** The median over all groups is (40) with $s$ in place of $\sigma$, so $\delta$ depends on the row. With $A[\cdot]$ from (41),

$$\frac{\partial\delta}{\partial\theta_{km}} = \frac{A[v]}{s}\, a_{km}\, z_k\, c_m, \qquad \frac{A[v]}{s} \to -p(1 - \log 2) \text{ as } s \to 0 \text{ (exponential, Weibull)} \tag{63}$$

In the log-normal and log-logistic models $\delta = 0$, so $e^{b_k}$ is still the ratio of medians over all groups. In the exponential and Weibull models it is not, for a variable with a random slope.

### Linear regression

The linear mixed model has no integral to compute, so it has its own section, 4. The equations above already contain it as the log-normal model without censoring, which is used as a check.

### Differences from published descriptions and from other software

| Here | Elsewhere | Why |
| --- | --- | --- |
| Grid with cell centres, refined until it settles | Rabe-Hesketh et al. use Gauss–Hermite points in each dimension | Its error is checked in every group |
| Points placed by the mode and curvature | Rabe-Hesketh et al. use the mean and covariance of $v$ given the data | As in section 1 |
| $\Sigma = \Gamma\Gamma'$ with $\Gamma$ lower triangular | Pinheiro & Bates write $\Sigma = L'L$ with $L$ upper triangular | The same matrix: $\Gamma = L'$ |
| Full integral for random slopes | `lme4` and `glmmTMB` use the Laplace approximation for more than one random effect | They will agree less closely, most of all for small groups |
| A model on the boundary is not shown | `lme4` shows it with a warning | Its standard errors have no meaning |

### Checks

| Script | What it compares |
| --- | --- |
| [random_slopes.py](../Validation/maths/random_slopes.py) | 92 identities, by SymPy: (43), (44) and (46) for three correlated effects; (47) to (49) for a correlated intercept and slope with an extra parameter; (52) to (54); (56); (59), (60) and (62) |
| [random_slopes.R](../Validation/maths/random_slopes.R) | 59 comparisons, most with `numDeriv`: gradient and Hessian for all eleven models with a correlated intercept and slope, and for independent effects, a slope alone and three effects; the rule (50) and (51) for two and three effects; the closed form of the log-normal; (52) to (64); and a published table |

**A published table.** Rabe-Hesketh et al. (2002, p. 16) print a Poisson model with a correlated random intercept and slope of the visit, for the epilepsy data in `MASS::epil`. The equations above give every printed estimate to within 0.001, apart from the constant, which depends on how the
variables are centred. For example, the variances are 0.2515 and 0.5315 here and 0.2516 and 0.5315 in print, and the log-likelihood is −655.68102 here and −655.68101 in print. The standard errors agree to within 0.001 except two: treatment is 0.402 here and 0.393 in print, and its interaction with the
baseline 0.204 and 0.197. `lme4` gives 0.401 and 0.204, close to the values here.

### References

- Pinheiro, J. C., & Bates, D. M. (1996). Unconstrained parametrizations for variance-covariance matrices. *Statistics and Computing*, 6(3),
  289–296.
- Shapiro, A. (1988). Towards a unified theory of inequality constrained testing in multivariate analysis. *International Statistical Review*,
  56(1), 49–62.
- Stram, D. O., & Lee, J. W. (1994). Variance components testing in the longitudinal mixed effects model. *Biometrics*, 50(4), 1171–1177.
- Louis (1982) and Rabe-Hesketh et al. (2002) are listed in section 1.

## 4. Linear regression with a random intercept and slopes

The app's linear mixed-effects model has a random intercept. This section adds random slopes. The random effects are those of section 3: up to three per group, correlated or independent, with the same $z$, $\Sigma$ and
$\Gamma$. What differs is the outcome. It is normal given the random effects, so there is no integral to compute and nothing is approximated.

### Model

$$y_{ij} = x_{ij}'b + z_{ij}'\Gamma v_j + \varepsilon_{ij}, \qquad v_j \sim N(0, I_d), \qquad \varepsilon_{ij} \sim N(0, \sigma_e^2), \text{ all independent} \tag{65}$$

$\sigma_e$ is the standard deviation of the error within groups. With $y_j$, $X_j$ and $Z_j$ holding the $n_j$ rows of group $j$, the outcomes of a group are jointly normal:

$$y_j \sim N(X_jb,\; V_j), \qquad V_j = \sigma_e^2 I + Z_j\Sigma Z_j' \tag{66}$$

$$\log L = -\tfrac12\sum_{j=1}^{J}\left[n_j\log 2\pi + \log\lvert V_j\rvert + (y_j - X_jb)'V_j^{-1}(y_j - X_jb)\right] \tag{67}$$

**Source.** Laird & Ware (1982): (65) is their eq. (2.1), p. 965, and (66) is on the same page, where the case of independent errors is called the conditional-independence model.

### Parameters

The climb uses the random effects relative to the error, as Bates et al. (2015, eq. 4) do: $\Gamma = \sigma_e\Delta$. For $d = 3$,

$$\Delta = \begin{pmatrix} e^{\omega_1} & 0 & 0 \\ \omega_{21} & e^{\omega_2} & 0 \\ \omega_{31} & \omega_{32} & e^{\omega_3} \end{pmatrix}, \qquad \Psi = \Delta\Delta' = \Sigma/\sigma_e^2, \qquad
\theta = (b,\; \lambda_e = \log\sigma_e,\; \omega_1, \omega_{21}, \omega_2, \dots) \tag{68}$$

Independent random effects have only $\omega_1, \dots, \omega_d$. The number of parameters, counted in AIC and BIC, is that of section 3 plus one for $\sigma_e$. This choice makes the derivatives in $\lambda_e$ very simple.
It does not change the maximum. The results are reported for $\Gamma$, by (78).

### Splitting each group into two parts

$Z_j$ has rank $q_j \le d$. Write $Z_j = Q_jR_j$, where the $q_j$ columns of $Q_j$ are orthonormal and $R_j = Q_j'Z_j$. The random effects move a group's rows only along $Q_j$. Everything else is ordinary regression. With $T_j = (X_j, y_j)$, $c = (-b', 1)'$ and
$N = \sum_j n_j$, the data are needed only through

$$W = \sum_j (T_j - Q_jQ_j'T_j)'(T_j - Q_jQ_j'T_j), \qquad F_j = Q_j'X_j, \qquad e_j = Q_j'(y_j - X_jb) \tag{69}$$

$$B_j = I + R_j\Psi R_j', \qquad S = c'Wc + \sum_j e_j'B_j^{-1}e_j \tag{70}$$

$$\log L = -\tfrac12\left[N\log(2\pi\sigma_e^2) + \sum_j\log\lvert B_j\rvert + \frac{S}{\sigma_e^2}\right] \tag{71}$$

$W$ is computed once. After that a step costs the same for ten rows per group as for ten thousand, and the largest matrix to invert for a group is 3 by 3. No large numbers are subtracted from each other either, so nothing is lost when the groups differ very much.

For a random intercept alone, $Q_j$ is the column $1/\sqrt{n_j}$. $W$ and $e_j$ then hold the sums within and between groups that the app already uses, and (71) is its present formula. (69) to (71) are derived here, not taken from a paper.

### Gradient and Hessian

Let $D_a = \partial\Delta/\partial\omega_a$. It has a single entry that is not 0: $e^{\omega_k}$ for a diagonal parameter, otherwise 1. With $1_{[\cdot]}$ equal to 1 if $a$ and $b$ are the same diagonal parameter,

$$u_j = R_j'B_j^{-1}e_j, \quad K_j = R_j'B_j^{-1}R_j, \quad \Psi_a = D_a\Delta' + \Delta D_a', \quad \Psi_{ab} = D_aD_b' + D_bD_a' + 1_{[a = b]}\Psi_a \tag{72}$$

$$\frac{\partial\log L}{\partial b} = \frac{1}{\sigma_e^2}\Big[W_{X\cdot}\,c + \sum_j F_j'B_j^{-1}e_j\Big], \quad
\frac{\partial\log L}{\partial\lambda_e} = \frac{S}{\sigma_e^2} - N, \quad
\frac{\partial\log L}{\partial\omega_a} = \frac12\sum_j\Big[\frac{u_j'\Psi_au_j}{\sigma_e^2} - \mathrm{tr}(K_j\Psi_a)\Big] \tag{73}$$

where $W_{X\cdot}$ holds the rows of $W$ that belong to $X$, and $W_{XX}$ below their first columns. The second derivatives are

$$\frac{\partial^2}{\partial b\,\partial b'} = -\frac{1}{\sigma_e^2}\Big[W_{XX} + \sum_j F_j'B_j^{-1}F_j\Big], \quad
\frac{\partial^2}{\partial b\,\partial\lambda_e} = -2\frac{\partial\log L}{\partial b}, \quad
\frac{\partial^2}{\partial\lambda_e^2} = -\frac{2S}{\sigma_e^2}, \quad
\frac{\partial^2}{\partial\lambda_e\partial\omega_a} = -\sum_j\frac{u_j'\Psi_au_j}{\sigma_e^2} \tag{74}$$

$$\frac{\partial^2}{\partial b\,\partial\omega_a} = -\sum_j\frac{F_j'B_j^{-1}R_j\Psi_au_j}{\sigma_e^2}, \quad
\frac{\partial^2}{\partial\omega_a\partial\omega_b} = \sum_j\Big[\tfrac12\mathrm{tr}(K_j\Psi_aK_j\Psi_b) - \tfrac12\mathrm{tr}(K_j\Psi_{ab}) + \frac{\tfrac12u_j'\Psi_{ab}u_j - u_j'\Psi_aK_j\Psi_bu_j}{\sigma_e^2}\Big] \tag{75}$$

These follow from the derivatives of a determinant and of an inverse matrix, and are derived here.

### Starting values

For a given $\Delta$ the best $b$ and $\sigma_e$ have a closed form:

$$\hat b = \Big[W_{XX} + \sum_j F_j'B_j^{-1}F_j\Big]^{-1}\Big[W_{Xy} + \sum_j F_j'B_j^{-1}Q_j'y_j\Big], \qquad \hat\sigma_e^2 = \frac{S}{N} \tag{76}$$

The first is Laird & Ware's eq. (3.1) and the second Bates et al.'s eq. (33). So only $\Delta$ needs a starting value. The starts are those of section 3: one half in units of one over the variable's root mean square, here also in units of $\sigma_e$, and every model with one random effect fewer. The rule that a
model must fit at least as well as the simpler ones it contains stays too. As in the present model, $y$ is first replaced by its least-squares residuals, which keeps the sums accurate.

### What is reported

**Group effects** are the averages of $\Gamma v_j$ given the data, Laird & Ware's eq. (3.2):

$$E_j[\Gamma v] = \Sigma Z_j'V_j^{-1}(y_j - X_jb) = \Psi u_j \tag{77}$$

A group's own slope is $b_k$ plus its group effect. Fitted values include the group effects, as now.

**Standard deviations and correlations.** The entries of $\Gamma$ are

$$\lambda_k = \omega_k + \lambda_e, \qquad \gamma_{km} = e^{\lambda_e}\omega_{km}, \qquad
\frac{\partial\lambda_k}{\partial\omega_k} = \frac{\partial\lambda_k}{\partial\lambda_e} = 1, \quad \frac{\partial\gamma_{km}}{\partial\omega_{km}} = e^{\lambda_e}, \quad \frac{\partial\gamma_{km}}{\partial\lambda_e} = \gamma_{km} \tag{78}$$

Their covariance matrix follows from (78) by the delta method, and (52) and (53) then give the standard deviations, correlations and limits as in section 3.

**Standard errors of the coefficients** are those the app uses now, Laird & Ware's eq. (3.3):

$$\widehat{\mathrm{Var}}(\hat b) = \Big[\sum_j X_j'V_j^{-1}X_j\Big]^{-1} = \sigma_e^2\Big[W_{XX} + \sum_j F_j'B_j^{-1}F_j\Big]^{-1} \tag{79}$$

Those of the variance parameters come from the inverse of the full Hessian. Coefficients and variance parameters are treated as independent of each other, which they are in large samples.

**Averages over groups.** The random effects have mean 0 and the model is linear, so a row from a group not yet seen has the expected value $x'b$. $b_k$ is therefore both the average slope and the average marginal effect. This is simpler than in section 3. Predictions and their limits
do not change.

**Intraclass correlation.** Not shown with random slopes, as in section 3. The share of groups with a positive effect, $\Phi(b_k/\sigma_k)$, is shown.

### When a variance is zero or a correlation is ±1

(54) holds with $S_j = Z_j'r_j/\sigma_0^2$ and $H_j = -Z_j'Z_j/\sigma_0^2$, where $r_j$ are the least-squares residuals and $\sigma_0^2$ their mean square. (55) becomes, for the last random effect with a relative diagonal entry $\epsilon$ in place of 0,

$$\log L(\epsilon) - \log L(0) = \frac{\epsilon^2}{2}\sum_j\left[\frac{u_{jd}^2}{\sigma_e^2} - K_{j,dd}\right] + O(\epsilon^4) \tag{80}$$

The rules of section 3 then apply unchanged, with the same messages. The warning for a very small $\sigma_k$ compares its random part with $0.01\,\sigma_e$ instead of 0.01.

### Tests

The tests of section 3 are used unchanged. Stram & Lee (1994) derived theirs for exactly this model.

### Limits of what the data can tell

- **No rows left for the error.** If $N = \sum_j q_j$, every group has only as many different rows as random effects. $W$ is then 0. With two rows per group at the same two values of the variable, any smaller $\sigma_e$ can be
  made up for by a larger $\Sigma$, and the likelihood stays the same. The app refuses. Data in which the values differ from group to group could in principle still separate the two, but only weakly, so they are refused as well.
- **A perfect fit within groups.** If some $b$ makes $c'Wc = 0$ although rows are left, the likelihood rises for ever as $\sigma_e$ falls to 0. This is checked before the climb, and the app reports a perfect fit.
- **A variable that does not vary within groups, few groups, and where the zero of a variable lies:** as in section 3, with the same warnings and the same refusal for a yes/no variable that never varies within a group.
- **Three random effects.** Without an integral, more would be possible. The limit stays the same as for the other models, because each one adds a variance and its correlations, which few data sets can support.

Estimation is by maximum likelihood, as now, so standard deviations between groups come out slightly too small when there are few groups. Restricted maximum likelihood (REML), the default of many programs, reduces this. The app does not offer it, because its log-likelihoods cannot be used to
compare models with different explanatory variables.

### Differences from published descriptions and from other software

| Here | Elsewhere | Why |
| --- | --- | --- |
| Maximum likelihood | `lme4` and `nlme` use REML unless told otherwise | So that likelihood ratio tests, AIC and BIC can compare models with different variables |
| Climb over all parameters with exact second derivatives | Bates et al. climb over $\Delta$ alone, without derivatives | The Hessian is needed for the standard errors in any case |
| Standard errors of the standard deviations are shown | `lme4` does not print them | As for the other models here |
| Normal limits, 1.96 standard errors | `nlme` uses the t distribution | As in the app's present model |
| A model on the boundary is not shown | `lme4` shows it with a warning | As in section 3 |

### Checks

| Script | What it compares |
| --- | --- |
| [linear_slopes.py](../Validation/maths/linear_slopes.py) | 88 identities, by SymPy with exact fractions: (69) to (75) for one, two and three random effects, correlated and independent, with groups of full and of lower rank; the present model as a special case; (78) |
| [linear_slopes.R](../Validation/maths/linear_slopes.R) | 97 comparisons: (71) against (67); (73) to (76) with `numDeriv`; estimates, standard errors and group effects against `nlme` or `lme4` on three data sets; (54), (56), (78) and (80); the case without an estimate; and published results |

**Published results.** Bates et al. (2015, section 5.2.4) print a comparison of three maximum likelihood fits to the `sleepstudy` data. The equations above give the same AIC and BIC, and the same likelihood ratio statistics, 42.08 and 0.06, in every printed digit. Their table of estimates (section
5.2.2) is by REML. With the REML term added to (71) in the R script, the printed standard deviations 24.74045, 5.92213 and 25.59182 and the correlation 0.06555 are matched to within 0.0001.

### References

- Bates, D., Mächler, M., Bolker, B., & Walker, S. (2015). Fitting linear mixed-effects models using lme4. *Journal of Statistical Software*,
  67(1), 1–48. Equation and section numbers are those of [arXiv:1406.5823](https://arxiv.org/abs/1406.5823).
- Laird, N. M., & Ware, J. H. (1982). Random-effects models for longitudinal data. *Biometrics*, 38(4), 963–974.
- Stram & Lee (1994) is listed in section 3.

## 5. Random parameters

In sections 1 to 4 coefficients differ between groups. Here they differ between **observations**: the effect of rain on a crash may be stronger for one driver than for another, for reasons that were not measured. If the same driver, site or
household appears in several rows, a **panel variable** says so, and those rows then share their coefficients. The section covers the same eleven models. Their row log-likelihoods $\ell$ and derivatives, (5), (6) and (22) to (36), are used as they are.

**Sources.** Train (2009): the likelihood of one observation is his eq. (6.1), of a panel unit (6.2) and (6.3), and the simulated log-likelihood is on p. 144. He writes them for mixed logit. Sarrias (2016, eqs. 5 and 6) gives the same for binary, ordered and
Poisson models.

### Model

$$\eta_i = x_i'b + o_i + \sum_{k=1}^{K} z_{ik}\,\beta_k(w_{uk}), \qquad w_{u1}, \dots, w_{uK} \text{ independent} \tag{81}$$

| Symbol | Meaning |
| --- | --- |
| $u = 1, \dots, U$ | Units: single observations or, with a panel variable, its different values |
| $x_i$, $b$ | Variables with the same coefficient for everyone, and these coefficients |
| $z_{ik}$, $k = 1, \dots, K$ | Variables with random coefficients. $z = 1$ for a random constant |
| $\beta_k(w)$ | The coefficient of a unit whose random term is $w$ |
| $R$ | Number of draws for each unit |

**Distributions.** Each random coefficient has two parameters:

| Distribution | $\beta_k(w)$ | $w$, from a uniform $\upsilon$ between 0 and 1 |
| --- | --- | --- |
| Normal | $b_k + \sigma_k w$ | $\Phi^{-1}(\upsilon)$ |
| Uniform | $b_k + \sigma_k w$ | $\sqrt3\,(2\upsilon - 1)$ |
| Triangular | $b_k + \sigma_k w$ | $\sqrt6\,(\sqrt{2\upsilon} - 1)$ if $\upsilon < \frac12$, otherwise $\sqrt6\,(1 - \sqrt{2(1 - \upsilon)})$ |
| Lognormal | $q_k\exp(m_k + \sigma_k w)$, with $q_k = 1$ or $-1$ chosen by the user | $\Phi^{-1}(\upsilon)$ |

In the first three $w$ has mean 0 and variance 1, so **$\sigma_k$ is always the standard deviation of the coefficient** and $b_k$ its mean. The uniform one lies between $b_k \pm \sqrt3\sigma_k$ and the triangular one between $b_k \pm \sqrt6\sigma_k$. A lognormal coefficient
has the same sign for everyone. Its $m_k$ and $\sigma_k$ are the mean and standard deviation of $\log\lvert\beta_k\rvert$. It is offered for variables, not for the constant.

A category variable with $C$ categories has $C - 1$ random coefficients. Coefficients are independent of each other.

**Parameters**, $\theta = (b, r, \lambda)$: $b$ now also contains every $b_k$ and $m_k$, $r$ holds the extra parameters of the model, and $\lambda_k = \log\sigma_k$. All of them count in AIC and BIC.

**Likelihood**, with $S_u$ the rows of unit $u$:

$$\log L = \sum_{u=1}^{U}\log\int \prod_{i \in S_u} e^{\ell_i(w)}\, dG(w) \tag{82}$$

The rows are multiplied first and the product is then averaged over $w$, because they share it.

### Simulated likelihood

The integral is replaced by an average over $R$ draws $w_{ur}$, which stay the same during the whole estimation:

$$\log\tilde L = \sum_{u=1}^{U}\log\tilde L_u, \qquad \tilde L_u = \frac1R\sum_{r=1}^{R} e^{g_{ur}}, \qquad g_{ur} = \sum_{i \in S_u}\ell_i(w_{ur}) \tag{83}$$

computed as $\log\tilde L_u = \max_r g_{ur} + \log\sum_r e^{g_{ur} - \max_r g_{ur}} - \log R$. The weight of draw $r$ given the unit's data is

$$\pi_{ur} = \frac{e^{g_{ur}}}{\sum_{s} e^{g_{us}}} \tag{84}$$

**Halton draws.** Write the whole number $t$ in base $p$, $t = \sum_m d_m p^m$. Element $t$ of the Halton sequence for the prime $p$ is

$$H_p(t) = \sum_{m \ge 0} d_m\, p^{-(m+1)} \tag{85}$$

which mirrors the digits at the decimal point (Train 2009, section 9.3.3, builds the same sequence step by step). The draws are

$$\upsilon_{urk} = H_{p_k}\big(100 + (u - 1)R + r\big), \qquad r = 1, \dots, R \tag{86}$$

- Random coefficient $k$ uses the $k$-th prime: 2, 3, 5, 7, 11. The constant comes first, then the variables in the order of the model.
- **The first 100 elements are left out.** Sequences for different primes start alike; Train (p. 227) asks for at least as many as the largest prime.
- Each unit has its own part of one long sequence, so the gaps of one unit are filled by the next (Train, p. 224).
- There is no random number anywhere. An element depends only on its place, so the result does not depend on the number of processor cores.
- **It does depend on the order of the units**: the rows as they stand in the file, or the values of the panel variable in the order the app lists them. Sorting the file changes the results a little, by no more than a different set of draws would.
- Draws are computed when needed. Storing them for 10,000 observations with 500 draws of five coefficients would take 200 MB.

### Gradient and Hessian

(83) is a finite sum, so these are its exact derivatives and not approximations. For the coefficient of $z_k$ and one draw, with $\beta = \beta_k(w)$, equation **(87)** is this table:

| | $\dfrac{\partial\eta}{\partial b_k}$ or $\dfrac{\partial\eta}{\partial m_k}$ | $\dfrac{\partial\eta}{\partial\lambda_k}$ | Second derivatives of $\eta$ |
| --- | --- | --- | --- |
| Normal, uniform, triangular | $z_k$ | $\sigma_k w z_k$ | $\dfrac{\partial^2\eta}{\partial\lambda_k^2} = \sigma_k w z_k$ |
| Lognormal | $\beta z_k$ | $\sigma_k w\beta z_k$ | $\dfrac{\partial^2\eta}{\partial m_k^2} = \beta z_k$, $\;\dfrac{\partial^2\eta}{\partial m_k\partial\lambda_k} = \sigma_k w\beta z_k$, $\;\dfrac{\partial^2\eta}{\partial\lambda_k^2} = (\sigma_k w + \sigma_k^2w^2)\beta z_k$ |

With $\omega_i$ the vector of first derivatives of $\eta_i$ and $\Omega_i$ the matrix of second ones, both 0 in the places of $r$, a unit has for each draw

$$s_{ur} = \sum_{i \in S_u}\left(\ell'_i\,\omega_i + \partial_r\ell_i\right), \qquad
h_{ur} = \sum_{i \in S_u}\left[\ell''_i\,\omega_i\omega_i' + \ell'_i\,\Omega_i + \omega_i\,\partial_r\ell'_i{}' + \partial_r\ell'_i\,\omega_i' + \partial^2_{rr}\ell_i\right] \tag{88}$$

$$\frac{\partial\log\tilde L_u}{\partial\theta} = \sum_r\pi_{ur}s_{ur} = \bar s_u, \qquad
\frac{\partial^2\log\tilde L_u}{\partial\theta\,\partial\theta'} = \sum_r\pi_{ur}\left(h_{ur} + s_{ur}s_{ur}'\right) - \bar s_u\bar s_u' \tag{89}$$

These are (47) to (49) with the integral over $v$ replaced by the sum over draws. $\Omega$ is new only for the lognormal.

**Saving work.** Without a panel variable $\omega_i$ depends on the draw only through at most $1 + 2K$ numbers, 1 and the factors of $z_k$ in (87). It is enough to average their products over the draws, and to bring in the variables once per row. The cost of a draw then does not grow with the
number of variables that have ordinary coefficients.

### How many draws

Every $\tilde L_u$ is close to $L_u$ but its logarithm is slightly biased, and more draws reduce the bias. The estimator behaves like ordinary maximum likelihood if $R$ rises faster than the square root of the number of units (Train 2009, pp. 239 and 255–256). For 10,000 units that
square root is 100. The default is $R = 500$, and the user can choose 200 to 5,000.

Largest error of $\log\tilde L$ at the true parameters, in six simulated logit data sets of 600 rows for each line, normal coefficients. The reference is an exact integral for single rows, and 100,000 draws for the panels:

| | $K$ | $R = 200$ | 500 | 1,000 | 2,000 | 5,000 |
| --- | --- | --- | --- | --- | --- | --- |
| 600 units with one row | 1 | 0.09 | 0.02 | 0.01 | 0.01 | 0.00 |
| | 3 | 0.27 | 0.07 | 0.04 | 0.02 | 0.01 |
| | 5 | 0.15 | 0.12 | 0.06 | 0.05 | 0.01 |
| | 8 | 0.18 | 0.27 | 0.21 | 0.06 | 0.03 |
| 60 units with ten rows | 1 | 0.10 | 0.05 | 0.02 | 0.01 | 0.01 |
| | 3 | 0.31 | 0.12 | 0.09 | 0.08 | 0.03 |
| | 5 | 0.71 | 0.27 | 0.14 | 0.11 | 0.04 |
| | 8 | 1.18 | 1.15 | 0.52 | 0.50 | 0.20 |

- **At most five random coefficients.** With more, the draws for large primes cover the space badly and the default is no longer enough.
- **A simulated log-likelihood can be wrong by about 1** in real data (see *Checks*). The app labels it as simulated, and says that an AIC difference of 1 or 2 between two such models means little.
- **Stability check.** On request the model is fitted again with $2R$ draws, starting from the estimates. By (86) nearly every unit then gets different draws. The app shows both sets of results, and each change divided by its standard error. Above 0.25 it advises more draws.

**When few draws carry the likelihood.** The number of draws that count for unit $u$ is, with the weights (84),

$$R_u = \frac{1}{\sum_r\pi_{ur}^2} \tag{103}$$

between 1 and $R$; it is the usual effective sample size of a weighted average. If a unit has $R_u$ near 1, its likelihood depends on the single draw that happens to fit best, and the sum (83) becomes rough, with **many false peaks**. In the test data this happened for one model only: Poisson, when the counts have extra
variation that it cannot describe, so that some rows need extreme coefficients. In two such data sets, 24 climbs from different places ended at eight or more peaks, up to 9 units of log-likelihood apart; for the ten other models all 24 ended at the same one. If any unit has $R_u < 5$ at the estimates, the app therefore climbs
again from 12 other places, keeps the best result, and warns if the ends differ. A better peak found in this way is not necessarily a truer one. The remedy is a model that suits the data, such as negative binomial, or more draws.

**How many draws are enough depends on the data**: on the rows of each unit, on how much each row says, and on how much the coefficients differ. The more the rows of a unit say, the fewer draws fit them. The estimates then carry the error of the draws, which the standard errors from (89) leave out, and
those standard errors themselves come out too small. Lowest coverage of the 95% intervals in 60 simulated Poisson data sets for each case:

| | $R = 500$ | 2,000 | 5,000 | Exact integration (section 3) |
| --- | --- | --- | --- | --- |
| 100 units of 5 to 15 rows | 72% | 80% | 88% | 90% |
| 12 units of 15 to 45 rows | 67% | 80% | 85% | 90% |
| 1,500 single rows | 80% | 87% | 87% | |

The app warns if any unit has $R_u < 15$ at the estimates. The limit was found by simulation and has no theory behind it. On other simulated panels, not used to find it, fits with draws were compared with exact integration of the same data. A fit counts as far off if an estimate moves by more than half a standard error, or
if a standard error is more than 15% too small:

| | Fits | Far off | Of those, warned | Close, but warned |
| --- | --- | --- | --- | --- |
| $R = 500$, all eleven models | 438 | 93 | 92 | 188 of 345 |
| $R = 2{,}000$, Poisson, negative binomial, Weibull and log-normal | 160 | 35 | 29 | 49 of 125 |

So the warning is cautious: it asks for a check, and does not say that the result is wrong. The mean of $1/R_u$ over the units did not separate the two kinds of fit any better. Of the fits far off with 500 draws, 38 were Poisson, 17 log-normal, 14 Weibull and 4 one of the binary or ordered models, which say least about each row.
`oas-study draws` repeats the second table.

### Starting values

The climb starts from the ordinary model with $\sigma_k = 0.1$ and $0.5$ divided by the root mean square of $z_k$ (durations: also divided by $p$), and from every model with one random coefficient fewer, which the tests need anyway. A lognormal coefficient starts at $m_k = \log\lvert b_k\rvert$
if the ordinary $b_k$ has the chosen sign, and otherwise from a small value. The sum (83) is not concave and can have several peaks, so the best result is kept. A model must fit at least as well as the simpler ones it contains; if not, it is reported as not converged.

### When a standard deviation is zero

At $\sigma_k = 0$ coefficient $k$ is the same for everyone. As a reduced model keeps the primes of the coefficients that stay, (83) with $\sigma_k = 0$ is then exactly its simulated likelihood. A model without any random coefficient is the ordinary one. For small $\sigma_k$, with $\pi_{ur}$ and
$S_{ur} = \sum_i\ell'_iz_{ik}$, $T_{ur} = \sum_i\ell''_iz_{ik}^2$ from the reduced model:

$$\log\tilde L(\sigma_k) - \log\tilde L(0) = \sigma_k\sum_u\bar a_u
+ \frac{\sigma_k^2}{2}\sum_u\left[\sum_r\pi_{ur}w_{urk}^2\left(S_{ur}^2 + T_{ur}\right) - \bar a_u^2\right] + O(\sigma_k^3), \qquad \bar a_u = \sum_r\pi_{ur}w_{urk}S_{ur} \tag{90}$$

With the true integral the first term is 0, because $w$ has mean 0 and is independent of the rest. With draws it is only close to 0. It can therefore put a false peak at a small $\sigma_k$, or hide a small true one. This is derived here, not taken from a paper. In practice:

- If the climb sends $\lambda_k$ towards $-\infty$, the app sets $\sigma_k$ to exactly 0 and compares, as in section 3. If nothing is lost, it says that this coefficient does not vary and names the simpler model.
- The reduced models of the tests start from the full one, so they do not pass through every simpler model. There the false slope in (90) can leave a peak at $\sigma_k > 0$ that lies below the fit with $\sigma_k = 0$. If the standard error of $\lambda_k$ is above 0.25, so that $\sigma_k$ is less than four standard errors from 0, the model without that random part is fitted too, and the better value is used.
- A random part below 0.01 on the scale of the index gives a warning with the same advice.

### Tests

$D = 2(\log\tilde L - \log\tilde L_0)$, where both models use the same rows, units and draws.

| Question | Compared with | Source |
| --- | --- | --- |
| Does coefficient $k$ vary? | Equal mixture of $\chi^2_0$ and $\chi^2_1$ | Stram & Lee (1994), Case 1, as in section 3 |
| Does a variable matter? Its mean and standard deviation are removed together | Equal mixture of $\chi^2_1$ and $\chi^2_2$ | As in section 3 |
| Two or more standard deviations are removed (a category variable, or all random coefficients) | (64), shown as "p at most" | Shapiro (1988) |
| Does a variable with a lognormal coefficient matter? | $D$ is shown without a p-value | See below |

A lognormal coefficient of zero needs $m_k \to -\infty$, where $\sigma_k$ has no meaning. None of the distributions above is known to hold there, so no p-value is given. The same applies to the test of the whole model if it contains such a coefficient. Whether a lognormal coefficient *varies* is the first
case, and can be tested.

### Limits of what the data can tell

**Without a panel variable, or if every unit has one row**, the random terms have to be told apart from the error of the row itself.

**Probit, ordered probit and log-normal durations** have a normal error. Normal coefficients only add to its variance, which for the probit models is

$$P(y_i = 1) = \Phi\!\left(\frac{x_i'b}{\sqrt{V_i}}\right), \qquad V_i = 1 + \sum_k\sigma_k^2 z_{ik}^2 \tag{91}$$

with $x_i$ taken to include every $z_k$. For log-normal durations the variance is $1/p^2 + \sum_k\sigma_k^2z_{ik}^2$. Multiplying $V_i$ by any $c^2$ and $b$ by $c$ changes nothing. If numbers $a_k$ exist with $\sum_k a_kz_{ik}^2 = 1$ in every row, then

$$c^2V_i = 1 + \sum_k\left[c^2\sigma_k^2 + (c^2 - 1)\,a_k\right]z_{ik}^2 \tag{92}$$

so many sets of parameters fit equally well. The app therefore **refuses** the model when the columns $1, z_1^2, \dots, z_K^2$ of the normal coefficients are linearly dependent. This covers a random constant ($z^2 = 1$), and also a variable coded −1 and 1. In a simulated likelihood the
error of the draws hides the problem: the fit seems to have a maximum. (91) and (92) are derived here.

**Logit and ordered logit with a random constant** are identified only by the small difference between a logistic and a normal curve. As $\sigma \to \infty$ with $b = \sigma c$,

$$\int F(x'b + \sigma v)\,\varphi(v)\,dv \to \Phi(x'c) \tag{93}$$

  so if a probit fits better, there is no finite estimate. In a simulated logit data set of 2,000 rows with a true $\sigma$ of 1, 500 draws gave 3.0 with a standard error of 9.5, and 1,000 draws gave 2,663, where the climb was stopped. With eight rows per unit both gave 0.94 with a standard error of 0.09. The app **warns** before the fit, and stops with
an explanation when a random part exceeds 100 on the scale of the index.

The other models:

- **Negative binomial, Poisson–Lindley, Weibull and log-logistic with a random constant**: the model already has a term for extra variation, and the constant adds another. The app warns.
- **A 0/1 variable** adds variance to one group of rows only. It can be estimated but weakly, so the app warns.
- **Poisson and exponential** have no spare variance term. A random constant there describes overdispersion and is well identified.

**With a panel variable** and units of several rows these problems are gone, because rows of a unit share the random terms. With normal coefficients this is the model of section 3 with independent effects, and only the way of computing the integral differs. Variables
that never vary within a unit still get the warnings above, as does a variable that varies in few units.

**Where the zero of a variable lies.** Coefficients are independent, so by (56) the fit changes when the zero of a variable with a random coefficient moves, or the reference of a category variable, whether or not the constant is random. The app explains this.

**Standard errors that cannot be trusted.** The information matrix, minus the Hessian, is first scaled to have ones on its diagonal. If its smallest eigenvalue is below $10^{-6}$, or negative, no standard errors are shown and the app says which coefficient is the likely cause. If a $\lambda_k$ has a standard error above 1, the 95% limits of
$\sigma_k$ differ by a factor of 50 or more, and the app warns that the data hardly determine it.

### What is reported

**Standard errors** come from the inverse of minus the Hessian (89), as for exact likelihoods (Train 2009, p. 255). They do not include the error of the draws; the stability check shows that.

**Each random coefficient**: mean, standard deviation, and the share of units with a coefficient above and below zero. For the first three distributions the mean is $b_k$, the standard deviation $\sigma_k$ with limits on $\lambda_k$, and

$$P(\beta_k > 0) = \Phi\!\left(\frac{b_k}{\sigma_k}\right) \text{ (normal)}, \qquad
\min\!\left(1, \max\!\left(0,\; \tfrac12 + \frac{b_k}{2\sqrt3\,\sigma_k}\right)\right) \text{ (uniform)} \tag{94}$$

$$\text{triangular, with } a = \frac{b_k}{\sqrt6\,\sigma_k}: \quad 1 - \tfrac12(1 - a)^2 \text{ if } 0 \le a \le 1, \quad \tfrac12(1 + a)^2 \text{ if } -1 \le a < 0 \tag{95}$$

and 0 or 1 beyond. For the lognormal, with $\mu$ the size of the mean and $\tau$ the standard deviation (Train 2009, p. 150, where $s$ is the variance $\sigma^2$):

$$\text{median} = e^{m}, \qquad \mu = e^{m + \sigma^2/2}, \qquad \tau = \mu\sqrt{e^{\sigma^2} - 1} \tag{96}$$

$$\frac{\partial\log\mu}{\partial m} = \frac{\partial\log\tau}{\partial m} = 1, \qquad \frac{\partial\log\mu}{\partial\lambda} = \sigma^2, \qquad
\frac{\partial\log\tau}{\partial\lambda} = \sigma^2 + \frac{\sigma^2e^{\sigma^2}}{e^{\sigma^2} - 1} \tag{97}$$

Limits are set on the logarithms, and the sign $q_k$ is put back afterwards. $m_k$ and $\sigma_k$ are shown as well.

**Ratios.** $e^{b_k}$ is the odds, count or time ratio of a unit with the average coefficient. It is not the average ratio. The app says so.

**Averages over the random coefficients.** With $F$ the probability, or the expected count, of a row:

$$M_i = \frac{1}{\lvert D\rvert}\sum_{w \in D}F\big(\eta_i(w)\big), \qquad
\frac{\partial M_i}{\partial\theta} = \frac{1}{\lvert D\rvert}\sum_{w \in D}F'\,\omega_i \tag{98}$$

For a row of the data $D$ holds the $R$ draws of its unit. For a prediction at chosen values it holds all $UR$ draws of the fit. Limits of predictions are set on the scale used in sections 1 to 3.

**Average marginal effects** are averages over the rows of $\partial M_i/\partial x_k$, or for a category of the difference in $M_i$. With $\beta_k(w) = b_k$ for a variable with an ordinary coefficient:

$$\frac{\partial M_i}{\partial x_k} = \frac{1}{\lvert D\rvert}\sum_{w \in D}F'\beta_k(w), \qquad
\frac{\partial}{\partial\theta}: \; \frac{1}{\lvert D\rvert}\sum_{w \in D}\left[F''\beta_k(w)\,\omega_i + F'\,\frac{\partial\beta_k(w)}{\partial\theta}\right] \tag{99}$$

Ordered categories use differences of (98) between neighbouring cut-points, as in (38).

**Expected counts with a lognormal coefficient do not exist** when $q_kz_k > 0$:

$$E\!\left[\exp\!\left(z\,e^{m + \sigma w}\right)\right] = \infty \quad \text{for } z > 0,\; \sigma > 0,\; w \sim N(0, 1) \tag{100}$$

because the double exponential grows faster than the normal density falls. An average over draws would give some number, which only grows with more draws. The likelihood itself is not affected. For count models with such a coefficient and any such row, the app leaves out
marginal effects, expected counts and predictions, and gives the reason. If $q_kz_k \le 0$ in every row they are finite and are shown.

**Median duration.** As in the other duration models the median is predicted. $\log m$ solves

$$\frac{1}{\lvert D\rvert}\sum_{w \in D}G(z_w) = \tfrac12, \qquad z_w = p\left(\log m - \eta(w)\right) \tag{101}$$

$$\frac{\partial\log m}{\partial\theta} = \frac{\sum_w g(z_w)\,\omega}{\sum_w g(z_w)}, \qquad \frac{\partial\log m}{\partial r} = -\frac{\sum_w g(z_w)\,z_w}{p\sum_w g(z_w)} \tag{102}$$

with $G$ and $g = -G'$ from section 2.

**Not reported.** An intraclass correlation, for the reasons of section 3, and coefficients of single units.

**Curves over all rows** (the fitted survival curve and the fitted shares of counts) average over the rows as well, so few draws per row are enough. They use the first $\min(R, \lceil 500{,}000/n\rceil)$ draws of each row.

### Not part of this section

Means or variances that depend on other variables. Correlated coefficients are in section 6. Linear regression is not covered either: its random coefficients without a panel variable only make the variance of the error depend on the variables, and with one it is the model of section 4.

### Differences from published descriptions and from other software

| Here | Elsewhere | Why |
| --- | --- | --- |
| $\sigma_k$ is the standard deviation for the uniform and triangular distributions too | Train and Sarrias estimate the half-width: $\sqrt3\sigma_k$ and $\sqrt6\sigma_k$ | One meaning for all; the fit is the same |
| $\lambda_k = \log\sigma_k$, so $\sigma_k > 0$ | Sarrias estimates $\sigma_k$, which can come out negative | Limits stay above 0. With draws, $\sigma$ and $-\sigma$ do not give exactly the same likelihood |
| $q_k = -1$ for a negative lognormal coefficient | Train and Sarrias enter the negative of the variable | The same model, without changing the data |
| 500 draws, the first 100 elements left out | `Rchoice` uses 40 draws unless told otherwise | See *How many draws* |
| Tests at $\sigma = 0$ use mixtures | Sarrias (p. 18) uses $\chi^2_3$ for three standard deviations | Variances cannot be negative. (64) gives the same number, as an upper bound |

Other programs use other draws, so their results will agree only as closely as the error of the draws allows.

### Checks

The scripts are in [Validation/maths](../Validation/maths).

| Script | What it checks |
| --- | --- |
| [random_parameters.py](../Validation/maths/random_parameters.py) | SymPy: the distributions, (85) against the numbers printed by Train (2009, pp. 222–224), and (87), (89), (90), (92), (94) to (97), (99) and (102) from their definitions; (91) in the derivative with respect to the mean; the growth of the integrand in (100) |
| [random_parameters.R](../Validation/maths/random_parameters.R) | numDeriv: the full gradient and Hessian (89) of all eleven models, with single rows and with a panel, and with all four distributions. Also (90), (98), (99) and (102), the simulated likelihood against an exact integral, and (91) to (96) and (100) by calculation |
| [random_parameters_draws.py](../Validation/maths/random_parameters_draws.py) | The table in *How many draws*, the logit with a random constant, and the example below |

**An example with published results.** Sarrias (2016, section 5.2) fits a Poisson model with three normal coefficients to 915 scientists. With single rows and normal coefficients one integral is left, so the exact answer is known:

| | Log-likelihood | Standard deviations: kid5, phd, ment |
| --- | --- | --- |
| Published, 40 draws | −1574.17 | 0.285, 0.165, 0.016 |
| (86), 40 draws | −1575.13 | 0.363, 0.137, 0.021 |
| (86), 500 draws | −1571.53 | 0.307, 0.157, 0.016 |
| (86), 1,000 draws | −1571.96 | 0.309, 0.154, 0.017 |
| (86), 2,000 draws | −1572.17 | 0.298, 0.156, 0.017 |
| Exact | −1572.48 | 0.289, 0.156, 0.016 |

The two rows with 40 draws differ because their draws differ. The error at the maximum is larger than in the table above, because the climb also fits the error of the draws. The app gives the rows with 500, 1,000 and 2,000 draws in every digit shown.

**The app.** It is checked by its unit tests and by `Validation/run.sh`, which compares 29 fits with separate programs in R and Python ([validate_random.R](../Validation/validate_random.R) and [validate_random.py](../Validation/validate_random.py)). All three use the same draws: R builds them from (85) and Python takes them from SciPy.
The 29 fits cover each of the eleven models with single rows and with a panel, and each distribution at least once. The simulation study is `oas-study parameters` in [oas-study](../Engine/Sources/oas-study/main.swift):
200 data sets with 500 draws for each of the eleven models in four situations. None of the 8,800 fits failed. With equal coefficients the test of $\sigma = 0$ rejected in 2.5% to 7.5% of the data sets at the 5% level. Apart from Poisson, the 95% intervals covered the truth in 90% to 99% of the data sets with single rows or 100 units,
and in 79% to 99.5% with 12 units, where $\sigma$ also comes out too small, as in sections 2 and 3. Poisson covered as little as 66%; *When few draws carry the likelihood* gives the reason.

### References

- Sarrias, M. (2016). Discrete choice models with random parameters in R: The Rchoice package. *Journal of Statistical Software*, 74(10), 1–31.
- Train, K. E. (2009). *Discrete choice methods with simulation* (2nd ed.). Cambridge University Press.
- Shapiro (1988) and Stram & Lee (1994) are listed in section 3.

## 6. Correlated random parameters

In section 5 the random coefficients of a unit are independent of each other. Here they can be correlated: drivers on whom rain has a strong effect may also be those on whom darkness has one. This is a choice next to the independent coefficients, which stay as they are. Everything in section 5 that is not
mentioned here applies unchanged: the eleven models, the panel variable, the draws, the effective number of draws and its warning, averages and predictions.

**Sources.** Train (2009, section 9.2.5, pp. 208–209) makes correlated normal terms from independent ones with a Cholesky factor. Sarrias (2016, eq. 3) gives the model for binary, ordered and Poisson outcomes, and an example with correlated coefficients (pp. 19–21), used under *Checks*. The logarithm on the diagonal is that of section 3.

### Model

$$a_u = m + \Gamma w_u, \qquad w_u \sim N(0, I), \qquad \beta_{uk} = a_{uk} \text{ (normal)} \quad\text{or}\quad q_k\,e^{a_{uk}} \text{ (lognormal)}, \qquad \Sigma = \Gamma\Gamma' \tag{104}$$

$$\Gamma = \begin{pmatrix} e^{\lambda_1} & & \\ \gamma_{21} & e^{\lambda_2} & \\ \gamma_{31} & \gamma_{32} & e^{\lambda_3} \end{pmatrix}, \qquad
\theta = (b,\; r,\; \lambda_1, \gamma_{21}, \lambda_2, \gamma_{31}, \gamma_{32}, \lambda_3, \dots) \tag{105}$$

- $m_k$ is the $b_k$ of a normal coefficient and the $m_k$ of a lognormal one, as in section 5. $\Sigma$ is the covariance matrix of $a_u$: of the coefficients themselves if they are normal, and of $\log\lvert\beta_k\rvert$ if they are lognormal.
- **Normal and lognormal coefficients are correlated, all of them with each other.** Uniform and triangular ones stay independent of everything, with $\gamma = 0$: a sum of uniform terms is not uniform.
- $K$ correlated coefficients have $K(K+1)/2$ parameters in $\Gamma$: 3, 6, 10 or 15 for $K$ = 2 to 5. All count in AIC and BIC.
- With every $\gamma = 0$ this is section 5, with the same draws. The independent model is therefore contained in this one exactly, and not only up to the error of the draws.

The likelihood is (83) with these coefficients and the draws (86).

### Gradient and Hessian

(88) and (89) hold with new derivatives of $\eta$. Let $A_k = \partial\beta_k/\partial a_k$, which is 1 for a normal coefficient and $\beta_k$ for a lognormal one, and let $\delta_s$ be the derivative of $a_k$ in a parameter $s$ of coefficient $k$:

$$\delta_{m_k} = 1, \qquad \delta_{\gamma_{kl}} = w_l \;(l < k), \qquad \delta_{\lambda_k} = e^{\lambda_k}w_k$$

$$\frac{\partial\eta}{\partial s} = z_kA_k\delta_s, \qquad
\frac{\partial^2\eta}{\partial s\,\partial t} = z_k\left(\beta_k\,\delta_s\delta_t\,[k \text{ lognormal}] + A_k\,\delta_{\lambda_k}\,[s = t = \lambda_k]\right) \tag{106}$$

where $[\cdot]$ is 1 if the condition holds and 0 if not. Second derivatives in parameters of two different coefficients are 0. Without the $\gamma$ this is (87).

### Standard deviations and correlations

$\sigma_k$ and $\rho_{kl}$ follow from $\Gamma$ by (52) and (53), with standard errors by the delta method and limits on $\log\sigma$ and $\mathrm{artanh}\,\rho$. With a lognormal coefficient $\rho$ is the correlation of the logarithms. The correlation $\kappa_{kl}$ of the coefficients themselves is, from the moments of
the normal distribution,

$$\kappa_{kl} = \frac{q_l\,\rho_{kl}\,\sigma_l}{\sqrt{e^{\sigma_l^2} - 1}} \;\text{ (only } l \text{ lognormal)}, \qquad
\kappa_{kl} = q_kq_l\frac{e^{\rho_{kl}\sigma_k\sigma_l} - 1}{\sqrt{(e^{\sigma_k^2} - 1)(e^{\sigma_l^2} - 1)}} \;\text{ (both)} \tag{107}$$

With $c(\sigma) = \sigma^2e^{\sigma^2}/(e^{\sigma^2} - 1)$ the derivatives for the delta method are

$$\text{one: } \frac{\partial\kappa}{\partial\rho} = \frac{q_l\,\sigma_l}{\sqrt{e^{\sigma_l^2} - 1}}, \quad \frac{\partial\kappa}{\partial\log\sigma_l} = \kappa\left(1 - c(\sigma_l)\right); \qquad
\text{both: } \frac{\partial\kappa}{\partial\rho} = E, \quad \frac{\partial\kappa}{\partial\log\sigma_k} = \rho E - \kappa\,c(\sigma_k) \tag{108}$$

with $E = q_kq_l\,\sigma_k\sigma_l\,e^{\rho\sigma_k\sigma_l}/\sqrt{(e^{\sigma_k^2} - 1)(e^{\sigma_l^2} - 1)}$. The app shows $\kappa$, with limits on $\mathrm{artanh}\,\kappa$, and also $\rho$ where the two differ. $\kappa$ cannot reach every value: for two lognormal coefficients of the same sign with $\sigma = 1$ it is at least −0.37.

### Limits of what the data can tell

**When a covariance has no effect.** With normal coefficients the rows of a unit depend on $\Sigma$ only through $Z_u\Sigma Z_u'$, where the rows of $Z_u$ are its $z_i$. For two rows $i$ and $j$ of the unit, or one row twice, the entry is

$$z_i'\Sigma z_j = \sum_k\Sigma_{kk}\,z_{ik}z_{jk} + \sum_{k<l}\Sigma_{kl}\left(z_{ik}z_{jl} + z_{il}z_{jk}\right) \tag{109}$$

Write the factors of the $\Sigma_{kl}$ as columns, with one line for every such pair of rows in every unit. If the columns are linearly dependent, different $\Sigma$ give exactly the same likelihood, for all eleven models, and the app **refuses** the model. For probit, ordered probit and log-normal durations the variance of
the row itself adds a column that is 1 where $i = j$ and 0 elsewhere, as in (92). What this means:

| Coefficients | Without a panel variable | With one |
| --- | --- | --- |
| Constant and a number | Possible; refused for the three models with a normal error | Possible |
| Constant and a 0/1 variable | Refused | Possible if the variable varies within some unit |
| Two categories of one variable | Refused: no row has both | Possible if some unit has both |

If a pair with a lognormal coefficient never has both $z$ different from 0 in the same unit, its covariance has no effect either, and the model is refused too. (109) and this rule are derived here. They find what can never be estimated; what is only hard to estimate shows in the standard errors.

**Without a panel variable** correlations rest only on how the spread of the outcome changes with the variables. The app warns.

**Where the zero of a variable lies.** With normal coefficients, all correlated, and a random constant, (56) applies: moving the zero of a variable changes the constant's standard deviation and correlations, but not the fit, apart from the error of the draws. This is a reason to prefer correlated coefficients when the constant is random.

**The order of the coefficients** decides which prime each one gets and which row of $\Gamma$. Without draws it would not matter. With draws it changes the result as another set of draws would, see the table below.

### Zero variance and correlations of ±1

As in section 3: if the climb sends a $\lambda_k$ towards $-\infty$, that entry is set to exactly 0, the signs of the entries below it are reversed and the climb repeated, and the results are compared. If nothing is lost, the estimate is on the boundary, there is no standard error for it, and the app names the simpler model: independent
coefficients if a correlation is ±1, one random coefficient fewer if $\sigma_k = 0$. A $\rho$ beyond ±0.95 gives a warning. A result may not fit worse than the independent model.

### Several peaks

When the data say little about a correlation, the exact likelihood is almost flat in it, and a finite number of draws adds small peaks of its own. A Poisson model with a random constant and one random coefficient, for 1,495 rows of 300 units in the test data, shows it:

| | Correlation | Standard error | Log-likelihood |
| --- | --- | --- | --- |
| 500 draws, highest peak | 0.60 | 0.31 | −2252.805 |
| 500 draws, other peaks | 0.20, 0.50, 0.92 | | −2252.873, −2252.880, −2253.230 |
| 5,000 draws | 0.49 | 0.30 | −2253.046 |
| Exact, by section 3 | 0.46 | 0.49 | −2253.084 |

The climb therefore starts from the independent model, from the ordinary model with standard deviations of 0.5 and 0.15, and then, from the best of these, with correlations of ±0.4, ±0.8 and ±0.95 (±0.6 for four or more coefficients) in every pattern of signs. For the reduced models of the tests, of which only the
value is needed, each $e^{\lambda_k}$ is also set to exactly 0, because a finite number of draws can place their highest point there. If a maximum within 1 of the highest log-likelihood has a correlation that differs by more than 0.1, the app gives the range and says not to rely on the value.

Another peak can lie just inside a perfect correlation, where none of these climbs comes past. So each $e^{\lambda_k}$ is set to 0 in the full model too, and if the likelihood has a maximum there, the climb starts again with 0.95 and 0.8 times the correlations found there.

The likelihood is the same for $e^{\lambda_k}$ and $-e^{\lambda_k}$, but with a finite number of draws only nearly so. All programs here keep to (105), where it is positive.

### Tests

| Question | Compared with | Source |
| --- | --- | --- |
| Are the coefficients correlated? All $\gamma$ are removed | $\chi^2$ with $K(K-1)/2$ degrees of freedom | The usual test: 0 lies inside the possible values of $\gamma$ |
| Does coefficient $k$ vary, correlated with $q$ others? | Equal mixture of $\chi^2_q$ and $\chi^2_{q+1}$ | Stram & Lee (1994), Case 3, as in section 3 |
| Does a variable with a normal coefficient matter? | Equal mixture of $\chi^2_{q+1}$ and $\chi^2_{q+2}$ | As in section 3 |
| Two or more standard deviations are removed | (64), shown as "p at most" | Shapiro (1988) |
| Does a variable with a lognormal coefficient matter? | $D$ is shown without a p-value | As in section 5 |

The first test uses the same draws in both models, one inside the other. For the others the smaller model keeps the primes of the coefficients that stay. It is then contained in the larger one exactly only if the coefficient that leaves is the last. Otherwise the later ones no longer share its draws, and $D$ also holds a little of the error of
the draws. If that makes $D$ negative it is shown as 0.

### How many draws, and how many coefficients

Largest error of $\log\tilde L$ at the true parameters, in six simulated logit data sets of 60 units with ten rows for each line, against 100,000 draws. "Reversed" is the largest change when the coefficients are put in the opposite order:

| $K$ | Correlation | $R = 200$ | 500 | 1,000 | 2,000 | 5,000 | Reversed, $R = 500$ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2 | 0 | 0.20 | 0.09 | 0.03 | 0.03 | 0.01 | 0.10 |
| | 0.5 | 0.18 | 0.07 | 0.02 | 0.01 | 0.00 | 0.11 |
| 3 | 0 | 0.48 | 0.23 | 0.10 | 0.03 | 0.01 | 0.33 |
| | 0.5 | 0.41 | 0.13 | 0.08 | 0.04 | 0.02 | 0.22 |
| 4 | 0 | 1.03 | 0.51 | 0.19 | 0.06 | 0.09 | 0.60 |
| | 0.5 | 0.54 | 0.34 | 0.15 | 0.15 | 0.07 | 0.33 |
| 5 | 0 | 1.18 | 0.41 | 0.14 | 0.09 | 0.09 | 0.59 |
| | 0.5 | 0.54 | 0.36 | 0.15 | 0.13 | 0.05 | 0.28 |

Correlation does not make more draws necessary. What it needs is data. A panel logit with ten rows for each unit, every true correlation 0.5, ten data sets for each line, 500 draws:

| $K$ | Correlations | Units | Mean estimate | Root mean square error | Data sets with a correlation beyond ±0.95 |
| --- | --- | --- | --- | --- | --- |
| 2 | 1 | 100 | 0.58 | 0.19 | 0 |
| | | 300 | 0.50 | 0.10 | 0 |
| 3 | 3 | 100 | 0.49 | 0.21 | 0 |
| | | 300 | 0.52 | 0.11 | 0 |
| 4 | 6 | 100 | 0.48 | 0.23 | 1 |
| | | 300 | 0.52 | 0.13 | 0 |
| 5 | 10 | 100 | 0.51 | 0.24 | 2 |
| | | 300 | 0.50 | 0.14 | 0 |

So the limit of **five random coefficients** of section 5 also holds here. A single correlation is uncertain by about 0.2 with 100 units, however many coefficients there are, and the limits shown say so.

**Simulation study.** Panels of 100 units with 5 to 15 rows, a random constant and one random coefficient, 500 draws, 200 data sets for each case (`oas-study correlated`). None of the 4,400 fits failed; in six ordered logit and probit data sets the estimate was a correlation of exactly ±1, which the app reports instead of
a result:

| Model | Mean estimate of 0.4 | Its 95% limits cover | Correlation found | Limits cover 0 | Found when there is none |
| --- | --- | --- | --- | --- | --- |
| Binary logit | 0.397 | 97.5% | 38.0% | 95.5% | 6.5% |
| Binary probit | 0.441 | 98.5% | 43.0% | 97.5% | 4.0% |
| Ordered logit | 0.400 | 98.5% | 27.0% | 98.5% | 6.5% |
| Ordered probit | 0.418 | 96.5% | 66.5% | 95.5% | 5.5% |
| Negative binomial | 0.404 | 96.0% | 68.5% | 95.0% | 5.5% |
| Poisson–Lindley | 0.426 | 94.0% | 70.5% | 90.0% | 8.5% |
| Exponential | 0.409 | 93.0% | 68.0% | 95.0% | 4.5% |
| Weibull | 0.409 | 89.0% | 88.5% | 95.0% | 4.5% |
| Log-normal | 0.402 | 93.0% | 90.0% | 90.0% | 7.5% |
| Log-logistic | 0.406 | 97.0% | 68.0% | 94.5% | 6.0% |
| **Poisson** | 0.399 | **70.0%** | 89.5% | **66.0%** | **15.0%** |

The estimates are right on average for every model. For Poisson the standard errors with 500 draws are much too small. With 2,000 draws the limits covered 0.4 in 70% of 40 data sets, with exact integration of the same 200 data sets as above in 96%. For Weibull exact integration gives 91.5%.

**The warning about few draws** ($R_u < 15$ or several peaks, section 5) was tried again with correlated coefficients: panels of 100 units with 5 to 15 rows and a true correlation of 0.4, each fitted with draws and with exact integration. "Far off" is defined as in section 5:

| | Fits | Far off | Of those, warned | Close, but warned |
| --- | --- | --- | --- | --- |
| $R = 500$, Poisson | 24 | 24 | 24 | 0 of 0 |
| $R = 500$, Weibull and log-normal | 40 | 15 | 15 | 25 of 25 |
| $R = 500$, the other eight models | 159 | 7 | 6 | 80 of 152 |
| $R = 2{,}000$, Poisson | 20 | 19 | 19 | 1 of 1 |
| $R = 2{,}000$, Weibull and log-normal | 40 | 4 | 4 | 19 of 36 |

**For Poisson, random intercept and slopes (section 3) are the better choice**: with normal coefficients it is the same model, integrated without draws. `oas-study correlated-draws` repeats this table.

### What is reported

In addition to section 5: every correlation with its standard error and limits, and the test of all correlations together. Section 5 says how means, standard deviations and shares above 0 are shown. Averages, marginal effects, predictions and median durations use (98) to (102) with the coefficients (104) and the derivatives (106).

### Not part of this section

Correlation for only some of the normal and lognormal coefficients, correlated uniform or triangular ones, and means or variances that depend on other variables.

### Checks

| Script | What it checks |
| --- | --- |
| [correlated_parameters.py](../Validation/maths/correlated_parameters.py) | SymPy, 22 checks: (106) with one normal and two lognormal coefficients; (107) and (108) from the moments of the normal distribution; (109), and the table of what can be estimated; which smaller models are contained exactly |
| [correlated_parameters.R](../Validation/maths/correlated_parameters.R) | numDeriv, 49 checks: the full gradient and Hessian of all eleven models, with single rows and with a panel, also next to an independent uniform coefficient; $\gamma = 0$ against the independent model; the simulated likelihood against an exact integral; (107) by integration |
| [correlated_parameters_draws.py](../Validation/maths/correlated_parameters_draws.py) | The two tables in *How many draws, and how many coefficients*, and the example below |

**An example with published results.** Sarrias (2016, pp. 19–21) gives the Poisson model of section 5 with three correlated coefficients as well. With normal coefficients and single rows the exact answer can again be calculated:

| | Log-likelihood | Standard deviations: kid5, phd, ment | Correlations: kid5–phd, kid5–ment, phd–ment |
| --- | --- | --- | --- |
| Published, 40 draws | −1571 | 0.280, 0.167, 0.028 | 0.51, −0.91, −0.39 |
| (86), 40 draws | −1568.20 | 0.519, 0.175, 0.026 | −0.36, −0.35, −0.43 |
| (86), 500 draws | −1569.10 | 0.338, 0.172, 0.022 | 0.24, −0.91, −0.36 |
| (86), 2,000 draws | −1569.85 | 0.343, 0.170, 0.024 | 0.23, −0.88, −0.36 |
| Exact | −1570.44 | 0.358, 0.172, 0.025 | 0.15, −0.80, −0.38 |

With 40 draws the correlations belong to the draws as much as to the data: two sets of draws give 0.51 and −0.36 for the same one. Against the independent model (exact −1572.48 in section 5) $D = 4.08$ with 3 degrees of freedom, $p = 0.25$, so these data do not show that the coefficients are correlated.

### References

- Pinheiro & Bates (1996), Shapiro (1988) and Stram & Lee (1994) are listed in section 3, Sarrias (2016) and Train (2009) in section 5.

## 7. Multinomial logit with random parameters

Sections 5 and 6 cover models with one index per row. The multinomial logit has one for each outcome category except the base, so a variable has several coefficients, and each of them can be random. This model is usually called the mixed logit. The panel variable, the distributions, the draws (85) and (86), the
effective number of draws (103) and the correlated coefficients of section 6 are used as they are. Only what is different is written here.

**Sources.** Train (2009): the probability is his eq. (6.1), a panel unit (6.2) and (6.3), and the simulated log-likelihood is on p. 144. Haan & Uhlendorff (2006, pp. 230–231) write the model for variables that describe the person and not the alternatives, as here, with random constants and a panel. What the data can tell is studied by
Walker, Ben-Akiva & Bolduc (2007) and Keane (1992).

### Model

The categories are $c = 0, \dots, C - 1$, and 0 is the base, chosen by the user. Random coefficient $k = 1, \dots, K$ belongs to a **pair**: a variable, whose value in row $i$ is $z_{ik}$, and a category $c_k \ge 1$. The user chooses the pairs.

$$\eta_{i0} = 0, \qquad \eta_{ic} = x_{ic}'b_c + \sum_{k:\,c_k = c} z_{ik}\,\beta_k(w_u), \quad c = 1, \dots, C - 1 \tag{110}$$

$$p_{ic} = \frac{e^{\eta_{ic}}}{\sum_{m=0}^{C-1}e^{\eta_{im}}}, \qquad \ell_i = \log p_{i,y_i} = \eta_{i,y_i} - \log\sum_{m=0}^{C-1}e^{\eta_{im}} \tag{111}$$

| Symbol | Meaning |
| --- | --- |
| $y_i$ | The category of row $i$ |
| $x_{ic}$, $b_c$ | The constant and variables whose coefficients for category $c$ are the same for everyone, and these coefficients |
| $z_{ik}$, $c_k$ | The variable of random coefficient $k$ (1 for a constant) and the category it belongs to |
| $\beta_k(w_u)$ | The coefficient of unit $u$: section 5 if independent, (104) if correlated |
| $p_{ic}$ | Probability of category $c$, for given $w_u$ |

**Parameters.** $\theta = (b, \lambda)$ or, if correlated, $(b, \lambda_1, \gamma_{21}, \lambda_2, \dots)$. $b$ holds all coefficients of category 1, then of category 2, and so on, with $b_k$ or $m_k$ in the place of a random one. There are no extra parameters $r$. All count in AIC and BIC. The random coefficients take the primes in the same
order. The largest $\eta_{im}$ is taken out before the exponentials in (111), so that they cannot overflow.

The likelihood is (83) with this $\ell_i$. With $C = 2$ the model is the binary logit of sections 5 and 6, with the same draws.

### Gradient and Hessian

With $d_{ic} = 1$ if $y_i = c$, otherwise 0, and $[\cdot]$ equal to 1 if the condition holds, otherwise 0:

$$\frac{\partial\ell_i}{\partial\eta_{ic}} = d_{ic} - p_{ic}, \qquad \frac{\partial^2\ell_i}{\partial\eta_{ic}\,\partial\eta_{im}} = -p_{ic}\left([c = m] - p_{im}\right) \tag{112}$$

Let $\omega_{ic}$ and $\Omega_{ic}$ be the first and second derivatives of $\eta_{ic}$ in $\theta$: $x_{ic}$ for $b_c$, (87) or (106) for the random coefficients of category $c$, and 0 in the places of every other category. With $\bar\omega_i = \sum_{c\ge1}p_{ic}\,\omega_{ic}$ a unit has for each draw

$$s_{ur} = \sum_{i \in S_u}\sum_{c\ge1}(d_{ic} - p_{ic})\,\omega_{ic}, \qquad
h_{ur} = \sum_{i \in S_u}\left[\sum_{c\ge1}\left((d_{ic} - p_{ic})\,\Omega_{ic} - p_{ic}\,\omega_{ic}\omega_{ic}'\right) + \bar\omega_i\bar\omega_i'\right] \tag{113}$$

and (89) gives the gradient and Hessian of $\log\tilde L_u$ from them. With correlated coefficients of two categories, $\gamma_{kl}$ belongs to category $c_k$, the one whose index it moves.

### Starting values

The climb starts from the ordinary multinomial logit, with the standard deviations of section 5, or with those and the correlations of section 6. A model must fit at least as well as the simpler ones it contains; if not, it is reported as not converged. When a $\lambda_k$ goes towards $-\infty$, (90) holds with
$S_{ur} = \sum_i(d_{i,c_k} - p_{i,c_k})z_{ik}$ and $T_{ur} = -\sum_ip_{i,c_k}(1 - p_{i,c_k})z_{ik}^2$, and the app acts as in sections 5 and 6.

### The base category

Taking the index of category $s$ away from all indices leaves every probability as it was. With $s$ as the base the coefficients of a unit are

$$\tilde\beta_c = \beta_c - \beta_s, \qquad \beta_0 = 0, \qquad \tilde\Sigma = D\Sigma D' \tag{114}$$

where $D$ is the matrix of these differences and $\Sigma$ holds the $C - 1$ coefficients of one variable. For $C = 3$ and category 2 as the new base,

$$D = \begin{pmatrix} 0 & -1 \\ 1 & -1 \end{pmatrix}, \qquad \tilde\Sigma_{11} = \Sigma_{22}, \quad \tilde\Sigma_{22} = \Sigma_{11} - 2\Sigma_{12} + \Sigma_{22}, \quad \tilde\Sigma_{12} = \Sigma_{22} - \Sigma_{12}$$

- **Correlated normal coefficients in all $C - 1$ categories**: another base gives the same model and the same fit, apart from the error of the draws. Standard deviations and correlations then describe other differences.
- **In every other case the choice of the base changes the model.** Independent coefficients for one base are correlated for another, because $\tilde\Sigma_{12} = \Sigma_{22}$ is not 0. The same holds if a variable is random for some categories only, or is not normal.

An ordinary multinomial logit does not depend on its base, so users will not expect this. The app says so next to the choices, and offers to make the chosen variables random in all categories, normal and correlated, if the limit of five allows it.

### Limits of what the data can tell

**When variances and covariances have no effect.** With normal coefficients a unit depends on $\Sigma$ only through the covariances of its indices. For rows $i$ and $j$ of the unit, or one row twice, and categories $c$ and $m$:

$$\mathrm{Cov}(\eta_{ic}, \eta_{jm}) = \sum_k\Sigma_{kk}\,z_{ik}z_{jk}\,[c_k = c = m]
+ \sum_{k<l}\Sigma_{kl}\left(z_{ik}z_{jl}\,[c_k = c,\, c_l = m] + z_{il}z_{jk}\,[c_l = c,\, c_k = m]\right) \tag{115}$$

This is (109) for several indices. The factors of the $\Sigma_{kl}$ that are estimated are written as columns, with one line for every pair of rows and categories. The app **refuses** the model if the columns are linearly dependent. A pair with a lognormal coefficient is treated as in section 6. This rule alone says, without a panel variable (random constants are refused there for another reason, below):

| Random and correlated | |
| --- | --- |
| Constant and a number, same category | Not ruled out |
| Constant and a 0/1 variable, same category | Refused |
| Constant of one category, 0/1 variable of another | Not ruled out |
| Two categories of one explanatory variable, for the same or for different outcome categories | Refused: no row has both |

With a panel variable the two refused cases are possible if the variable varies within some unit, or if some unit has both categories.

**More parameters than shares.** Without a panel variable, rows with the same values of all variables differ only in their outcome. If the data hold $G$ different combinations of values, all they can tell is $(C - 1)G$ shares. The app **refuses** a model with more parameters than that. This matters when every variable is a category.

**Random constants without a panel variable.** Let all coefficients be large, $b_c = s\,\tilde b_c$ and $\Sigma = s^2\tilde\Sigma$. As $s \to \infty$ the errors of the logit no longer count, and

$$P(y = c) \to P\left(\tilde\eta_c > \tilde\eta_m \text{ for all } m \ne c\right), \qquad \tilde\eta_0 = 0, \quad \tilde\eta_m \sim N(x'\tilde b_m, \tilde\Sigma) \tag{116}$$

This is a multinomial probit, and (93) is the case $C = 2$. If the probit fits better, there is no finite estimate. A probit can tell at most $C(C - 1)/2 - 1$ variances and covariances of constants, because one number sets the scale (Walker et al. 2007, section 4.1). Correlated random constants in all categories have $C(C - 1)/2$, one too
many. Even the number that is allowed says little in practice: Keane (1992, p. 193) finds identification of the multinomial probit "extremely tenuous" when no variable is left out of some category. Here none is, because every variable describes the row and not a category.

(115), the rule on shares and (116) are derived here.

With a panel all variances and covariances of the constants can be told, because rows of a unit share them while the errors of the logit differ from row to row (Walker et al. 2007, section 5.3).

Fits to simulated data with $C = 3$, 2,400 rows and one number as variable. Two coefficients are random, the constants or those of the variable, one for each category. Every true standard deviation is 1, and the true correlation 0.5 where there is one. 20 data sets for each line, 500 draws:

| Random | Rows per unit | Estimated standard deviations: middle half | Smallest and largest | Data sets with one outside 0.5 to 2 |
| --- | --- | --- | --- | --- |
| Constants, independent | 8 | 0.94 to 1.05 | 0.84, 1.18 | 0 |
| Constants, correlated | 8 | 0.91 to 1.04 | 0.80, 1.19 | 0 |
| Variable, independent | 8 | 0.92 to 1.08 | 0.75, 1.16 | 0 |
| Variable, correlated | 8 | 0.92 to 1.04 | 0.79, 1.13 | 0 |
| **Constants, independent** | 1 | **0.01 to 7.49** | 0.00, 67.8 | **19** |
| **Constants, correlated** | 1 | **1.46 to 25.1** | 0.00, 147 | **18** |
| Variable, independent | 1 | 0.67 to 1.22 | 0.00, 2.24 | 6 |
| Variable, correlated | 1 | 0.71 to 1.17 | 0.10, 1.97 | 4 |

The correlations had a root mean square error of 0.10 with eight rows per unit, and of 0.45 for the variable with one. More draws do not help: with 2,000 draws the independent constants were still outside 0.5 to 2 in 9 of 10 data sets. Only 5 of the 20 data sets with independent constants and 500 draws had a smallest eigenvalue below $10^{-6}$, so the check of
section 5 would let most of these results through. Therefore:

- **Without a panel variable the app refuses random constants**, and asks for one. A variable with a different value in every row is not accepted as a panel variable in any model. In section 5 it only warns for the binary and ordered logit; here the constants are more in number and the results worse.
- **Without a panel variable, a random coefficient of a variable is allowed with a warning** that the spread is uncertain and needs a large sample, and the app proposes the stability check with $2R$ draws.

**A category that never changes.** Suppose that a panel is used, the constant of category $c$ is random, and no unit has rows both in $c$ and in another category. Then the estimate of $\sigma$ grows without limit, as in section 1. The model splits into two parts,

$$P(y = m) = P(y = m \mid y \ne c)\,P(y \ne c) \;\; (m \ne c), \qquad \log\frac{P(y = c)}{P(y \ne c)} = \eta_c - \log\sum_{m \ne c}e^{\eta_m} \tag{117}$$

and the second is a binary logit with a random constant. The app checks this for every category with a random constant before the climb.

**Few rows in a category.** A random coefficient of category $c$ is learned mostly from the rows in $c$. The results show how many rows and how many units have each category.

The warnings of sections 5 and 6 on 0/1 variables without a panel, on variables that vary in few units, on where the zero of a variable lies, on standard errors, on correlations near ±1 and on several peaks apply here too.

### How many draws

Largest error of $\log\tilde L$ at the true parameters, in six simulated data sets of 600 rows for each line, normal independent coefficients, against 100,000 draws:

| | $C$ | $K$ | $R = 200$ | 500 | 1,000 | 2,000 | 5,000 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 600 units with one row | 3 | 2 | 0.18 | 0.07 | 0.03 | 0.01 | 0.01 |
| | 4 | 3 | 0.14 | 0.10 | 0.03 | 0.01 | 0.01 |
| | 3 | 4 | 0.30 | 0.17 | 0.08 | 0.04 | 0.01 |
| | 5 | 4 | 0.36 | 0.11 | 0.06 | 0.03 | 0.01 |
| | 6 | 5 | 0.26 | 0.16 | 0.07 | 0.04 | 0.03 |
| 60 units with ten rows | 3 | 2 | 0.18 | 0.07 | 0.11 | 0.06 | 0.02 |
| | 4 | 3 | 0.80 | 0.24 | 0.16 | 0.06 | 0.02 |
| | 3 | 4 | 1.12 | 0.47 | 0.11 | 0.09 | 0.04 |
| | 5 | 4 | 0.70 | 0.41 | 0.15 | 0.09 | 0.13 |
| | 6 | 5 | 0.44 | 0.42 | 0.17 | 0.12 | 0.06 |

The errors are about as large as in sections 5 and 6 for the same number of random coefficients, so the default of 500 draws, the range of 200 to 5,000, the limit of **five random coefficients** and the warnings about few draws stay. Five places are used up quickly here: one variable that is random in every category takes $C - 1$ of them,
so with more than six categories no variable can be random in all.

### Tests

$D$ is defined as in section 5, with the same rows, units and draws in both models. $q$ is the number of other random coefficients the tested one is correlated with, 0 if independent.

| Question | Compared with |
| --- | --- |
| Does one random coefficient vary? | Equal mixture of $\chi^2_q$ and $\chi^2_{q+1}$ |
| Are the coefficients correlated? | $\chi^2$ with one degree of freedom for each $\gamma$ removed |
| Does a variable matter? Its coefficients in all $C - 1$ categories are removed, $f$ of them, together with one $\sigma$ | Equal mixture of $\chi^2_{f+q}$ and $\chi^2_{f+q+1}$ |
| The same with two or more $\sigma$, or all random coefficients at once | (64), shown as "p at most" |
| A variable with a lognormal coefficient in some category | $D$ is shown without a p-value |

These are the tests of sections 5 and 6, with their sources. Only the count of ordinary coefficients is larger. For a number or a 0/1 variable $f = C - 1$.

### What is reported

**Each random coefficient**, named by variable and category: mean, standard deviation and share above zero, by (94) to (97). A coefficient above zero means that the variable makes $c$ more likely **compared with the base**. It does not mean that $c$ itself becomes more likely: that also depends on the other categories, see (119).

**Ratios.** $e^{b}$ is the relative risk ratio, the ratio by which $p_c/p_0$ changes, for a unit with the average coefficient. It is not the ratio of the averaged probabilities.

**Averaged probabilities**, with $D$ as in (98):

$$M_{ic} = \frac{1}{\lvert D\rvert}\sum_{w \in D}p_{ic}(w), \qquad \frac{\partial M_{ic}}{\partial\theta} = \frac{1}{\lvert D\rvert}\sum_{w \in D}p_{ic}\left(\omega_{ic} - \bar\omega_i\right), \qquad \omega_{i0} = 0 \tag{118}$$

In the ordinary multinomial logit $p_c/p_m$ does not depend on the other categories. The ratio $M_c/M_m$ does, because the sums in (111) do not cancel once they are averaged (Train 2009, section 6.4).

**Average marginal effects.** Let $\beta_{c}(w)$ be the coefficient of variable $j$ in category $c$, random or not, with $\beta_0 = 0$, and $\bar\beta = \sum_cp_c\beta_c$. For one row and one draw

$$\frac{\partial p_c}{\partial x_j} = p_c\left(\beta_c - \bar\beta\right) \tag{119}$$

$$\frac{\partial}{\partial\theta}\left[p_c(\beta_c - \bar\beta)\right] = \frac{\partial p_c}{\partial\theta}\left(\beta_c - \bar\beta\right)
+ p_c\left(\frac{\partial\beta_c}{\partial\theta} - \sum_m\left[p_m\frac{\partial\beta_m}{\partial\theta} + \beta_m\frac{\partial p_m}{\partial\theta}\right]\right) \tag{120}$$

with $\partial p_c/\partial\theta = p_c(\omega_c - \bar\omega)$. They are averaged over the draws and then over the rows. The effects on the $C$ categories add up to 0. For a category variable the effect is a difference of (118). Every average is finite, also with lognormal coefficients, because probabilities lie between 0 and 1.

**Predictions** are (118) at the chosen values, with limits on the scale of the probability, as in the ordinary multinomial logit. The share of correctly predicted categories uses the largest $M_{ic}$. An intraclass correlation and the coefficients of single units are not reported.

### Not part of this section

- **Variables that differ between the alternatives**, such as the cost or time of each travel mode. They need another layout of the data.
- **A random coefficient for the base category.** Its coefficients are 0. A random term of the base is a term shared by all other categories, which correlated coefficients include.
- **Random intercepts and slopes by group, integrated without draws**: section 11.

### Differences from published descriptions and from other software

| Here | Elsewhere | Why |
| --- | --- | --- |
| $\lambda_k = \log\sigma_k$ and $\gamma_{kl}$ are estimated | Haan & Uhlendorff estimate $\log\sigma$ and $\mathrm{artanh}\,\rho$ (Table 3, p. 242) | One form for any number of coefficients; the model is the same |
| Random constants without a panel variable are refused | Stata's `cmmixlogit` accepts them. In the example of its manual (example 4, one choice for each of 250 people) the default number of integration points did not converge, and the 95% limits of one standard deviation are 1.08 and 6.63. The manual of `Apollo` 0.2.4 (section 6.1.5) asks for special care and refers to Walker et al. | Those programs are mostly used with variables that differ between alternatives, which help to tell the constants apart. Here there are none |
| All variables describe the row | Train writes the model with variables of each alternative | The data have one row for each choice |

### Checks

| Script | What it checks |
| --- | --- |
| [multinomial_parameters.py](../Validation/maths/multinomial_parameters.py) | SymPy, 30 checks: (110) to (112); (89) with (113) for three categories, two rows and two draws, with a normal and a lognormal coefficient that are correlated; (114), (115) and (117) to (120), and the table of what can be told |
| [multinomial_parameters.R](../Validation/maths/multinomial_parameters.R) | numDeriv, 24 checks: the full gradient and Hessian for two, three and four categories, with single rows and with a panel, independent and correlated, with all four distributions; the smaller models it contains; the simulated likelihood against an exact integral; (114), (116) and (118) to (120) by calculation |
| [multinomial_parameters_draws.py](../Validation/maths/multinomial_parameters_draws.py) | The tables in *Limits of what the data can tell* and *How many draws* |

**The app.** It is checked by its unit tests and by `Validation/run.sh`, which compares nine fits with separate programs in R and Python ([validate_multinomial.R](../Validation/validate_multinomial.R) and [validate_multinomial.py](../Validation/validate_multinomial.py)) that use the same draws.
Six have a panel of 200 people with six trips each and three have single rows. They cover independent and correlated coefficients, random constants, a number and a 0/1 variable, and every distribution. The simulated data are in [commutes.csv](../Validation/data/commutes.csv).

**Simulation study.** Three categories, 500 draws, 200 data sets for each case (`oas-study multinomial`). The panels have 100 units with 5 to 15 rows; the single rows are 3,000. The averages are over the standard deviations of both categories:

| Case | True $\sigma$ | Mean estimates | 95% limits cover | Fitted |
| --- | --- | --- | --- | --- |
| Panel, random constants, independent | 1.0 | 0.996, 0.974 | 95.5%, 98.0% | 200 |
| Panel, random constants, correlated (0.5) | 1.0 | 0.977, 0.961 | 97.0%, 98.5% | 200 |
| Panel, a random variable | 0.6 | 0.572, 0.584 | 97.5%, 98.0% | 198 |
| Single rows, a random variable | 1.2 | 1.199, 1.204 | 98.0%, 98.5% | 199 |

With correlated constants the mean estimate of the correlation was 0.486 (true 0.5), its 95% limits covered the truth in 97.5% of the data sets, and the test of independence rejected in 68.0%. With uncorrelated constants the mean estimate was −0.027, the limits covered 0 in 95.0%, and the test rejected in 7.0%, where 5% is expected.
In about a quarter of the data sets with random constants the app warned that the draws may be too few or that there are several solutions.
The 95% limits of the ordinary coefficients covered the truth in 92% to 98.5% of the data sets in every case. In the three data sets that were not fitted, a standard deviation was estimated as 0, and the app names the simpler model instead. When the constant did not differ at all, it did so in 97 of 200 data sets, and the test found a difference in 2.0%.
With single rows the average is right but one data set says little: the estimates spread by 0.3 to 0.5 around a true 1.2.

### References

- Haan, P., & Uhlendorff, A. (2006). Estimation of multinomial logit models with unobserved heterogeneity using maximum simulated likelihood. *Stata Journal*, 6(2), 229–245.
- StataCorp. *Stata choice models reference manual*: cmmixlogit. https://www.stata.com/manuals/cmcmmixlogit.pdf
- Hess, S., & Palma, D. (2021). *Apollo* user manual, version 0.2.4. http://www.apollochoicemodelling.com
- Keane, M. P. (1992). A note on identification in the multinomial probit model. *Journal of Business & Economic Statistics*, 10(2), 193–200.
- Walker, J. L., Ben-Akiva, M., & Bolduc, D. (2007). Identification of parameters in normal error component logit-mixture (NECLM) models. *Journal of Applied Econometrics*, 22(6), 1095–1125.
- Train (2009) is listed in section 5, Shapiro (1988) and Stram & Lee (1994) in section 3.

## 8. Plots

The Visualize screen calculates these numbers itself:

| Plot | Method |
| --- | --- |
| Histogram | Bins of equal width. The suggested number follows Freedman & Diaconis (1981), or Sturges (1926) if the middle half of the values has no width. Whole numbers have their edges halfway between them, and every bin covers equally many: one each for up to 30 numbers, and otherwise as many as bring the bins closest to the suggested number without exceeding it |
| Density, violin | Gaussian kernel. The bandwidth is Silverman's rule (1986, eq. 3.31), $0.9 \min(s, \mathrm{IQR}/1.34)\, n^{-1/5}$ |
| Box plot | Quartiles as in R's type 7 (Hyndman & Fan, 1996). Whiskers reach the last value within 1.5 times the interquartile range (Tukey, 1977) |
| Means | Mean with 95% limits from the t distribution |
| Normal Q–Q | Values against normal quantiles of $(k - 0.5)/n$, with the line through the quartiles |
| Straight trend | Least squares, with 95% limits of the mean |
| Smooth trend | Lowess with three robust steps and a span of 2/3 (Cleveland, 1979) |
| Correlations | Pearson, or Spearman with average ranks for equal values |
| Cramér's V, Theil's U | As in section 9, for every pair of categorical variables |
| Over time | The number of rows, the sum or the mean in each hour, day, week, month, quarter or year. Weeks start on Monday. A period without rows counts as 0 for numbers of rows and sums, and is left out for means. A moving average is the mean of a point and the ones before it |

[validate_plots.R](../Validation/validate_plots.R) and [validate_plots.py](../Validation/validate_plots.py) compare them with R and Python. The unit tests compare the periods and the moving average with values from pandas.

## 9. Hypothesis tests

Every test and its options are described in the app's Help. This table gives the source of each formula and the choices where programs differ.

| Tests | Source and choices |
| --- | --- |
| z and t tests, paired t test, F test of two variances, chi-squared test of one variance | The standard formulas. Without equal variances, the degrees of freedom of Welch (1947) |
| Equivalence of means | Two one-sided t tests (Schuirmann, 1987), with 90% limits |
| One proportion | Score test with the limits of Wilson (1927); exact binomial test with those of Clopper & Pearson (1934). An exact two-sided p-value adds the chances of all results that are no more likely than the observed one |
| Two proportions | z test with a pooled standard error, without a continuity correction |
| Rates of counts | Exact Poisson test with the limits of Garwood (1936); two rates given their total (Przyborowski & Wilenski, 1940) |
| Wilcoxon signed-rank (1945), Mann–Whitney (1947) | Exact for small samples without equal values, otherwise normal with a continuity correction, as in R. Differences of 0 are left out |
| Brunner–Munzel (2000), Kolmogorov–Smirnov, Ansari–Bradley (1960), Mood's test of scale (1954) | Kolmogorov–Smirnov is exact for small samples. Equal values share the average score in the tests of scale |
| ANOVA, Welch's ANOVA (1951) | Comparisons of Tukey and Kramer, and of Games & Howell (1976) |
| Two-way ANOVA | Sums of squares of type II |
| Repeated-measures ANOVA | Corrected with the $\varepsilon$ of Greenhouse & Geisser (1959). Mauchly's test (1940) of sphericity |
| Kruskal–Wallis (1952), median test, Jonckheere–Terpstra (1952, 1954) | Corrected for equal values. Comparisons of Dunn (1964) with the adjustment of Holm (1979) |
| Friedman (1937), Quade (1979), Page (1963), Cochran's Q (1950) | Rows with a missing value are left out |
| Trend in proportions | Cochran (1954) and Armitage (1955) |
| Equal variances | Levene (1960) about the means, Brown & Forsythe (1974) about the medians, Bartlett (1937), Fligner & Killeen (1976) as advised by Conover, Johnson & Johnson (1981) |
| Pearson, partial, Spearman, Kendall | Limits with Fisher's transformation (1921). Kendall's $\tau_b$ (1945) |
| Independence of categories | Pearson's chi-squared (1900) and the likelihood ratio G, without a continuity correction; Fisher's exact test (1935). Odds ratios with the limits of Woolf (1955) |
| Cramér's V (1946) | $\sqrt{\chi^2 / (n \min(r - 1, c - 1))}$, also with the correction of Bergsma (2013) |
| Theil's U (1970) | $(H(X) + H(Y) - H(X, Y)) / H(X)$ with entropies $H$, in both directions, and $2(H(X) + H(Y) - H(X, Y)) / (H(X) + H(Y))$. Limits from its asymptotic variance (Goodman & Kruskal, 1972) |
| McNemar (1947) | With a continuity correction, and exact; Bowker (1948) for more than two categories |
| Cochran–Mantel–Haenszel | Mantel & Haenszel (1959), with the limits of Robins, Breslow & Greenland (1986) |
| Cohen's kappa (1960) | Standard errors of Fleiss, Cohen & Everitt (1969) |
| Normal distribution | Shapiro & Wilk (1965) with Royston (1995); Anderson & Darling (1954) with the p-values of D'Agostino & Stephens (1986); Lilliefors (1967) with Dallal & Wilkinson (1986), up to 0.1; D'Agostino & Pearson (1973); Jarque & Bera (1980) |
| Several outcomes | Hotelling's $T^2$ (1931); MANOVA with Wilks' lambda and the F of Rao (1951), and Pillai's trace (1955); Box's M (1949); Bartlett's sphericity (1951) |
| Log-rank | Mantel (1966) |

[validate_tests.R](../Validation/validate_tests.R) and [validate_tests.py](../Validation/validate_tests.py) compare the tests with R and Python on simulated data ([tests.csv](../Validation/data/tests.csv)). Where neither has a test, the script calculates it from the published formula.

### Time series

The rows are sorted by the time variable, or taken in the order of the file if there is none. Each time may occur once, and the steps are taken as equal, except in the slope of Sen, which uses the times themselves. $n$ is the number of rows. The user can set the number of lags; the table gives the usual one.

| Tests | Source and choices |
| --- | --- |
| Augmented Dickey–Fuller | Dickey & Fuller (1979), Said & Dickey (1984), about a level or a straight trend. Lags with the lowest AIC, compared over the same rows, up to $12 (n/100)^{1/4}$ rounded up. The approximate p-value of MacKinnon (1994) with his coefficients of 2010 |
| Phillips–Perron (1988) | The $Z(\tau)$ statistic, with the variance of Newey & West (1987) over $4 ((n-1)/100)^{1/4}$ lags rounded down, and the same p-value |
| KPSS | Kwiatkowski, Phillips, Schmidt & Shin (1992), with the variance of Newey & West over $4 (n/100)^{1/4}$ lags rounded down. The p-value comes from their table, so it is given only between 0.01 and 0.1 |
| Mann–Kendall | Mann (1945), Kendall (1975), corrected for equal values, with a continuity correction. The slope is that of Sen (1968). It assumes that the values do not depend on each other |
| Change point | Pettitt (1979), with his approximate p-value |
| Runs | Wald & Wolfowitz (1940) |
| Ljung–Box (1978) | 10 lags |
| Durbin–Watson (1950) | For the distances from the mean. The exact p-value for normal values, by the integral of Rice (1980) |
| ARCH effects | Engle (1982), 5 lags |
| Granger (1969) | F test in both directions, 2 lags |
| Cointegration | Engle & Granger (1987), with the lags chosen by AIC and MacKinnon's p-value for two series |

[validate_series.R](../Validation/validate_series.R) and [validate_series.py](../Validation/validate_series.py) compare these tests with R and Python on simulated data ([series.csv](../Validation/data/series.csv)), once with all rows and once with the first 40.

### Not included

Dunnett's comparisons with a control, the tests of Barnard and Boschloo, and calculations of power.

## 10. More random coefficients

Sections 5 to 7 stop at five random coefficients. This section studies what stands in the way of more, gives the method with which the app allows ten, and ends with the checks of that method. The models, the parameters, the tests and what is reported stay as they are; only the places of the draws change.

**Sources.** Bhat (2003) finds that plain Halton draws become worse beyond five dimensions, and scrambles them. Czajkowski & Budziński (2019) compare kinds of draws for mixed logit models and recommend scrambled Sobol draws. Owen (2017) gives the random digit permutations used here for Halton draws,
Joe & Kuo (2008) the direction numbers of the Sobol sequence, and Matoušek (1998) its scrambling. Pinheiro & Bates (1995) use importance sampling, among other approximations, for the random effects of each group. Hesterberg (1995) makes the original density a part of the mixture that is drawn from, which bounds the weights.

### The kind of draw is not the obstacle

Root mean square error of $\log\tilde L$ at the true parameters, simulated logit panels of 200 units with ten rows, independent normal coefficients, six data sets:

| $K$ | Halton, $R = 500$ | Scrambled Halton, 500 | Sobol, 512 | Pseudo-random, 512 |
| --- | --- | --- | --- | --- |
| 5 | 0.81 | 0.47 | 0.42 | 1.74 |
| 8 | 1.26 | 1.18 | 0.79 | 2.55 |
| 10 | 1.12 | 1.22 | 0.80 | 1.92 |
| 15 | 1.81 | 2.41 | 1.30 | 2.89 |

Sobol draws are the best of them, if $R$ is a power of two. But no kind helps when the rows of a unit say much about its coefficients. The integrand is then a narrow peak, and hardly any draw falls on it: the smallest number of effective draws (103) in Poisson panels is 1.0 with every kind, also with 8,192 draws.

### Draws around each unit

Write the random terms of a unit as $w_k = T_k(v_k)$ with $v \sim N(0, I)$: $T$ is the identity for normal and lognormal coefficients, and $T(v) = w(\Phi(v))$ with the table under (81) for uniform and triangular ones. Correlated coefficients have $w = v$ in (104). With $\varphi$ the density of $N(0, I)$ and any density $q_u > 0$,

$$L_u = \int e^{g_u(v)}\,\varphi(v)\,dv = \int e^{g_u(v)}\,\frac{\varphi(v)}{q_u(v)}\,q_u(v)\,dv, \qquad g_u(v) = \sum_{i \in S_u}\ell_i\big(T(v)\big) \tag{121}$$

so draws from $q_u$ give the same likelihood if each carries the weight $\varphi/q_u$. The density used here is a mixture of the ordinary one and a normal one around the unit's own values:

$$q_u(v) = \alpha\,\varphi(v) + (1 - \alpha)\,N(v;\, m_u, C_uC_u'), \qquad \alpha = \tfrac14 \tag{122}$$

From Sobol points $\upsilon_{ur}$ and $z_{ur} = \Phi^{-1}(\upsilon_{ur})$, the first $\alpha R$ draws of a unit stay, $v_{ur} = z_{ur}$, and the others are placed, $v_{ur} = m_u + C_uz_{ur}$. All have the weight of the whole mixture, and

$$\tilde L_u = \frac1R\sum_{r=1}^{R}\exp\Big(g_u(v_{ur}) + \log\frac{\varphi(v_{ur})}{q_u(v_{ur})}\Big), \qquad \frac{\varphi}{q_u} \le \frac1\alpha = 4 \tag{123}$$

- **The weights do not contain the parameters** once the places are chosen. (123) is (83) with a constant added to every $g_{ur}$, so the gradient and Hessian (88) and (89), the weights (84) and the effective draws (103) keep their form.
- **The bound matters.** Without the part that stays ($\alpha = 0$), a unit whose likelihood is flat in some direction gets a few draws with enormous weights. Uniform coefficients showed it: see the table below.

**Places.** First the peak of $g_u(v) - \tfrac12v'v$, by Newton's method with halved steps. With $J_i$ the derivatives of $\eta_i$ in $v$ and the second derivatives of $T$ left out, the curvature

$$H_u = I + \sum_{i \in S_u}(-\ell''_i)\,J_iJ_i' \tag{124}$$

is positive definite where every $\ell''_i \le 0$; a positive $\ell''_i$ counts as 0. The first places are the peak and $C_uC_u' = c^2H_u^{-1}$, $c = 1.2$: a little too wide is safe, too narrow is not. They are then renewed twice from 512 scrambled Halton draws of (122) with their weights $\pi_{ur}$, mean $\mu_u$, covariance $V_u$ and effective number $R_u$:

$$m_u \leftarrow \tau_u\mu_u + (1 - \tau_u)\,m_u, \qquad C_uC_u' \leftarrow \tau_uc^2V_u + (1 - \tau_u)\,C_uC_u', \qquad \tau_u = \frac{R_u}{R_u + 2K} \tag{125}$$

so that a unit with few effective draws moves little. The places need not be exact: they change the error of (123), not what it estimates.

The places must not come from the same draws as the likelihood. With 512 Sobol draws for both, every unit uses the same stretch of the sequence twice, all units err in the same direction, and the errors add up instead of cancelling: with 15 coefficients and 600 units the root mean square error was 7.3, and
0.5 with scrambled Halton draws for the places.

**Climb.** The places are found at the current parameters and held fixed for at most ten steps, then found again. A step that leaves some unit with $R_u < 0.2R$, and with less than half of what it had when the places were found, is only taken halfway, and new places are found there. Where the rows of one unit say a great deal about its coefficients, even tiny steps can be halved again and again. Once two such rounds differ by less than 2 in the log-likelihood, the climb goes on with new places for every step, as described below. Everything reported comes from (123) with the last places, held fixed.

**The end of the climb.** The estimates are the point $\hat\theta$ whose own places give a score of zero:

$$s\big(\hat\theta;\, q(\hat\theta)\big) = 0 \tag{126}$$

with $s$ the gradient of $\sum_u\log\tilde L_u$ in $\theta$ and $q(\theta)$ the places for $\theta$. This does not depend on the way there, so that other programs can find the same numbers. Climbing with fixed places, and renewing them, does not always get there: new places can push the estimates back and forth between two points without end,
which happened with a Poisson model with six correlated coefficients. Close to the top the app therefore takes the steps $H^{-1}s$ with one Hessian and new places for each, and combines the last few of them (Anderson, 1965), until a step is shorter than $10^{-9}$ standard errors. R and Python solve (126) with the method of Broyden (1965).
Averages over the population, such as marginal effects and predictions, use the Sobol draws $z_{ur}$ where they are.

### What it gains

Root mean square error of $\log\tilde L$ at the true parameters, panels of 200 units with ten rows, three data sets with two scramblings each. The last column has $\alpha = 0$ and no renewal (125):

| | $K$ | 2,048 ordinary draws | 512 draws by (122) | 512, all placed at the peak |
| --- | --- | --- | --- | --- |
| Logit, normal | 5 | 0.11 | 0.05 | 0.02 |
|  | 10 | 0.54 | 0.09 | 0.06 |
| Logit, lognormal | 5 | 0.04 | 0.04 | 0.21 |
|  | 10 | 0.05 | 0.07 | 0.06 |
| Logit, uniform | 5 | 0.04 | 0.11 | 0.55 |
|  | 10 | 0.41 | 0.13 | 0.34 |
| Logit, triangular | 5 | 0.12 | 0.07 | 0.09 |
|  | 10 | 0.56 | 0.09 | 0.08 |
| Logit, all four mixed | 5 | 0.10 | 0.07 | 0.19 |
|  | 10 | 0.24 | 0.15 | 0.10 |
| Poisson, normal | 5 | 11.43 | 0.04 | 0.02 |
|  | 10 | 55.96 | 0.19 | 0.06 |
| Poisson, lognormal | 5 | 0.27 | 0.04 | 0.38 |
|  | 10 | 0.48 | 0.09 | 0.05 |
| Poisson, uniform | 5 | 1.62 | 0.30 | 1.08 |
|  | 10 | 4.40 | 0.58 | 0.84 |
| Poisson, triangular | 5 | 6.86 | 0.20 | 0.32 |
|  | 10 | 8.34 | 0.23 | 0.17 |
| Poisson, all four mixed | 5 | 6.21 | 0.17 | 0.40 |
|  | 10 | 41.28 | 0.16 | 0.41 |

The gain is largest where ordinary draws fail. Where they already do well, as for some logit models with lognormal or uniform coefficients, 512 of the new draws are about as good as 2,048 ordinary ones or slightly worse. With two coefficients, where a fine grid gives the integral, (123) agrees with it for the logit and the
Poisson model and all four distributions: 8 of 8, within 0.001 with 32,768 draws.

**Estimates.** Panels with ten rows for each unit, normal coefficients. The change is the root mean square, over the parameters, of the distance from a fit with 4,096 draws by (122), in standard errors. One data set for each line, two for the Poisson lines with 10 independent and 5 correlated coefficients; two scramblings of the new draws. The last
column is the range of the standard errors, divided by those of the reference:

| Model | Random coefficients | Units | 2,048 ordinary draws | 512 by (122) | 1,024 by (122) | Standard errors, 1,024 |
| --- | --- | --- | --- | --- | --- | --- |
| Logit | 5 independent | 200 | 0.01 | 0.01 | 0.01 to 0.02 | 1.00 to 1.01 |
| Logit | 10 independent | 200 | 0.03 | 0.02 to 0.03 | 0.02 | 0.98 to 1.04 |
| Logit | 15 independent | 1,000 | 0.08 | 0.06 to 0.08 | 0.04 | 0.95 to 1.05 |
| Logit | 5 correlated | 300 | 0.02 | 0.01 to 0.03 | 0.01 | 0.99 to 1.02 |
| Logit | 8 correlated | 1,000 | 0.08 | 0.06 to 0.07 | 0.03 | 0.83 to 1.06 |
| Logit | 10 correlated | 1,500 | 0.10 | 0.06 to 0.34 | 0.05 to 0.06 | 0.96 to 1.13 |
| Poisson | 5 independent | 200 | 0.52 | 0.02 to 0.03 | 0.01 | 0.99 to 1.01 |
| Poisson | 10 independent | 200 | 0.70 to 0.74 | 0.05 to 0.06 | 0.03 to 0.05 | 0.92 to 1.24 |
| Poisson | 15 independent | 1,000 | 1.86 | 0.13 to 0.17 | 0.11 to 0.12 | 0.95 to 1.10 |
| Poisson | 5 correlated | 300 | 0.73 to 1.39 | 0.03 to 0.12 | 0.02 to 0.04 | 0.14 to 1.07 |
| Poisson | 8 correlated | 1,000 | 1.40 | 0.07 to 0.19 | 0.04 to 0.19 | 0.65 to 1.08 |
| Poisson | 10 correlated | 1,000 | 1.13 | 0.13 to 0.15 | 0.07 to 0.10 | not all found |

- With 1,024 draws no fit is off by more than 0.2 standard errors on this measure. With 2,048 ordinary draws the Poisson fits are off by 0.5 to 1.9.
- **Standard errors remain the weak point for Poisson with correlated coefficients.** In one fit they could not all be found, and in others single ones were far too small. This needs a check in the app, and a warning.
- These climbs start at the true values, and only the logit and the Poisson model were tried. The other models with one index have the same form (124). The multinomial logit needs a matrix in the place of $-\ell''_i$.

### Starting points with correlations

The search of section 6 tries every pattern of signs, $2^{K-1}$ of them: 16 for five coefficients and 512 for ten, for the full model and again for reduced ones. Climbs with 256 draws from no correlation and from six random patterns of ±0.6:

| Model | Draws by (122): the six ends, compared with the climb from no correlation | Ordinary draws |
| --- | --- | --- |
| Logit, 3, 5, 5 and 8 correlated | The same | The same, or 0.04 lower |
| Poisson, 3 correlated | The same | The same |
| Poisson, 5 correlated, first data set | 0.5 to 54 lower | 22 to 81 higher |
| Poisson, 5 correlated, second | Up to 0.05 higher | From 62 lower to 21 higher |
| Poisson, 8 correlated | 0.03 to 0.7 lower | 19 to 60 lower |

With the new draws the climb from no correlation ended at the best place or within 0.06 of it. The false peaks of ordinary draws are mostly gone.

### Limits of what the data can tell

Draws cannot replace data. $K$ correlated coefficients have $K(K+1)/2$ parameters of spread: 15 for five and 55 for ten.

- A logit with 15 independent coefficients and 300 units, and one with 8 correlated and 500 units, had a spread with a standard error in the hundreds or more, also with the most draws tried. With 1,000 units both could be estimated.
- A logit with 8 random coefficients and 3,000 single rows, without a panel, did not converge to a usable result in most fits of two data sets.

### What the app does

| | |
| --- | --- |
| Most random coefficients | **10**, independent or correlated. More than 5 only with a panel variable |
| Draws with more than 5 | By (122), Sobol, **1,024** unless changed; 512, 2,048 and 4,096 can be chosen |
| Draws with up to 5 | Halton, 500, as before, so that no earlier result changes. (122) can be chosen, and the app suggests it where it warns about few effective draws |
| Starting points with more than 5 correlated | No correlation, and $K$ patterns in which one coefficient has the opposite sign |
| Too few units | A warning with fewer than 25 units for each parameter of spread |
| Uncertain standard errors | A warning that names the coefficients whose standard error changes by more than a quarter with four times the draws, placed for the same estimates |

Why 10 and not 15: with 15 the errors are still acceptable, but it was tried with independent coefficients only, and 15 correlated ones would have 120 parameters of spread. The number 25 comes from the few cases above and has no theory behind it.

**Simpler models.** With up to five coefficients the search also fits the model without each random coefficient in turn, and again without each of the others, which is every combination: 1,024 for ten. With placed draws it only fits the simpler models that the climbs point to: without the spreads that went to zero or beyond all limits, and with one of those kept. The likelihood ratio test of each random coefficient still fits its own simpler model.

**Spreads of almost zero.** Values of (123) with different places differ a little by chance, so a tiny spread can move back and forth without end. In correlated models with placed draws, a spread left over by the other coefficients counts as zero below 0.02 on the scale of the index, and it stays zero unless moving it away raises the log-likelihood by more than 0.01.

### Validation

**Against R and Python.** Seven models with one index and one multinomial logit, with simulated data of 320 customers ([visits.csv](../Validation/data/visits.csv)) and, for the probit, [trips.csv](../Validation/data/trips.csv): logit with six and with ten random coefficients, Poisson with six correlated ones, negative binomial and ordered logit with six, Weibull with a
mix of all four distributions, probit with two and placed draws, and multinomial logit with six. R and Python build the same draws and places from (121) to (125) and solve (126) in their own way. All 1,359 quantities agree within $10^{-6}$ in all four configurations of the engine, and none of the 11,674 for the models with random effects, for up to
five random coefficients and for the ordinary models has changed.

**Simulation study** (`oas-study many`). Panels with ten rows for each unit, normal coefficients, a standard deviation of 0.8 for the logit and 0.4 for Poisson, correlations of ±0.4 where there are any, and 512 draws. The last three columns are how often the 95% limits contain the truth:

| Model | Units | Data sets | Fitted | Means | Standard deviations | Correlations |
| --- | --- | --- | --- | --- | --- | --- |
| Logit, 6 independent | 200 | 100 | 100 | 94.7% | 95.5% | |
| Poisson, 6 independent | 200 | 100 | 100 | 95.3% | 95.5% | |
| Logit, 10 independent | 300 | 50 | 50 | 94.9% | 97.8% | |
| Poisson, 10 independent | 300 | 50 | 49 | 97.0% | 94.1% | |
| Logit, 6 correlated | 550 | 40 | 40 | 96.4% | 95.0% | 96.3% |
| Poisson, 6 correlated | 550 | 40 | 40 | 93.2% | 96.2% | 95.5% |
| Logit, 6 correlated | 200 | 100 | 88 | 96.1% | 95.3% | 96.8% |
| Poisson, 6 correlated | 200 | 60 | 60 | 96.0% | 95.6% | 94.0% |

- In the logit with 200 units, 12 fits were refused because the random coefficients overlap: with 21 parameters of spread the rule above asks for 525 units. The app warned about too few units in all others, and in all Poisson fits with 200 units and correlations.
- The one Poisson model that was not fitted circled around its best place with 512 draws. With 1,024 the same data were fitted. The app now names the number of draws and advises more.
- **Standard errors for Poisson with correlated coefficients**, the weak point above, match the spread of the estimates: on average 0.034 against 0.033 for the standard deviations, and 0.112 against 0.115 for the correlations, with 200 units.
- **The warning about uncertain standard errors is cautious.** With 200 units and 512 draws it appeared in 40 of the 60 Poisson fits with correlations; with 1,024 draws for the same data, in 20. The 95% limits it warned about contained the truth in 93.0% and 95.5% of the cases, and the others in 95.9% and 95.7%.

### Checks

| Script | What it does |
| --- | --- |
| [many_draws.py](../Validation/maths/many_draws.py) | Builds the Halton, scrambled Halton and Sobol draws from whole numbers, checks them, and prints the first table |
| [adaptive_draws.py](../Validation/maths/adaptive_draws.py) | Draws placed at the peak only, and exact integrals for single rows |
| [adaptive_shapes.py](../Validation/maths/adaptive_shapes.py) | (121) to (125) for all four distributions, and the check against a fine grid |
| [adaptive_fits.py](../Validation/maths/adaptive_fits.py) | The fits, and the climbs from several starting points |

### References

- Anderson, D. G. (1965). Iterative procedures for nonlinear integral equations. *Journal of the ACM*, 12(4), 547–560.
- Broyden, C. G. (1965). A class of methods for solving nonlinear simultaneous equations. *Mathematics of Computation*, 19(92), 577–593.
- Bhat, C. R. (2003). Simulation estimation of mixed discrete choice models using randomized and scrambled Halton sequences. *Transportation Research Part B*, 37(9), 837–855.
- Czajkowski, M., & Budziński, W. (2019). Simulation error in maximum likelihood estimation of discrete choice models. *Journal of Choice Modelling*, 31, 73–85.
- Hesterberg, T. (1995). Weighted average importance sampling and defensive mixture distributions. *Technometrics*, 37(2), 185–194.
- Joe, S., & Kuo, F. Y. (2008). Constructing Sobol sequences with better two-dimensional projections. *SIAM Journal on Scientific Computing*, 30(5), 2635–2654.
- Matoušek, J. (1998). On the L2-discrepancy for anchored boxes. *Journal of Complexity*, 14(4), 527–556.
- Owen, A. B. (2017). A randomized Halton algorithm in R. arXiv:1706.02808.
- Pinheiro, J. C., & Bates, D. M. (1995). Approximations to the log-likelihood function in the nonlinear mixed-effects model. *Journal of Computational and Graphical Statistics*, 4(1), 12–35.

## 11. Multinomial logit with random intercepts and slopes

The model of section 7, with groups in place of units and the integral of section 3 in place of draws. Its random effects are normal, and there are at most three. The row probabilities (111), their derivatives (112), the parameters $\Gamma$ of (44) and the choice of pairs of a variable and a category are used as they are.
Only what is different is written here.

**Sources.** Hartzel, Agresti & Caffo (2001) write the model as their eq. (1), p. 83, and its likelihood as eq. (5), p. 86. They recommend a covariance matrix without restrictions (p. 83) and Gauss–Hermite points placed by the mode and curvature of each group (p. 86). Their example is reproduced under *Checks*.

### Model

The categories are $c = 0, \dots, C - 1$, with 0 the base. Random effect $k = 1, \dots, d$, with $d \le 3$, belongs to a pair: a variable with value $z_{ijk}$ in row $i$ of group $j$ (1 for an intercept) and a category $c_k \ge 1$. The user chooses the pairs.

$$\eta_{ij0} = 0, \qquad \eta_{ijc} = x_{ij}'b_c + a_{ijc}'v_j, \qquad a_{ijc} = \sum_{k:\,c_k = c}z_{ijk}\,\Gamma_{k\cdot}', \qquad v_j \sim N(0, I_d) \text{ independently}, \qquad \Sigma = \Gamma\Gamma' \tag{127}$$

$$\log L = \sum_{j=1}^{J}\log L_j, \qquad L_j = \int_{\mathbb{R}^d}\varphi_d(v)\prod_{i=1}^{n_j}p_{ij,y_{ij}}(v)\,dv \tag{128}$$

| Symbol | Meaning |
| --- | --- |
| $b_c$ | Coefficients of category $c$ against the base, in a group with average random effects. A variable with a random slope keeps its coefficient here |
| $\Gamma_{k\cdot}$ | Row $k$ of $\Gamma$ |
| $a_{ijc}$ | How strongly the index of category $c$ reacts to each of the $d$ standard normal terms; $a_{ij0} = 0$ |
| $(\Gamma v_j)_k$ | How far group $j$ is from the average intercept or slope of pair $k$ |

$\theta = (b, \lambda, \gamma)$ in the order of section 7. With $C = 2$ this is the binary logit of section 3. Three random effects are, for example:

| Categories | Possible choices |
| --- | --- |
| 3 | Both intercepts; both intercepts and one slope; the intercept and slope of one category |
| 4 | All three intercepts |
| 5 or more | The intercepts of up to three categories |

### Gradient and Hessian

With $\omega_{ijc}$ the derivatives of $\eta_{ijc}$ in $\theta$: $x$ in the places of $b_c$, and (46) in the places of the $\lambda$ and $\gamma$ of every pair with $c_k = c$. With $d_{ijc}$ as in (112), $\bar\omega_{ij} = \sum_{c \ge 1}p_{ijc}\,\omega_{ijc}$ and $s_\lambda$ as in (48), a group has for a given $v$

$$s = \sum_i\sum_{c \ge 1}(d_{ijc} - p_{ijc})\,\omega_{ijc}, \qquad
h = \sum_i\Big[\bar\omega_{ij}\bar\omega_{ij}' - \sum_{c \ge 1}p_{ijc}\,\omega_{ijc}\omega_{ijc}'\Big] + \mathrm{diag}(s_\lambda) \tag{129}$$

and (47) and (49) give the gradient and Hessian of $\log L_j$.

### Integration

$G(v) = \log\varphi_d(v) + \sum_i\log p_{ij,y_{ij}}(v)$. Minus its matrix of second derivatives is

$$N = I_d + \sum_i\Big[\sum_c p_{ijc}\,a_{ijc}a_{ijc}' - \bar a_{ij}\bar a_{ij}'\Big]
= I_d + \sum_i\sum_{c < m}p_{ijc}\,p_{ijm}\,(a_{ijc} - a_{ijm})(a_{ijc} - a_{ijm})', \qquad \bar a_{ij} = \sum_c p_{ijc}\,a_{ijc} \tag{130}$$

where the sums run over all categories, the base included. The second form shows that $G$ is strictly concave, so it has one peak, and that only differences between two categories count. The steps of section 3 are used with this $N$ and

$$h = 0.9\,\min\Big(1,\; 1/\max_{i,\,c < m}\lvert K'(a_{ijc} - a_{ijm})\rvert\Big) \tag{131}$$

in place of the step in (50). For $C = 2$ they are equal. The sum over the grid and the centers of its cells, the check to $10^{-8}$, the range of 30 and the limit of 500,000 points stay. One random effect keeps the rule of section 1, with the step $\min(w, 1/\max\lvert a_c - a_m\rvert)$. In 800 random groups its largest error was $3 \times 10^{-14}$.

**Why all pairs.** The error of the rule depends on how far the integrand can be continued into complex $v$ (section 1). It breaks down where $\sum_c e^{\eta_c} = 0$. If the imaginary parts of the indices are less than $\pi$ apart, all terms point into one half of the plane and their sum is not 0. So the largest difference between two
indices matters, not the largest index. The rule then does not depend on the base category either. This argument is made here, not taken from a paper.

It was tried on random groups of 1 to 200 rows with random intercepts and slopes of any correlation. The reference is a separate, finer grid that is moved sideways:

| Standard deviations | Categories and random effects | Groups | Largest error of $\log L_j$, first grid alone | Largest error, rule above | Points: middle, largest | Stopped at 500,000 points |
| --- | --- | --- | --- | --- | --- | --- |
| 0.02 to 2 | 3, two intercepts | 400 | $3 \times 10^{-6}$ | $1 \times 10^{-9}$ | 620; 3,300 | 0 |
| | 3, intercept and slope of one category | 400 | $5 \times 10^{-7}$ | $2 \times 10^{-11}$ | 630; 7,700 | 0 |
| | 4, three intercepts | 400 | $1 \times 10^{-6}$ | $1 \times 10^{-11}$ | 8,800; 160,000 | 0 |
| | 3, two intercepts and a slope | 400 | $1 \times 10^{-5}$ | $3 \times 10^{-11}$ | 8,900; 155,000 | 1 |
| 0.02 to 6 | 3, two intercepts | 300 | $5 \times 10^{-5}$ | $9 \times 10^{-11}$ | 650; 13,000 | 0 |
| | 3, intercept and slope of one category | 300 | $1 \times 10^{-5}$ | $2 \times 10^{-11}$ | 710; 26,000 | 0 |
| | 4, three intercepts | 300 | $3 \times 10^{-5}$ | $8 \times 10^{-10}$ | 12,600; 304,000 | 7 |
| | 3, two intercepts and a slope | 300 | $3 \times 10^{-5}$ | $1 \times 10^{-9}$ | 15,400; 305,000 | 19 |

The errors are for the groups that were not stopped.

### When a variance is zero or a correlation is ±1

(54) and (55) hold with these sums in place of $S_j$ and $H_j$:

$$S_{jk} = \sum_i(d_{ijc_k} - p_{ijc_k})\,z_{ijk}, \qquad H_{jkl} = -\sum_i p_{ijc_k}\left([c_k = c_l] - p_{ijc_l}\right)z_{ijk}z_{ijl} \tag{132}$$

In (55) only $k = l = d$ is needed. The app acts as in section 3: an estimate on the boundary is not shown, and the user is told which simpler model to fit. The starting values are those of section 3, from the ordinary multinomial logit and from every model with one random effect fewer; correlated effects also start from the independent ones.

A correlation close to 1 between the intercepts of two categories has a simple meaning: groups differ in how often they leave the base, but not in which of the two they choose.

### The base category

(114) holds. Correlated random effects of a variable in **all** $C - 1$ categories give the same model with any base (Hartzel et al. 2001, p. 83). In every other case the base is part of the model: independent intercepts for one base are correlated for another. The app says so next to the choices, and proposes correlated intercepts in all categories when there are three or
four. As there are no draws, the fit with another base is the same to the accuracy of the integral, not only approximately.

### Limits of what the data can tell

- **Every group has one row.** Refused, as in section 3.
- **Outcomes that never mix.** Join two categories if some group contains both. The categories then fall into one or more parts. If $A$ is a part without the base, the outcomes in it never share a group with those outside, and

$$\log\frac{P(y \in A)}{P(y \notin A)} = \log\sum_{c \in A}e^{\eta_c} - \log\sum_{c \notin A}e^{\eta_c} \tag{133}$$

  A random term shared by all indices of $A$ is added to these log odds and leaves the shares inside $A$ as they were. The estimate of its spread then grows without limit, as in section 1. The app **refuses** the model if every category of such a part has a random intercept and the part is a single category or the intercepts are correlated. (117) is the
  case of a single category. If the base itself never shares a group with another category, the others form such parts.
- **Covariances that have no effect.** The rule (115) is used with the rows of a group in place of those of a unit, and the model is refused if its columns are linearly dependent. This contains the rule of section 3 for a yes/no variable that does not vary within groups.
- **A slope without the random intercept of the same category**, a variable that varies within few groups, where the zero of a variable lies, a correlation beyond 0.95 and fewer than 20 groups: the warnings of section 3, for each category. The app shows how many rows and how many groups have each category.
- **Few groups.** Fits to simulated data with ten rows in each group, a number as variable, standard deviations of 1 (0.7 for the slope) and correlations of 0.4. 100 data sets for each line:

| Categories and random effects, correlated | Groups | On the boundary | 95% limits cover: coefficients | Standard deviations | Correlations | Mean estimate of the correlation |
| --- | --- | --- | --- | --- | --- | --- |
| 3, two intercepts | 10 | 44% | 94.2% | 99.1% | 100.0% | 0.42 |
|  | 20 | 15% | 91.2% | 98.2% | 98.8% | 0.37 |
|  | 50 | 1% | 96.7% | 97.0% | 97.0% | 0.40 |
|  | 100 | 0% | 96.2% | 97.5% | 94.0% | 0.39 |
| 3, two intercepts and a slope | 20 | 30% | 96.1% | 97.1% | 98.1% | 0.29 |
|  | 50 | 10% | 96.1% | 98.1% | 99.6% | 0.37 |
|  | 100 | 4% | 97.1% | 96.9% | 96.5% | 0.40 |
| 4, three intercepts | 20 | 24% | 96.1% | 98.7% | 100.0% | 0.28 |
|  | 50 | 4% | 93.8% | 97.9% | 98.6% | 0.39 |
|  | 100 | 1% | 93.4% | 95.3% | 97.3% | 0.40 |

  Coverage is for the data sets with an estimate. On the boundary means a standard deviation of 0, or a correlation or a combination of the effects that leaves no variance. With 20 groups or fewer this happens in 15% to 44% of the data sets, although the true correlation is only 0.4, so the warning below 20 groups is needed here too. Each fit had one starting point and
  Gauss–Hermite points, which left errors of up to 0.002 in $\log L$. The app uses the rule above; its own study is under *Checks*.

### More than three random effects

Two intercepts and two slopes for three categories are four random effects. In the same trial, with standard deviations of 0.02 to 2, a typical group then needed about 115,000 points instead of 8,900, and 8 of 20 groups needed more than 500,000. The limit of **three** of section 3 therefore stays.

The same model can be fitted with the random parameters of section 7: normal coefficients and the group as the panel variable. It allows up to ten random coefficients (section 10), and the likelihood is (128), computed from draws. The app points to it when more than three are chosen.

### Tests

$D = 2(\log L - \log L_0)$, where both models use the same groups. $q$ is the number of other random effects that the tested one is correlated with, 0 if independent.

| Question | Compared with |
| --- | --- |
| Does this intercept or slope differ between groups? | Equal mixture of $\chi^2_q$ and $\chi^2_{q+1}$ |
| Do the groups differ at all, with two or three random effects | (64), shown as "p at most" |
| Are the random effects correlated? | $\chi^2$ with one degree of freedom for each $\gamma$ removed |
| Does a variable matter? Its $f$ coefficients in all categories are removed, together with one random slope | Equal mixture of $\chi^2_{f+q}$ and $\chi^2_{f+q+1}$ |
| The same, together with two or three random slopes | (64), shown as "p at most" |

These are the tests of sections 3 and 7, with their sources.

### What is reported

**Each random effect**, named by variable and category: its standard deviation and, if correlated, the correlations, with the limits of (52) and (53). For a slope also the average and the share of groups in which it is above zero, $\Phi(b_k/\sigma_k)$. Above zero means that the variable makes $c$ more likely **compared with the base**, as in section 7. Group effects are $E_j[\Gamma v]$.

**Relative risk ratios** $e^{b}$ hold for one group with the average coefficient, not for the averaged probabilities.

**Averages over groups.** For a row from a group not yet seen

$$M_c = \int_{\mathbb{R}^d}p_c(v)\,\varphi_d(v)\,dv \tag{134}$$

These are probabilities, marginal effects and predictions, and (118), (119) and (120) give their derivatives, with this integral in place of the average over the draws. For a slope, $\beta_c(v) = b_c + (\Gamma v)_k$. Unlike in section 3 one integral is not enough, because the $C - 1$ indices move separately. The grid is that of (131) with $K = I$ and mode 0, so that it only depends on the row. It starts at
twice the step, which is halved until all probabilities agree to $10^{-8}$, with points up to $\lvert v\rvert^2 = 50$. In trials with standard deviations of 0.5 to 3 the largest error was $3 \times 10^{-9}$, with about 400 to 4,000 points for two random effects and 4,000 to 120,000 for three. Rows with the same values are computed once.

**Intraclass correlation.** For a category with a random intercept and no random slope, comparing it with the base,

$$\rho_c = \frac{\sigma_c^2}{\sigma_c^2 + \pi^2/3} \tag{135}$$

This is (16): $p_c/(p_0 + p_c)$ is a binary logit with index $\eta_c$, and the difference of two extreme value errors is logistic. It depends on the base. It is not shown for a category with a random slope.

### Not part of this section

- **One random effect shared by all categories**, $a_{ijc}$ equal for every $c \ge 1$. It is the correlated model with correlations of 1 and equal variances.
- Variables that differ between the alternatives, as in section 7.

### Differences from published descriptions and from other software

| Here | Elsewhere | Why |
| --- | --- | --- |
| Grid with cell centers, refined until it settles | Hartzel et al. use Gauss–Hermite points, 50 for their example, and report that 10 were nearly enough (p. 96) | Its error is checked in every group |
| Correlated random effects by default | Stata's `gsem` too (Example 41g); an older program, MIXNO, had them independent or perfectly correlated (Hartzel et al., p. 84) | The model does not depend on the base |
| A model on the boundary is not shown | Other programs show it | Its standard errors have no meaning |

### Checks

| Script | What it checks |
| --- | --- |
| [multinomial_effects.py](../Validation/maths/multinomial_effects.py) | 20 checks. SymPy: (127); (129) with (49) for three categories, three correlated random effects, two rows and two points; (130) for four categories; (132), (133), (135). By numbers: the argument for (131). The example below, in the form of Hartzel et al. |
| [multinomial_effects.R](../Validation/maths/multinomial_effects.R) | 39 checks, most with numDeriv: gradient and Hessian for seven models with one to three random effects and three or four categories; (130); (131) against a fixed grid; the smaller models it contains; (132); (114) with this likelihood; (134) and (118) to (120); (133); and the example below, in the form of (127) |
| [multinomial_effects_grid.py](../Validation/maths/multinomial_effects_grid.py) | The table under *Integration*, and four random effects |
| [multinomial_effects_fits.py](../Validation/maths/multinomial_effects_fits.py) | The table under *Limits of what the data can tell* |

**Against R and Python.** Seven models, five of them with [commutes.csv](../Validation/data/commutes.csv), 1,200 simulated trips, and two with [clinics.csv](../Validation/data/clinics.csv), 703 simulated patients in 70 clinics: one intercept; two intercepts, correlated and independent; two slopes; an intercept and the effect of a yes/no variable; three correlated intercepts with four categories; and two intercepts with a slope. The
scripts [validate_multinomial_groups.R](../Validation/validate_multinomial_groups.R) and [validate_multinomial_groups.py](../Validation/validate_multinomial_groups.py) are written separately and integrate in their own way. All 1,138 quantities agree within $10^{-6}$ in all four configurations of the engine. The slope of a number needs a fine integral: with 30 Gauss–Hermite points in each direction in place of 110, the Python log-likelihood was off by $2 \times 10^{-6}$ and some coefficients, limits and p-values by more than the tolerance.

With the first file, three correlated random effects have no estimate, because the highest point has a combination of effects without variance. The app says so. The second file was made for this reason.

**Simulation study** (`oas-study groups`). Three categories, a number that varies within groups and a yes/no variable that does not, 8 to 24 rows in each group, standard deviations of 0.8 and correlations of 0.4. The last three columns are how often the 95% limits contain the truth, for the parameter where it is lowest and highest:

| Random effects | Groups | Data sets | Fitted | Coefficients | Standard deviations | Correlations |
| --- | --- | --- | --- | --- | --- | --- |
| Two intercepts, correlated | 50 | 200 | 200 | 93.5% to 96.0% | 96.5% to 98.5% | 98.5% |
| The same, 15 to 45 rows in each group | 12 | 200 | 168 | 89.9% to 97.6% | 98.2% to 98.8% | 99.4% |
| Two intercepts, independent | 50 | 200 | 200 | 92.0% to 96.5% | 97.5% | |
| Intercept and slope of one category | 50 | 200 | 199 | 92.0% to 95.5% | 97.5% | 97.5% |
| Two intercepts and a slope, independent | 50 | 100 | 100 | 92.0% to 96.0% | 97.0% to 99.0% | |

The fits that are missing ended on the boundary, and the app said which. With 12 groups the standard deviations are estimated 0.08 to 0.11 too low on average. When the groups do not differ, the test of one random intercept rejects in 5.0% of 200 data sets, as it should.

**A published table.** Hartzel et al. (2001, Table 1, p. 96) print the ratings of 93 movies by four critics as pro, mixed or con. Their model (24) has random intercepts by movie and separate effects of each critic, which is (127) with "mixed" as the base. Table 2 (p. 97) prints the results for correlated and for independent intercepts. The equations above give

- all 12 coefficients and all 12 standard errors, to the three decimals printed;
- both standard deviations of the independent model, 1.24 and 1.27. For the correlated one they are 1.417 and 1.453 with a correlation of −0.396, and 1.41, 1.45 and −0.39 in print;
- **not** the statistic $G^2$: it is 70.2 and 71.9 here, and 72.0 and 72.7 in print. The two scripts compute it in different ways and agree on both log-likelihoods, −355.15897 and −356.01226. The same calculation gives the printed $G^2$ of their model (22) with correlated, with shared and without random effects: 80.6, 90.8 and 118.9. The reason for the difference is not known.

### References

- Hartzel, J., Agresti, A., & Caffo, B. (2001). Multinomial logit random effects models. *Statistical Modelling*, 1(2), 81–102.
- StataCorp. *Stata structural equation modeling reference manual*: Example 41g, two-level multinomial logistic regression. https://www.stata.com/manuals/semexample41g.pdf
- Louis (1982) is listed in section 1, Shapiro (1988) and Stram & Lee (1994) in section 3, Walker et al. (2007) in section 7.

## 12. Multinomial probit

The outcome is one of $C$ categories without an order, as in sections 7 and 11, but the errors are normal. The section covers the ordinary model, the model with random parameters and the model with random intercepts and slopes by group. Only the probability of a row is new. Everything around it is used as it is.

**Sources.** Train (2009, chapter 5): the probabilities are his eq. (5.1) to (5.4), and what can be identified is on pp. 100–103. The model with independent errors and one integral in place of $C - 1$ is in the Stata reference manual, `mprobit`, *Methods and formulas*, which uses a result of Dunnett (1989).

### Model

Each category has a utility, and the category with the largest one is observed:

$$U_{ic} = \eta_{ic} + e_{ic}, \qquad \eta_{i0} = 0, \qquad e_{ic} \sim N\left(0, \tfrac12\right) \text{ independently}, \qquad y_i = \arg\max_c U_{ic} \tag{136}$$

The index $\eta_{ic}$ is $x_i'b_c$ in the ordinary model, (110) with random parameters and (127) with groups. The difference of two errors has variance 1, so for $C = 2$ this is the binary probit. Its coefficients are $\sqrt2$ times smaller than with errors of variance 1.

Given the error of the observed category $y$, the others are independent. With $e_y = t/\sqrt2$ and $a_m = \sqrt2(\eta_y - \eta_m)$,

$$P(y) = \int_{-\infty}^{\infty}\varphi(t)\prod_{m \ne y}\Phi(t + a_m)\,dt \tag{137}$$

for any number of categories. $\log P$ is concave in the indices, because the integrand is log-concave in $t$ and all indices together and integrating over $t$ keeps this (Prékopa's theorem). So the ordinary model has one peak, and so has the integrand of each group in section 11.

### Computing the probability

$$P(y) \approx \frac{h}{\sqrt{2\pi}}\sum_q\exp\Big(-\tfrac12t_q^2 + \sum_{m \ne y}\log\Phi(t_q + a_m)\Big), \qquad t_q = \hat t + qh, \qquad h = \pi\sqrt{\frac{2}{C\,E}}, \quad E = 25 \tag{138}$$

$\hat t$ is the peak of the integrand, found by Newton steps, and the points reach 8.5 to each side of it. The largest term is taken out before the exponentials, so that nearly impossible outcomes do not become 0.

**Why this step.** The integrand has no poles. Moved to $t + iv$ it grows at most about like $e^{Cv^2/2}$: one factor $e^{v^2/2}$ from $\varphi$ and one from each $\Phi$. Moving the sum by $v = 2\pi/(hC)$ gives an error of about $e^{-2\pi^2/(h^2C)} = e^{-E}$, relative to $P$. This argument is made here and is not a proof, so it was tried on 36 sets of indices
with 3, 5 and 8 categories and $\log P$ down to −242, against 30-digit arithmetic:

| $E$ | Largest error of $\log P$ | Most points |
| --- | --- | --- |
| 20 | $3 \times 10^{-9}$ | 51 |
| **25** | $2 \times 10^{-11}$ | 57 |
| 30 | $9 \times 10^{-14}$ | 61 |

$\Phi$ and $\varphi/\Phi$ are computed for eight points at once. The Mills ratio $\Phi(-x)/\varphi(x)$ times $1 + x$ is a smooth function of $(x - 5)/(x + 5)$ for all $x \ge 0$ (Shepherd & Laframboise 1981). A polynomial of degree 23 was fitted to it for this app in 40-digit arithmetic. Compared with 40-digit values, the
largest relative error is $6 \times 10^{-14}$ for $\Phi$, reached far in the tail, and $4 \times 10^{-15}$ for the ratio.

There are no random draws in it. Stata's `mprobit` uses 15 Gauss–Laguerre points by default, so small differences from it are expected.

### Gradient and Hessian

With $E_t[\cdot]$ the average over (137), as in (8), $z_m = t + a_m$, $r_m = \varphi(z_m)/\Phi(z_m)$ and $m, k \ne y$:

$$\frac{\partial\log P}{\partial a_m} = E_t[r_m], \qquad
\frac{\partial^2\log P}{\partial a_m\,\partial a_k} = \mathrm{Cov}_t(r_m, r_k) - [m = k]\,E_t[r_m(z_m + r_m)], \qquad
\frac{\partial a_m}{\partial\eta_c} = \sqrt2\left([c = y] - [c = m]\right) \tag{139}$$

Let $g_{ic}$ and $H_{icm}$ be the derivatives of $\log P(y_i)$ in the indices that follow. With $\omega_{ic}$ and $\Omega_{ic}$ the derivatives of the indices in $\theta$, as in (113) and (129), a row has

$$s_i = \sum_{c \ge 1}g_{ic}\,\omega_{ic}, \qquad h_i = \sum_{c \ge 1}g_{ic}\,\Omega_{ic} + \sum_{c \ge 1}\sum_{m \ge 1}H_{icm}\,\omega_{ic}\,\omega_{im}' \tag{140}$$

in place of the terms of (113) and (129). For the logit the two agree. The gradient and Hessian of the whole likelihood then follow from (89) with draws, and from (47) and (49) with groups.

### Why the errors are independent

In general the errors may have any covariance matrix. Only differences count, and

$$P\left(\eta, S\right) = P\left(k\eta, k^2S\right) \quad\text{for every } k > 0 \tag{141}$$

where $S$ is the covariance matrix of the $C - 1$ differences with the base. One variance therefore has to be fixed, and $C(C - 1)/2 - 1$ numbers are left (Train 2009, pp. 101–102), 2 for three categories. The probability then has $C - 1$ dimensions and is usually simulated, with $S = LL'$ and uniform draws $u$, by the GHK simulator (Train 2009, section 5.6.3). For the base category and $C = 3$:

$$P(0) = E_u\left[\Phi(q_1)\,\Phi(q_2)\right], \qquad q_1 = \frac{-\eta_1}{L_{11}}, \quad q_2 = \frac{-\eta_2 - L_{21}\,\Phi^{-1}\!\left(u\,\Phi(q_1)\right)}{L_{22}} \tag{142}$$

**The app does not estimate $S$.** Every variable here describes the row and none describes a category, such as the price of each option. In that case the data say very little about $S$: Keane (1992, p. 193) finds identification "extremely tenuous" when no variable is left out of some category. Fits to simulated data with three categories, one number as
variable and independent errors, so that the true standard deviation of the second difference is 1 and the true correlation 0.5. 40 data sets for each line, probabilities by numerical integration, three starting points:

| Rows | Standard deviation of the second difference: middle half | Smallest and largest | Correlation: middle half | Middle half of the second slope, divided by the one with independent errors | Outside 0.5 to 2, or a correlation beyond 0.95 |
| --- | --- | --- | --- | --- | --- |
| 1,000 | 0.27 to 3.13 | 0.01, 113 | 0.42 to 0.76 | 0.08 to 4.93 | 28 of 40 |
| 5,000 | 0.52 to 1.88 | 0.02, 25.7 | 0.43 to 0.59 | 0.48 to 2.24 | 18 of 40 |

The coefficients move with $S$, because their scale depends on it. $S$ belongs together with variables that differ between the alternatives, which are not in the app yet. (142) is written down here for that step.

**What this means for the user.** With independent errors the probabilities of the multinomial probit are usually close to those of the multinomial logit. Like the logit, the ordinary model says nothing about which categories are closer substitutes. Random coefficients change this: the covariance of two utilities in a unit or group is then

$$\mathrm{Cov}(U_{ic}, U_{i'm}) = \mathrm{Cov}(\eta_{ic}, \eta_{i'm}) + \tfrac12[i = i'][c = m]$$

with the first term from (115).

### Random parameters

Sections 5, 6, 7 and 10 hold with (137) and (140) in place of (111) and (113): the distributions, the draws, placed draws, up to ten random coefficients, the starting values and the tests. In (124) the matrix $-H_{icm}$ of (139) takes the place of $-\ell''$. It is never negative, because $\log P$ is concave.

- **Random constants without a panel variable are refused**, as in section 7. Here the reason is exact: normal random constants of the same row only change $S$, which is the case above.
- **Without a panel variable, a random coefficient of a variable is allowed with the warning** of section 7.
- (114) holds, because all $C$ errors have the same variance. The rules on shares and on (115), and all warnings of section 7, stay.

### Random intercepts and slopes by group

Section 11 holds with (137) and (140): up to three normal random effects, (130) with

$$N = I_d - \sum_i\sum_{c,m}H_{icm}\,a_{ijc}\,a_{ijm}'$$

the step (131), the sum over a grid and the centers of its cells, the check to $10^{-8}$ in every group, the boundary, and the tests. In (132) $g$ and $H$ of (139) take the places of $d - p$ and of the second factor. The rule of the step was made for the logit, so it was tried again with random groups of 1 to 60 rows:

| Standard deviations | Categories and random effects | Groups | Largest error of $\log L_j$, first grid alone | Largest error, rule | Points: middle, largest |
| --- | --- | --- | --- | --- | --- |
| 0.02 to 2 | 3, two intercepts | 100 | $3 \times 10^{-10}$ | $2 \times 10^{-11}$ | 620; 3,500 |
| | 3, intercept and slope of one category | 100 | $6 \times 10^{-9}$ | $2 \times 10^{-10}$ | 620; 2,900 |
| | 4, three intercepts | 12 | $2 \times 10^{-9}$ | $8 \times 10^{-12}$ | 8,600; 146,000 |
| 0.02 to 6 | 3, two intercepts | 100 | $1 \times 10^{-6}$ | $9 \times 10^{-9}$ | 630; 33,000 |
| | 3, intercept and slope of one category | 100 | $1 \times 10^{-8}$ | $5 \times 10^{-10}$ | 630; 25,000 |

No group needed more than 500,000 points. Each point needs the sum (138), with about 50 terms, for every row, so these fits are slower than those of the logit.

**Outcomes that never mix.** (133) belongs to the logit. Here too a common random term added to all indices of a part $A$ makes the outcomes in $A$ either nearly certain or nearly impossible, and the shares inside $A$ tend to fixed values. The estimate of its spread is then expected to grow without limit. For a part with one category in data with two this is the case of
section 1. For larger parts it is not proven here, because the size of the largest utility in $A$ depends slightly on which category has it. The app refuses the model by the same rule.

**Few groups.** Three categories, 15 rows in each group, a number as variable, two correlated random intercepts with standard deviations of 0.7 and a correlation of 0.4:

| Groups | Data sets | First standard deviation: middle half; range | Second | Correlation: middle half; range | Slopes, true 0.6 and −0.5: middle half |
| --- | --- | --- | --- | --- | --- |
| 20 | 60 | 0.57 to 0.79; 0.27 to 1.15 | 0.54 to 0.85; 0.39 to 1.26 | 0.24 to 0.63; −0.37 to 0.90 | 0.52 to 0.69; −0.57 to −0.39 |
| 50 | 60 | 0.62 to 0.75; 0.53 to 0.97 | 0.63 to 0.76; 0.45 to 0.93 | 0.27 to 0.57; −0.09 to 0.77 | 0.56 to 0.64; −0.56 to −0.46 |

The warning below 20 groups stays.

### What is reported

- **Coefficients** $b_c$: how much one unit more of a variable moves the utility of $c$ compared with the base, in units of the standard deviation of the difference of two errors. There is no relative risk ratio in a probit.
- **Averages over units or groups.** For normal random effects the probability of a new row is again a multinomial normal probability,

$$\int P_c\big(\eta(v)\big)\,\varphi_d(v)\,dv = P\left(U_c > U_m \text{ for all } m \ne c\right), \qquad U \sim N\left(\bar\eta,\; \mathrm{Cov}(\eta) + \tfrac12I_C\right) \tag{143}$$

  where $\bar\eta$ holds the indices with the average coefficients. The app computes the left side, by the grid of (134) or by the draws. The right side is used to check it.
- **Marginal effects.** With $\beta_m$ the coefficient of the variable in the index of $m$ and $g^{(c)}$, $H^{(c)}$ the derivatives (139) for outcome $c$,

$$\frac{\partial P_c}{\partial x} = P_c\sum_{m \ge 1}g^{(c)}_m\beta_m, \qquad \frac{\partial^2P_c}{\partial\eta\,\partial\eta'} = P_c\left(H^{(c)} + g^{(c)}g^{(c)\prime}\right) \tag{144}$$

  averaged over $v$. The second one gives the standard errors.
- **Intraclass correlation**, for a category with a random intercept and no random slope: the correlation of $U_c - U_0$ between two rows of a group with the same values,

$$\rho_c = \frac{\sigma_c^2}{\sigma_c^2 + 1} \tag{145}$$

### Differences from other software

| Here | Elsewhere | Why |
| --- | --- | --- |
| The difference of two errors has variance 1 | Stata's `mprobit` has 2 unless `probitparam` is chosen: its coefficients are $\sqrt2$ times larger | The same scale as the binary probit |
| Independent errors | Stata's `cmmprobit` can estimate the covariance matrix | It needs variables that differ between the alternatives |
| Points around the peak of (137) | 15 Gauss–Laguerre points in `mprobit` | The error is known also for unlikely outcomes |

### Checks

| Script | What it checks |
| --- | --- |
| [multinomial_probit.py](../Validation/maths/multinomial_probit.py) | 30 checks: (137) against the normal probabilities of SciPy; the variance 1 and covariance 1/2 of the differences for any base; (139) and the concavity in 30-digit arithmetic; (138), with the table above; (141); (142); (143) |
| [multinomial_probit.R](../Validation/maths/multinomial_probit.R) | 21 checks, written separately, most with numDeriv: (136) against (137); (139); (140) with (89) and with (49) for four models with three or four categories, with points and with draws; the binary probit as a special case; (114); (144) |
| [multinomial_probit_grid.py](../Validation/maths/multinomial_probit_grid.py) | The table under *Random intercepts and slopes by group* |
| [multinomial_probit_fits.py](../Validation/maths/multinomial_probit_fits.py) | The tables on the covariance matrix of the errors and on few groups |

**The app.** `Validation/run.sh` compares it with separate programs in R and Python. The ordinary model is in the first part, with the other models without random effects. Eleven more have random parameters, with a panel, single rows or placed draws, or random intercepts and slopes by group. The programs use the same draws, but their own formulas for (137): a fixed grid in
[probit_rows.c](../Validation/probit_rows.c) and Gauss–Hermite points around the peak in [probit_rows.py](../Validation/probit_rows.py). All 1,695 quantities of the eleven models, and the 181 of the ordinary one, agree within $10^{-6}$ in all four configurations of the engine.

**Simulation study** (`oas-study probit`). Three categories, a number of the row and a yes/no variable of the unit, 200 data sets for each case. The panels have 100 units with 5 to 15 rows, the groups have 8 to 24 rows. The last two columns are how often the 95% limits contain the truth, for the parameter where it is lowest and highest:

| Case | Fitted | Standard deviation: true; mean estimates | Correlation: true; mean estimate | Coefficients | Standard deviations and correlation |
| --- | --- | --- | --- | --- | --- |
| Panel, two random constants, correlated | 200 | 0.7; 0.694, 0.694 | 0.5; 0.496 | 92.5% to 97.0% | 94.5% to 96.5% |
| Panel, a random variable | 200 | 0.5; 0.496, 0.499 | | 91.0% to 97.0% | 94.5% to 97.0% |
| 3,000 single rows, a random variable | 200 | 0.8; 0.798, 0.809 | | 92.0% to 96.0% | 95.5% to 96.5% |
| 50 groups, two intercepts, correlated | 200 | 0.6; 0.583, 0.581 | 0.4; 0.382 | 93.0% to 95.5% | 95.0% to 96.5% |
| 12 groups of 15 to 45 rows, the same | 192 | 0.6; 0.520, 0.545 | 0.4; 0.381 | 90.6% to 97.4% | 97.4% to 98.4% |
| 50 groups, intercept and slope of one category | 200 | 0.6; 0.578, 0.587 | 0.4; 0.396 | 93.0% to 97.5% | 94.5% to 97.5% |

The mean estimates of the coefficients are within 0.02 of the truth, and within 0.03 with 12 groups. The eight fits that are missing ended on the boundary. When a constant does not differ between units, the test finds a difference in 6.5% of 200 data sets, and in 3.0% when an intercept does not differ between groups; 5% is expected.
In 115 data sets with two random constants and 60 with a random variable in a panel, the app warned that the draws may be too few or that there are several solutions.

### References

- Shepherd, M. M., & Laframboise, J. G. (1981). Chebyshev approximation of (1 + 2x)exp(x²)erfc x in 0 ≤ x < ∞. *Mathematics of Computation*, 36(153), 249–253.
- Dunnett, C. W. (1989). Algorithm AS 251: Multivariate normal probability integrals with product correlation structure. *Applied Statistics*, 38(3), 564–579. Cited in the Stata manual.
- StataCorp. *Stata base reference manual*: mprobit, multinomial probit regression. https://www.stata.com/manuals/rmprobit.pdf
- Train (2009) is listed in section 5, Keane (1992) in section 7.

## 13. Zero-inflated counts with random intercepts

A zero-inflated model has two parts. Some rows can only be zero, such as a road where nobody cycles. The others have a count, which can also be zero. The groups can differ in the counts, in the chance of such an extra zero, or in both.
Only what differs from sections 1 to 3 is written here.

**Sources.** Hall (2000, section 5.1, p. 1035) gives the zero-inflated Poisson model with a normal random intercept in the count part, and its likelihood as his eq. (5). Lee et al. (2006, p. 49) put independent normal random intercepts in both parts; their model is not numbered. The models without random effects are those of Lambert (1992) and Greene (1994).

### Model

Row $i$ of group $j$ has two indices, one for the count and one for the extra zeros:

$$\eta_{ij} = x_{ij}'b + o_{ij} + \sigma_c v_{j1}, \qquad \zeta_{ij} = z_{ij}'g + \sigma_z v_{j2}, \qquad v_{j1}, v_{j2} \sim N(0, 1) \text{ independently} \tag{146}$$

$$\log L = \sum_{j=1}^{J}\log L_j, \qquad L_j = \int\!\!\int\varphi(v_1)\varphi(v_2)\prod_{i=1}^{n_j}P(y_{ij} \mid \eta_{ij}, \zeta_{ij})\,dv_1\,dv_2 \tag{147}$$

| Symbol | Meaning |
| --- | --- |
| $b$, $o_{ij}$ | Coefficients and offset of the count part |
| $g$ | Coefficients of the extra-zero part. Its variables $z$ can differ from $x$ |
| $\mu = e^{\eta}$ | Expected count of a row that is not an extra zero |
| $\pi = 1/(1 + e^{-\zeta})$ | Chance that the row is an extra zero |
| $\sigma_c$, $\sigma_z$ | Standard deviations between groups, on the log scale for the count and on the logit scale for the extra zeros |
| $f(y)$ | The Poisson probability, or the negative binomial (NB2) one with $\alpha = e^r$ |

The user chooses the count part, the extra-zero part, or both. With one of them the other $\sigma$ is 0 and its integral disappears. With both, the two effects are independent.

### One row

With $c = \log f(y)$ from section 2, and $c = \log f(0)$ for a zero: $-\mu$ for Poisson and $-\log(1 + \alpha\mu)/\alpha$ for NB2.

$$y > 0: \quad \ell = c - \log(1 + e^{\zeta}) \tag{148}$$

$$y = 0: \quad \ell = \log\left(e^{\zeta} + e^{c}\right) - \log(1 + e^{\zeta}) \tag{149}$$

Let $R$ be the chance that a zero is an extra one, $R = 1/(1 + e^{c - \zeta})$, with $R = 0$ if $y > 0$, and $Q = 1 - R$. Subscripts 1, 2 and 3 are derivatives in $\eta$, $\zeta$ and $r$; $c'$, $c''$, $c_r$, $c'_r$ and $c_{rr}$ are those of section 2.

$$\begin{aligned}
\ell_1 &= Q\,c', & \ell_2 &= R - \pi, & \ell_3 &= Q\,c_r, \\
\ell_{11} &= Q\,c'' + RQ\,c'^2, & \ell_{12} &= -RQ\,c', & \ell_{13} &= Q\,c'_r + RQ\,c'c_r, \\
\ell_{22} &= RQ - \pi(1 - \pi), & \ell_{23} &= -RQ\,c_r, & \ell_{33} &= Q\,c_{rr} + RQ\,c_r^2
\end{aligned} \tag{150}$$

### Gradient and Hessian

$\theta = (b, g, r, \lambda_c, \lambda_z)$ with $\lambda = \log\sigma$; $r$ only for NB2, and only the $\lambda$ that are in the model. Let $w_1$, $w_2$ and $w_3$ be the derivatives of $\eta$, $\zeta$ and $r$ in $\theta$: $w_1 = (x, 0, 0, \sigma_c v_1, 0)$, $w_2 = (0, z, 0, 0, \sigma_z v_2)$, $w_3 = (0, 0, 1, 0, 0)$.

$$s = \sum_i\sum_{a}\ell_a w_a, \qquad h = \sum_i\sum_{a,b}\ell_{ab}\,w_a w_b' + \mathrm{diag}(0, 0, 0, s_{\lambda_c}, s_{\lambda_z}) \tag{151}$$

$$\nabla\log L_j = E_j[s], \qquad \nabla^2\log L_j = E_j[h + ss'] - E_j[s]\,E_j[s]' \tag{152}$$

$E_j$ is the average over $v$ with weights proportional to the integrand of (147), as in sections 1 to 3.

### Integration

**Why the earlier rule is not enough.** Sections 1 to 3 go from the peak outwards until the integrand has become negligible. That is right for one peak. But $\ell$ of a zero is not concave: $\ell_{11}$ and $\ell_{22}$ in (150) can be positive. A group with many zeros and a few large counts can have two peaks of similar height with a deep valley between them.
One peak says that the average count is high and the zeros are extra ones, the other that it is low. For 200 zeros and eight counts of 19, with $\pi = 0.1$ for the average group and $\sigma_c = 2$, the earlier rule finds only one peak and $\log L_j$ is off by 9.8.

**A search that cannot miss a peak.** Let $G(v) = \sum_i\ell - (v_1^2 + v_2^2)/2$. In a box $[a, b] \times [c, d]$ it has an upper bound, because the rows are simple in each direction:

$$G \le \sum_{y = 0}\ell(a, d) - \sum_{y > 0}\log(1 + e^{\zeta(c)}) + \max_{[a, b]}\Big[\sum_{y > 0}c(v_1) - \tfrac12 v_1^2\Big] - \tfrac12\min_{[c, d]}v_2^2 \tag{153}$$

- A zero becomes less likely as $\eta$ grows and more likely as $\zeta$ grows, so its largest value is in one corner.
- The bracket is concave. It is at most its value at an end if it does not rise inside, and otherwise the height at which the tangents at the two ends cross.

The search starts from the square $\lvert v_k\rvert \le \sqrt{2(\bar\ell - G(0) + 40)}$, where $\bar\ell$ is the sum of the largest possible $c$ of the positive counts. Outside it $G$ is at least 40 below its maximum. Boxes whose bound (153) is 40 below the best value found are left out, and the others are halved, until no side is longer than 1, $1/\sigma_k$ or $2/\sqrt{N_k}$, with

$$N_k = 1 + \sigma_k^2\sum_i\lvert\ell_{kk}\rvert, \qquad h_k = 0.9\,\min\Big(\frac{1}{\sigma_k},\; \min_{\text{boxes}}\frac{1}{\sqrt{N_k}}\Big) \tag{154}$$

$N_k$ is taken in the middle of a box. The integral is the sum over a grid with steps $h_k$ inside the remaining boxes. As in (51), it is compared with the sum over the centers of the cells, and the steps are halved until the two agree to $10^{-8}$.

The rule was tried on random groups of 1 to 200 rows, and on difficult ones with 20 to 300 zeros and 1 to 11 large counts. The reference is a separate, finer grid that is moved sideways. With one random effect it covers the whole starting square without the search:

| Standard deviations | Random intercept in | Groups | More than one peak | Earlier rule wrong by over $10^{-6}$ | Largest error, rule above | Points: middle, largest |
| --- | --- | --- | --- | --- | --- | --- |
| 0.02 to 3, random | Count part | 997 | 0.2% | 0 | $1 \times 10^{-10}$ | 46; 350 |
| | Extra-zero part | 1,000 | 0% | 0 | $2 \times 10^{-13}$ | 44; 336 |
| | Both | 250 | | | $8 \times 10^{-13}$ | 932; 15,800 |
| 0.5 to 3, difficult | Count part | 1,000 | 3.5% | 12 (by up to 110) | $4 \times 10^{-12}$ | 72; 216 |
| | Extra-zero part | 1,000 | 0% | 0 | $8 \times 10^{-13}$ | 88; 312 |
| | Both | 250 | | | $4 \times 10^{-14}$ | 3,170; 29,300 |
| 0.02 to 6, random | Count part | 591 | 0.2% | 0 | $7 \times 10^{-11}$ | 48; 812 |
| | Extra-zero part | 600 | 0% | 0 | $5 \times 10^{-13}$ | 44; 516 |
| | Both | 150 | | | $5 \times 10^{-13}$ | 998; 42,100 |
| 0.5 to 6, difficult | Count part | 600 | 3.5% | 8 (by up to 120) | $5 \times 10^{-12}$ | 72; 286 |
| | Extra-zero part | 600 | 0.2% | 0 | $1 \times 10^{-12}$ | 104; 486 |
| | Both | 150 | | | $4 \times 10^{-14}$ | 3,360; 64,800 |

For 12 other groups the reference would have needed more than 3,000,000 points, and they were not compared. Every group settled.

### Starting values

The ordinary zero-inflated model comes first, with all the starting points that the app already uses for it. The model with a random intercept starts from its estimates with $\sigma = 0.5$ and with $\sigma = 1.2$, and from the count model with a random intercept and few extra zeros ($g_0 = -3$). With both intercepts it also starts from each model with one. The highest maximum is kept, and the user is **warned** when two starting points end in different maxima.

### When σ is zero

At $\sigma = 0$ the slope of $\log L$ in $\sigma^2$ is half of

$$T_k = \sum_j\Big[\Big(\sum_i\ell_k\Big)^2 + \sum_i\ell_{kk}\Big], \qquad k = 1 \text{ for the count part}, \; 2 \text{ for the extra-zero part} \tag{155}$$

at the estimates of the model without that intercept. If $T_k \le 0$ the likelihood does not rise from $\sigma_k = 0$. As in section 1, an estimate on the boundary is not shown and the user is told which simpler model to fit:

| What vanishes | Model to fit |
| --- | --- |
| $\sigma_c$ or $\sigma_z$ | The same model without that random intercept |
| $\alpha \to 0$ | Zero-inflated Poisson with the same random intercepts |
| $\pi \to 0$ | Poisson or NB2 with a random intercept (section 2) |

### Tests

$D = 2(\log L - \log L_0)$, where both models use the same groups.

| Question | Compared with |
| --- | --- |
| Do the groups differ in this part? | Equal mixture of $\chi^2_0$ and $\chi^2_1$ |
| Do they differ at all, with both intercepts? | (64), shown as "p at most" |
| Does a variable matter in one part, or in both? | $\chi^2$ with the number of coefficients removed |

There is no test here for whether extra zeros exist. $\pi = 0$ is at $g_0 \to -\infty$, where the other coefficients of that part have no meaning, and the usual results do not hold. AIC and BIC compare the models.

### Limits of what the data can tell

- **Every group has one row.** Refused, as in section 1.
- **Every group is all zeros or has no zeros.** With a random intercept in the extra-zero part, the likelihood rises without limit in $\sigma_z$: each group is then either always or never an extra zero. In a simulated example the largest log-likelihood at $\sigma_z = 1, 3, 10, 30$ was −48.24, −41.57, −38.14 and −37.19. The app **refuses** the model before fitting it.
- **Three explanations for the same zeros.** A low average count, much variation ($\alpha$ or $\sigma_c$) and extra zeros all give zeros. The part that explains them is found from the positive counts and from how the zeros are spread over the groups. Few groups or few positive counts leave this open, so the app shows how many rows are zero and how many groups contain a zero.
- **Few groups.** The study below shows what happens with 20. The warning below 20 groups is that of section 1.

100 simulated data sets for each line, ten rows in each group, a number in the count part and a yes/no variable in the extra-zero part, about half of the rows zero. The truth is $\sigma_c = 0.6$, $\sigma_z = 1$ and $\alpha = 0.5$. The last three columns are the mean estimate and how often the 95% limits contain the truth:

| Model, random intercept in | Groups | With an estimate | Limits cover: coefficients, lowest and highest | $\sigma_c$ | $\sigma_z$ | $\alpha$ |
| --- | --- | --- | --- | --- | --- | --- |
| Poisson, count part | 20 | 100 | 93% to 96% | 0.57; 98% |  |  |
| Poisson, count part | 50 | 100 | 92% to 96% | 0.59; 96% |  |  |
| Poisson, count part | 100 | 100 | 95% to 97% | 0.59; 98% |  |  |
| Poisson, extra-zero part | 20 | 100 | 95% to 97% |  | 1.00; 98% |  |
| Poisson, extra-zero part | 50 | 100 | 92% to 98% |  | 0.93; 99% |  |
| Poisson, extra-zero part | 100 | 100 | 89% to 95% |  | 0.99; 94% |  |
| Poisson, both parts | 20 | 95 | 86% to 97% | 0.58; 95% | 0.98; 93% |  |
| Poisson, both parts | 50 | 100 | 92% to 98% | 0.59; 93% | 0.98; 100% |  |
| Poisson, both parts | 100 | 100 | 93% to 96% | 0.59; 98% | 0.98; 96% |  |
| NB2, count part | 20 | 95 | 91% to 97% | 0.57; 99% |  | 0.47; 97% |
| NB2, count part | 50 | 100 | 93% to 94% | 0.59; 97% |  | 0.49; 100% |
| NB2, count part | 100 | 100 | 94% to 99% | 0.59; 97% |  | 0.51; 94% |
| NB2, extra-zero part | 20 | 94 | 94% to 97% |  | 1.02; 100% | 0.51; 96% |
| NB2, extra-zero part | 50 | 100 | 92% to 97% |  | 1.00; 97% | 0.49; 94% |
| NB2, extra-zero part | 100 | 100 | 93% to 97% |  | 1.00; 97% | 0.49; 97% |
| NB2, both parts | 20 | 86 | 87% to 97% | 0.56; 95% | 1.05; 99% | 0.48; 98% |
| NB2, both parts | 50 | 100 | 91% to 95% | 0.59; 92% | 0.98; 96% | 0.49; 98% |
| NB2, both parts | 100 | 100 | 92% to 100% | 0.59; 98% | 0.98; 99% | 0.50; 95% |

With 20 groups up to 14 of 100 data sets have no estimate. In nearly all of them the highest point has a standard deviation of 0, and in the others no extra zeros. With 50 groups every data set has one. Two starting points never ended in different maxima. Each fit used a fixed grid, whose error in $\log L$ was at most $7 \times 10^{-5}$. The app uses the rule above; its own study is under *Checks*.

### What is reported

**Each random intercept**: its standard deviation with the limits of (52), and the group effects $E_j[\sigma_c v_1]$ and $E_j[\sigma_z v_2]$. One standard deviation in the count part multiplies the expected count by $e^{\sigma_c}$, and in the extra-zero part the odds of an extra zero by $e^{\sigma_z}$.

**Ratios.** $e^{b}$ is a ratio of expected counts among rows that are not extra zeros, for one group. $e^{g}$ is an odds ratio for an extra zero, for one group.

**Averages over groups**, for a row from a group not yet seen. $M$ is the averaged logistic function of (17), and $M'$, $M''$ and $M'''$ are its derivatives in $\zeta$. Because the two effects are independent, the average of the product is the product of the averages:

$$m = E[Y] = (1 - M(\zeta, \sigma_z))\,E, \qquad E = e^{\eta + \sigma_c^2/2} \tag{156}$$

Its limits are found on the log scale, from the derivatives of $\log m$ in $b$, $g$, $\lambda_c$ and $\lambda_z$:

$$x, \qquad -\frac{M'}{1 - M}\,z, \qquad \sigma_c^2, \qquad -\frac{\sigma_z^2 M''}{1 - M} \tag{157}$$

The marginal effect of a variable that may be in both parts, with coefficients $b_k$ and $g_k$ (0 in a part without it), and its derivatives:

$$A_k = \frac{\partial m}{\partial x_k} = E\left[(1 - M)\,b_k - M'g_k\right] \tag{158}$$

$$\begin{aligned}
\frac{\partial A_k}{\partial b_l} &= A_k x_l + [k = l]\,E(1 - M), & \frac{\partial A_k}{\partial\lambda_c} &= \sigma_c^2 A_k, \\
\frac{\partial A_k}{\partial g_l} &= -E\,(M'b_k + M''g_k)\,z_l - [k = l]\,E M', & \frac{\partial A_k}{\partial\lambda_z} &= -\sigma_z^2 E\,(M''b_k + M'''g_k)
\end{aligned} \tag{159}$$

For a yes/no variable the difference of $m$ is used. The chance of a zero, for the chart of observed and expected counts, is

$$P(Y = 0) = M + (1 - M)\int\varphi(v)\,f(0 \mid \eta + \sigma_c v)\,dv \tag{160}$$

There is no intraclass correlation, as for the other counts in section 2.

### Not part of this section

- Random slopes, which are in section 15, and a correlation between the two intercepts. Lee et al. (2006, p. 50) take them as independent too.
- Hurdle models, in which every zero comes from the first part.

### Differences from published descriptions and from other software

| Here | Elsewhere | Why |
| --- | --- | --- |
| Integral over a searched range, refined until it settles | Hall (2000, pp. 1035–1036) uses the EM algorithm with Gaussian quadrature | Several peaks are possible, and the error is checked in every group |
| Maximum likelihood | Lee et al. (2006) use a penalized likelihood, with variances by restricted maximum likelihood | The likelihood is comparable with those of the other models |
| Integral | `glmmTMB` uses the Laplace approximation, which replaces the integral by one peak | As above |
| A model on the boundary is not shown | Other programs show it | Its standard errors have no meaning |

### Checks

| Script | What it checks |
| --- | --- |
| [zero_inflated_effects.py](../Validation/maths/zero_inflated_effects.py) | 31 checks with SymPy: (149), (150), what (153) relies on, (151) and (152) for two rows and two points with 50 digits, (156) to (159) |
| [zero_inflated_effects.R](../Validation/maths/zero_inflated_effects.R) | 24 checks, most with numDeriv: gradient and Hessian for six models; (155) to (160); the refused case; and the package `GLMMadaptive`, whose log-likelihood agrees to $2 \times 10^{-12}$ and whose estimates agree to $2 \times 10^{-6}$ once its stopping rule is made stricter |
| [zero_inflated_grid.py](../Validation/maths/zero_inflated_grid.py) | The table under *Integration* |
| [zero_inflated_fits.py](../Validation/maths/zero_inflated_fits.py) | The table under *Limits of what the data can tell* |

**Against `glmmTMB`.** Its public data `Salamanders` have 644 counts at 23 sites. Each part has the variable *mined* and an intercept. The package uses the Laplace approximation, so its log-likelihood differs a little from the integral:

| Model, random intercept in | Log-likelihood, `glmmTMB` | The integral (147) at its estimates | Highest value of (147) | $\sigma$, `glmmTMB` | $\sigma$ here |
| --- | --- | --- | --- | --- | --- |
| Poisson, count part | −949.2348 | −949.2291 | −949.2289 | 0.280 | 0.282 |
| Poisson, extra-zero part | −949.9788 | −949.8339 | −949.8321 | 0.677 | 0.687 |
| Poisson, both | −941.5915 | −941.3943 | −941.3906 | 0.228 and 0.648 | 0.229 and 0.662 |
| NB2, count part | −864.7108 | −864.6580 | −864.6570 | 0.366 | 0.373 |

The app's engine gives the last log-likelihood and the last $\sigma$ of each line.

**Against R and Python.** Seven models with [schools.csv](../Validation/data/schools.csv), 603 simulated pupils in 45 schools: Poisson and NB2, each with a random intercept in the count part, in the extra-zero part and in both, and Poisson with the same chance of an extra zero in every row. The scripts [validate_zero_inflated_groups.R](../Validation/validate_zero_inflated_groups.R) and [validate_zero_inflated_groups.py](../Validation/validate_zero_inflated_groups.py) are written separately. Neither searches for peaks: R uses Gauss–Legendre points on short intervals side by side, and Python an even grid. All 623 quantities agree within $10^{-6}$ in all four configurations of the engine.

**Study with the app's own code** (`oas-study inflated`): 200 data sets for each line, true values $\sigma_c = 0.5$ and $\sigma_z = 1$ where the groups differ, 50 groups of 8 to 24 rows unless stated.

| Data | Estimated | 95% intervals of the coefficients cover the truth in | Mean $\hat\sigma_c$; covers | Mean $\hat\sigma_z$; covers |
| --- | --- | --- | --- | --- |
| Zero-inflated Poisson, counts differ | 200 of 200 | 92.0% to 98.0% | 0.491; 95.0% | – |
| Zero-inflated Poisson, extra zeros differ | 200 of 200 | 91.5% to 96.5% | – | 0.965; 93.5% |
| Zero-inflated Poisson, both differ | 200 of 200 | 92.5% to 95.5% | 0.483; 93.5% | 1.003; 97.0% |
| Zero-inflated negative binomial, counts differ | 200 of 200 | 93.0% to 99.5% | 0.477; 92.5% | – |
| Zero-inflated negative binomial, both differ | 200 of 200 | 93.0% to 97.0% | 0.477; 96.5% | 0.989; 96.5% |
| Zero-inflated Poisson, both differ, 12 groups of 15 to 45 rows | 200 of 200 | 87.5% to 97.0% | 0.434; 85.5% | 0.954; 98.5% |

With only 12 groups the intervals are too narrow and $\sigma_c$ is too small, which is why the app warns below 20 groups.

When the groups did not differ, the 5% test found a difference in 3.0% of the data sets (counts), 4.5% (extra zeros) and 0.5% (both tested together, with "p at most"). No fit warned of several solutions.

### References

- Hall, D. B. (2000). Zero-inflated Poisson and binomial regression with random effects: a case study. *Biometrics*, 56(4), 1030–1039.
- Lee, A. H., Wang, K., Scott, J. A., Yau, K. K. W., & McLachlan, G. J. (2006). Multi-level zero-inflated Poisson regression modelling of correlated count data with excess zeros. *Statistical Methods in Medical Research*, 15(1), 47–61.
- Lambert, D. (1992). Zero-inflated Poisson regression, with an application to defects in manufacturing. *Technometrics*, 34(1), 1–14.
- Greene, W. H. (1994). Accounting for excess zeros and sample selection in Poisson and negative binomial regression models. Working paper EC-94-10, Stern School of Business, New York University.

## 14. Conway–Maxwell–Poisson counts with a random intercept

The Conway–Maxwell–Poisson (CMP) distribution allows counts to vary more or less than Poisson. The groups differ in their expected count. The dispersion, which may depend on variables, stays the same for all groups.
Only what differs from sections 1, 2 and 13 is written here.

**Sources.** Huang (2017, eqs. (2.1) and (2.2), p. 3) gives the distribution by its mean, and the regression for the dispersion on p. 5. Morris & Sellers (2022, eq. (9), p. 4) give the likelihood with a normal random intercept, but for the rate $\lambda$, not the mean. Here Huang's distribution gets their random intercept.

### Model

$$\eta_{ij} = x_{ij}'b + o_{ij} + \sigma v_j, \quad \zeta_{ij} = z_{ij}'g, \quad v_j \sim N(0, 1), \qquad
P(y \mid \mu, \nu) = \frac{e^{\tau y}}{(y!)^{\nu}\,Z(\tau, \nu)}, \quad Z = \sum_{k \ge 0}\frac{e^{\tau k}}{(k!)^{\nu}} \tag{161}$$

$\mu = e^{\eta}$ is the expected count, $\nu = e^{\zeta}$ the dispersion, and $\tau = \log\lambda$ is found for each row so that the mean is $\mu$. The likelihood is (3) and (4).

| Symbol | Meaning |
| --- | --- |
| $b$, $o_{ij}$ | Coefficients and offset of the expected count |
| $g$ | Coefficients of $\log\nu$: only a constant in the CMP model, also variables in the heterogeneous one |
| $\nu$ | 1 is Poisson. Above 1 the counts of a group vary less than Poisson, below 1 more |
| $\sigma$ | Standard deviation between groups on the log scale. **The group effect multiplies the expected count of the group** by $e^{\sigma v_j}$ |

### One row

With $l = \log y!$, let $L = E[l]$, $V = \mathrm{Var}(y)$, $C = \mathrm{Cov}(y, l)$, $W = \mathrm{Var}(l)$ and $k_{ab} = E[(y - \mu)^a(l - L)^b]$. In an exponential family the derivatives of moments are the next moments:

$$\begin{aligned}
&\frac{\partial\log Z}{\partial\tau} = \mu, \quad \frac{\partial\mu}{\partial\tau} = V, \quad \frac{\partial L}{\partial\tau} = C, \quad \frac{\partial V}{\partial\tau} = k_{30}, \quad \frac{\partial C}{\partial\tau} = k_{21}, \\
&\frac{\partial\log Z}{\partial\nu} = -L, \quad \frac{\partial\mu}{\partial\nu} = -C, \quad \frac{\partial L}{\partial\nu} = -W, \quad \frac{\partial V}{\partial\nu} = -k_{21}, \quad \frac{\partial C}{\partial\nu} = -k_{12}
\end{aligned} \tag{162}$$

Holding $\nu$ fixed gives $\partial\tau/\partial\mu = 1/V$, and holding $\mu$ fixed $\partial\tau/\partial\nu = C/V$. With $a = \mu/V$, $\beta = C/V$, $r = y - \mu$ and $D = r\beta - (l - L)$, and subscripts 1 for $\eta$ and 2 for $\zeta$:

$$\begin{aligned}
\ell_1 &= ra, \qquad \ell_2 = \nu D, \qquad \ell_{11} = -\mu a + ra\left(1 - \frac{a\,k_{30}}{V}\right), \qquad \ell_{12} = -\frac{\nu r a\,(\beta k_{30} - k_{21})}{V}, \\
\ell_{22} &= \nu D + \nu^2\left[\frac{r\,\big(\beta k_{21} - k_{12} - \beta(\beta k_{30} - k_{21})\big)}{V} + \beta C - W\right]
\end{aligned} \tag{163}$$

$\ell_1$ is Huang's score for the mean (p. 6). The gradient and Hessian of a group are (151) and (152) with $\theta = (b, g, \lambda)$, $w_1 = (x, 0, \sigma v)$, $w_2 = (0, z, 0)$ and no third term.

### Integration

$$\ell_1 = \frac{(y - \mu)\,\mu}{V} \quad\Rightarrow\quad \ell \text{ rises until } \eta = \log y \text{ and falls after it} \tag{164}$$

So each row has one peak, but it need not be concave. In a table of $\nu$ from 0.05 to 30, means up to 40 and counts up to 200, $\ell_{11}$ was negative everywhere for $\nu \le 1$. For $\nu > 1$ it can be positive when the count is far above the mean. Then a sum of rows could have several peaks, so the search of section 13 is used here too. For a large $\nu$ the variance almost vanishes where $\mu$ is a whole number, and $\ell$ has near-kinks there. The curvature at these points
would ask for a needlessly small step, so the first step uses the curvature without them:

$$h = 0.9\,\min\Big(\frac{1}{\sigma},\; \min_{\text{boxes}}\Big(1 + \sigma^2\nu\sum_i\mu_i\Big)^{-1/2}\Big) \tag{165}$$

and it is halved until two sums agree to $10^{-8}$. With different $\nu$ in the rows, $\nu\mu_i$ becomes $\nu_i\mu_i$. By (164), $G(v) = \sum_i\ell - v^2/2$ in an interval $[a, b]$ is at most

$$G \le \sum_i\ell\big(\eta_i(\hat v_i)\big) - \tfrac12\min_{[a, b]}v^2, \qquad \hat v_i = \text{the point of } [a, b] \text{ nearest to } \frac{\log y_i - \eta_i(0)}{\sigma} \tag{166}$$

where $\eta_i(0)$ is the index at $v = 0$. For $y_i = 0$ that is the end $a$. The search walks outward from 0 in both directions until (166) shows that nothing beyond matters, and at most to $\lvert v\rvert \le \sqrt{2(\bar\ell - G(0) + 40)}$, with $\bar\ell$ the sum of $\ell$ at $\mu_i = y_i$.

Random groups of 1 to 60 rows, with a separate finer grid as the reference:

| Dispersion | $\sigma$ | Groups | More than one peak | Largest error, rule here | Points: middle, largest |
| --- | --- | --- | --- | --- | --- |
| $\nu$ 0.1 to 1 | up to 2 | 91 | 0 | $3 \times 10^{-13}$ | 51; 234 |
| $\nu$ 1 to 5 | up to 2 | 97 | 0 | $2 \times 10^{-12}$ | 61; 244 |
| $\nu$ 5 to 10 | up to 2 | 100 | 0 | $4 \times 10^{-12}$ | 71; 827 |
| $\nu$ 10 to 20 | up to 2 | 100 | 0 | $3 \times 10^{-8}$ | 156; 6,591 |
| $\nu$ 0.1 to 1 | up to 3 | 35 | 0 | $1 \times 10^{-13}$ | 46; 297 |
| $\nu$ 1 to 5 | up to 3 | 36 | 0 | $2 \times 10^{-13}$ | 52; 290 |
| $\nu$ 5 to 10 | up to 3 | 39 | 0 | $3 \times 10^{-13}$ | 65; 439 |
| $\nu$ 10 to 20 | up to 3 | 40 | 0 | $4 \times 10^{-10}$ | 182; 4,926 |

Every group settled. 22 of the 560 groups are not counted, because the reference would have needed too many terms. The rule of section 1 was wrong by $4 \times 10^{-6}$ in one group with $\nu$ above 10, and by less than $10^{-6}$ in all others.

**Cost.** Each value needs a root and a sum over the counts. Rows of a group with the same $x$, $z$ and offset are computed once, and so are the terms that do not depend on $v$. Along the grid the root of one point is the start for the next. For a given $\nu$, $\tau$, $\log Z$ and the moments in (163) are smooth functions of $\eta$ alone. If at least eight rows share a $\nu$, the app keeps them as Chebyshev series on short intervals of $\eta$, made when first needed. An interval is halved until the series reproduces direct sums to $10^{-13}$ ($10^{-11}$ for the moments); where that does not succeed, the sums are used themselves. Beyond the limits that the app already has for one distribution (a mean of 100,000 or 200,000 terms), a point is only skipped if (166) shows that it does not matter; otherwise the fit stops with the existing message that the counts are too dispersed.

### Starting values

The model without the random intercept, with $\sigma = 0.5$ and $\sigma = 1.2$, and the Poisson model with a random intercept, with $\nu = 1$. If all of these fail, $\sigma = 0.1$ and $0.02$ are tried. A step changes no $\log\nu$ by more than 1 and raises $\log\sigma$ by at most 1, because a longer first step can reach a $\nu$ in the hundreds. A climb that stays at $\log\nu < -18$ is stopped: no CMP distribution varies as much as the data. The user is warned if the starts end in different maxima.

### When σ is zero

(155) with (163), for $k = 1$. If the estimate is on the boundary, the user is told to fit the same model without the random intercept.

### Tests

| Question | Compared with |
| --- | --- |
| Do the groups differ? | Equal mixture of $\chi^2_0$ and $\chi^2_1$ |
| Is $\nu = 1$? Compared with Poisson with the same random intercept | $\chi^2_1$: unlike $\alpha = 0$ in the negative binomial, $\nu = 1$ is not on a boundary (Huang 2017, p. 4) |
| Does the dispersion depend on variables? | $\chi^2$ with the number of coefficients of $g$ except the constant |

### Limits of what the data can tell

- **Every group has one row.** Refused, as in section 1.
- **Two kinds of variation.** Differences between groups go into $\sigma$, and variation inside a group into $\nu$. Without the random intercept the second has to explain both. So $\nu$ is often larger with a random intercept than without it, and counts that seemed to vary more than Poisson may vary less within the groups.
- **Very strong variation** ($\nu \to 0$). The existing messages "too dispersed" stay. The negative binomial with a random intercept is the alternative.
- **Hardly any variation** ($\nu$ above about 20). The kinks above make the integral expensive. The limit of 500,000 points of section 3 applies.
- **Few groups.** The warning below 20 groups is that of section 1.

40 simulated data sets for each line, ten rows in each group. The truth is $b_1 = 0.4$ and $\sigma = 0.5$. "Covered" is how often the 95% limits contain the truth:

| $\nu$ | Groups | With an estimate | Covered: $b_0$, $b_1$ | Mean $b_1$ | Mean $\nu$; covered | Mean $\sigma$; covered |
| --- | --- | --- | --- | --- | --- | --- |
| 0.5 | 10 | 39 | 95%, 92% | 0.400 | 0.55; 95% | 0.453; 100% |
| 0.5 | 20 | 40 | 92%, 92% | 0.385 | 0.53; 85% | 0.481; 98% |
| 0.5 | 50 | 40 | 95%, 95% | 0.405 | 0.51; 95% | 0.484; 92% |
| 0.5 | 100 | 40 | 90%, 95% | 0.407 | 0.50; 95% | 0.498; 98% |
| 2 | 10 | 40 | 95%, 95% | 0.401 | 2.16; 95% | 0.449; 95% |
| 2 | 20 | 40 | 98%, 92% | 0.388 | 2.11; 88% | 0.485; 95% |
| 2 | 50 | 40 | 92%, 92% | 0.404 | 2.00; 95% | 0.489; 90% |
| 2 | 100 | 40 | 88%, 95% | 0.404 | 2.01; 90% | 0.497; 92% |

With 40 data sets, each coverage is uncertain by about 7 points. With few groups $\sigma$ is somewhat too small and $\nu$ somewhat too large.

### What is reported

As for the other counts in section 2. $e^{b}$ is a ratio of expected counts, within a group and also over all groups together. The mean and variance of a row from a group not yet seen are

$$E[Y] = e^{\eta + \sigma^2/2} \tag{167}$$

$$\mathrm{Var}(Y) = \int\varphi(v)\,V(e^{\eta + \sigma v}, \nu)\,dv + e^{2\eta + \sigma^2}\left(e^{\sigma^2} - 1\right) \tag{168}$$

Marginal effects and their limits follow from (37), and do not depend on $\nu$. The chart of observed and expected counts averages the CMP probabilities over $v$. $\nu$ is shown with the note that it describes the variation **within** a group. There is no intraclass correlation.

### Not part of this section

- Random intercepts in the dispersion. Random slopes in the expected count are in section 17.
- Zero-inflated CMP models.

### Differences from published descriptions and from other software

| Here | Elsewhere | Why |
| --- | --- | --- |
| The group effect multiplies the mean | Morris & Sellers (2022): it multiplies the rate $\lambda$ | $e^{b}$ and $e^{\sigma v}$ are then ratios of expected counts |
| Integral, refined until it settles | `glmmTMB` uses the Laplace approximation | The error is checked in every group |
| $\nu$ | `glmmTMB` shows $1/\nu$ as its dispersion | $\nu$ is what the app already shows |

### Checks

| Script | What it checks |
| --- | --- |
| [cmp_effects.py](../Validation/maths/cmp_effects.py) | 14 checks: (162) with SymPy; (163) against numerical derivatives with 60 digits, for five rows, to $2 \times 10^{-20}$; Poisson and geometric as special cases; (164) |
| [cmp_effects.R](../Validation/maths/cmp_effects.R) | 15 checks, most with numDeriv: gradient and Hessian for four models; (155), (167) and (168); Poisson as a special case; `glmmTMB` |
| [cmp_grid.py](../Validation/maths/cmp_grid.py) | The table under *Integration* |
| [cmp_fits.py](../Validation/maths/cmp_fits.py) | The table under *Limits of what the data can tell* |

**Against `glmmTMB`**, with 25 simulated groups of 8 to 10 rows:

| True $\nu$ | Log-likelihood, `glmmTMB` | The integral at its estimates | Highest value of the integral | $\sigma$, `glmmTMB` and here | $\nu$, `glmmTMB` and here |
| --- | --- | --- | --- | --- | --- |
| 0.6 | −482.0795 | −482.0645 | −482.0644 | 0.597 and 0.598 | 0.693 and 0.694 |
| 2 | −403.6122 | −403.5184 | −403.5180 | 0.587 and 0.587 | 2.111 and 2.112 |

**Against R and Python.** Four models with [workshops.csv](../Validation/data/workshops.csv), for counts that vary less and more than Poisson, with one dispersion and with one that depends on variables. The scripts [validate_cmp_groups.R](../Validation/validate_cmp_groups.R) and [validate_cmp_groups.py](../Validation/validate_cmp_groups.py) are written separately and integrate in their own way. All 320 quantities agree within $10^{-6}$, with both optimizers and both linear algebra libraries.

**Study with the app's own code** (`oas-study cmp`): 500 data sets for each line, 50 groups of 8 to 24 rows unless stated, $\sigma = 0.5$. The last three columns are how often the 95% limits contain the truth:

| Counts | Fitted | Poisson rejected | Coefficients | Dispersion | $\sigma$ |
| --- | --- | --- | --- | --- | --- |
| $\nu = 2$ | 500 | 100% | 94% to 96% | 96% | 94% |
| $\nu = 0.5$ | 500 | 100% | 93% to 94% | 96% | 93% |
| $\nu = 1$, which is Poisson | 500 | 5% | 93% to 95% | 95% | 92% |
| $\nu = 2$, 8 groups | 500 | 100% | 86% to 96% | 95% | 83% |
| $\nu$ depends on a variable | 500 | | 93% to 96% | 95%, 96% | 94% |

With 8 groups $\sigma$ is estimated as 0.42 instead of 0.5, and the intervals of $\sigma$, of the constant and of variables that are the same for a whole group are too narrow. The app warns about few groups. When the groups do not differ, the test finds a difference in 3% of 500 data sets.

### References

- Huang, A. (2017). Mean-parametrized Conway–Maxwell–Poisson regression models for dispersed counts. *Statistical Modelling*, 17(6), 359–380. Page numbers are those of arXiv:1606.03214.
- Morris, D. S., & Sellers, K. F. (2022). A flexible mixed model for clustered count data. *Stats*, 5(1), 52–69.
- Shmueli, G., Minka, T. P., Kadane, J. B., Borle, S., & Boatwright, P. (2005). A useful distribution for fitting discrete data: revival of the Conway–Maxwell–Poisson distribution. *Journal of the Royal Statistical Society C*, 54(1), 127–142. Cited in Huang (2017).

## 15. Zero-inflated counts with random slopes

Section 13 lets the groups differ in the average count and in the chance of an extra zero. Here the effect of a variable can differ too: warm weather may bring more visitors to some places than to others, or noise may keep them away at some places only.
The section joins sections 3 and 13. Only what is new is written out.

**Sources.** The rows are those of Lambert (1992) and Greene (1994), as in section 13. The random part is that of section 3: a Cholesky factor times independent standard normal terms (Rabe-Hesketh, Skrondal & Pickles, 2002). Joining them, the bound (171) and the rule below are worked out here, not taken from a paper.

### Model

$$\eta_{ij} = x_{ij}'b + o_{ij} + u_{ij}'\Gamma_c v_{j1}, \qquad \zeta_{ij} = z_{ij}'g + w_{ij}'\Gamma_z v_{j2}, \qquad v_j = (v_{j1}, v_{j2}) \sim N(0, I_d) \tag{169}$$

| Symbol | Meaning |
| --- | --- |
| $u_{ij}$ | What differs in the count part: 1 for the random intercept, if chosen, then each variable with a random slope there |
| $w_{ij}$ | The same for the extra-zero part |
| $\Gamma_c$, $\Gamma_z$ | Lower triangular matrices with a positive diagonal, as in (44). $\Sigma_c = \Gamma_c\Gamma_c'$ and $\Sigma_z = \Gamma_z\Gamma_z'$ |
| $d = d_c + d_z$ | Number of random effects in both parts together, 1 to 3 |
| $p_{ij} = \Gamma_c'u_{ij}$, $q_{ij} = \Gamma_z'w_{ij}$ | The random parts are $p'v_1$ and $q'v_2$, with variances $s_c^2 = u'\Sigma_c u$ and $s_z^2 = w'\Sigma_z w$ |

- A variable with a random slope in a part also has its coefficient in that part, which is the average effect. The same variable can have a random slope in both parts.
- Within a part the random effects are **correlated** or **independent**, as the user chooses for both parts together. Between the parts they are always independent, as in section 13.
- With only intercepts this is section 13. Without extra zeros the count part is section 3.

$$\log L = \sum_{j=1}^{J}\log\int_{\mathbb{R}^d}\varphi_d(v)\prod_{i=1}^{n_j}P(y_{ij} \mid \eta_{ij}, \zeta_{ij})\,dv \tag{170}$$

### Gradient and Hessian

$\theta = (b, g, r, \theta_c, \theta_z)$, where $\theta_c$ and $\theta_z$ are the entries of $\Gamma_c$ and $\Gamma_z$ in the order of (44). (151) and (152) hold with

$$w_1 = (x, 0, 0, \partial\eta/\partial\theta_c, 0), \qquad w_2 = (0, z, 0, 0, \partial\zeta/\partial\theta_z), \qquad w_3 = (0, 0, 1, 0, 0)$$

The derivatives in the entries are those of (46): $u_k v_m$ for $\gamma_{km}$ and $e^{\lambda_k}u_k v_k$ for $\lambda_k$. The diagonal term of (151) has the score of every $\lambda$ in its place.

### Integration

As in section 13, $G(v) = \sum_i\ell_{ij} - v'v/2$ can have several peaks. In section 13 all rows of a group move together with $v$, so one corner of a box was the best for every row. With slopes, rows can move in opposite directions, and the bound needs a new form.

**New coordinates.** The random effects of a group are often strongly related given its data, for example the intercept and a slope of a variable far from 0. $G$ is then a narrow ridge. With $v = Kw$ and

$$KK' = \Big(I_d + \sum_i\big[\lvert\ell_{11}\rvert\,\bar p_i\bar p_i' + \lvert\ell_{22}\rvert\,\bar q_i\bar q_i'\big]\Big)^{-1}, \qquad \bar p = (p, 0), \; \bar q = (0, q)$$

at a peak found from $v = 0$, the ridge is about as wide in every direction. Any invertible $K$ gives the same integral, so this choice affects only the speed.

**The bound.** Take a box with center $m$ and half sides $h_k$ in the coordinates $w$. The index of row $i$ lies between $\eta_i(m) \pm \sum_k h_k\lvert(K'\bar p_i)_k\rvert$, and $\zeta_i$ in the same way. A zero is most likely at the lowest $\eta$ and the highest $\zeta$. The counts above zero, $c(\eta) - \log(1 + e^{\zeta})$, and the normal density are concave in $w$, so they lie below their tangent plane at $m$. With $C(w)$ the sum of these concave terms:

$$G \le \sum_{y = 0}\ell\big(\eta_i^{\text{low}}, \zeta_i^{\text{high}}\big) + C(m) + \sum_k h_k\left\lvert\frac{\partial C(m)}{\partial w_k}\right\rvert \tag{171}$$

The bound approaches $G(m)$ as the box shrinks. So the search of section 13 works as before: it starts from a box around all $v$ with $\lvert v\rvert \le \sqrt{2(\bar\ell - G + 40)}$, leaves out every box whose bound is 40 below the best value found, and halves the others until no side is longer than $2/\sqrt{N_k}$.
**No peak that matters can be missed.** $N_k$ and the steps are

$$N_k = (K'K)_{kk} + \sum_i\left[\lvert\ell_{11}\rvert(K'\bar p_i)_k^2 + \lvert\ell_{22}\rvert(K'\bar q_i)_k^2\right], \qquad h_k = 0.9\,\min\Big(\min_{\text{boxes}}\frac{1}{\sqrt{N_k}},\; \min_i\frac{1}{\lvert(K'\bar p_i)_k\rvert},\; \min_i\frac{1}{\lvert(K'\bar q_i)_k\rvert}\Big) \tag{172}$$

The sum over the grid is compared with the sum over the centers of its cells, as in (51), and the steps are made smaller until the two agree to $2 \times 10^{-8}$. The average of the two is used.

It was tried on 2,000 random groups of 1 to 119 rows, both count distributions, standard deviations of 0.05 to 1.5 and any correlation. Half of them are hard on purpose: many zeros and a few large counts. The reference is a finer grid at other places, over a wider range.

| Random effects | Largest error of $\log L_j$, first grid alone | Largest error, rule above | Typical points | Most points |
| --- | --- | --- | --- | --- |
| Intercept and slope of the count | $2 \times 10^{-5}$ | $1 \times 10^{-8}$ | 1,200–1,600 | 9,100 |
| Intercept and slope of the extra zeros | $7 \times 10^{-8}$ | $3 \times 10^{-9}$ | 800–1,200 | 8,600 |
| Intercept and slope of the count, intercept of the extra zeros | $6 \times 10^{-8}$ | $3 \times 10^{-12}$ | 23,000–41,000 | 605,000 |
| Intercept of the count, intercept and slope of the extra zeros | $8 \times 10^{-8}$ | $1 \times 10^{-9}$ | 19,000–33,000 | 409,000 |
| Intercept and two slopes of the count | $5 \times 10^{-7}$ | $1 \times 10^{-9}$ | 19,000–37,000 | 395,000 |

All 2,000 settled. With two random effects a fit should take seconds. With three it can take minutes, because each group needs 20 to 30 times as many points.

**The limit of three** is that of section 3, counted over both parts. A third random effect needs 20 to 30 times as many points as two.

### Starting values, and when a variance is zero

The climb starts from the ordinary zero-inflated model with $\sigma_k = 0.5$ and $1.2$ in the units of section 3, and from every model with one random effect fewer. Correlated effects also start from the independent ones. The highest maximum is kept, and the user is **warned** when two starting points end in different maxima, as in section 13.

(54) and (55) hold in each part, with $\ell_1$, $\ell_{11}$ and $u$ in the count part and $\ell_2$, $\ell_{22}$ and $w$ in the extra-zero part:

$$T_c = \sum_j\left[\Big(\sum_i\ell_1u_i\Big)\Big(\sum_i\ell_1u_i\Big)' + \sum_i\ell_{11}u_iu_i'\right], \qquad T_z = \sum_j\left[\Big(\sum_i\ell_2w_i\Big)\Big(\sum_i\ell_2w_i\Big)' + \sum_i\ell_{22}w_iw_i'\right] \tag{173}$$

A model with a standard deviation of 0, a correlation of ±1, $\alpha \to 0$ or no extra zeros is not shown, and the user is told which simpler model to fit, as in sections 3 and 13.

### Tests

Those of section 3, within each part. For a slope that is correlated with $q$ other random effects **of the same part**, the statistic is compared with an equal mixture of $\chi^2_q$ and $\chi^2_{q + 1}$. If two or more random effects are removed, (64) gives "p at most".

### Limits of what the data can tell

The limits of sections 3 and 13 hold together: a slope needs variables that vary within the groups, and the extra zeros are seen only indirectly.

- **A random slope in the extra-zero part asks much of the data.** The app never sees which zeros are extra ones, so each group tells little about its own effect there. The study below shows it.
- **Every group is all zeros or has none**, with a random intercept in the extra-zero part: refused, as in section 13.

**How much data slopes need.** 100 simulated data sets for each line, zero-inflated Poisson, 15 rows in each group. True values: standard deviations of 0.5 and 0.3 for the intercept and slope of the count, 1 and 0.7 for those of the extra zeros, and a correlation of 0.4 within a part. Each cell has the mean estimate and how often the 95% interval covers the truth.

| Random effects | Groups | With an estimate | Coefficients: intervals cover | Count: intercept | Slope | Correlation | Extra zeros: intercept | Slope | Correlation |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Count: intercept and slope | 20 | 97 of 100 | 93% to 96% | 0.48; 94% | 0.28; 93% | 0.44; 99% | – | – | – |
| Count: intercept and slope | 50 | 99 of 100 | 92% to 97% | 0.49; 100% | 0.29; 93% | 0.42; 96% | – | – | – |
| Count: intercept and slope | 100 | 100 of 100 | 93% to 99% | 0.49; 87% | 0.29; 94% | 0.41; 97% | – | – | – |
| Extra zeros: intercept and slope | 20 | 82 of 100 | 89% to 95% | – | – | – | 0.96; 99% | 0.73; 96% | 0.36; 100% |
| Extra zeros: intercept and slope | 50 | 95 of 100 | 88% to 95% | – | – | – | 0.97; 98% | 0.71; 94% | 0.39; 97% |
| Extra zeros: intercept and slope | 100 | 100 of 100 | 96% to 98% | – | – | – | 1.00; 97% | 0.70; 97% | 0.38; 96% |
| Count: intercept and slope; extra zeros: intercept | 20 | 94 of 100 | 91% to 98% | 0.47; 99% | 0.28; 98% | 0.40; 97% | 0.98; 97% | – | – |
| Count: intercept and slope; extra zeros: intercept | 50 | 100 of 100 | 90% to 99% | 0.49; 91% | 0.29; 96% | 0.43; 99% | 0.96; 98% | – | – |
| Count: intercept and slope; extra zeros: intercept | 100 | 100 of 100 | 94% to 97% | 0.50; 95% | 0.30; 97% | 0.40; 93% | 0.98; 96% | – | – |
| Count: intercept; extra zeros: intercept and slope | 20 | 83 of 100 | 92% to 99% | 0.48; 96% | – | – | 1.00; 98% | 0.69; 98% | 0.40; 100% |
| Count: intercept; extra zeros: intercept and slope | 50 | 98 of 100 | 92% to 99% | 0.49; 95% | – | – | 1.02; 97% | 0.71; 99% | 0.43; 99% |
| Count: intercept; extra zeros: intercept and slope | 100 | 100 of 100 | 93% to 99% | 0.50; 97% | – | – | 1.01; 95% | 0.72; 95% | 0.42; 99% |

- The other data sets have their highest point at a standard deviation of 0 or a correlation of ±1, where the app would suggest a simpler model.
- **Slopes of the count** can be estimated well even with 20 groups. **Slopes of the extra zeros** gave no estimate in 17 or 18 of 100 data sets with 20 groups and in 2 to 5 with 50. The warning below 20 groups stays, and for a random slope of the extra zeros the app warns below 50.
- Two starting points ended in different maxima in 5 of the 1,200 data sets, so several starting points and the warning are needed.

### What is reported

Standard deviations and correlations of each part follow (52) and (53), and group effects are $E_j[\Gamma_c v_1]$ and $E_j[\Gamma_z v_2]$.

**Averages over groups**, for a row from a group not yet seen. $M = M(\zeta, s_z)$ is the averaged logistic function of (57):

$$m = E[Y] = (1 - M)\,E, \qquad E = e^{\eta + s_c^2/2} \tag{174}$$

The derivatives of $\log m$, with $a_{km}$ from (52):

$$\frac{\partial}{\partial b} = x, \qquad \frac{\partial}{\partial g} = -\frac{M'}{1 - M}z, \qquad \frac{\partial}{\partial\theta^c_{km}} = a_{km}u_kp_m, \qquad \frac{\partial}{\partial\theta^z_{km}} = -\frac{M''}{1 - M}a_{km}w_kq_m \tag{175}$$

A variable can act in four ways: through its coefficient and its random slope in each part. With $b_k$ and $g_k$ its coefficients, $\kappa_c = (\Sigma_cu)_k$ and $\kappa_z = (\Sigma_zw)_k$, each 0 where the variable has none, and $B = b_k + \kappa_c$:

$$A_k = \frac{\partial m}{\partial x_k} = E\left[(1 - M)B - M'g_k - M''\kappa_z\right] \tag{176}$$

$$\begin{aligned}
\frac{\partial A_k}{\partial b_l} &= A_kx_l + 1_{[l = k]}E(1 - M) \\
\frac{\partial A_k}{\partial g_l} &= -E\left(M'B + M''g_k + M'''\kappa_z\right)z_l - 1_{[l = k]}EM' \\
\frac{\partial A_k}{\partial\theta^c_{lm}} &= a_{lm}\left[A_ku_lp_m + E(1 - M)\left(1_{[l = k]}p_m + \gamma^c_{km}u_l\right)\right] \\
\frac{\partial A_k}{\partial\theta^z_{lm}} &= -a_{lm}E\left[\left(M''B + M'''g_k + M''''\kappa_z\right)w_lq_m + M''\left(1_{[l = k]}q_m + \gamma^z_{km}w_l\right)\right]
\end{aligned} \tag{177}$$

For a category the difference of $m$ is used, where the indices and both spreads change. The chance of a zero is (160) with $s_c$ in place of $\sigma_c$.

**Ratios.** For a variable with a random slope in the count part, $e^{b_k}$ is the ratio in a group with the average slope, not the ratio over all groups together. For the other variables of the count part it is both.

### Not part of this section

- Correlations between the two parts. The data would have to show them through zeros whose kind is not known.
- Random parameters that are estimated by simulation, with other distributions or without groups.

### Checks

| Script | What it checks |
| --- | --- |
| [zero_inflated_slopes.py](../Validation/maths/zero_inflated_slopes.py) | 17 checks: the derivatives of the index (169); (57); (175) to (177) for a variable with a random slope in both parts, by SymPy; and that no point of 4,000 random boxes lies above the bound (171) |
| [zero_inflated_slopes.R](../Validation/maths/zero_inflated_slopes.R) | 22 comparisons: the gradient and Hessian of (170) with `numDeriv` for eight models of one to three random effects; (173); (174) by a double integral; (175) to (177) |
| [zero_inflated_slopes_grid.py](../Validation/maths/zero_inflated_slopes_grid.py) | The table under *Integration* |
| [zero_inflated_slopes_fits.py](../Validation/maths/zero_inflated_slopes_fits.py) | The table under *Limits of what the data can tell* |

**Against R and Python.** Eight models with [clinic_visits.csv](../Validation/data/clinic_visits.csv), 1,297 simulated rows in 80 clinics: Poisson and NB2, each with an intercept and a slope in the count part, in the extra-zero part, and with three random effects over both parts; and Poisson with a slope in each part and with independent effects. The scripts [validate_zero_inflated_slopes.R](../Validation/validate_zero_inflated_slopes.R) and [validate_zero_inflated_slopes.py](../Validation/validate_zero_inflated_slopes.py) are written separately and integrate in their own way. All 653 quantities agree within $10^{-6}$, with both optimizers and both linear algebra libraries.

**Study with the app's own code** (`oas-study inflated-slopes`): 200 data sets for each line. True values: $\sigma = 0.5$ and 0.3 for the intercept and slope of the count, 1 and 0.7 for those of the extra zeros, and correlations of 0.4. Groups have 8 to 24 rows, or 15 to 45 where there are 12. The last three columns are the mean estimate and how often the 95% intervals contain the truth.

| Data | Groups | With an estimate | Coefficients: intervals cover | Intercept | Slope | Correlation |
| --- | --- | --- | --- | --- | --- | --- |
| Poisson, count: intercept and slope | 50 | 199 of 200 | 92.5% to 96.5% | 0.485; 94.0% | 0.285; 92.0% | 0.42; 97.0% |
| Poisson, count: intercept and slope | 12 | 181 of 200 | 87.8% to 95.6% | 0.444; 89.5% | 0.279; 98.3% | 0.44; 99.4% |
| NB2, count: intercept and slope | 50 | 186 of 200 | 91.4% to 97.3% | 0.480; 93.5% | 0.299; 97.3% | 0.42; 95.2% |
| Poisson, extra zeros: intercept and slope | 100 | 199 of 200 | 93.5% to 97.5% | 0.999; 93.5% | 0.684; 96.0% | 0.40; 97.0% |
| Poisson, extra zeros: intercept and slope | 50 | 196 of 200 | 91.3% to 97.4% | 1.006; 97.4% | 0.694; 95.9% | 0.42; 97.4% |
| NB2, extra zeros: intercept and slope | 100 | 200 of 200 | 94.0% to 96.5% | 0.994; 94.0% | 0.692; 98.0% | 0.42; 98.0% |
| Poisson, a slope in each part, no intercepts | 100 | 200 of 200 | 92.0% to 98.5% | – | count 0.298; 94.0%, extra zeros 0.689; 95.5% | – |
| Poisson, count: intercept and slope; extra zeros: intercept | 50 | 200 of 200 | 94.5% to 95.5% | count 0.484; 91.5%, extra zeros 0.981; 96.5% | 0.293; 96.0% | 0.42; 93.0% |

With 12 groups the standard deviations are too small and some intervals too narrow, as in section 13, and the app warns. When the slopes did not differ, the test found a difference in 5.0% of 200 data sets, and most of those fits ended on the boundary, which the app reports. No fit warned of several solutions.

**Against the package `GLMMadaptive`.** It integrates with adaptive Gauss–Hermite points, and has the same model where each part has at most one random effect or only the count part has them. The app's results for the same data:

| Random effects | Counts | Points in each direction | Log-likelihood, app | Log-likelihood, package | Largest difference of an estimate |
| --- | --- | --- | --- | --- | --- |
| Intercept and slope of the count | Poisson | 21 | −2710.609498 | −2710.609498 | 0.0002 of a standard error |
| Intercept and slope of the count | NB2 | 21 | −2586.323178 | −2586.323181 | 0.0001 of a standard error |
| A slope in each part | Poisson | 7 | −3003.450387 | −3003.450004 | 0.002 of a standard error |
| A slope in each part | Poisson | 11 | −3003.450387 | −3003.450392 | 0.001 of a standard error |
| A slope in each part | Poisson | 15 | −3003.450387 | −3003.450387 | 0.0004 of a standard error |

Standard errors of the coefficients agree within 0.1%. More points bring the package closer to the app.

**Against `glmmTMB`**, which has all these models but uses the Laplace approximation, one point for each group:

| Random effects | Counts | Log-likelihood, app | Log-likelihood, package | Largest difference of an estimate |
| --- | --- | --- | --- | --- |
| Intercept and slope of the count | Poisson | −2710.609 | −2711.099 | 0.20 of a standard error |
| Intercept and slope of the count | NB2 | −2586.323 | −2586.976 | 0.05 of a standard error |
| Intercept and slope of the extra zeros | Poisson | −3430.945 | −3432.812 | 0.44 of a standard error |
| Intercept and slope of the extra zeros | NB2 | −2656.435 | −2660.050 | 1.1 standard errors |
| Intercept of the count, intercept and slope of the extra zeros | Poisson | −2910.970 | −2913.496 | 0.61 of a standard error |

A group tells little about its extra zeros, so its integral is far from the shape that the approximation assumes. The script is [packages_zero_inflated.R](../Validation/packages_zero_inflated.R).

### References

- Rabe-Hesketh et al. (2002) is listed in section 1, and Lambert (1992), Greene (1994) and Lee et al. (2006) in section 13.

## 16. Zero-inflated counts with random parameters

Section 5 lets coefficients differ between observations, or between the units of a panel. Here this is done for the count part of the zero-inflated Poisson and negative binomial models: rain may reduce the number of visitors a lot for some rows and little for others, while some rows are zero for another reason.
The section joins sections 5, 6, 10 and 13. Only what is new is written out.

**Sources.** The rows are those of Lambert (1992) and Greene (1994), as in section 13. Random coefficients and the simulated likelihood are those of Train (2009) and Sarrias (2016), as in section 5, and the placed draws those of section 10. Joining them, (179) to (182) are worked out here, not taken from a paper.

### Model

$$\eta_i = x_i'b + o_i + \sum_{k=1}^{K}z_{ik}\,\beta_k(w_{uk}), \qquad \zeta_i = t_i'g \tag{178}$$

| Symbol | Meaning |
| --- | --- |
| $\eta_i$ | Index of the count: (81), with the four distributions of section 5, or with correlated coefficients (104) |
| $t_i$, $g$ | Variables of the extra-zero part, and their coefficients. They are the same for every unit |
| $u$, $w_u$, $R$ | Units, random terms and number of draws, as in section 5 |

The likelihood is (82) and its simulated form (83), with the row log-likelihoods (148) and (149). A variable with a random coefficient may also be in the extra-zero part, where its coefficient is an ordinary one.

### Gradient and Hessian

$\zeta$ does not depend on the draw, so $g$ enters a row in the same way as $r$ does. Section 5 therefore applies with $(g, r)$ in the place of $r$. In (88), with the derivatives (150):

$$\partial_g\ell = \ell_2\,t, \quad \partial_g\ell' = \ell_{12}\,t, \quad \partial^2_{gg}\ell = \ell_{22}\,tt', \quad \partial^2_{gr}\ell = \ell_{23}\,t, \qquad \ell' = \ell_1, \quad \ell'' = \ell_{11}, \quad \partial_r\ell = \ell_3, \quad \partial_r\ell' = \ell_{13}, \quad \partial^2_{rr}\ell = \ell_{33} \tag{179}$$

(89) follows unchanged, and with correlated coefficients so does (106).

**One row for each unit.** The draws can then be averaged before the extra zeros are added:

$$\tilde L_i = \pi_i\,[y_i = 0] + (1 - \pi_i)\,\frac1R\sum_{r=1}^{R}f\big(y_i \mid \eta_i(w_{ir})\big) \tag{180}$$

so the model is an ordinary zero-inflated one, whose count distribution is the simulated one of section 5.

### Draws

**Placed draws.** (121) to (123), (125) and (126) hold as they are. In the curvature (124), $-\ell_{11}$ takes the place of $-\ell''$. For a zero, $\ell_{11}$ can be positive, see (150), and then counts as 0, as section 10 already says. So

$$H_u = I + \sum_{i \in S_u}\max(0, -\ell_{11,i})\,J_iJ_i' \tag{181}$$

is positive definite. A unit with many zeros and a few large counts can have two peaks, see section 13. The places are found around one of them. The quarter of the draws that stays, and the two renewals (125) with all draws, are what covers the other.

**The draws of section 5 are often not enough.** Root mean square error of $\log\tilde L$ at the true parameters, 100 units with ten rows, three data sets for each line, normal coefficients. The reference is an even grid, refined until it settles, for one and two random coefficients, and 32,768 placed draws with another scrambling for three. The hard data have standard deviations three times as large and counts up to 160,000:

| Data | Counts | Random coefficients | Halton, $R = 500$ | Halton, 2,000 | Placed, 512 | Placed, 1,024 |
| --- | --- | --- | --- | --- | --- | --- |
| Usual | Poisson | 1 | 0.444 | 0.013 | 0.001 | 0.001 |
| Usual | Poisson | 2 | 1.528 | 0.492 | 0.013 | 0.005 |
| Usual | Poisson | 3 | 0.607 | 0.201 | 0.012 | 0.009 |
| Usual | NB2 | 1 | 0.310 | 0.136 | 0.000 | 0.000 |
| Usual | NB2 | 2 | 0.129 | 0.011 | 0.011 | 0.003 |
| Usual | NB2 | 3 | 0.475 | 0.079 | 0.018 | 0.003 |
| Hard | Poisson | 1 | 46 | 20 | 0.005 | 0.001 |
| Hard | Poisson | 2 | 1,903 | 277 | 0.006 | 0.007 |
| Hard | Poisson | 3 | 1,729 | 605 | 0.026 | 0.014 |
| Hard | NB2 | 1 | 0.098 | 0.015 | 0.004 | 0.002 |
| Hard | NB2 | 2 | 3.261 | 0.160 | 0.017 | 0.001 |
| Hard | NB2 | 3 | 5.491 | 1.824 | 0.059 | 0.015 |

With Halton draws the smallest number of effective draws (103) was 17 in the best of these cases and 1 or 2 in most. With 512 placed draws it was never below 275.

**So these models use placed draws unless the user chooses otherwise**: 512 with up to five random coefficients, and 1,024 with more, as in section 10. This holds with and without a panel variable. Halton draws can still be chosen, with the warning of section 5. The limits stay: ten random coefficients, and more than five only with a panel variable.

### When something vanishes

(90) holds with $\ell_1$ and $\ell_{11}$ of (150). As in sections 5 and 13, a result on the boundary is not shown and the user is told which simpler model to fit: without that random coefficient ($\sigma_k = 0$), zero-inflated Poisson ($\alpha \to 0$), or the count model of section 5 without extra zeros ($\pi \to 0$).

The climb starts as in section 5, from the ordinary zero-inflated model with all the starting points the app already uses for it, and also from the count model with the same random coefficients and few extra zeros ($g_0 = -3$).

### Tests

Those of sections 5 and 6. A variable of the extra-zero part is tested with $\chi^2$, as in section 13. If a variable is in both parts, each part has its own test. There is no test of whether extra zeros exist, for the reason given in section 13.

### Limits of what the data can tell

- **Without a panel variable, a random constant** makes the count part a mixture of its own: Poisson–lognormal instead of Poisson. That is allowed. For the negative binomial it adds a second term for the same extra variation, so the app warns, as in section 5.
- **Extra zeros and random coefficients both give zeros.** A strongly negative coefficient in some rows makes zeros too. The two are told apart by the positive counts, and by the variables.
- (109) and the refusals that follow from it hold for the count part. Those of section 5 for a normal error do not arise.
- The warnings about few units, few effective draws (103) and a badly determined $\sigma_k$ stay.

**How well they are estimated.** 100 simulated data sets for each line: 1,500 single rows, 100 units with ten rows, or 20 units with twenty. Normal coefficients of the constant ($\sigma = 0.5$), a number (0.4) and a yes/no variable (0.4), as listed, and $\alpha = 0.5$ for NB2. The last columns have the mean estimate of each $\sigma$ and how often its 95% limits contain the truth, and the mean standard error of $\log\sigma$ divided by the spread of its estimates, which should be 1:

| Counts | Random coefficients | Draws | With an estimate | Coefficients: limits cover | $\sigma$, in the order listed | Standard error / spread |
| --- | --- | --- | --- | --- | --- | --- |
| Poisson | Single rows, number | 500 Halton | 100 | 92% to 97% | 0.40; 88% | 0.91 |
| Poisson | Single rows, number | 512 placed | 100 | 93% to 97% | 0.40; 95% | 1.01 |
| NB2 | Single rows, number | 500 Halton | 100 | 90% to 96% | 0.40; 97% | 0.72 |
| Poisson | Single rows, constant and number | 500 Halton | 100 | 86% to 95% | 0.49; 90%, 0.41; 72% | 0.82, 0.51 |
| Poisson | Single rows, constant and number | 512 placed | 100 | 91% to 96% | 0.49; 95%, 0.40; 92% | 0.93, 0.83 |
| NB2 | Single rows, constant | 500 Halton | 93 | 90% to 98% | 0.47; 98% | 0.85 |
| Poisson | 100 units, constant and number | 500 Halton | 100 | 89% to 97% | 0.51; 79%, 0.41; 77% | 0.67, 0.60 |
| Poisson | 100 units, constant and number | 512 placed | 100 | 93% to 98% | 0.50; 95%, 0.40; 98% | 1.00, 1.09 |
| NB2 | 100 units, constant and number | 500 Halton | 100 | 94% to 95% | 0.49; 96%, 0.39; 99% | 0.93, 0.96 |
| NB2 | 100 units, constant and number | 512 placed | 100 | 94% to 96% | 0.49; 96%, 0.39; 100% | 0.93, 0.97 |
| Poisson | 100 units, all three | 512 placed | 100 | 93% to 99% | 0.50; 97%, 0.39; 94%, 0.39; 98% | 1.00, 1.00, 1.00 |
| Poisson | 20 units, constant and number | 512 placed | 100 | 90% to 97% | 0.48; 92%, 0.37; 93% | 0.84, 0.80 |

- **With Halton draws the intervals for Poisson are too narrow**: those of $\sigma$ contained the truth in only 72% to 90% of the data sets. With placed draws it was 92% to 98%.
- NB2 with a random constant and single rows gave no estimate in 7 of 100 data sets, and in others $\alpha$ was hardly determined, with a standard error of $\log\alpha$ up to 6.6. That is the overlap named above.
- With 20 units the standard errors of $\sigma$ are about a fifth too small. The app warns, as in section 5.
- In a few data sets one unit kept only 2 effective draws even with placed draws. The warning of section 5 below 15 covers this.

**No random coefficients in the extra-zero part.** Without a panel variable they cannot be told from ordinary ones. If $\zeta_i = t_i'g + s_iv$ with a random term $v$ that is independent of the count part, then

$$P(y_i) = \bar\pi_i\,[y_i = 0] + (1 - \bar\pi_i)\,f(y_i), \qquad \bar\pi_i = E_v[\pi(\zeta_i)] \tag{182}$$

Only the average chance $\bar\pi_i$ appears. It is another S-shaped curve in $t_i'g$, so $s_i$ rests on the small difference between two such curves, as in (93), and for zeros of which nobody knows whether they are extra ones. With several rows for each unit, random slopes of the extra zeros are possible, and section 15 has them with exact integration.

### What is reported

The random coefficients are described by (94) to (97), and with correlations by (107) and (108). $e^{b_k}$ is a ratio of expected counts among rows that are not extra zeros, for a unit with the average coefficient.

**Averages over the random coefficients**, with $D$ the draws of (98) and

$$E = \frac{1}{\lvert D\rvert}\sum_{w \in D}e^{\eta(w)}, \qquad B_k = \frac{1}{\lvert D\rvert}\sum_{w \in D}e^{\eta(w)}\beta_k(w)$$

the expected count, and the derivatives of its logarithm in the parameters $\theta_c$ of the count part and in $g$, are

$$m = (1 - \pi)E, \qquad \frac{\partial\log m}{\partial\theta_c} = \frac{1}{\lvert D\rvert E}\sum_{w \in D}e^{\eta}\omega, \qquad \frac{\partial\log m}{\partial g} = -\pi\,t \tag{183}$$

**Average marginal effects** of a variable that may be in both parts, with $g_k$ its coefficient in the extra-zero part (0 if it is not there):

$$A_k = \frac{\partial m}{\partial x_k} = (1 - \pi)\left(B_k - \pi g_kE\right) \tag{184}$$

$$\begin{aligned}
\frac{\partial A_k}{\partial\theta_c} &= (1 - \pi)\,\frac{1}{\lvert D\rvert}\sum_{w \in D}e^{\eta}\left[\left(\beta_k(w) - \pi g_k\right)\omega + \frac{\partial\beta_k(w)}{\partial\theta_c}\right] \\
\frac{\partial A_k}{\partial g_l} &= -\pi(1 - \pi)\left[t_l\left(B_k + (1 - 2\pi)g_kE\right) + [l = k]\,E\right]
\end{aligned} \tag{185}$$

For a category the difference of $m$ is used. The chance of each count, for the chart of observed and expected counts, is

$$P(Y = y) = \pi\,[y = 0] + (1 - \pi)\,\frac{1}{\lvert D\rvert}\sum_{w \in D}f\big(y \mid \eta(w)\big) \tag{186}$$

(100) still holds: with a lognormal coefficient and $q_kz_k > 0$ the expected count is infinite, and the app leaves out marginal effects, expected counts and predictions.

### Not part of this section

- Random coefficients in the extra-zero part, for the reason above.
- Means or variances of the coefficients that depend on other variables, as in section 5.

### Checks

| Script | What it checks |
| --- | --- |
| [zero_inflated_parameters.py](../Validation/maths/zero_inflated_parameters.py) | 38 checks with SymPy: (179), (180) and (183) to (185), for both count distributions and for normal and lognormal coefficients |
| [zero_inflated_parameters.R](../Validation/maths/zero_inflated_parameters.R) | 30 comparisons: the gradient and Hessian (89) with (179) by `numDeriv` for both count distributions, with single rows and a panel, all four distributions, and three correlated coefficients; (183) to (182); and (90) |
| [zero_inflated_parameters_fits.py](../Validation/maths/zero_inflated_parameters_fits.py) | The tables of this section |

**Against exact integration and the package `GLMMadaptive`.** No R or Python package was found that fits these models with simulated random parameters: `flexCountReg` has random parameters, but not with extra zeros. With normal coefficients and a panel variable, though, the model is that of section 15 with random effects in the count part only, for which the exact fit is known. For the correlated one, `GLMMadaptive` gives the same log-likelihood as section 15, −2710.609498. The data are [clinic_visits.csv](../Validation/data/clinic_visits.csv), with a random constant and a random coefficient of *age_score*:

| Coefficients | Draws | $\log\tilde L$ | Exact | Difference |
| --- | --- | --- | --- | --- |
| Independent | 500 Halton | −2707.5681 | −2711.2263 | +3.6581 |
| Independent | 5,000 Halton | −2711.3188 | −2711.2263 | −0.0925 |
| Independent | 512 placed | −2711.2428 | −2711.2263 | −0.0165 |
| Independent | 4,096 placed | −2711.2278 | −2711.2263 | −0.0016 |
| Correlated | 500 Halton | −2707.5287 | −2710.6095 | +3.0808 |
| Correlated | 5,000 Halton | −2710.6059 | −2710.6095 | +0.0036 |
| Correlated | 512 placed | −2710.6253 | −2710.6095 | −0.0158 |
| Correlated | 4,096 placed | −2710.6097 | −2710.6095 | −0.0002 |

With 500 Halton draws the standard errors of $\log\sigma$ are also only about half of the right size (0.051 and 0.052 instead of 0.094 and 0.104 with independent coefficients).

**Against R and Python.** Nine models with the same data: ZIP and NB2 with a random constant and a random coefficient of *age_score*, independent and correlated, with placed draws; ZIP with a uniform constant, a triangular and a lognormal coefficient; ZIP and NB2 with single rows; and ZIP and NB2 with 500 Halton draws, one of them without variables for the extra zeros. The scripts [validate_random.R](../Validation/validate_random.R) and [validate_zero_inflated_parameters.py](../Validation/validate_zero_inflated_parameters.py) build the same draws and are written separately. All 651 quantities agree within $10^{-6}$ in all three programs, with both optimizers and both linear algebra backends; the largest difference between R and Python is $4 \times 10^{-10}$.

**Study with the app's own code** (`oas-study inflated-parameters`): 100 data sets for each line, ten rows for each unit, and a random constant ($\sigma = 0.5$) and a random coefficient of a number ($\sigma = 0.4$), 500 Halton or 512 placed draws. The last three columns are how often the 95% limits contain the truth:

| Counts | Units | Draws | Fitted | Coefficients | $\sigma$ of the constant | $\sigma$ of the number |
| --- | --- | --- | --- | --- | --- | --- |
| Poisson | 100 | Placed | 100 | 91% to 96% | 95% | 97% |
| NB2 | 100 | Placed | 100 | 94% to 97% | 98% | 99% |
| Poisson | 100 | Halton | 100 | 86% to 100% | 80% | 80% |
| Poisson | 20 | Placed | 99 | 93% to 96% | 95% | 95% |

The mean estimates of the coefficients are within 0.04 of the truth, and those of the standard deviations within 0.02, or 0.04 with 20 units. With placed draws no fit was warned about too few draws, and with Halton draws 43 of 100 were. This is why the app starts with placed draws for these models. When the coefficient does not differ, the test finds a difference in 4% of the data sets, and in 60 of 100 the app says that the coefficient can be fixed.

With Halton draws these models have many false peaks. In one of the nine, R and Python first stopped at a lower peak than the app, and the app at a lower one in the test of a variable. All three now start from more places, and agree. With placed draws none of them differed.

### References

- Train (2009) and Sarrias (2016) are listed in section 5, and Lambert (1992) and Greene (1994) in section 13.

## 17. Conway–Maxwell–Poisson counts with random slopes

Section 14 lets the groups differ in the expected count. Here the effect of a variable can differ too. This section joins sections 14 and 15, and only what is new is written out.

**Sources.** The distribution is that of Huang (2017), as in section 14, and the random part that of section 3 (Rabe-Hesketh, Skrondal & Pickles, 2002). Joining them, the bound (188) and the rule below are worked out here, not taken from a paper.

### Model

$$\eta_{ij} = x_{ij}'b + o_{ij} + u_{ij}'\Gamma v_j, \qquad \zeta_{ij} = z_{ij}'g, \qquad v_j \sim N(0, I_d), \qquad y_{ij} \sim \text{CMP}(e^{\eta_{ij}}, e^{\zeta_{ij}})$$

$u$, $\Gamma$ and $d \le 3$ are those of (44), and $b$, $g$ and the distribution those of (161). The dispersion has no random effects. With $u = 1$ this is section 14, and with $\nu = 1$ it is the Poisson model of section 3.

### Gradient and Hessian

$\theta = (b, g, \theta_\Gamma)$ with the entries of $\Gamma$ in the order of (44). (151) and (152) hold with the derivatives (163) of one row and

$$w_1 = (x, 0, \partial\eta/\partial\theta_\Gamma), \qquad w_2 = (0, z, 0) \tag{187}$$

where $\partial\eta/\partial\theta_\Gamma$ is (46). The diagonal term of (151) has the score of every $\lambda$ in its place.

### Integration

The search is that of section 15, in the coordinates $v = Kw$ with $KK' = (I_d + \sum_i\nu_i\mu_ip_ip_i')^{-1}$ at a peak, where $p_i = \Gamma'u_i$. As in (165), $\nu\mu$ stands for the size of the second derivative without its narrow peaks. A row is not concave in $\eta$, but by (164) it has one peak, at $\eta = \log y$. In a box with center $m$ and half sides $h_k$, the index of row $i$ lies in $[\eta_i^-, \eta_i^+] = \eta_i(m) \pm \sum_kh_k\lvert(K'p_i)_k\rvert$. So

$$G \le \sum_i\ell_i\big(\min(\max(\log y_i, \eta_i^-), \eta_i^+)\big) - \tfrac12\lvert Km\rvert^2 + \sum_kh_k\lvert(K'Km)_k\rvert \tag{188}$$

with $\ell_i$ at the lower end for $y_i = 0$. The last two terms are the tangent plane of the normal density. The sizes for the boxes and the steps are

$$N_k = (K'K)_{kk} + \sum_i\nu_i\mu_i(K'p_i)_k^2, \qquad h_k = 0.9\,\min\Big(\min_{\text{boxes}}\frac{1}{\sqrt{N_k}},\; \min_i\frac{1}{\lvert(K'p_i)_k\rvert}\Big) \tag{189}$$

**Two grids that differ in every direction.** The sum over the grid is compared with that over a second grid, and the steps are made smaller until both agree to $2 \times 10^{-8}$. In section 15 the second grid lies at the centers of the cells of the first. For CMP counts that is not enough. A narrow ridge that runs diagonally to the grid gives an error that is the same in both, and one group with values of $\nu$ from 0.4 to 9 was wrong by $2 \times 10^{-5}$ although the two sums agreed to $10^{-15}$. So the second grid is moved by 1/2, 1/4 and 1/8 of a step in the three directions.

**The slopes must settle too.** For a large $\nu$ the variance almost vanishes where $\mu$ is a whole number, and $\ell_1$ has narrow peaks there that hardly show in $\ell$. If a group has a row with $\nu > 4$, the averages of the first derivatives of the two grids are also compared, to $3 \times 10^{-6}$, as long as a grid has fewer than 100,000 points.

It was tried on random groups of 1 to 79 rows with three different $\nu$ in each group, standard deviations up to 1.5 and any correlation, half of them hard on purpose. The reference is a finer grid at other places, over a wider range. 60 groups for each line:

| Random effects | Dispersion | Largest error, first grid alone | Largest error, rule above | Points: middle, largest |
| --- | --- | --- | --- | --- |
| 2 | $\nu$ 0.1 to 1 | $1 \times 10^{-10}$ | $4 \times 10^{-11}$ | 2,000; 14,000 |
| 2 | $\nu$ 1 to 5 | $3 \times 10^{-10}$ | $3 \times 10^{-10}$ | 2,200; 7,900 |
| 2 | $\nu$ 5 to 10 | $9 \times 10^{-6}$ | $5 \times 10^{-9}$ | 2,600; 18,000 |
| 3 | $\nu$ 0.1 to 1 | $6 \times 10^{-10}$ | $4 \times 10^{-10}$ | 51,000; 385,000 |
| 3 | $\nu$ 1 to 5 | $1 \times 10^{-10}$ | $7 \times 10^{-11}$ | 70,000; 520,000 |
| 3 | $\nu$ 5 to 10 | $2 \times 10^{-5}$ | $1 \times 10^{-7}$ | 96,000; 1,822,000 |

All 360 settled.

**Cost.** Where many rows have a $\nu$ of their own, making the series of section 14 for each of them would take most of the time. $\tau$, $\log Z$ and the moments are smooth in $\log\nu$ too. So the app keeps them as Chebyshev series in both $\eta$ and $\log\nu$, with 16 terms each, and reads off the series of every $\nu$. They depend on neither the data nor the parameters, and all fits share them. At 300,000 places they agree with direct sums to $10^{-10}$.

### Starting values, and when a variance is zero

As in section 15, one random effect after another, but with standard deviations of 0.5 and 1.2 and the short steps of section 14. Where the model without random effects has no estimate because $\nu \to 0$, the search starts from the Poisson model. If the estimate has a standard deviation of 0 or a correlation of ±1, the user is told which simpler model to fit.

### Tests, and what is reported

The tests are those of section 3 for the random effects and those of section 14 for the dispersion, now with the same random effects in both models. The average over the groups is that of a log-linear model, $E[Y] = e^{\eta + u'\Gamma\Gamma'u/2}$, so marginal effects and predictions follow section 3 and do not depend on $\nu$. The chart of observed and expected counts averages the CMP probabilities over a normal index with variance $u'\Gamma\Gamma'u$.

### Checks

| Script | What it checks |
| --- | --- |
| [cmp_slopes.py](../Validation/maths/cmp_slopes.py) | No point of 1,800 random boxes lies above the bound (188); the gradient (151) with (187) against differences of the log-likelihood, to $3 \times 10^{-12}$ |
| [cmp_slopes_grid.py](../Validation/maths/cmp_slopes_grid.py) | The table under *Integration* |

**Against R and Python.** Six models with [kitchens.csv](../Validation/data/kitchens.csv), 408 simulated rows in 45 kitchens: counts that vary less and more than Poisson, correlated and independent effects, a slope without an intercept, a dispersion that depends on a variable, and three random effects. The scripts [validate_cmp_slopes.R](../Validation/validate_cmp_slopes.R) and [validate_cmp_groups.py](../Validation/validate_cmp_groups.py) are written separately and integrate in their own way. All 443 quantities agree within $10^{-6}$, with both optimizers and both linear algebra libraries.

**Against `glmmTMB`**, which uses the Laplace approximation, with the script [packages_cmp_slopes.R](../Validation/packages_cmp_slopes.R):

| Model | Log-likelihood, app | Log-likelihood, package | Largest difference of a coefficient | Of a standard deviation |
| --- | --- | --- | --- | --- |
| Meals, correlated | −846.809 | −846.876 | 0.001 of a standard error | 0.008 of a standard error |
| Spills, correlated | −823.384 | −823.331 | 0.003 of a standard error | 0.02 of a standard error |
| Meals, independent | −848.436 | −848.510 | 0.001 of a standard error | 0.008 of a standard error |
| Spills, slope only | −862.040 | −861.964 | 0.002 of a standard error | 0.04 of a standard error |
| Meals, dispersion depends on a variable | −846.289 | −846.356 | 0.001 of a standard error | 0.008 of a standard error |

**Study with the app's own code** (`oas-study cmp-slopes`): 200 data sets for each line, 50 groups of 8 to 24 rows unless stated, $\sigma = 0.5$ for the intercept and 0.3 for the slope, correlation 0.4. The last four columns are how often the 95% limits contain the truth:

| Counts | Fitted | Coefficients | Dispersion | $\sigma$, intercept and slope | Correlation |
| --- | --- | --- | --- | --- | --- |
| $\nu = 2$ | 200 | 95% to 96% | 94% | 96%, 95% | 94% |
| $\nu = 0.5$ | 200 | 94% to 96% | 95% | 95%, 95% | 93% |
| $\nu = 2$, 12 groups | 200 | 80% to 94% | 94% | 90%, 93% | 89% |
| $\nu$ depends on a variable | 200 | 93% to 97% | 94%, 95% | 90%, 94% | 98% |

With 12 groups the coefficient of a variable that is the same for a whole group is covered in only 80%, so its interval is too narrow. The app warns about few groups. When the slopes do not differ, the test finds a difference in 1% of 200 data sets, and in 129 of them the app gives no estimate and names the simpler model. No fit was left without standard errors or had several solutions.

### References

- Huang (2017) is listed in section 14, and Rabe-Hesketh et al. (2002) in section 1.

## 18. Conway–Maxwell–Poisson counts with random parameters

Section 17 integrates exactly over up to three random effects of a group. Here coefficients are random parameters as in section 5: they can have other distributions than the normal, can belong to single rows, and there can be up to ten. The section joins sections 5, 6, 10 and 14, and only what is new is written out.

**Sources.** The distribution is that of Huang (2017), as in section 14, and the simulated likelihood that of Train (2009) and Sarrias (2016), as in section 5. Joining them, and the rule (190), are worked out here, not taken from a paper.

### Model

The index of the count is (178) without the extra zeros, and the dispersion is that of section 14:

$$\eta_i = x_i'b + o_i + \sum_{k=1}^{K}z_{ik}\,\beta_k(w_{uk}), \qquad \zeta_i = t_i'g, \qquad y_i \mid w_u \sim \text{CMP}(e^{\eta_i}, e^{\zeta_i})$$

$\zeta$ does not depend on the draw, so the gradient and Hessian are those of section 16: (179), now with the derivatives (163) of one row. The dispersion has no random coefficients.

### Draws

**Placing them.** (121) to (126) need the curvature of a row. For a large $\nu$ the second derivative $\ell_{11}$ has narrow peaks where $\mu$ passes a whole number, see section 14, and says little about the width of the row. In its place

$$H_u = I + \sum_{i \in S_u}\min\Big(\frac{\mu_i^2}{V_i},\; \max(1, \nu_i)\,\mu_i\Big)J_iJ_i' \tag{190}$$

is used, where $\mu^2/V$ is the expected value of $-\ell_{11}$. The likelihood itself does not depend on this choice, only how many draws fall where they count.

**The draws of section 5 are not enough**, as for the zero-inflated models. For [kitchens.csv](../Validation/data/kitchens.csv), against the exact integration of section 17:

| Model | Draws | $\log\tilde L$ | Exact |
| --- | --- | --- | --- |
| Spills, random constant | 500 Halton | −673.4388 | −673.4953 |
| Spills, random constant | 512 placed | −673.4963 | −673.4953 |
| Meals, constant and number | 2,000 Halton | −848.6670 | −848.4356 |
| Meals, constant and number | 512 placed | −848.4290 | −848.4356 |
| Meals, constant and number | 2,048 placed | −848.4358 | −848.4356 |

So these models also start with 512 placed draws, or 1,024 with more than five random coefficients. Halton draws can be chosen, with the warning of section 5.

### Starting values, and when something vanishes

The climb starts from the ordinary CMP model, and from the Poisson model with the same random coefficients and $\nu = 1$. If the ordinary model has no estimate because $\nu \to 0$, it starts from the Poisson model. No step changes a $\log\nu$ by more than 1, as in section 14. If $\nu \to 0$ in the model itself, there is no estimate and the user is told so. A random coefficient with $\sigma_k = 0$ is handled as in section 5.

### Tests, and what is reported

Those of sections 5 and 6, and those of section 14 for the dispersion: against Poisson, or against one $\nu$ for every row, with the same random coefficients in both models. Marginal effects and predictions follow section 5 and do not depend on $\nu$, except through the estimates. The chart of observed and expected counts averages the CMP probabilities over the draws.

Without a panel variable a random constant describes the same extra variation as $\nu$, in the other direction. The app warns, as in section 5.

### Checks

**Against R and Python.** Eight models with [kitchens.csv](../Validation/data/kitchens.csv): a random constant and a random coefficient of *demand_score*, independent and correlated, for counts that vary less and more than Poisson; a dispersion that depends on a variable; a uniform constant with a triangular coefficient; a lognormal coefficient; single rows; and 500 Halton draws. The scripts [validate_random.R](../Validation/validate_random.R) with [cmp_table.R](../Validation/cmp_table.R) and [validate_cmp_parameters.py](../Validation/validate_cmp_parameters.py) build the same draws and are written separately. All 531 quantities agree within $10^{-6}$ in all three programs, with both optimizers and both linear algebra libraries.

**Against packages.** With normal coefficients and a panel variable the model is that of section 17, which was compared with `glmmTMB`. The R package `flexCountReg` has the same distribution and can give every row its own coefficient. It averages over its own 500 Halton draws. The script is [packages_cmp_parameters.R](../Validation/packages_cmp_parameters.R):

| Meals, single rows | App, 512 placed draws | flexCountReg, 500 Halton draws | Difference in standard errors |
| --- | --- | --- | --- |
| Log-likelihood | −938.8035 | −938.8542 | |
| Constant | 1.0826 | 1.0826 | 0.000 |
| *helper* | 0.1407 | 0.1414 | 0.016 |
| *demand_score*, mean | 0.2182 | 0.2183 | 0.006 |
| *demand_score*, standard deviation | 0.2637 | 0.2642 | 0.013 |
| $\nu$ | 1.3960 | 1.3943 | 0.010 |

The standard errors differ by less than 1%.

**Study with the app's own code** (`oas-study cmp-parameters`): 100 data sets for each line, a random constant ($\sigma = 0.5$) and a random coefficient of a number ($\sigma = 0.4$), ten rows for each unit unless stated. The last four columns are how often the 95% limits contain the truth:

| Model | Units | Coefficients | Dispersion | $\sigma$ |
| --- | --- | --- | --- | --- |
| $\nu = 2$ | 100 | 92% to 95% | 94% | 95%, 95% |
| $\nu = 0.5$ | 100 | 92% to 95% | 97% | 94%, 91% |
| $\nu = 2$, 20 units | 20 | 89% to 93% | 90% | 90%, 93% |
| $\nu$ depends on a variable | 100 | 91% to 94% | 95%, 95% | 97%, 89% |
| $\nu = 2$, 500 Halton draws | 100 | 59% to 78% | 96% | 61%, 48% |
| Single rows, number, $\nu = 2$ | 1,500 | 94% to 97% | 96% | 93% |
| Single rows, number, $\nu = 0.5$ | 1,500 | 96% to 98% | 93% | 95% |
| Single rows, constant, $\nu = 2$ | 1,500 | 95% to 97% | 93% | 97% |
| Single rows, constant, $\nu = 0.5$ | 1,500 | 94% to 97% | 95% | 96% |

- Every data set of these lines was fitted, with standard errors. With 100 data sets a figure of 95% can come out between about 90% and 99% by chance.
- **Placed draws are close to the exact integration.** For one $\nu$, the log-likelihood of 300 data sets differed by at most 0.043 and no estimate moved by more than 0.06 of its standard error. Where $\nu$ depends on a variable the largest differences were 2.2 and 0.6 of a standard error, in one of 100 data sets, and the middle one 0.02 of a standard error. More draws are worth trying there.
- **With 500 Halton draws the results are poor**: the log-likelihood was off by up to 9.4, estimates moved by up to 5 standard errors, and the limits are far too narrow. The app warned about the draws in all 100 data sets.
- **A random constant for single rows can be told apart from $\nu$** with 1,500 rows, so the app only warns there.
- When the coefficients do not differ, the test finds a difference in 3% of 100 data sets. In 64 of them the app gives no estimate and names the simpler model.

### References

- Huang (2017) is listed in section 14, and Train (2009) and Sarrias (2016) in section 5.

## 19. Negative binomial–Lindley counts with random effects and random parameters

Crash counts often have a great many zeros and a few very large values. The negative binomial–Lindley model in the app describes them with a Lindley variable on top of the negative binomial. Here groups can differ too, in the average count and in the effects of variables. The section joins that model with sections 1 to 3 and 5, and only what is new is written out.

**Sources.** The model for crash counts is that of Geedipally, Lord and Dhavala (2012), after Zamani and Ismail (2010) and Lord and Geedipally (2011). They estimate it by Bayesian simulation, where the Lindley term is a random term of every row with prior distributions. Later crash studies add random parameters in the same way, such as Shaon et al. (2018), and all of those found are Bayesian too. Here the likelihood is maximized instead, as in the app's ordinary model. (191), the proof below and the series are worked out here, not taken from a paper.

### Model

$$y_i \mid \varepsilon_i, v \sim \text{NB2}\big(\text{mean } e^{\eta_i}\varepsilon_i,\; \alpha\big), \qquad p(\varepsilon) = \frac{\theta^2}{1 + \theta}(1 + \varepsilon)e^{-\theta\varepsilon}, \qquad \theta = \sqrt2$$

| Symbol | Meaning |
| --- | --- |
| $\varepsilon_i$ | The Lindley variable of row $i$, independent between rows. $\theta = \sqrt2$ makes its mean 1 |
| $\alpha$ | Dispersion of the negative binomial part |
| $\eta_i$ | Index: with a random intercept (1), with random slopes (44), with random parameters (81) |

$\theta$ and the constant both set the average count, so $\theta$ is fixed, as in the ordinary model. Then $E[y_i \mid v] = e^{\eta_i}$, and the coefficients are read as in a negative binomial model.

The term $\varepsilon$ belongs to a row and $v$ to a group, so the inner integral can be taken first:

$$L_j = \int\phi(v)\prod_{i \in j}f(y_i \mid \eta_i(v))\,dv, \qquad f(y \mid \eta) = \int_{-\infty}^{\infty}e^{g(u)}\,du, \qquad g(u) = \log\text{NB2}\big(y \mid \eta + u\big) + \log p(e^u) + u \tag{191}$$

with $u = \log\varepsilon$. Everything in sections 1 to 3, 5, 6 and 10 then holds with this $f$ as the row.

**Each group still has a single peak.** The second derivative of $\log p(e^u) + u$ is

$$\frac{\varepsilon}{(1 + \varepsilon)^2} - \theta\varepsilon < 0 \qquad \text{for every } \varepsilon > 0, \text{ because } \theta = \sqrt2 > 1 \tag{192}$$

and the negative binomial is log-concave in its index, see section 2. So $g$ is concave in $(\eta, u)$ together, and by the theorem of Prékopa (1973) its integral over $u$ is log-concave in $\eta$. That is all the search and the integration of sections 1 and 3 need.

### Derivatives

Those of $\log f$ are averages over $\varepsilon$ given the count, with $E$ for the average with weights $e^{g(u)}/f$ and $\ell$ for the row of the negative binomial at the index $\eta + u$:

$$\partial_a\log f = E[\ell_a], \qquad \partial^2_{ab}\log f = E[\ell_{ab} + \ell_a\ell_b] - E[\ell_a]\,E[\ell_b], \qquad a, b \in \{\eta, \log\alpha\} \tag{193}$$

### Computation

The integral (191) takes about 50 points for each row, and random effects ask for it at many places. But for one count and one $\alpha$, $\log f$ and its derivatives are smooth functions of $\eta$ alone. The app keeps them as Chebyshev series with 12 terms on intervals of width 0.5, makes a series when it is first needed, and shares it between all rows with that count and all groups. In a separate check the series and the integral agree to $2 \times 10^{-12}$, for counts up to 3,000 and $\log\alpha$ from −10 to 4.

For $\lvert\eta\rvert > 40$ the logarithm is continued as a straight line, which it is there to rounding: $e^\eta$ no longer matters for a small mean, and for a large one the probability falls as a power of it. Only trial steps with a very large $\sigma$ get there.

Seconds for a fit with two predictors, all tests included, on a Mac with an M-series processor that was also busy with other work:

| Rows | Random intercept | Intercept and slope | Two random parameters, 512 placed draws |
| --- | --- | --- | --- |
| 500 | 0.4 | 1.8 | 5.7 |
| 3,000 | 1.4 | 5.0 | 11 |
| 10,000 | 3.1 | 11 | 32 |

### Limits of what the data can tell

- **Three kinds of extra variation.** The Lindley part always adds a variance of about $0.83\mu^2$. If the counts within the groups vary less, $\alpha \to 0$ and the user is told to use negative binomial or Poisson–Lindley with the same random effects.
- **Without a panel variable, a random constant** would be a third term for the variation of single rows. The app refuses it.
- $\alpha$ and $\sigma$ are told apart by how alike the rows of a group are, so groups need several rows. The warnings about few groups stay.

### Tests, and what is reported

Those of the sections joined here. The test of the random effects is against the ordinary negative binomial–Lindley model. The expected count of an average over groups is $e^{\eta + \sigma^2/2}$, or its counterpart for slopes and for the four distributions of section 5. The variance within a group is $\mu + \mu^2\big(\alpha(1 + s) + s\big)$ with $s = \mathrm{Var}(\varepsilon) = 0.83$.

### Draws for random parameters

For [clinic_visits.csv](../Validation/data/clinic_visits.csv), with a random constant and a random coefficient of *age_score*, against the exact integration of the same model with random effects:

| Coefficients | Draws | $\log\tilde L$ | Exact | Difference |
| --- | --- | --- | --- | --- |
| Independent | 500 Halton | −2692.5078 | −2692.6145 | +0.1067 |
| Independent | 5,000 Halton | −2692.6074 | −2692.6145 | +0.0071 |
| Independent | 512 placed | −2692.6300 | −2692.6145 | −0.0155 |
| Independent | 4,096 placed | −2692.6151 | −2692.6145 | −0.0006 |
| Correlated | 500 Halton | −2689.9205 | −2690.0338 | +0.1133 |
| Correlated | 5,000 Halton | −2690.0435 | −2690.0338 | −0.0097 |
| Correlated | 512 placed | −2690.0485 | −2690.0338 | −0.0147 |
| Correlated | 4,096 placed | −2690.0338 | −2690.0338 | +0.0000 |

The rows are less narrow than those of Poisson, so Halton draws do better here than for the zero-inflated models. Placed draws are still nearer, and the app starts with them.

### Checks

| Script | What it checks |
| --- | --- |
| [lindley_rows.py](../Validation/maths/lindley_rows.py) | (192), and that 300 curves of $\log f$ bend down everywhere; the app's rule for the integral at 1,000 places against a much finer one, to $2 \times 10^{-11}$; and the series |

**Against R and Python.** Nine models with [clinic_visits.csv](../Validation/data/clinic_visits.csv), 1,297 simulated rows: random intercept, correlated and independent slopes, a slope without an intercept, and random parameters with normal, correlated, uniform and triangular coefficients, single rows, and Halton draws. The three programs integrate over a row in three ways: the app evenly in $\log\varepsilon$, R in closed form over $\varepsilon$ and then over the gamma variable of the negative binomial ([lindley_table.R](../Validation/lindley_table.R)), and Python by Gauss–Legendre points in $\sqrt\varepsilon$ ([validate_lindley.py](../Validation/validate_lindley.py)). All 577 quantities agree within $10^{-6}$ in all three programs, with both optimizers and both linear algebra libraries.

**Against a package.** No R package found has this model with random effects. But `GLMMadaptive` accepts a distribution from the user, and does the integration over the groups and the search by itself. With the row of this section given to it, by the script [packages_lindley.R](../Validation/packages_lindley.R), and 21 points for each effect, it finds the same log-likelihoods for a random intercept (−2702.1798) and for correlated (−2690.0338) and independent slopes (−2692.6145). No estimate differs by more than 0.0005 of its standard error.

**Study with the app's own code** (`oas-study lindley`): 200 data sets for each line, $\alpha = 0.5$, $\sigma = 0.5$ for the intercept or constant and 0.4 for the number unless stated. The last columns are how often the 95% limits contain the truth:

| Model | Groups or units | Coefficients | $\alpha$ | $\sigma$ | Correlation |
| --- | --- | --- | --- | --- | --- |
| Random intercept | 50 of 8 to 24 rows | 95% to 97% | 98% | 97% | |
| Random intercept, few groups | 12 of 15 to 45 rows | 89% to 94% | 98% | 100% | |
| Intercept and slope, correlation 0.4 | 50 of 8 to 24 rows | 94% to 96% | 97% | 96%, 99% | 98% |
| Two random parameters, 512 placed draws | 100 of 5 to 15 rows | 93% | 96% | 99%, 98% | |
| Two random parameters, 500 Halton draws | 100 of 5 to 15 rows | 96% | 98% | 98%, 99% | |
| Single rows, number with $\sigma = 0.6$ | 1,500 | 95% to 96% | 96% | 97% | |

- No fit failed and none was left without standard errors. With slopes, 4 of 200 data sets had an estimated correlation of 1 or −1. The app then gives no estimate and names the simpler model.
- With 12 groups $\hat\sigma$ is on average 0.43 instead of 0.5, and the interval of a variable that is the same for a whole group is too narrow. The app warns about few groups.
- When the groups do not differ, the test finds a difference in 4.5% of 200 data sets. When only the slopes do not differ, it finds one in 1.5%.

### References

- Geedipally, S. R., Lord, D. & Dhavala, S. S. (2012). The negative binomial-Lindley generalized linear model: Characteristics and application using crash data. *Accident Analysis & Prevention*, 45, 258–265.
- Lord, D. & Geedipally, S. R. (2011). The negative binomial–Lindley distribution as a tool for analyzing crash data characterized by a large amount of zeros. *Accident Analysis & Prevention*, 43(5), 1738–1742.
- Prékopa, A. (1973). On logarithmic concave measures and functions. *Acta Scientiarum Mathematicarum*, 34, 335–343.
- Shaon, M. R. R., Qin, X., Shirazi, M., Lord, D. & Geedipally, S. R. (2018). Developing a random parameters negative binomial-Lindley model to analyze highly over-dispersed crash count data. *Analytic Methods in Accident Research*, 18, 33–44.
- Zamani, H. & Ismail, N. (2010). Negative binomial–Lindley distribution and its application. *Journal of Mathematics and Statistics*, 6(1), 4–9.

## 20. The Cox model with a random intercept (shared frailty)

Durations can come in groups too: repairs from the same workshop, or patients of the same clinic. In the Cox model the groups then differ in how fast their durations end. This is known as a shared frailty.

**Sources.** The model and the penalized partial likelihood are those of Ripatti and Palmgren (2000), with the presentation of Therneau, Grambsch and Pankratz (2003). The Laplace approximation follows Breslow and Clayton (1993). The way (199) is maximized is worked out here.

### Model

$$h_i(t \mid v_j) = h_0(t)\,e^{x_i'b + v_j}, \qquad v_j \sim N(0, \sigma^2) \tag{194}$$

| Symbol | Meaning |
| --- | --- |
| $h_i(t)$ | The rate at which the duration of row $i$ ends at time $t$, if it has lasted until then |
| $h_0(t)$ | The baseline, of any shape. It is not estimated |
| $v_j$ | The effect of group $j$, the same for all of its rows |
| $u_j$ | $v_j/\sigma$ |

A positive $v_j$ means that durations end sooner. $e^{b}$ is a hazard ratio between two rows of the same group.

### Why this model needs an approximation

In all other models with random effects the likelihood is a product over the groups, and each group needs one integral. The partial likelihood compares each row that ends with every row still at risk, whatever its group. So all group effects are tied together, and there is one integral with as many dimensions as there are groups:

$$L(b, \sigma) = \int e^{\ell(b, \sigma u)}\prod_j\phi(u_j)\,du \tag{195}$$

where $\ell$ is the logarithm of the partial likelihood with Efron's treatment of equal durations, in the indices $\eta_i = x_i'b + v_{j(i)}$:

$$\ell = \sum_t\Big[\sum_{i \in D_t}\eta_i - \sum_{l=0}^{d_t - 1}\log\Big(\sum_{i \in R_t}e^{\eta_i} - \frac{l}{d_t}\sum_{i \in D_t}e^{\eta_i}\Big)\Big] \tag{196}$$

$D_t$ are the $d_t$ rows that end at $t$, and $R_t$ those still at risk.

### Estimation

**For a given $\sigma$**, $b$ and $u$ maximize the penalized partial likelihood, which is concave, by Newton's method:

$$P(b, u) = \ell(b, \sigma u) - \tfrac12\sum_j u_j^2 \tag{197}$$

With $A$ the matrix of the $x_i$ and of $\sigma$ times the indicators of the groups, and $p_{tl}$ the shares of the rows in the sum of (196), the negative Hessian is

$$H = \begin{pmatrix}0 & 0\\ 0 & I\end{pmatrix} + \sum_{t,l}\Big[A'\,\mathrm{diag}(p_{tl})\,A - (A'p_{tl})(A'p_{tl})'\Big] \tag{198}$$

**For $\sigma$**, the integral (195) is replaced by the Laplace approximation at this peak:

$$\log\tilde L(\sigma) = P(\hat b, \hat u) - \tfrac12\log\lvert H_{uu}\rvert \tag{199}$$

$H_{uu}$ is the part of $H$ that belongs to the groups. $\log\tilde L$ is maximized over $\log\sigma$: first a coarse search from 0.02 to 2 or higher, then the polynomial of degree 8 through nine values around the top, once with steps of 0.25 and then with steps of 0.05. This gives both the top and the second derivative there.

**Standard errors.** Those of $b$ come from the part of $H^{-1}$ that belongs to $b$, so they take $\hat\sigma$ as given, as is usual for this model. That of $\log\sigma$ comes from the second derivative of (199).

**When the groups do not differ.** For a small $\sigma$, $\log\tilde L$ rises from the ordinary model with $\sigma^2$ times

$$\tfrac12\sum_j\Big[\Big(\frac{\partial\ell}{\partial v_j}\Big)^2 + \frac{\partial^2\ell}{\partial v_j^2}\Big] \tag{200}$$

which is also the exact slope of (195). If this is not positive and no larger $\sigma$ fits better, the user is told that random effects have nothing to add.

### Tests, and what is reported

The tests compare values of (199), or of the ordinary partial likelihood if the groups are left out. The test that the groups differ halves its p-value, as in section 1. The group effects are $\hat v_j = \hat\sigma\hat u_j$. The curve of the share still ongoing averages $\exp(-\hat H_0(t)e^{\hat\eta_i})$ over the rows, with $\hat\eta_i$ including the effect of the group. A prediction is a hazard ratio within a group.

There is no intraclass correlation, since the model says nothing about the spread of the durations themselves. As for the ordinary model, AIC and BIC cannot be compared with those of the other duration models.

### Limits

- **Random intercept only.** Random slopes would need the same approximation in more dimensions, where it is less certain. Random parameters without groups cannot be averaged unit by unit, for the reason above.
- **The approximation is weakest for very small groups**, see below.
- $H$ has a row for every group. A fit with all tests takes about 0.4 seconds for 600 rows in 60 groups, 2 seconds for 3,000 rows in 300 groups, and 35 seconds for 10,000 rows in 1,000 groups.

### Checks

| Script | What it checks |
| --- | --- |
| [cox_frailty.py](../Validation/maths/cox_frailty.py) | The derivatives of (196), and (199) against the integral (195), by importance sampling with 20,000 draws |
| [cox_frailty.R](../Validation/maths/cox_frailty.R) | (197) for a fixed $\sigma$ against `coxph` of the `survival` package, with and without equal durations: coefficients, standard errors, group effects and likelihood agree to rounding |

How good the approximation is, for one simulated data set in each line. The last column maximizes the sampled integral over $\sigma$ at the same $\hat b$:

| Groups | Rows in each | Ended | $\log\tilde L$ − exact | $\hat\sigma$ | $\hat\sigma$ by the integral |
| --- | --- | --- | --- | --- | --- |
| 10 | 30 | 202 of 300 | −0.024 | 0.540 | 0.541 |
| 10 | 30 | 188 of 300 | −0.038 | 1.019 | 1.020 |
| 25 | 8 | 130 of 200 | −0.125 | 0.603 | 0.611 |
| 25 | 8 | 122 of 200 | −0.244 | 0.980 | 0.990 |
| 50 | 8 | 275 of 400 | −0.190 | 0.567 | 0.574 |
| 50 | 8 | 263 of 400 | −0.497 | 1.089 | 1.098 |
| 50 | 8 | 82 of 400 | −0.190 | 0.678 | 0.712 |
| 50 | 8 | 83 of 400 | −0.640 | 1.133 | 1.186 |
| 50 | 3 | 94 of 150 | −0.002 | 0.282 | 0.298 |
| 50 | 3 | 86 of 150 | −0.481 | 0.933 | 0.997 |
| 100 | 2 | 129 of 200 | −0.482 | 0.794 | 0.898 |
| 100 | 2 | 119 of 200 | −1.112 | 1.088 | 1.223 |

With 30 rows in a group the two are the same. With two rows in a group $\hat\sigma$ is about a tenth too small.

**Against R and Python.** Three models with [corridors.csv](../Validation/data/corridors.csv) and [routes.csv](../Validation/data/routes.csv), one of them with many equal durations. In [validate_frailty.R](../Validation/validate_frailty.R) the penalized fits are those of the `survival` package, and (199) is built from its covariance matrix. [validate_frailty.py](../Validation/validate_frailty.py) is written separately. All 183 quantities agree within $10^{-6}$ in all three programs, with both linear algebra libraries.

**Study with the app's own code** (`oas-study frailty`): 1,000 data sets for each line, with about a fifth of the rows censored. The last columns are how often the 95% limits contain the truth:

| Groups | True $\sigma$ | Mean $\hat\sigma$ | Variable of the row | Variable of the group | $\sigma$ |
| --- | --- | --- | --- | --- | --- |
| 50 | 0.5 | 0.489 | 94.2% | 94.8% | 95.9% |
| 50 | 1 | 0.983 | 95.5% | 94.9% | 93.0% |
| 12 | 0.5 | 0.456 | 95.1% | 90.9% | 96.7% |
| 200 groups of 3 to 5 rows | 0.5 | 0.487 | 95.0% | 95.5% | 97.5% |
| 300 pairs | 0.5 | 0.462 | 93.8% | 94.1% | 98.2% |
| 300 pairs | 1 | 0.907 | 94.4% | 94.7% | 92.0% |

- No fit failed. $\sigma$ was estimated as zero in 2 data sets with 12 groups and in 8 with pairs.
- The coefficients are right even for pairs, where $\hat\sigma$ is 8% to 9% too small. The app says in its results that the approximation is less close for very small groups.
- With 12 groups, the interval of a variable that is the same for a whole group is too narrow. The app warns about few groups.
- When the groups do not differ, the test finds a difference in 3.8% of 1,000 data sets, and in 535 the app gives no estimate and names the simpler model.

### References

- Breslow, N. E. & Clayton, D. G. (1993). Approximate inference in generalized linear mixed models. *Journal of the American Statistical Association*, 88(421), 9–25.
- Ripatti, S. & Palmgren, J. (2000). Estimation of multivariate frailty models using penalized partial likelihood. *Biometrics*, 56(4), 1016–1022.
- Therneau, T. M., Grambsch, P. M. & Pankratz, V. S. (2003). Penalized survival models and frailty. *Journal of Computational and Graphical Statistics*, 12(1), 156–175.

## 21. Linear regression with random parameters

In section 4 the effects of variables differ between groups, and they follow a normal distribution. Here linear regression gets the random parameters of section 5: the coefficients differ between rows, or between the units of a panel, and each can be normal, uniform, triangular or lognormal. Only what is new is written out.

**Sources.** The random coefficient regression model with normal coefficients is that of Laird and Ware (1982), as in section 4. The simulated likelihood is that of Train (2009), as in section 5, and the placed draws are those of section 10. (204), (205) and the remarks on single rows are worked out here.

### Model

$$y_i = \eta_i + \varepsilon_i, \qquad \varepsilon_i \sim N(0, \sigma_e^2), \qquad \eta_i = x_i'b + \sum_{k=1}^{K} z_{ik}\,\beta_k(w_{uk}) \tag{201}$$

| Symbol | Meaning |
| --- | --- |
| $\beta_k(w)$ | The coefficient of a unit, with the four distributions under (81). They can be correlated as in section 6 |
| $u$ | Units: single rows or, with a panel variable, its different values |
| $\sigma_e$ | Standard deviation of the error. The extra parameter is $r = \log\sigma_e$ |

One row has, with $e = (y - \eta)/\sigma_e$,

$$\ell = -\log\sigma_e - \tfrac12\log 2\pi - \tfrac12e^2, \qquad \ell' = \frac{e}{\sigma_e}, \qquad \frac{\partial\ell}{\partial r} = e^2 - 1 \tag{202}$$

$$\ell'' = -\frac{1}{\sigma_e^2}, \qquad \frac{\partial^2\ell}{\partial\eta\,\partial r} = -\frac{2e}{\sigma_e}, \qquad \frac{\partial^2\ell}{\partial r^2} = -2e^2 \tag{203}$$

Likelihood (82), gradient and Hessian (88) and (89), correlated coefficients (section 6) and placed draws (121) to (125) hold with this row.

**This row is already in the app.** It is that of the log-normal duration model, (34) with $p = 1/\sigma_e$, for a duration $t = e^y$ that has ended: the two log-likelihoods differ by $\sum_i y_i$, whatever the parameters. So the estimates, standard errors and tests of the two are the same.

### Exact values

Here, unlike for most models of section 5, the integral over every *normal* coefficient has a closed form. With $r_u(w)$ the rest of the unit's outcomes once the fixed part and the other coefficients are taken off, and $k \in \mathcal N$ the independent normal coefficients,

$$L_u = \int N\Big(r_u(w);\; 0,\; \sigma_e^2I + \sum_{k \in \mathcal N}\sigma_k^2z_{uk}z_{uk}'\Big)\,dG(w_{k \notin \mathcal N}) \tag{204}$$

If one uniform coefficient is the only random one, with limits $a, c = b \mp \sqrt3\sigma$, and $S = \sum_i z_i^2$, $\hat\beta = \sum_i z_ih_i/S$, where $h_i$ is $y_i$ less the fixed part,

$$L_u = \frac{(2\pi\sigma_e^2)^{-n_u/2}}{2\sqrt3\,\sigma}\,e^{-\left(\sum_i h_i^2 - S\hat\beta^2\right)/2\sigma_e^2}\;\sqrt{\frac{2\pi\sigma_e^2}{S}}\left[\Phi\!\left(\frac{(c - \hat\beta)\sqrt S}{\sigma_e}\right) - \Phi\!\left(\frac{(a - \hat\beta)\sqrt S}{\sigma_e}\right)\right] \tag{205}$$

and if all are normal, nothing is left to integrate:

$$y_u \sim N\Big(X_ub,\; \sigma_e^2I + \sum_k\sigma_k^2z_{uk}z_{uk}'\Big) \tag{206}$$

which is (66): **with a panel variable and normal coefficients this is the model of section 4**, and both must give the same estimates. The app uses draws for all distributions alike, and these exact values serve to check them.

### Only placed draws

Largest error of $\log\tilde L$ at the true parameters in four simulated data sets for each line, against (204). 100 units of 5 to 15 rows, a random constant and one random coefficient, each with $\sigma = 0.5$:

| $\sigma_e$ | Coefficient | 500 Halton | 5,000 Halton | 512 placed | 2,048 placed |
| --- | --- | --- | --- | --- | --- |
| 1 | Normal | 0.74 | 0.06 | 0.010 | 0.001 |
| | Uniform | 0.26 | 0.03 | 0.027 | 0.009 |
| | Triangular | 0.36 | 0.02 | 0.011 | 0.005 |
| | Lognormal | 0.61 | 0.28 | 0.011 | 0.002 |
| 0.3 | Normal | 10.8 | 0.64 | 0.016 | 0.007 |
| | Uniform | 3.6 | 0.16 | 0.076 | 0.042 |
| | Triangular | 4.1 | 0.25 | 0.036 | 0.016 |
| | Lognormal | 14.9 | 0.41 | 0.015 | 0.007 |
| 0.1 | Normal | 196 | 11.6 | 0.024 | 0.009 |
| | Uniform | 73.6 | 4.6 | 0.10 | 0.054 |
| | Triangular | 95.9 | 6.6 | 0.045 | 0.017 |
| | Lognormal | 229 | 11.8 | 0.079 | 0.079 |

A measurement says much more about a unit than a yes or no does. The smaller the error, the narrower the peak, and no number of ordinary draws is safe. The app therefore offers **only placed draws** for this model, and starts with 512.

### Limits of what the data can tell

- **Single rows, normal coefficients.** The variance of a row is then

$$\mathrm{Var}(y_i) = \sigma_e^2 + \sum_k\sigma_k^2z_{ik}^2 \tag{209}$$

  so a random constant, or a variable coded −1 and 1, only adds to the error. The app refuses these, by the rule under (92). Any other normal coefficient says that the spread of the outcome grows with the variable, and can be estimated. It cannot be told apart from an error whose variance depends on the variable for another reason, so the app warns.
- **Single rows, other distributions.** A uniform or triangular constant differs from a normal error only in its shape, which takes very many rows. The app warns.
- **A panel** in which every unit has only as many different rows as random coefficients leaves nothing for the error. The rules of sections 4 and 6 apply.
- **A perfect fit.** If the variables explain the outcome without error, $\sigma_e \to 0$ and the likelihood has no maximum. This is checked before the climb.
- **A few rows where every random variable is 0.** With single rows and a fixed constant, the likelihood also grows without limit if $\sigma_e \to 0$ while the line passes exactly through such rows. This peak is as narrow as the error is small and means nothing. The climb starts from least squares, so it finds the ordinary maximum.

### What is reported

The model is linear, so nothing has to be averaged over draws. With $\mu_k$ the mean of coefficient $k$,

$$E[y_i] = x_i'b + \sum_kz_{ik}\,\mu_k, \qquad \mu_k = b_k \;\text{ or, lognormal, }\; q_ke^{m_k + \sigma_k^2/2}, \qquad \frac{\partial\mu_k}{\partial(m_k, \lambda_k)} = \mu_k\,(1, \sigma_k^2) \tag{207}$$

- **Marginal effects** are the $\mu_k$, and a prediction is $E[y]$, both with limits from (207). Unlike the expected counts in (100), this is finite for a lognormal coefficient too. The marginal effects are the mean coefficients themselves, so the app does not list them a second time.
- **Variance of a row**: $\sigma_e^2 + \sum_kz_{ik}^2\,\mathrm{Var}(\beta_k)$ for independent coefficients, with $\mathrm{Var}(\beta_k) = \sigma_k^2$ or (96). (208) It is used in the checks; the app does not show limits for a single new row.
- $\sigma_e$ is shown with limits set on its logarithm. Tests, shares above 0, and AIC and BIC are those of section 5.
- Coefficients have z values, as in section 4, not the t values of ordinary linear regression.

### Checks of the equations

| Script | What it checks |
| --- | --- |
| [linear_parameters.R](../Validation/maths/linear_parameters.R) | 52 comparisons: (202) and (203) with `numDeriv`; the link to log-normal durations; (204) to (208) against numerical integration for all four distributions; (209); and (206) against `nlme` |
| [linear_parameters.py](../Validation/maths/linear_parameters.py) | The table above, the fit below and the study |

**Against a package.** For [routes.csv](../Validation/data/routes.csv), with the logarithm of the clearance time as the outcome and a random constant and a random coefficient of *curvature*, `nlme` has the exact answer:

| | `nlme` | 512 placed draws | 4,096 placed draws |
| --- | --- | --- | --- |
| Log-likelihood | −941.9826 | −941.9866 | −941.9817 |
| *curvature*, mean | 0.10621 | 0.10625 | 0.10620 |
| $\sigma$ of the constant | 0.42891 | 0.42873 | 0.42885 |
| $\sigma$ of *curvature* | 0.09085 | 0.09096 | 0.09087 |
| $\sigma_e$ | 0.90684 | 0.90679 | 0.90684 |

`nlme` and the other R packages that were at hand have normal coefficients only. The other three distributions are checked against (204) and (205) instead.

**Study of the estimates**, by `linear_parameters.py fits`, with 512 placed draws: 200 simulated data sets for each line, every $\sigma = 0.5$. The last columns are how often the 95% limits contain the truth:

| Model | $\sigma_e$ | Units | Coefficients | $\sigma_e$ | $\sigma$ |
| --- | --- | --- | --- | --- | --- |
| Random constant and number, normal | 1 | 100 of 5 to 15 rows | 95% to 97% | 95% | 96%, 97% |
| The same, precise measurements | 0.3 | 100 of 5 to 15 rows | 96% to 97% | 94% | 97%, 94% |
| Normal constant, uniform number | 1 | 100 of 5 to 15 rows | 96% to 97% | 95% | 96%, 94% |
| Normal constant, triangular number | 1 | 100 of 5 to 15 rows | 96% to 97% | 95% | 96%, 96% |
| Normal constant, lognormal number | 1 | 100 of 5 to 15 rows | 97% to 99% | 95% | 96%, 99% |
| Few units, normal | 1 | 12 of 15 to 45 rows | 93% to 97% | 95% | 93%, 95% |
| Single rows, normal number | 0.5 | 1,500 | 93% to 97% | 96% | 98% |

- No fit failed. In one data set with 12 units, one standard deviation came out as zero. The app then names the simpler model.
- With 12 units the standard deviations are on average about 11% too small, as is usual for maximum likelihood. The app warns about few units.
- At the estimates $\log\tilde L$ was never further than 0.06 from the exact value (204).

**The same with the app's own engine**, by `oas-study linear-parameters`, on other simulated data with a yes or no of the unit as a third variable, again 200 data sets for each line and every $\sigma = 0.5$:

| Model | $\sigma_e$ | Units | Coefficients | $\sigma_e$ | $\sigma$ |
| --- | --- | --- | --- | --- | --- |
| Random constant and number, normal | 1 | 100 of 5 to 15 rows | 95% to 96% | 94% | 98%, 96% |
| The same, precise measurements | 0.3 | 100 of 5 to 15 rows | 95% to 96% | 96% | 93%, 97% |
| The same, correlation 0.4 | 1 | 100 of 5 to 15 rows | 95% | 96% | 98%, 96%; correlation 96% |
| Few units, normal | 1 | 12 of 15 to 45 rows | 89% to 91% | 95% | 89%, 96% |
| Single rows, normal number | 0.5 | 1,500 | 95% to 97% | 95% | 94% |

- With 12 units the limits are too narrow: they contain the truth in about 90% of the data sets instead of 95%. The standard deviation of the constant is on average 14% too small. This is why the app warns about few units.
- With equal coefficients, $\sigma = 0$, the standard deviation came out as zero in 101 of 200 data sets, about half, as it should, and the test rejected equal coefficients in 2% of the data sets at the 5% level.

### References

- Laird, N. M. & Ware, J. H. (1982). Random-effects models for longitudinal data. *Biometrics*, 38(4), 963–974.
- Train, K. E. (2009). *Discrete choice methods with simulation* (2nd ed.). Cambridge University Press.

---

## 22. Time series: regression with ARIMA errors

AR, MA, ARMA, ARIMA, seasonal ARIMA, ARIMA with predictors and regression with autocorrelated errors are one model with different settings. The last one has no differences.

### Model

With $B$ the step back in time, $By_t = y_{t-1}$, and $s$ the length of the season,

$$y_t = x_t'\beta + n_t, \qquad \phi(B)\,\Phi(B^s)\,(1-B)^d(1-B^s)^D\,n_t = \theta(B)\,\Theta(B^s)\,a_t, \qquad a_t \sim N(0, \sigma^2) \tag{210}$$

$$\phi(B) = 1 - \phi_1B - \dots - \phi_pB^p, \qquad \theta(B) = 1 + \theta_1B + \dots + \theta_qB^q \tag{211}$$

and the same for $\Phi$ and $\Theta$ (Box & Jenkins 1970). The signs of (211) are those of R and statsmodels; some books write $\theta$ with minus signs. The constant is a column of ones, the **mean**, if $d + D = 0$, and the time $t$, the **drift**, if $d + D = 1$. With more differences it would be a curved trend, and the app refuses it.

### Likelihood

Differences are taken of the outcome and of every predictor, which leaves $N = n - d - sD$ values $w$ and a regression with stationary errors:

$$w = W\beta + u, \qquad u \sim N(0, \sigma^2 V(\phi, \theta, \Phi, \Theta)) \tag{212}$$

$$\log L = -\frac N2\Big(\log\frac{2\pi\,u'V^{-1}u}{N} + 1\Big) - \frac12\log|V|, \qquad \hat\sigma^2 = \frac{u'V^{-1}u}{N} \tag{213}$$

This is the exact likelihood of the differenced series. $V$ is never formed. Multiplying out the two polynomials gives an ARMA$(p^*, q^*)$ model, and with $m = \max(p^*, q^*)$ the values

$$z_t = u_t \;(t \le m), \qquad z_t = u_t - \sum_i\phi^*_iu_{t-i} \;(t > m) \tag{214}$$

have a covariance matrix with at most $m$ bands below the diagonal and the same determinant (Ansley 1979). Its Cholesky factor takes time in proportion to $N$. The derivatives are carried through the whole calculation as dual numbers, so they are exact too.

The climb starts from zero, from the two regressions of Hannan & Rissanen (1982), and from four other points, because the likelihood can have several peaks. First $\beta$ is replaced by its best value for given $\phi, \theta$; then all parameters are climbed together by Newton's method. Roots of the moving averages inside the unit circle are turned outside, which leaves the likelihood as it is. Standard errors come from the Hessian of (213).

### Forecasts

$E[w_{N+h} \mid w]$ and its error follow from the rows of the same Cholesky factor for $N + h$ values. Undoing the differences adds them up, so with $\psi_{hj}$ the weight of the later error $j$ in the value $h$ steps ahead

$$\mathrm{Var}(y_{n+h} \mid y) = \sigma^2\sum_{j=1}^h\psi_{hj}^2 \tag{215}$$

exactly for the sample, not only for long series. The estimates count as known, as in other software, so the intervals are a little too narrow for short series. A logarithm is turned back by $e^{(\cdot)}$, which gives the median and its limits.

### Automatic choice

1. $D = 1$ if the strength of the season (Wang, Smith & Hyndman 2006), $1 - \mathrm{Var}(\text{rest})/\mathrm{Var}(\text{season} + \text{rest})$ by classical decomposition, is above 0.64.
2. $d$ is the number of differences, at most 2, until the KPSS test no longer rejects a steady level at 5%. The test looks back $\lfloor 3\sqrt n/13\rfloor$ values, the default of the package `forecast`.
3. Every model with $p, q \le 3$, $P, Q \le 1$ and at most five terms, with and without a constant, is fitted, and the lowest $\mathrm{AICc} = -2\log L + 2k + 2k(k+1)/(N-k-1)$ wins. $k$ counts $\sigma^2$. Models with a root of the moving average on the unit circle are left out.

Hyndman & Khandakar (2008) describe a search by steps instead. Fitting all of them takes a few seconds and cannot miss the best one.

### What is reported

- **Ljung–Box test** of the residuals, with the degrees of freedom less the number of ARMA terms.
- **Accuracy.** MASE divides the mean absolute error by that of repeating the value of one season before, or of one step before without a season (Hyndman & Koehler 2006).

### References

- Ansley, C. F. (1979). An algorithm for the exact likelihood of a mixed autoregressive-moving average process. *Biometrika*, 66(1), 59–65.
- Box, G. E. P. & Jenkins, G. M. (1970). *Time series analysis: Forecasting and control*. Holden-Day.
- Hannan, E. J. & Rissanen, J. (1982). Recursive estimation of mixed autoregressive-moving average order. *Biometrika*, 69(1), 81–94.
- Hyndman, R. J. & Khandakar, Y. (2008). Automatic time series forecasting: The forecast package for R. *Journal of Statistical Software*, 27(3), 1–22.
- Hyndman, R. J. & Koehler, A. B. (2006). Another look at measures of forecast accuracy. *International Journal of Forecasting*, 22(4), 679–688.
- Ljung, G. M. & Box, G. E. P. (1978). On a measure of lack of fit in time series models. *Biometrika*, 65(2), 297–303.
- Wang, X., Smith, K. & Hyndman, R. (2006). Characteristic-based clustering for time series data. *Data Mining and Knowledge Discovery*, 13(3), 335–364.

---

## 23. Time series: exponential smoothing

Simple exponential smoothing, Holt's trend and Holt–Winters are members of one family, named by errors, trend and season (Hyndman, Koehler, Snyder & Grose 2002).

### Model

A level $l$, a slope $b$ and $m$ seasonal figures $s$ move with the error of each forecast. With $q_t = l_{t-1} + \phi b_{t-1}$,

$$\mu_t = q_t + s_{t-m} \;\text{ or }\; q_ts_{t-m}, \qquad e_t = y_t - \mu_t, \qquad r_t = 1 \;\text{ or }\; s_{t-m} \tag{216}$$

$$l_t = q_t + \alpha e_t/r_t, \qquad b_t = \phi b_{t-1} + \beta e_t/r_t, \qquad s_t = s_{t-m} + \gamma e_t \;\text{ or }\; s_{t-m} + \gamma e_t/q_t \tag{217}$$

where the second form is that of a multiplied season. Errors are added, $e_t \sim N(0, \sigma^2)$, or relative, $e_t/\mu_t \sim N(0, \sigma^2)$. A multiplied season needs relative errors here. Without damping $\phi = 1$. In the paper the trend fades from the second step on; here it does from the first, as in `forecast`. The paper's slope gain $\alpha\beta$ is our $\beta$.

### Likelihood

$$\log L = -\frac n2\big(\log 2\pi\hat\sigma^2 + 1\big) - \sum_t\log|k_t|, \qquad \hat\sigma^2 = \frac1n\sum_t\Big(\frac{e_t}{k_t}\Big)^2, \qquad k_t = 1 \;\text{ or }\; \mu_t \tag{218}$$

This is the paper's eq. (9), $L^* = -2\log L$, without its constants. R's `ets()` leaves the same constants out, so its log-likelihood and AICc differ from ours by a number that depends only on $n$. The first states are estimated with the smoothing parameters. The seasonal figures add up to 0, or to $m$ if multiplied, so one of them is not free.

The parameters keep within $0 \le \alpha \le 1$, $0 \le \beta \le \alpha$, $0 \le \gamma \le 1 - \alpha$ and $0.8 \le \phi \le 0.98$. The best value often lies on a limit, so the climb holds such parameters there and lets them go again if the gradient points inside. The likelihood can have one peak inside the limits and a higher one where the slope or the season never changes. Climbs therefore also start with $\beta = 0$ and $\gamma = 0$. The gradient comes from one pass back through (216) and (217).

### Forecasts

With $c_j = \alpha + \beta(\phi + \dots + \phi^j) + \gamma\,1\{m \mid j\}$, the variance $h$ steps ahead is, for added errors,

$$v_h = \sigma^2\Big(1 + \sum_{j=1}^{h-1}c_j^2\Big) \tag{219}$$

and, for relative errors without a multiplied season,

$$v_h = (1 + \sigma^2)\,\vartheta_h - \mu_h^2, \qquad \vartheta_h = \mu_h^2 + \sigma^2\sum_{j=1}^{h-1}c_j^2\,\vartheta_{h-j} \tag{220}$$

For a multiplied season, every product of the level or slope with a seasonal figure is a linear function of these products one step before, with coefficients of up to the second power of the error. Their means and second moments then follow exactly, step by step. The mean shown is that of the recursion without errors, as in `forecast`, and the limits are normal ones.

### Automatic choice

Every form is fitted whose parts suit the series, relative and multiplied ones only for values above 0, and the lowest AICc wins.

### References

- Hyndman, R. J., Koehler, A. B., Snyder, R. D. & Grose, S. (2002). A state space framework for automatic forecasting using exponential smoothing methods. *International Journal of Forecasting*, 18(3), 439–454.
- Gardner, E. S. (1985). Exponential smoothing: The state of the art. *Journal of Forecasting*, 4(1), 1–28.

---

## 24. Time series: regression with Newey–West errors

The coefficients are those of ordinary least squares, $y_t = x_t'\beta + u_t$. Their standard errors allow for errors $u_t$ that depend on earlier ones and vary in size (Newey & West 1987):

$$\widehat{\mathrm{Var}}(\hat\beta) = \frac{n}{n-k}\,(X'X)^{-1}\Big(\Gamma_0 + \sum_{j=1}^{L}\Big(1 - \frac{j}{L+1}\Big)(\Gamma_j + \Gamma_j')\Big)(X'X)^{-1}, \qquad \Gamma_j = \sum_{t=j+1}^{n}\hat u_t\hat u_{t-j}\,x_tx_{t-j}' \tag{221}$$

Without a choice $L = \lfloor 4(n/100)^{2/9}\rfloor$, a rule cited in many texts from Newey & West (1994). Tests and limits use the $t$ distribution with $n - k$ degrees of freedom. With $L = 0$ these are the standard errors of White with a correction for $k$. The same numbers come from `NeweyWest(prewhite = FALSE, adjust = TRUE)` of the package `sandwich`, whose default is another one.

**Breusch–Godfrey test**, for this model and those of section 25: the residuals are regressed on the regressors and on $h$ earlier residuals, with zeros before the first one. Then $nR^2 \sim \chi^2_h$ if the errors do not depend on earlier ones (Breusch 1978, Godfrey 1978). It stays valid with earlier outcomes among the regressors, where the Ljung–Box test does not. $h$ is two seasons, or 10, and at most $n/5$.

### References

- Breusch, T. S. (1978). Testing for autocorrelation in dynamic linear models. *Australian Economic Papers*, 17(31), 334–355.
- Godfrey, L. G. (1978). Testing against general autoregressive and moving average error models when the regressors include lagged dependent variables. *Econometrica*, 46(6), 1293–1301.
- Newey, W. K. & West, K. D. (1987). A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix. *Econometrica*, 55(3), 703–708.
- Newey, W. K. & West, K. D. (1994). Automatic lag selection in covariance matrix estimation. *Review of Economic Studies*, 61(4), 631–653.

---

## 25. Time series: ARDL and error correction

### ARDL

$$y_t = c + \sum_{i=1}^{p}\phi_iy_{t-i} + \sum_{j=1}^{k}\sum_{i=0}^{q_j}\beta_{ji}x_{j,t-i} + u_t \tag{222}$$

is fitted by least squares to the $N = n - \max(p, q_1, \dots, q_k)$ values that have all lags. The same model in changes shows a return to a long-run relation:

$$\Delta y_t = \pi\,(y_{t-1} - \theta_0 - \theta'x_{t-1}) + \text{changes} + u_t, \qquad \pi = \sum_i\phi_i - 1, \qquad \theta_j = -\frac{\sum_i\beta_{ji}}{\pi}, \qquad \theta_0 = -\frac c\pi \tag{223}$$

$\pi$ is the **speed of adjustment** and $\theta_j$ the **long-run effect**. Its variance follows from the delta method with

$$\frac{\partial\theta_j}{\partial\beta_{ji}} = -\frac1\pi, \qquad \frac{\partial\theta_j}{\partial\phi_i} = -\frac{\theta_j}{\pi} \tag{224}$$

The instrumental variable regression of Bewley (1979) gives the same estimates and standard errors, which the R script uses as a check.

**Choice of lags.** Every combination with $1 \le p \le m$ and $0 \le q_j \le m$ is fitted to the same $n - m$ values, and the lowest AICc wins. The winner is then fitted to all values it can use.

**Bounds test** (Pesaran, Shin & Smith 2001), with a constant that is not restricted and no trend, their case III. $F$ tests

$$\pi = 0, \quad \sum_i\beta_{1i} = 0, \quad \dots, \quad \sum_i\beta_{ki} = 0 \tag{225}$$

together. Its distribution depends on whether the predictors wander. Above the limit for predictors that all wander there is a long-run relation; below the limit for predictors that all stay around a level there is no sign of one; between them the test does not decide. The limits for 1 to 10 predictors are those that statsmodels holds for long series. `Validation/bounds_limits.py` simulates them again, 40,000 times with 1,000 steps each.

### Error correction model

The two steps of Engle & Granger (1987):

$$y_t = \theta_0 + \theta'x_t + e_t \tag{226}$$

$$\Delta y_t = c + \pi\hat e_{t-1} + \sum_{i=1}^{p}\gamma_i\Delta y_{t-i} + \sum_{j=1}^{k}\sum_{i=0}^{p}\delta_{ji}\Delta x_{j,t-i} + u_t \tag{227}$$

Both are fitted by least squares. The standard errors of (226) are not valid for series that wander, so the app shows none. $p$ is the one with the lowest AICc, at most 4, over the same values. The long-run relation is tested by the Dickey–Fuller statistic of $\hat e_t$, as in section 9, with MacKinnon's p-value for $k + 1$ series, up to 6.

### Forecasts

(222) and (227) run forward with the later values of the predictors, or with their last ones where there are none. Written in levels, both have coefficients $\phi^*_i$ of earlier outcomes, and the effects $\psi_h$ of an error on later values give

$$\psi_0 = 1, \qquad \psi_h = \sum_{i=1}^{\min(h, p^*)}\phi^*_i\psi_{h-i}, \qquad \mathrm{Var}(y_{n+h} \mid y, x) = \hat\sigma^2\sum_{j=0}^{h-1}\psi_j^2, \qquad \hat\sigma^2 = \frac{\hat u'\hat u}{N - K} \tag{228}$$

with $K$ the number of coefficients. The estimates and the predictors count as known.

### References

- Bewley, R. A. (1979). The direct estimation of the equilibrium response in a linear dynamic model. *Economics Letters*, 3(4), 357–361.
- Engle, R. F. & Granger, C. W. J. (1987). Co-integration and error correction: Representation, estimation, and testing. *Econometrica*, 55(2), 251–276.
- MacKinnon, J. G. (1994). Approximate asymptotic distribution functions for unit-root and cointegration tests. *Journal of Business & Economic Statistics*, 12(2), 167–176.
- Pesaran, M. H., Shin, Y. & Smith, R. J. (2001). Bounds testing approaches to the analysis of level relationships. *Journal of Applied Econometrics*, 16(3), 289–326.

## 26. Checks of proportional hazards and parallel lines

Both are calculated for models without random effects and without random parameters.

### Proportional hazards

The Cox model takes the effect $\beta_j$ of a variable to be the same at all times. Against it stands $\beta_j + \theta_j g(t)$ (Grambsch & Therneau 1994), with $g(t) = 1 - \hat S(t^-)$, where $\hat S(t^-)$ is the Kaplan–Meier share still ongoing just before $t$. The test is the score test of $\theta = 0$ at the estimates $\hat\beta$, so no other model has to be fitted. With $\bar x_{kl}$ and $V_{kl}$ the mean and the covariance of the variables over the rows at risk, weighted by $e^{x'\hat\beta}$ and by Efron's share for the $l$-th of the $d_k$ durations that end at $t_k$,

$$U = \sum_k\sum_{l=1}^{d_k}\begin{pmatrix}1\\ g_k\end{pmatrix}\otimes(x_{kl} - \bar x_{kl}), \qquad I = \sum_k\sum_{l=1}^{d_k}\begin{pmatrix}1 & g_k\\ g_k & g_k^2\end{pmatrix}\otimes V_{kl}, \qquad U'I^{-1}U \sim \chi^2 \tag{229}$$

The test of one variable keeps the rows and columns of all $\beta$ and of its own $\theta$. The level of $g$ has no influence, because $\beta$ takes it up.

### Parallel lines

An ordered model takes the effects to be the same for every boundary $c$ between two categories. Brant (1990) fits a separate binary model of $y \ge c$ for each, $P(y \ge c) = F(x'b_c)$, and compares their coefficients. With $\pi_c = F(x'\hat b_c)$ and $s_c = F'(x'\hat b_c)/[\pi_c(1 - \pi_c)]$, and because $y \ge d$ implies $y \ge c$ for $c \le d$,

$$\mathrm{Cov}(\hat b_c, \hat b_d) = (X'W_{cc}X)^{-1}X'W_{cd}X(X'W_{dd}X)^{-1}, \qquad W_{cd} = \mathrm{diag}\{s_cs_d\,\pi_d(1 - \pi_c)\} \quad (c \le d) \tag{230}$$

The differences $\hat b_c - \hat b_1$ for $c > 1$ give a Wald statistic with $(J - 2)$ degrees of freedom for each coefficient of a variable, $J$ being the number of categories. Brant gives it for the logit, where $s_c = 1$. (230) is the same for any $F$, and the app uses it for the probit too. There is no result if a boundary can be predicted without error.

### References

- Brant, R. (1990). Assessing proportionality in the proportional odds model for ordinal logistic regression. *Biometrics*, 46(4), 1171–1178.
- Grambsch, P. M. & Therneau, T. M. (1994). Proportional hazards tests and diagnostics based on weighted residuals. *Biometrika*, 81(3), 515–526.

## 27. Volatility

### The mean and the errors

$$y_t = c + \sum_{i=1}^{m}\phi_iy_{t-i} + e_t, \qquad e_t = \sqrt{h_t}\,z_t, \qquad E(z_t) = 0, \quad \mathrm{Var}(z_t) = 1 \tag{231}$$

The first $m$ values count as given. $z_t$ is normal, or Student's $t$ with $\nu > 2$ degrees of freedom divided by its standard deviation $\sqrt{\nu/(\nu - 2)}$ (Bollerslev 1987).

### The variance

ARCH (Engle 1982) is the case $q = 0$ of GARCH (Bollerslev 1986). GJR-GARCH (Glosten, Jagannathan & Runkle 1993) adds $\gamma_i$, which counts after errors below zero only:

$$h_t = \omega + \sum_{i=1}^{p}\bigl[\alpha_i + \gamma_i\,\mathbf 1(e_{t-i} < 0)\bigr]e_{t-i}^2 + \sum_{j=1}^{q}\beta_jh_{t-j}, \qquad \omega > 0, \quad \alpha_i, \beta_j, \alpha_i + \gamma_i \ge 0 \tag{232}$$

EGARCH (Nelson 1991) needs no such limits:

$$\log h_t = \omega + \sum_{i=1}^{p}\bigl[\alpha_i\,(|z_{t-i}| - E|z|) + \gamma_iz_{t-i}\bigr] + \sum_{j=1}^{q}\beta_j\log h_{t-j} \tag{233}$$

$E|z|$ is $\sqrt{2/\pi}$ for normal errors and $\sqrt{(\nu - 2)/\pi}\;\Gamma(\tfrac{\nu - 1}{2})/\Gamma(\tfrac{\nu}{2})$ for $t$ errors. The first $\max(p, q)$ variances are the mean of all squared errors.

### Likelihood

$$\ell = -\frac{1}{2}\sum_t\Bigl[\log 2\pi + \log h_t + \frac{e_t^2}{h_t}\Bigr], \qquad \ell_t^{(\nu)} = \log\frac{\Gamma(\frac{\nu + 1}{2})}{\Gamma(\frac{\nu}{2})\sqrt{\pi(\nu - 2)}} - \frac{1}{2}\log h_t - \frac{\nu + 1}{2}\log\Bigl(1 + \frac{e_t^2}{(\nu - 2)h_t}\Bigr) \tag{234}$$

It is maximised from several starts, with exact derivatives and $\log(\nu - 2)$ in place of $\nu$. The standard errors come from its second derivatives. Where (233) has a corner, at an error of exactly 0, the highest point can lie on that corner; the second derivatives then leave the corner out. A model whose highest point lies on a limit of (232) is refused, with the advice to leave out a term.

### Persistence and forecasts

The persistence $\rho$ is $\sum\alpha_i + \sum\beta_j$, for GJR-GARCH with $\tfrac12\sum\gamma_i$ added, and for EGARCH $\sum\beta_j$. For $0 < \rho < 1$ half of a shock is gone after $\log\tfrac12/\log\rho$ steps, and the variance returns to $\omega/(1 - \rho)$, for EGARCH to $\exp\{\omega/(1 - \rho)\}$. For more than one lag the half-life is an approximation.

The variances ahead follow (232) with $E(e_{t}^2) = h_t$ and $E[\mathbf 1(e_t < 0)e_t^2] = h_t/2$ for errors not yet known, and (233) with $E\log h_t$. With $\psi_h$ as in (228) for the coefficients $\phi_i$,

$$\mathrm{Var}(y_{n+h} \mid y) = \sum_{j=0}^{h-1}\psi_j^2\,h_{n+h-j} \tag{235}$$

The intervals take the quantiles of the normal or of the standardised $t$ distribution. Beyond one step this is an approximation.

### Test for changing variance

The squares of $\hat z_t = \hat e_t/\sqrt{\hat h_t}$ are regressed on a constant and their 10 last values, or a fifth of their number if that is less. The number of rows times $R^2$ is $\chi^2$ with as many degrees of freedom as lags if nothing is left (Engle 1982).

### References

- Bollerslev, T. (1986). Generalized autoregressive conditional heteroskedasticity. *Journal of Econometrics*, 31(3), 307–327.
- Bollerslev, T. (1987). A conditionally heteroskedastic time series model for speculative prices and rates of return. *Review of Economics and Statistics*, 69(3), 542–547.
- Engle, R. F. (1982). Autoregressive conditional heteroscedasticity with estimates of the variance of United Kingdom inflation. *Econometrica*, 50(4), 987–1007.
- Glosten, L. R., Jagannathan, R. & Runkle, D. E. (1993). On the relation between the expected value and the volatility of the nominal excess return on stocks. *Journal of Finance*, 48(5), 1779–1801.
- Nelson, D. B. (1991). Conditional heteroskedasticity in asset returns: A new approach. *Econometrica*, 59(2), 347–370.

## 28. Several series together

$y_t$ holds $K$ series, 2 to 8, and $u_t$ their errors with covariance $\Sigma$.

### Vector autoregression

$$y_t = c + \sum_{i=1}^{p}A_iy_{t-i} + u_t \tag{236}$$

Every equation has the same regressors, so least squares for each one is maximum likelihood (Lütkepohl 2005, ch. 3). With $T = n - p$ values and $d = Kp + 1$ coefficients in an equation, $\hat\Sigma = \sum\hat u_t\hat u_t'/(T - d)$ gives the standard errors, $t$ tests and intervals, and $\tilde\Sigma = \sum\hat u_t\hat u_t'/T$ the likelihood. The number of lags has the lowest AICc for several equations (Hurvich & Tsai 1993) over the same values,

$$\ell = -\frac{T}{2}\bigl[K\log 2\pi + K + \log|\tilde\Sigma|\bigr], \qquad \mathrm{AICc} = -2\ell + \frac{2Tm}{T - d - K - 1} \tag{237}$$

with $m$ the number of all parameters, $K(K+1)/2$ of them in $\Sigma$. The app tries 1 to 8 lags, or one more than a season of up to 12, with at least three values for each coefficient. Earlier values of series $j$ help to predict series $i$ if the $F$ test of its $p$ coefficients in equation $i$ rejects that all are zero (Granger 1969). The largest inverse root is the spectral radius $\rho$ of the companion matrix $F$ of the $A_i$, from $\lVert F^{2^s}\rVert^{1/2^s}$.

### Vector error correction

$$\Delta y_t = c + \alpha\beta'y_{t-1} + \sum_{i=1}^{k}\Gamma_i\Delta y_{t-i} + u_t \tag{238}$$

$\beta$ holds $r$ long-run relations and $\alpha$ the speeds at which each series closes their gaps. $R_0$ and $R_1$ are the residuals of $\Delta y_t$ and $y_{t-1}$ on the constant and the earlier changes, and $S_{ij} = R_i'R_j/T$. The eigenvalues $\lambda_1 \ge \dots \ge \lambda_K$ of $S_{11}^{-1}S_{10}S_{00}^{-1}S_{01}$ give Johansen's (1988, 1991) tests of at most $r$ relations,

$$\mathrm{trace}_r = -T\sum_{i=r+1}^{K}\log(1 - \lambda_i), \qquad \mathrm{largest}_r = -T\log(1 - \lambda_{r+1}) \tag{239}$$

The limits are those of MacKinnon, Haug & Michelis (1999) for a constant that is not tied to the relations. `Validation/johansen_limits.py` simulates them. $r$ is the first number whose trace is below its 5% limit, unless the user sets it. If every number is rejected the app takes $K - 1$ and says that the series stay around fixed levels. $r = 0$ gives a VAR of the changes.

The eigenvectors of $\lambda_1, \dots, \lambda_r$ are turned so that $\beta' = (I_r \;\; B')$, and the app shows $-B$: series $i \le r$ in terms of the last $K - r$. With $R_{1b}$ the columns of $R_1$ for these,

$$\mathrm{Var}(\mathrm{vec}\,\hat B') = (R_{1b}'R_{1b})^{-1} \otimes (\hat\alpha'\tilde\Sigma^{-1}\hat\alpha)^{-1} \tag{240}$$

and tests use the normal distribution. The other coefficients follow by least squares with $\hat\beta$ as known, as $\hat\beta$ converges faster. In levels (238) is (236) with $A_1 = I + \alpha\beta' + \Gamma_1$, $A_i = \Gamma_i - \Gamma_{i-1}$ and $A_{k+1} = -\Gamma_k$. The number of lags is that of the best VAR, less one.

### Forecasts, responses and shares

$$\Phi_0 = I, \quad \Phi_h = \sum_{i=1}^{\min(h,p)}\Phi_{h-i}A_i, \qquad \hat\Sigma = PP', \quad \Theta_h = \Phi_hP, \qquad \Sigma_y(h) = \sum_{s=0}^{h-1}\Theta_s\Theta_s' \tag{241}$$

with $P$ lower triangular. $\Theta_h[i, j]$ is the response of series $i$, $h$ steps after a shock of one standard deviation to series $j$ (Sims 1980), and $\sum_{s<h}\Theta_s[i,j]^2/\Sigma_y(h)[i,i]$ the share of series $j$ in the variance of the forecasts of series $i$. With $Q$ the variance of the coefficients of an equation in levels, without the constant and in units of its error variance, and $\theta_{s,j} = (\Theta_s[\cdot,j]', \Theta_{s-1}[\cdot,j]', \dots, \Theta_{s-p+1}[\cdot,j]')'$ with zeros before the shock,

$$\mathrm{Var}(\hat\Theta_h[i,j]) = \sum_{a=0}^{h-1}\sum_{b=0}^{h-1}(\Theta_a\Theta_b')[i,i]\;\theta_{h-1-a,j}'\,Q\,\theta_{h-1-b,j} + \frac{1}{T}\Bigl(\frac{\Theta_h[i,j]^2}{2} + \sum_{l>j}\Theta_h[i,l]^2\Bigr) \tag{242}$$

This is proposition 3.6 of Lütkepohl (2005) written without Kronecker products. The first part comes from the coefficients and the second from $P$.

### Structure left in the errors

With $C_h = \sum_t\hat u_t\hat u_{t-h}'/T$ and $H = \max(k + 3, \min(10, T/5))$ lags, $k$ being the lags of the model (Hosking 1980),

$$Q = T^2\sum_{h=1}^{H}\frac{1}{T - h}\mathrm{tr}(C_h'C_0^{-1}C_hC_0^{-1}) \tag{243}$$

is $\chi^2$ with $K^2(H - p)$ degrees of freedom, and for (238) with $K^2(H - k) - Kr$ (Brüggemann, Lütkepohl & Saikkonen 2006).

### References

- Brüggemann, R., Lütkepohl, H. & Saikkonen, P. (2006). Residual autocorrelation testing for vector error correction models. *Journal of Econometrics*, 134(2), 579–604.
- Granger, C. W. J. (1969). Investigating causal relations by econometric models and cross-spectral methods. *Econometrica*, 37(3), 424–438.
- Hosking, J. R. M. (1980). The multivariate portmanteau statistic. *Journal of the American Statistical Association*, 75(371), 602–608.
- Hurvich, C. M. & Tsai, C.-L. (1993). A corrected Akaike information criterion for vector autoregressive model selection. *Journal of Time Series Analysis*, 14(3), 271–279.
- Johansen, S. (1988). Statistical analysis of cointegration vectors. *Journal of Economic Dynamics and Control*, 12(2–3), 231–254.
- Johansen, S. (1991). Estimation and hypothesis testing of cointegration vectors in Gaussian vector autoregressive models. *Econometrica*, 59(6), 1551–1580.
- Lütkepohl, H. (2005). *New Introduction to Multiple Time Series Analysis*. Springer.
- MacKinnon, J. G., Haug, A. A. & Michelis, L. (1999). Numerical distribution functions of likelihood ratio tests for cointegration. *Journal of Applied Econometrics*, 14(5), 563–577.
- Sims, C. A. (1980). Macroeconomics and reality. *Econometrica*, 48(1), 1–48.

## 29. Structural models

### The parts

$$y_t = \mu_t + \gamma_t + x_t'\beta_t + \varepsilon_t, \qquad \mu_{t+1} = \mu_t + \nu_t + \eta_t, \quad \nu_{t+1} = \nu_t + \zeta_t, \quad \gamma_{t+1} = -\sum_{j=0}^{m-2}\gamma_{t-j} + \omega_t, \quad \beta_{t+1} = \beta_t + \xi_t \tag{244}$$

with independent normal errors (Harvey 1989). The local level has no slope $\nu_t$, the smooth trend no $\eta_t$, and fixed coefficients no $\xi_t$. With all parts in a state $\alpha_t$ of size $d$ this is $y_t = Z_t\alpha_t + \varepsilon_t$, $\alpha_{t+1} = T\alpha_t + R\,e_t$, $\mathrm{Var}(e_t) = Q$.

### Filter and likelihood

Nothing is known about $\alpha_1$: its variance is $P + \kappa P_\infty$ with $P_\infty = I$ and $\kappa \to \infty$. With $a_t, P_t, P_{\infty,t}$ for the state before $y_t$ is known, $v_t = y_t - Z_ta_t$, $M = P_tZ_t'$, $F = Z_tM + \sigma_\varepsilon^2$, $M_\infty = P_{\infty,t}Z_t'$ and $F_\infty = Z_tM_\infty$, the limit is (Koopman 1997)

$$F_\infty > 0: \quad a \mathrel{+}= \frac{M_\infty v}{F_\infty}, \quad P \mathrel{+}= \frac{M_\infty M_\infty' F}{F_\infty^2} - \frac{MM_\infty' + M_\infty M'}{F_\infty}, \quad P_\infty \mathrel{-}= \frac{M_\infty M_\infty'}{F_\infty} \tag{245}$$

$$F_\infty = 0: \quad a \mathrel{+}= \frac{Mv}{F}, \quad P \mathrel{-}= \frac{MM'}{F}, \qquad \text{then} \quad a \to Ta, \quad P \to TPT' + RQR', \quad P_\infty \to TP_\infty T' \tag{246}$$

$$\ell = -\frac12\sum_{F_\infty > 0}\log(2\pi F_\infty) - \frac12\sum_{F_\infty = 0}\Bigl[\log(2\pi F) + \frac{v^2}{F}\Bigr] \tag{247}$$

The parameters are the standard deviations, and the filter carries their exact derivatives. The function is even in each of them, so a part that does not change is an ordinary flat top at zero. Values below $10^{-5}$ of the scale of the series count as zero and get no standard error. The limits of the others are $\hat\sigma\exp(\pm z\,\mathrm{se}/\hat\sigma)$. Inside the calculation the series is measured in units of its changes and each predictor in units of its size. AIC and BIC count the standard deviations and the $d$ unknown states. Some programs leave $2\pi$ out of the first sum of (247), which adds $\frac d2\log 2\pi$ to their log-likelihood.

### Smoothed parts

Backwards from $r = 0$, $N = 0$, with $L = T(I - MZ/F)$,

$$r \leftarrow \frac{Z'v}{F} + L'r, \quad N \leftarrow \frac{Z'Z}{F} + L'NL, \qquad \hat\alpha_t = a_t + P_tr, \quad \mathrm{Var}(\alpha_t \mid y) = P_t - P_tNP_t \tag{248}$$

While states are unknown, $r$ and $N$ are kept in powers of $1/\kappa$ (Durbin & Koopman 2012, ch. 5). The coefficients of (244) are those at the end of the series. Forecasts go on with (246) without new values, and their variance is $F$. Residuals are $v_t/\sqrt{F_t}$ after the first $d$ values.

In R the same results come from the normal distribution of the whole series without any filter: with $y = A\alpha_1 + u$ and $\mathrm{Var}(u) = \Omega$,

$$\ell = -\frac12\Bigl[n\log 2\pi + \log|\Omega| + \log|A'\Omega^{-1}A| + y'\bigl(\Omega^{-1} - \Omega^{-1}A(A'\Omega^{-1}A)^{-1}A'\Omega^{-1}\bigr)y\Bigr] \tag{249}$$

### References

- Durbin, J. & Koopman, S. J. (2012). *Time Series Analysis by State Space Methods* (2nd ed.). Oxford University Press.
- Harvey, A. C. (1989). *Forecasting, Structural Time Series Models and the Kalman Filter*. Cambridge University Press.
- Koopman, S. J. (1997). Exact initial Kalman filtering and smoothing for nonstationary time series models. *Journal of the American Statistical Association*, 92(440), 1630–1638.

## 30. Regimes and counts over time

### Markov switching

A regime $s_t \in \{1, \dots, K\}$, $K$ = 2 or 3, follows a Markov chain with $P_{ij} = P(s_t = j \mid s_{t-1} = i)$ (Hamilton 1989), and

$$y_t = c_{s_t} + \sum_{k=1}^{p}\phi_ky_{t-k} + x_t'\beta + \sigma_{s_t}e_t, \qquad e_t \sim N(0, 1) \tag{250}$$

in which $\phi$ and $\beta$ can depend on $s_t$ too, and $\sigma$ can be the same in all regimes. With $\eta_{tj}$ the density of $y_t$ in regime $j$ and $\pi_1$ the long-run chances of the chain,

$$L_t = \sum_j\pi_{tj}\eta_{tj}, \qquad \pi_{t|t,j} = \frac{\pi_{tj}\eta_{tj}}{L_t}, \qquad \pi_{t+1} = P'\pi_{t|t}, \qquad \ell = \sum_t\log L_t \tag{251}$$

and the chances given the whole series are, going back (Kim 1994),

$$\pi_{t|n,i} = \pi_{t|t,i}\sum_j\frac{P_{ij}\,\pi_{t+1|n,j}}{\pi_{t+1,j}} \tag{252}$$

The rows of $P$ are multinomial logits against staying, and $\log\sigma$ is used for $\sigma$. The likelihood has several tops and grows without limit if one $\sigma_j$ closes in on a few equal values, so 18 climbs start from regimes guessed from the size, the sign and the time of the errors of an ordinary regression, and deviations below 3% of that of the series do not count. With three regimes, chances that fall toward zero are set to zero if the regime can be left in another way. They count as parameters and have no standard error. Standard errors come from the curvature by the delta method. Limits are symmetric in $\log\sigma$ and in the logit of a chance. A regime lasts $1/(1 - P_{jj})$ steps on average. Regimes are numbered by the mean of $y_t$ weighted with (252).

The fitted value is $m_t = \sum_j\pi_{tj}\mu_{tj}$ and the residual is $(y_t - m_t)/v_t^{1/2}$ with $v_t = \sum_j\pi_{tj}(\sigma_j^2 + \mu_{tj}^2) - m_t^2$. Means of later values are exact, from the chance of each regime and the mean of the last values in it:

$$w_j^{(h)} = \sum_iP_{ij}w_i^{(h-1)}, \qquad M_j^{(h)} = w_j^{(h)}(c_j + x_{n+h}'\beta_j) + \sum_k\phi_{jk}\sum_i P_{ij}\,M_{i,k}^{(h-1)} \tag{253}$$

with $M_{i,k}$ the mean of $y_{n+h-k}$ times the indicator of regime $i$ one step before.

### Threshold autoregression

$$y_t = a_0 + \sum_k a_ky_{t-k} + u_t \;\text{ if } y_{t-d} \le r, \qquad y_t = b_0 + \sum_k b_ky_{t-k} + u_t \;\text{ if } y_{t-d} > r \tag{254}$$

(Tong 1990). $r$ and $d$ minimize the sum of squares $S(r, d)$ over all observed values that leave at least 15% of the $n$ values, and more than there are coefficients, on both sides. Without a set delay, $d$ runs over the lags. Given $r$ and $d$ the coefficients have the standard errors of least squares with the common variance $S/(n - 2k)$, $k = p + 1$, and normal tests. AIC and BIC count $2k$ coefficients, the variance and $r$. The interval of $r$ reaches over all values with (Hansen 2000)

$$n\,\frac{S(r, \hat d) - S(\hat r, \hat d)}{S(\hat r, \hat d)} \le -2\log\bigl(1 - \sqrt{0.95}\bigr) = 7.35 \tag{255}$$

The test for a threshold is $F = n(S_0 - \hat S)/\hat S$ with $S_0$ of one equation for all values. As $r$ means nothing without a threshold, $F$ has no standard distribution. Its p-value is the share of 1,000 series $\hat u_tz_t$, used in place of $y_t$ with the same regressors, whose $F$ is at least as large (Hansen 1996). $\hat u_t$ are the errors of the single equation and $z_t$ independent normal numbers, which keeps the test valid if the variance changes over time.

### Counts

$y_t$ is Poisson or negative binomial with mean $\lambda_t$ and variance $\lambda_t$ or $\lambda_t + \lambda_t^2/\varphi$, and

$$\lambda_t = \beta_0 + \sum_k\beta_ky_{t-k} + \sum_l\alpha_l\lambda_{t-l} + x_t'\eta \quad\text{or}\quad \nu_t = \beta_0 + \sum_k\beta_k\log(y_{t-k} + 1) + \sum_l\alpha_l\nu_{t-l} + x_t'\eta, \;\; \nu_t = \log\lambda_t \tag{256}$$

(Ferland, Latour & Oraichi 2006; Fokianos & Tjøstheim 2011; Liboschik, Fokianos & Fried 2017). Every $y$ and $\lambda$ before the series is the mean of the series. All parameters, $\log\varphi$ among them, are estimated together by maximum likelihood, with standard errors from the curvature. In the linear form a coefficient may be negative as long as every $\lambda_t$ of the series stays above 0. Residuals are $(y_t - \lambda_t)/\mathrm{Var}(y_t)^{1/2}$, and the sum of their squares divided by $n$ less the number of parameters is about 1 if the distribution suits. In the linear form the means of later counts follow from (256) with each count replaced by its mean. Other programs start the recursion in other ways or estimate $\varphi$ in a second step, which changes the estimates a little.

### Simulated intervals

The later values of these models have no simple distribution. The app follows 10,000 futures step by step and takes the 2.5%, 10%, 90% and 97.5% points of each step, and also the mean where there is no formula for it: after the first step, for thresholds and for log-linear counts. Uniform numbers come from $z_{i+1} = 48271\,z_i \bmod (2^{31} - 1)$ with $z_0 = 20000$ (Park & Miller 1988), and normal numbers and counts from the inverses of their distributions, so every program that does the same gets the same intervals.

### References

- Ferland, R., Latour, A. & Oraichi, D. (2006). Integer-valued GARCH process. *Journal of Time Series Analysis*, 27(6), 923–942.
- Fokianos, K. & Tjøstheim, D. (2011). Log-linear Poisson autoregression. *Journal of Multivariate Analysis*, 102(3), 563–578.
- Hamilton, J. D. (1989). A new approach to the economic analysis of nonstationary time series and the business cycle. *Econometrica*, 57(2), 357–384.
- Hansen, B. E. (1996). Inference when a nuisance parameter is not identified under the null hypothesis. *Econometrica*, 64(2), 413–430.
- Hansen, B. E. (2000). Sample splitting and threshold estimation. *Econometrica*, 68(3), 575–603.
- Kim, C.-J. (1994). Dynamic linear models with Markov-switching. *Journal of Econometrics*, 60(1–2), 1–22.
- Liboschik, T., Fokianos, K. & Fried, R. (2017). tscount: An R package for analysis of count time series following generalized linear models. *Journal of Statistical Software*, 82(5), 1–51.
- Park, S. K. & Miller, K. W. (1988). Random number generators: good ones are hard to find. *Communications of the ACM*, 31(10), 1192–1201.
- Tong, H. (1990). *Non-linear Time Series: A Dynamical System Approach*. Oxford University Press.

## 31. Interaction terms

### Model

The index gets the product of two explanatory variables that are also in the model on their own:

$$\eta_i = b_0 + b_1v_i + b_2w_i + b_{12}v_iw_i + c_i'g + o_i, \qquad E[y_i] = F(\eta_i) \tag{257}$$

A variable with categories has one column for each category but the reference, and the product has one column for each pair of such columns. $F$ is the logistic or normal distribution function, $e^\eta$ for counts, or $\eta$ itself in linear regression. The likelihood, its derivatives and the estimation do not change, because a product is one more column of $x_i$.

### Average effect of one variable

Let $x_i(v)$ be row $i$ with $v$ set to a value **in every column that contains it**, and $d_i = \partial x_i/\partial v$, which is 1 in the column of $v$ and $w_i$ in the column of the product.

$$\text{Number:}\quad m = \frac1n\sum_i F'(\eta_i)\,d_i'b, \qquad \frac{\partial m}{\partial b} = \frac1n\sum_i\big(F''(\eta_i)\,(d_i'b)\,x_i + F'(\eta_i)\,d_i\big) \tag{258}$$

$$\text{Category:}\quad m = \frac1n\sum_i\big(F(\eta_i^1) - F(\eta_i^0)\big), \qquad \frac{\partial m}{\partial b} = \frac1n\sum_i\big(F'(\eta_i^1)\,x_i^1 - F'(\eta_i^0)\,x_i^0\big) \tag{259}$$

$x_i^1$ and $x_i^0$ are the row in the category and in the reference. Without an interaction these are the formulas the app has now. The standard error is $\big(\tfrac{\partial m}{\partial b}{}'V\tfrac{\partial m}{\partial b}\big)^{1/2}$.

### Interaction effect

It says how much the effect of one variable on the **expected outcome** changes with the other (Ai & Norton 2003). In a nonlinear model it is not $b_{12}$, can have the other sign, and can be there even if $b_{12} = 0$. With $e_i = \partial x_i/\partial w$ and $r_i = \partial^2x_i/\partial v\,\partial w$:

$$\text{Two numbers:}\quad \frac1n\sum_i\big(F'(\eta_i)\,r_i'b + F''(\eta_i)\,(d_i'b)(e_i'b)\big) \tag{260}$$

$$\text{Number and category:}\quad \frac1n\sum_i\big(F'(\eta_i^1)\,d_i^{1\prime}b - F'(\eta_i^0)\,d_i^{0\prime}b\big) \tag{261}$$

$$\text{Two categories:}\quad \frac1n\sum_i\big(F(\eta_i^{11}) - F(\eta_i^{01}) - F(\eta_i^{10}) + F(\eta_i^{00})\big) \tag{262}$$

(260) for one row is their eq. (2), and the delta method their eq. (5). They give the effect for each row; the app averages it over the rows. The gradient of (260) is the mean of

$$F''(r'b)\,x + F'r + F'''(d'b)(e'b)\,x + F''\big((e'b)\,d + (d'b)\,e\big) \tag{263}$$

and those of (261) and (262) follow from (258) and (259). In linear regression all three are $b_{12}$.

### Tests

If $w$ is replaced by $w + a$, the same model has $b_1 + ab_{12}$ in place of $b_1$. So a test of $b_1 = 0$ alone depends on where $w$ has its zero. The app tests

- the product: all its columns are left out;
- each of its variables **together with** the products that contain it.

Neither depends on the zero of the other variable or on the reference category.

### Limits

- Every pair of categories needs rows. Otherwise the app names the pair that has none.
- VIF is not shown for a variable with a product, because it is high by construction.
- Not with random effects, and not in the second part of a model with two parts.

### References

- Ai, C. & Norton, E. C. (2003). Interaction terms in logit and probit models. *Economics Letters*, 80(1), 123–129.

## 32. Standard errors for related rows

Rows $i$ belong to clusters $g = 1, \dots, G$, such as the unit observed several times. The coefficients are those of the ordinary model. Only their covariance changes:

$$V = c\;H^{-1}\Big(\sum_{g=1}^G s_gs_g'\Big)H^{-1}, \qquad s_g = \sum_{i \in g}s_i \tag{264}$$

$s_i$ is the gradient of row $i$'s log-likelihood in **all** parameters, and $H$ minus the Hessian at the estimates. For least squares $s_i = x_i\hat u_i$ and $H = X'X$, which is eq. (10) and (11) of Cameron & Miller (2015). It allows for any relation between rows of a cluster and for variances that differ, and takes the clusters to be independent (Liang & Zeger 1986, cited in Cameron & Miller 2015).

| Model | $s_i$ for $b$ | Further parameter |
| --- | --- | --- |
| Linear | $x_i\hat u_i$ | – |
| Logit, Poisson | $x_i(y_i - F(\eta_i))$, $x_i(y_i - \mu_i)$ | – |
| Probit | $x_iq_im_i$ of (6) | – |
| NB2 | $x_i(y_i - \mu_i)/(1 + \alpha\mu_i)$ | $\log\alpha$: $\sum_{k<y_i}\frac{\alpha k}{1+\alpha k} + \frac{\log(1+\alpha\mu_i)}{\alpha} - \frac{(1+\alpha y_i)\mu_i}{1+\alpha\mu_i}$ |

### Small samples

$$c = \frac{G}{G-1}\cdot\frac{n-1}{n-k} \;\text{(least squares)}, \qquad c = \frac{G}{G-1} \;\text{(maximum likelihood)} \tag{265}$$

(Cameron & Miller 2015, eq. 12 and the text after it.) Limits and tests of one coefficient use $t$ with $G-1$ degrees of freedom, and a test of $h$ coefficients

$$F = \frac1h\,(Rb)'(RVR')^{-1}(Rb) \sim F(h, G-1) \tag{266}$$

For models other than least squares most programs use the normal and $\chi^2$ distributions. Cameron & Miller (2015, section VII.A) find it reasonable to use $t$ and $F$ there too, and the app does.

### Limits

- The rank of $V$ is at most $\min(k, G-1)$, so (266) needs $h \le G - 1$. Otherwise the joint test is left out with the reason.
- Likelihood ratio tests do not hold for related rows. (266) takes their place. AIC and BIC get a note.
- Few clusters make the limits too narrow. So do few clusters **with the intervention**, even if there are many others (section VI.D.2 there).
- Average effects (258) to (263) use $V$ as it is.

Trial, 4,000 data sets each: share of 95% limits that hold the true extra change of the treated. 10 rows per cluster.

| Clusters, treated | Linear, normal | Linear, $t$ | Poisson, normal | Poisson, $t$ |
| --- | --- | --- | --- | --- |
| 6, 3 | 85.5% | 92.3% | 81.2% | 89.0% |
| 10, 5 | 90.7% | 93.7% | 87.8% | 92.0% |
| 20, 10 | 92.1% | 93.5% | 91.8% | 93.8% |
| 50, 25 | 94.2% | 94.8% | 94.2% | 94.9% |
| 20, 2 | 72.9% | 75.3% | 70.1% | 72.5% |
| 50, 3 | 79.4% | 80.2% | 77.1% | 77.9% |

The app's own engine, by `oas-study clusters`, with the same number of data sets: 92.0% (linear) and 91.2% (Poisson) with 6 clusters, 3 treated; 94.6% and 94.5% with 30, 15 treated; 88.4% and 87.1% with 50, 5 treated; 93.5% and 93.2% with 50, 10 treated. So the app warns below about 30 clusters, and below 10 on either side of a comparison.

### Compared with packages

| Package | Result |
| --- | --- |
| `sandwich` (`vcovCL`) | Same for linear (type HC1), logit and Poisson (HC0). Probit: uses the expected information, 2% apart in the trial. NB2: leaves $\alpha$ out, up to 18% apart |
| statsmodels | Same for linear, logit, probit, Poisson and NB2, after its factor $(n-1)/(n-\text{parameters})$ |
| `fixest` | Same for linear and logit, after the same factor |

### References

- Cameron, A. C. & Miller, D. L. (2015). A practitioner's guide to cluster-robust inference. *Journal of Human Resources*, 50(2), 317–372.
- Liang, K.-Y. & Zeger, S. L. (1986). Longitudinal data analysis using generalized linear models. *Biometrika*, 73(1), 13–22.

## 33. Interrupted time series

### Model

$$y_t = \beta_0 + \beta_1t + \beta_2D_t + \beta_3(t - T_0)D_t + x_t'\gamma + e_t, \qquad D_t = 1 \text{ from } t = T_0 \text{ on, before } 0 \tag{267}$$

$T_0$ is the first time with the intervention. $\beta_1$ is the slope before it, $\beta_2$ the change in level at $T_0$, $\beta_3$ the change in slope, and $\beta_1 + \beta_3$ the slope after it. $x_t$ holds the season, as indicators, and other predictors. This is eq. (1) of Turner et al. (2021), the corrected equation of Lopez Bernal et al. (2020), and eq. (1) of Linden (2015) with the coding of his section 2.3. With $tD_t$ in place of $(t - T_0)D_t$, $\beta_2$ would be the change at $t = 0$, which means nothing.

A change in level only leaves out $\beta_3$, one in slope only $\beta_2$. The user chooses before seeing the results.

### Effects

With $z_t$ the row of (267) and $z_t^0$ the same row with $D_t = 0$, so without the intervention:

$$\delta_h = (z_{T_0+h} - z^0_{T_0+h})'\beta = \beta_2 + \beta_3h, \qquad \mathrm{Var}(\delta_h) = w'Vw, \quad w = z - z^0 \tag{268}$$

$$\text{Average over the } m \text{ times from } T_0: \quad \bar\delta = \beta_2 + \beta_3\frac{m-1}2 \tag{269}$$

$$\text{In per cent of the value expected without it:}\quad p = \frac{w'\beta}{z^{0\prime}\beta}, \qquad \frac{\partial p}{\partial\beta} = \frac{w - p\,z^0}{z^{0\prime}\beta} \tag{270}$$

For the average, $w$ and $z^0$ are averages over these times. If the outcome is a logarithm, the change is $100(e^{\delta_h} - 1)$ per cent, with the limits of $\delta_h$ turned in the same way. (270) is not shown if the expected value is 0 or below.

### Errors that depend on the one before

$$e_t = \rho e_{t-1} + a_t, \quad a_t \sim N(0, \sigma^2), \quad |\rho| < 1 \tag{271}$$

The covariance of $e$ is $\sigma^2P^{-1}$, where $P$ has $1, 1+\rho^2, \dots, 1+\rho^2, 1$ on the diagonal, $-\rho$ beside it, and the determinant $1 - \rho^2$. With $I = Z'PZ$, $\hat\beta = I^{-1}Z'Py$ and $S = (y - Z\hat\beta)'P(y - Z\hat\beta)$, the **restricted** log-likelihood is

$$\ell_R(\rho, \sigma^2) = -\frac12\Big((n-k)\log(2\pi\sigma^2) + \frac S{\sigma^2} - \log(1-\rho^2) + \log|I| - \log|Z'Z|\Big) \tag{272}$$

$$\hat\sigma^2 = \frac S{n-k}, \qquad V = \hat\sigma^2I^{-1} \tag{273}$$

Ordinary maximum likelihood, as in section 22, takes $\rho$ too small in short series. Turner et al. (2021) recommend (272) after 800 scenarios. Put $\hat\sigma^2$ into (272) and only $\rho$ is left to search for.

The limits allow for not knowing $\rho$ through Satterthwaite's degrees of freedom. For an effect $w'\beta$ with variance $q = w'Vw$,

$$\nu = \frac{2q^2}{g'Ag}, \qquad g = \Big(\frac{\partial q}{\partial\rho}, \frac{\partial q}{\partial\log\sigma^2}\Big) = \Big(-\frac{w'V(Z'\dot PZ)Vw}{\hat\sigma^2},\; q\Big) \tag{274}$$

$A$ is the inverse of minus the Hessian of (272) in $(\rho, \log\sigma^2)$, and $\dot P = \partial P/\partial\rho$ has $0, 2\rho, \dots, 2\rho, 0$ on the diagonal and $-1$ beside it. $\nu$ is at least 2, as Turner et al. advise, and at most $n - k$.

Trial, 2,500 to 3,000 data sets each: share of 95% limits that hold the true effect, for the change in level / the effect at the last time.

| Values before + after, $\rho$ | Least squares | Newey–West | AR(1), ML | (272), $t_{n-k}$ | (272), (274) |
| --- | --- | --- | --- | --- | --- |
| 12 + 12, 0 | 95 / 95 | 84 / 85 | 90 / 90 | 93 / 93 | 95 / 95 |
| 12 + 12, 0.6 | 77 / 69 | 75 / 65 | 83 / 77 | 90 / 89 | 92 / 95 |
| 24 + 24, 0 | 95 / 95 | 87 / 88 | 92 / 93 | 93 / 93 | 94 / 95 |
| 24 + 24, 0.6 | 71 / 66 | 76 / 71 | 88 / 85 | 92 / 92 | 93 / 95 |

### Errors by Newey–West

Least squares with (221). It allows for more kinds of dependence, but its limits are too narrow unless the series is long, as the table shows. The app needs the whole matrix for (268) to (270), not only its diagonal.

The app's own engine, by `oas-study interrupted`, 4,000 data sets each, for the change in level / the effect at the last time:

| Times before and after | $\rho$ | Related errors | Newey–West | Independent |
| --- | --- | --- | --- | --- |
| 12 and 12 | 0 | 94.6% / 95.5% | 85.6% / 84.3% | 95.2% / 94.5% |
| 12 and 12 | 0.3 | 93.0% / 95.8% | 79.9% / 76.4% | 88.2% / 85.8% |
| 12 and 12 | 0.6 | 92.4% / 95.0% | 73.8% / 65.3% | 76.5% / 69.9% |
| 24 and 24 | 0 | 94.9% / 95.5% | 87.3% / 87.7% | 94.8% / 95.4% |
| 24 and 24 | 0.3 | 94.8% / 94.9% | 83.9% / 80.9% | 87.0% / 84.6% |
| 24 and 24 | 0.6 | 92.6% / 95.6% | 76.3% / 71.9% | 70.3% / 66.1% |
| 60 and 36 | 0 | 95.1% / 95.7% | 90.5% / 92.6% | 94.6% / 95.4% |
| 60 and 36 | 0.3 | 94.5% / 95.6% | 86.4% / 87.7% | 84.6% / 84.5% |
| 60 and 36 | 0.6 | 94.0% / 95.2% | 80.1% / 80.0% | 68.4% / 67.5% |

### Transition

Times while the intervention is being introduced get an indicator each, and $T_0$ is the first time after them. For least squares this gives the coefficients of a series without these times, and their residuals are 0, while the distances between the other times stay right.

### Comparison series

With a second series without the intervention, $y^1_t$ and $y^0_t$, (267) is fitted to the difference $y^1_t - y^0_t$. For least squares the coefficients are $\hat\beta^1 - \hat\beta^0$, which are $\beta_4$ to $\beta_7$ of eq. (3) of Linden (2015). Fitting both series together, as he does, takes their errors as independent. The difference allows for what they share, so its limits are narrower if both move together. Both need the same times and the same unit. For logarithms the effect is a ratio of ratios.

### Limits

- (267) needs at least two times on each side. Below 24 values in all the app warns, as Turner et al. advise at least 24. With 12 or fewer they prefer ordinary least squares, whatever the dependence.
- Dependence is not tested first to choose a method, because such tests miss it in short series (the same paper).
- Without a comparison series, anything else that happened at $T_0$ counts as effect.

### Published example

Cigarette sales per head in California, 1970 to 2000, with Proposition 99 from 1989 (Linden 2015, pp. 489–490): all printed digits of the four coefficients, their Newey–West errors with one lag, the slope after 1989 and the F test agree.

### References

- Abadie, A., Diamond, A. & Hainmueller, J. (2010). Synthetic control methods for comparative case studies. *Journal of the American Statistical Association*, 105(490), 493–505.
- Linden, A. (2015). Conducting interrupted time-series analysis for single- and multiple-group comparisons. *Stata Journal*, 15(2), 480–500.
- Linden, A. (2017). A comprehensive set of postestimation measures to enrich interrupted time-series analysis. *Stata Journal*, 17(1), 73–88.
- Lopez Bernal, J., Cummins, S. & Gasparrini, A. (2017). Interrupted time series regression for the evaluation of public health interventions: a tutorial. *International Journal of Epidemiology*, 46(1), 348–355. Corrected in 2020, 50(3), 1045.
- Turner, S. L., Forbes, A. B., Karahalios, A., Taljaard, M. & McKenzie, J. E. (2021). Evaluation of statistical methods used in the analysis of interrupted time series studies: a simulation study. *BMC Medical Research Methodology*, 21, 181.

## 34. Difference-in-differences

### Model

Row $i$ belongs to a unit, such as a site. $T_i$ is 1 if the unit ever gets the intervention, and $A_i$ is 1 from its start on, for **all** units:

$$\eta_i = b_0 + b_1T_i + b_2A_i + b_3D_i + c_i'g + o_i, \qquad D_i = T_iA_i, \qquad E[y_i] = F(\eta_i) \tag{275}$$

$F$ is that of (257). Linear, logit, probit, Poisson and NB2 can be used. With two groups, two periods and no $c_i$, least squares gives the difference of the differences of the four means.

$A_i$ can give way to a level for every period but the first, which takes up whatever happened to all units in a period. In linear and Poisson regression $T_i$ can give way to a level for every unit but the first. Logit, probit and NB2 are left out there, because the many levels of units bias their estimates or errors when units have few rows.

### Effect

$\eta_i^0 = \eta_i - b_3D_i$ is the index without the intervention. With $n_1$ rows that have $D_i = 1$, the average effect on the treated is

$$\tau = \frac1{n_1}\sum_{D_i = 1}\big(F(\eta_i) - F(\eta_i^0)\big), \qquad \frac{\partial\tau}{\partial b} = \frac1{n_1}\sum_{D_i = 1}\big(F'(\eta_i)\,x_i - F'(\eta_i^0)\,x_i^0\big) \tag{276}$$

with $x_i^0$ the row with $D_i = 0$. This is the effect of Puhani (2012) for models that are not linear. It is **not** the interaction effect (262), which would take the difference of the differences on the scale of $F$. In linear regression $\tau = b_3$. For counts the app also gives the ratio and the change in per cent

$$e^{b_3}, \qquad 100\,(e^{b_3} - 1) \tag{277}$$

with the limits of $b_3$ turned in the same way: how many times as many events there are as without the intervention. What the treated rows were expected to have without it is the mean of $F(\eta_i^0)$, for each period in the plot. With an exposure $z_i$ the plot shows $\sum y_i/\sum z_i$.

### Standard errors

Those of section 32, with the units as clusters unless the user chooses larger ones. The number of coefficients $k$ in $c$ leaves out the levels of units that lie within one cluster each:

$$c = \frac G{G - 1}\,\frac{n - 1}{n - (k - N + 1)} \tag{278}$$

with $N$ units, because those levels do not take anything from the clusters (Cameron & Miller 2015, section III.B). In Poisson regression units without any event say nothing about the other coefficients and are left out.

### Were the groups alike before?

The model takes for granted that without the intervention both groups would have changed alike on the scale of $\eta$. That cannot be tested. What can be tested is whether they did before it. With periods $p = 1, \dots, P$ before the start and levels for all periods, two models add to (275)

$$\sum_{p=1}^{P-1}\lambda_p\,T_i\,1[p_i = p], \qquad H_0\colon \lambda = 0 \tag{279}$$

$$\lambda\,T_i\,(p_i - P)\,1[p_i \le P], \qquad H_0\colon \lambda = 0 \tag{280}$$

(279) asks whether the gap between the groups was the same in all periods before, and (280) whether it grew or shrank steadily. Both need $P \ge 3$. (279) has $P - 1$ coefficients, and its test by (266) is only shown if the smaller group has at least five clusters for each of them; the trials below say why. A large p-value does **not** show that the groups were alike: the data may be too few to tell.

### Limits

- One start for all units. If the group of a unit changes over time, or units start at different dates, the app stops. (275) then compares units that start late with units that have already started, and can mix up the effects (Goodman-Bacon 2021).
- All four combinations of $T$ and $A$ need rows.
- Few units with the intervention make the errors much too small, however many others there are (section 32).
- The effect is that on the units that got the intervention, and not on any others.

### Trials

`oas-study before-after`, 1,000 data sets for each line. Units with a level of their own, shocks shared by all units in a period, errors that depend on the one before (0.5) and three periods after the start. The units are the clusters. Share of 95% limits that hold the true effect, and share of data sets in which each test before the start has $p < 0.05$ although the groups did **not** differ. 5% would be right. Linear / Poisson.

| Units, with it | Periods before | Limits hold the effect | (279) | (280) |
| --- | --- | --- | --- | --- |
| 12, 6 | 3 | 94.8% / 93.5% | 5.8% / 9.5% | 4.5% / 6.9% |
| 12, 6 | 5 | 94.5% / 91.2% | 14.8% / 25.2% | 5.6% / 7.1% |
| 20, 10 | 3 | 93.9% / 93.1% | 4.7% / 9.0% | 4.9% / 7.1% |
| 20, 10 | 5 | 95.1% / 94.1% | 8.8% / 16.0% | 4.7% / 6.7% |
| 20, 10 | 8 | 94.6% / 92.8% | 19.3% / 30.0% | 4.6% / 6.5% |
| 30, 15 | 4 | 94.9% / 93.8% | 6.3% / 10.6% | 5.9% / 6.5% |
| 30, 15 | 6 | 94.7% / 93.1% | 7.0% / 14.0% | 4.4% / 6.1% |
| 50, 20 | 5 | 94.9% / 93.5% | 7.1% / 9.0% | 5.3% / 6.0% |
| 50, 20 | 8 | 93.8% / 93.7% | 10.2% / 12.7% | 5.4% / 5.8% |
| 50, 20 | 12 | 94.3% / 94.9% | 16.2% / 22.8% | 4.5% / 5.8% |
| 50, 10 | 3 | 92.8% / 92.1% | 10.2% / 8.9% | 6.6% / 7.7% |
| 50, 10 | 5 | 92.5% / 91.3% | 13.4% / 18.4% | 5.7% / 10.1% |
| 50, 5 | 3 | 86.5% / 85.4% | 21.1% / 23.1% | 11.0% / 12.8% |
| 50, 3 | 3 | 79.3% / 78.7% | 41.7% / 42.0% | 19.5% / 21.6% |

- (279) finds differences that are not there unless the **smaller** group has many clusters for each coefficient. With at least five, its share is between 4.7% and 10.6%, so the app shows it only then. (280) has one coefficient and holds up much better.
- With fewer than 10 units in the smaller group the limits are too narrow, and the app warns.

If the treated units drift away by 0.1 (linear) or 0.05 (Poisson) in each period, with five periods before, the effect is badly wrong, and the tests mostly do not notice:

| Units, with it | True effect | Mean estimate | Limits hold the effect | (280) notices |
| --- | --- | --- | --- | --- |
| 20, 10 | −0.5 / −0.3 | −0.11 / −0.10 | 84.2% / 81.7% | 9.1% / 10.9% |
| 50, 25 | −0.5 / −0.3 | −0.11 / −0.10 | 66.2% / 68.1% | 18.7% / 14.2% |

This is why the app says next to both tests that a large p-value proves nothing.

### Compared with packages

On `base_did`, the panel that comes with the R package `fixest` (108 units, ten periods), `Validation/packages_before_after.R` gets the same as `fixest` for the effect, its error and (279) in least squares, with and without levels of units and periods, and for Poisson regression after the factor $(n-1)/(n-k)$. The average effect (276) of a logit is that of `marginaleffects` with the errors of `sandwich`.

### References

- Puhani, P. A. (2012). The treatment effect, the cross difference, and the interaction term in nonlinear "difference-in-differences" models. *Economics Letters*, 115(1), 85–87.
- Goodman-Bacon, A. (2021). Difference-in-differences with variation in treatment timing. *Journal of Econometrics*, 225(2), 254–277.
- Cameron, A. C., & Miller, D. L. (2015). A practitioner's guide to cluster-robust inference. *Journal of Human Resources*, 50(2), 317–372.

## 35. Counts before and after, with a comparison group

For counts of events, such as crashes or falls, at units that all got the intervention, and at other units that did not. One number for each group before and after is enough.

### Notation

| Symbol | Meaning |
| --- | --- |
| $K$, $L$ | Events in the group with the intervention, before and after |
| $M$, $N$ | Events in the comparison group, before and after |
| $d$ | Time (or other exposure) after, divided by that before, for the same group |
| $\pi$ | Number expected after the start without the intervention |
| $\theta$ | Effect ratio: expected number with the intervention, divided by $\pi$. For crashes, the crash modification factor (CMF) |

Counts are Poisson given the level of the unit. All variances below follow from this.

### The ratio

From an estimate $\hat\pi$ with variance $V$, and with $v = V/\hat\pi^2$:

$$\hat\theta = \frac{L/\hat\pi}{1 + v} \tag{281}$$

The divisor is there because $E[1/\hat\pi] \approx (1 + v)/\pi$. The change in per cent is $100(\hat\theta - 1)$. Two forms of its variance are in use:

$$\text{Var}\,\hat\theta = \left(\frac{L}{\hat\pi}\right)^2\frac{1/L + v}{(1 + v)^2} \quad \text{(Hauer)} \qquad \left(\frac{L}{\hat\pi}\right)^2\frac{1/L + v}{1 + v} \quad \text{(Highway Safety Manual)} \tag{282}$$

- The first is that of Hauer (1997), as given by Persaud & Lyon (2007), eq. (6), and is what the delta method gives. They print it with $\hat\theta$; the delta method has $L/\hat\pi$ in its place, which is used here, and which held the true effect more often in the trials.
- The user chooses. The first is the default. The estimate is the same.

**Limits.** On the log scale, which keeps them above 0:

$$\hat\theta\exp\left(\pm z\sqrt{1/L + v}\right) \tag{283}$$

The user can choose $\hat\theta \pm z\sqrt{\text{Var}\,\hat\theta}$ with either form of (282) instead. The choice of form only matters there. The p-value for $\theta = 1$ uses the same scale as the limits.

### Without a comparison group

Sums over the units $j$, each with its own $d_j$:

$$\hat\pi = \sum_j d_jK_j, \qquad V = \sum_j d_j^2K_j \tag{284}$$

This counts everything that changed over time as effect. It is shown as a first look, with that warning.

### With a comparison group

$$\hat\pi = \hat r\sum_j d_jK_j, \qquad \hat r = \frac{N/d_C}{M + 1}, \qquad v = \frac{\sum_j d_j^2K_j}{\left(\sum_j d_jK_j\right)^2} + \frac1M + \frac1N + \hat\omega^2 \tag{285}$$

- $d_C$ is the time ratio of the comparison group. $\hat r$ is its change in the rate. $M + 1$ is the same as $(N/M)/(1 + 1/M)$ and takes away nearly all bias, because $E[1/(M+1)] = (1 - e^{-m})/m$.
- $\hat\omega^2$ is how much the two groups drift apart by themselves, (287).
- Without $\hat\omega^2$ and the corrections, the ratio and the error of its log are those of a Poisson model with the group, the period and their product: section 34 without levels of units. If the data have several units in both groups, section 34 is the better choice.

### Is the comparison group a good one?

With $P \ge 3$ periods of equal length before the start, and counts $K_t$ and $M_t$ in them, one ratio for each pair of neighbours (Hauer 1997, as described by Persaud & Lyon 2007, p. 552):

$$o_t = \frac{K_tM_{t+1}/(M_tK_{t+1})}{1 + 1/M_t + 1/K_{t+1}}, \qquad t = 1, \dots, P-1 \tag{286}$$

If both groups move alike, their mean $\bar o$ is close to 1. The app shows $\bar o \pm z\,s_o/\sqrt{P-1}$, with the standard deviation $s_o$, and warns if 1 is outside. What their spread has beyond chance is the drift:

$$\hat\omega^2 = \max\left(0,\ s_o^2 - \frac{1}{P-1}\sum_t\left(\frac1{K_t} + \frac1{K_{t+1}} + \frac1{M_t} + \frac1{M_{t+1}}\right)\right) \tag{287}$$

With fewer than three periods $\hat\omega^2$ is left out, and the app says that the limits are then too narrow if the groups drift.

### Trials

`comparison_group.py`. Share of 95% limits that hold the true ratio, 200,000 data sets each, no drift. Ratio 1, and 0.7 in brackets if it differs by more than 0.5 points:

| Expected $K$, $M$ | Hauer, $L/\hat\pi$ | Manual | Hauer, $\hat\theta$ | Log (283) |
| --- | --- | --- | --- | --- |
| 10, 20 | 86.9% (86.2%) | 88.6% (87.9%) | 83.1% (82.5%) | 95.5% |
| 20, 50 | 90.7% | 91.5% | 89.2% (88.6%) | 95.2% |
| 50, 200 | 93.4% | 93.7% | 92.8% | 95.1% |
| 200, 1000 | 94.6% | 94.7% | 94.4% | 95.0% |

So (283) is the default for the limits. With groups that drift (60 and 240 events in a period, standard deviation 0.15 of the log ratio, 20,000 data sets), log limits:

| Drift | Periods before | Without $\hat\omega^2$ | With $\hat\omega^2$ |
| --- | --- | --- | --- |
| None | 3, 5, 8 | 95.1%, 95.0%, 95.4% | 96.9%, 96.9%, 97.3% |
| Own in each period | 3, 5, 8 | 83.0%, 84.0%, 84.0% | 91.6%, 94.5%, 95.9% |
| Adds up over time | 3, 5, 8 | 66.2%, 58.3%, 50.2% | 78.9%, 76.6%, 71.8% |

(287) repairs drift that comes and goes, but not groups that steadily wander apart. The app says so.

### Limits

- $K$, $L$, $M$ and $N$ must all be above 0, and every $K_t$ and $M_t$ for (286). Below 10 events in any of the four the app warns.
- **Regression to the mean is not removed.** If the units were chosen because their counts were high, use section 36.
- The intervention may also change the comparison group, for example if traffic moves there. The ratio is then wrong.

## 36. Empirical Bayes before and after

For units that were chosen because their counts were high. Such counts tend to fall again by themselves. A reference model, fitted to similar units that were not chosen, says what is usual.

### Model

Unit $i$ has expected numbers $\mu_{it}$ from the reference model for each period $t$, with sums $P_i$ over the periods before and $A_i$ over those after. Its own level $u_i$ stays the same over time:

$$K_i \mid u_i \sim \text{Poisson}(u_iP_i), \qquad u_i \sim \text{gamma with mean 1 and variance } \alpha \tag{288}$$

Each period is then NB2 with the same $\alpha$, as in the app's negative binomial model.

### Expected without the intervention

Given $K_i$, $u_iP_i$ has the mean $E_i$ and the variance $(1 - w_i)E_i$ (Hauer et al. 2002, eqs. 1, 3 and 7, with $\phi = 1/\alpha$):

$$w_i = \frac{1}{1 + \alpha P_i}, \qquad E_i = w_iP_i + (1 - w_i)K_i \tag{289}$$

$$\hat\pi_i = E_i\frac{A_i}{P_i}, \qquad V_i = \left(\frac{A_i}{P_i}\right)^2(1 - w_i)E_i \tag{290}$$

With $\hat\pi = \sum\hat\pi_i$, $L = \sum L_i$ and $V = \sum V_i$, the ratio, its variance and its limits are (281) to (283). $A_i/P_i$ carries what changed for everybody, so the reference model needs a level for each period, or one for before and after.

### The error of the reference model

$V$ takes the reference model as exact, which is the usual practice. When the app fits the model itself, it knows better. With the covariance matrix $C$ of $(b, \alpha)$, clustered by unit (section 32):

$$V = \sum_iV_i + g'Cg, \qquad g_b = \sum_i\hat\pi_i\left(\bar x_{Ai} - (1 - w_i)\bar x_{Bi}\right), \qquad g_\alpha = \sum_iA_i(K_i - P_i)w_i^2 \tag{291}$$

$\bar x_{Bi}$ and $\bar x_{Ai}$ are the means of the explanatory variables over the periods before and after, weighted by $\mu_{it}$. It is on by default; the user can switch it off to get the usual method.

(291) is our own derivation by the delta method, not taken from the sources.

### Where the expected numbers come from

- **Fitted in the app**: NB2 on the reference units, one row for each unit and period.
- **From elsewhere**: the user gives a column with $\mu_{it}$ and types $\alpha$. Then (291) is not possible, and the app says that the limits leave out the error of that model.
- $\alpha$ may be given per unit of length, $\alpha_i = \alpha/\ell_i$, as is usual for road segments.
- The app has no built-in crash prediction models.

### Trials

`empirical_bayes.py`. 30 units with the intervention, 1,000 data sets for each line, $\alpha = 0.5$, and 16% more events after the start for everybody. Mean ratio, and share of 95% log limits that hold the true one:

| Chosen for | Reference units | True | Naive (284) | Comparison (285) | Usual (290) | With (291) |
| --- | --- | --- | --- | --- | --- | --- |
| 6 or more events | 50 | 1.0 | 0.974, 94.6% | 0.835, 71.6% | 1.027, 73.7% | 1.014, 94.2% |
| 6 or more events | 50 | 0.8 | 0.778, 94.8% | 0.672, 74.2% | 0.823, 76.7% | 0.814, 93.8% |
| 6 or more events | 200 | 1.0 | 0.975, 94.3% | 0.838, 56.9% | 1.006, 89.1% | 1.003, 93.7% |
| 6 or more events | 200 | 0.8 | 0.777, 94.4% | 0.668, 58.8% | 0.803, 90.2% | 0.800, 95.1% |
| 6 or more events | 500 | 1.0 | 0.971, 93.4% | 0.837, 49.7% | 1.001, 93.4% | 1.000, 94.5% |
| 6 or more events | 500 | 0.8 | 0.780, 93.3% | 0.672, 55.9% | 0.803, 91.3% | 0.802, 93.6% |
| Nothing | 50 | 1.0 | 1.168, 80.4% | 1.008, 95.2% | 1.011, 85.8% | 1.001, 94.4% |
| Nothing | 200 | 1.0 | 1.158, 84.1% | 0.996, 95.4% | 0.992, 93.6% | 0.989, 95.6% |
| Nothing | 500 | 1.0 | 1.163, 83.0% | 1.002, 95.9% | 0.997, 94.6% | 0.996, 95.4% |

- Units chosen for high counts: a comparison group shows a fall of 16% that is not there. Empirical Bayes does not.
- The naive ratio looks right in the upper lines only by luck: the general rise and the fall back to the mean happen to cancel. In the lower lines it is off by 16%.
- With few reference units the usual limits are much too narrow. (291) repairs that.

### Units taken from the same list as the reference units

If the units with the intervention are the highest counts of a list, and the rest of the list is the reference, the reference units were in turn chosen for low counts. Theirs rise again after the start, (290) takes that rise for a general trend, and the model expects too much. The reference units should therefore include some with counts as high as those of the chosen ones. The app says so next to the choice of the reference model. It cannot see from the data how the units were chosen.

For this case there is a second choice, **All units before the start**. The method above stays the default.

#### Step 1: what is usual

The NB2 model is fitted to the rows **before the start of all units**, with and without the intervention. Nobody had the intervention yet, and the high and the low counts are both there. The model has no term for before and after. $P_i$, $w_i$ and $E_i$ follow from (289). For the periods after the start, $\tilde A_i$ is the sum of $\exp(x_{it}'b)$ times the exposure, without any trend, and

$$S_i = E_i\frac{\tilde A_i}{P_i}, \qquad S_T = \sum_{i \in T}S_i, \qquad S_C = \sum_{i \in C}S_i \tag{292}$$

with $T$ the units with the intervention and $C$ the others.

#### Step 2: the general trend

The others are compared with their own expected numbers, not with their raw counts. With $N$ their events after the start:

$$\hat c = \frac{N}{S_C}, \qquad \hat\pi = \hat c\,S_T \tag{293}$$

Any factor that is common to all rows after the start cancels in (293).

#### Variance

$$v = \frac{\sum_{i \in T}V_i}{S_T^2} + \frac1N + \frac{\sum_{i \in C}V_i}{S_C^2} + h'Ch, \qquad h = \frac{g_T}{S_T} - \frac{g_C}{S_C} \tag{294}$$

$V_i$ is (290) with $\tilde A_i$, and $g_T$ and $g_C$ are the sums of (291) over each group, $C$ in $h'Ch$ being the covariance matrix of $(b, \alpha)$ clustered by unit. The ratio and its limits are (281) to (283) with $\hat\pi$ and $v$.

Why it holds: given the counts before the start, the later counts depend only on the level of the unit. How the units were picked from those earlier counts then does not matter.

The error of the model, $h'Ch$, can be switched off as in (291). A unit with the intervention needs periods before and after the start. Another unit without periods after the start helps to fit the model only, and one without periods before is left out.

(292) to (294) are our own derivation from (288), not taken from the sources. $h$ agrees with numerical derivatives. For $\alpha \to \infty$ and a model with only a constant, $\hat\pi$ becomes that of the comparison group, (285) without its $+1$.

#### Trials

`reference_pool.py`. 1,000 data sets for each line, four periods before and four after, and 15% more events after the start for everybody. Mean ratio, and share of 95% log limits that hold the true one. The levels of the units follow the gamma distribution that the method assumes, or a log-normal one that it does not.

| Levels | Got the intervention | Units | True | Other units (291) | All units before (294) | One model |
| --- | --- | --- | --- | --- | --- | --- |
| gamma | any | 25 of 150 | 0.8 | 0.796, 95.2% | 0.796, 94.9% | 0.800, 94.6% |
| gamma | any | 25 of 150 | 1.0 | 0.994, 95.5% | 0.993, 95.1% | 0.999, 95.2% |
| gamma | any | 20 of 520 | 0.8 | 0.797, 95.0% | 0.796, 95.1% | 0.800, 95.1% |
| gamma | any | 20 of 520 | 1.0 | 0.997, 95.4% | 0.997, 95.6% | 1.003, 95.4% |
| gamma | half highest | 25 of 150 | 0.8 | 0.802, 95.7% | 0.802, 95.7% | 0.804, 95.4% |
| gamma | half highest | 25 of 150 | 1.0 | 0.998, 94.3% | 0.999, 94.5% | 1.002, 94.6% |
| gamma | half highest | 20 of 520 | 0.8 | 0.813, 93.9% | 0.799, 94.4% | 0.800, 94.5% |
| gamma | half highest | 20 of 520 | 1.0 | 1.013, 95.3% | 0.997, 96.3% | 0.998, 96.2% |
| gamma | all highest | 25 of 150 | 0.8 | 0.898, 77.9% | 0.803, 96.0% | 0.805, 95.6% |
| gamma | all highest | 25 of 150 | 1.0 | 1.126, 75.4% | 1.003, 95.2% | 1.007, 95.0% |
| gamma | all highest | 20 of 520 | 0.8 | 0.835, 89.3% | 0.802, 95.0% | 0.804, 95.1% |
| gamma | all highest | 20 of 520 | 1.0 | 1.042, 88.0% | 1.000, 94.5% | 1.002, 95.0% |
| log-normal | any | 25 of 150 | 0.8 | 0.799, 95.5% | 0.798, 95.7% | 0.802, 95.7% |
| log-normal | any | 25 of 150 | 1.0 | 0.996, 95.2% | 0.995, 94.8% | 1.000, 94.7% |
| log-normal | any | 20 of 520 | 0.8 | 0.794, 95.1% | 0.794, 94.9% | 0.798, 94.9% |
| log-normal | any | 20 of 520 | 1.0 | 0.998, 94.4% | 0.998, 94.6% | 1.003, 94.4% |
| log-normal | half highest | 25 of 150 | 0.8 | 0.804, 94.2% | 0.800, 94.8% | 0.810, 94.9% |
| log-normal | half highest | 25 of 150 | 1.0 | 1.006, 95.0% | 0.998, 95.5% | 1.011, 95.0% |
| log-normal | half highest | 20 of 520 | 0.8 | 0.837, 90.0% | 0.817, 93.2% | 0.829, 92.0% |
| log-normal | half highest | 20 of 520 | 1.0 | 1.049, 88.7% | 1.023, 93.2% | 1.039, 91.2% |
| log-normal | all highest | 25 of 150 | 0.8 | 0.959, 57.9% | 0.814, 93.7% | 0.829, 92.7% |
| log-normal | all highest | 25 of 150 | 1.0 | 1.195, 57.2% | 1.017, 94.4% | 1.037, 91.9% |
| log-normal | all highest | 20 of 520 | 0.8 | 0.884, 67.4% | 0.831, 89.6% | 0.845, 85.5% |
| log-normal | all highest | 20 of 520 | 1.0 | 1.103, 66.3% | 1.036, 91.1% | 1.054, 86.8% |

- Picked at random, both methods agree. If all the highest counts got the intervention, the first method is off by 4% to 20%, and its limits hold the true ratio in only 57% to 89% of cases. The second is off by 0% to 4%, and its limits hold it in 90% to 96%.
- What is left comes from the log-normal levels: the more extreme the choice (20 of 520), the more the shape of that distribution matters.
- "One model" is the likelihood of all counts with a gamma level for each unit (Hausman, Hall & Griliches 1984). It does about as well, and a little worse with log-normal levels. The app uses the two steps, because they keep the weights and the table of units.

#### Limits of this choice

- The general trend must be the same for both groups, and the other units must have events after the start.
- It needs a model fitted in the app. With numbers from elsewhere, (290) stays as it is.

### Limits

- Only NB2. The weights do not hold for zero-inflated, Lindley or CMP models.
- Each unit must keep its own level over time, and the reference units must be like the chosen ones. The app warns if the explanatory variables of a chosen unit lie outside the range of the reference units.
- $\alpha$ must be above 0. At 0 the unit's own count has no weight.

### References

- Hauer, E. (1997). *Observational Before–After Studies in Road Safety*. Pergamon. Cited in Persaud & Lyon (2007).
- Hauer, E., Harwood, D. W., Council, F. M. & Griffith, M. S. (2002). Estimating safety by the empirical Bayes method: a tutorial. *Transportation Research Record*, 1784, 126–131.
- Hausman, J., Hall, B. H. & Griliches, Z. (1984). Econometric models for count data with an application to the patents–R&D relationship. *Econometrica*, 52(4), 909–938.
- Persaud, B. & Lyon, C. (2007). Empirical Bayes before–after safety studies: lessons learned from two decades of experience and future directions. *Accident Analysis & Prevention*, 39(3), 546–555.
- American Association of State Highway and Transportation Officials (2010). *Highway Safety Manual*, chapter 9. The app is independent of AASHTO and not endorsed by it.
## 37. Distributions of one variable

The Distribution Fitter fits distributions $f(x; \theta)$ to the values $x_1, \dots, x_n$ of one variable and ranks them. Below, $z = (x - \mu)/s$ for a location $\mu$ and a scale $s$, $y = x/s$ for positive values, $\phi$ and $\Phi$ are the standard normal density and distribution function, and $B$ is the beta function. The forms are those of Johnson, Kotz & Balakrishnan (1994, 1995) and Johnson, Kemp & Kotz (2005) unless another source is named. Distributions of positive values have no location parameter: with a free one the likelihood of several of them has no maximum.

### Any value

| Distribution | Density | |
|---|---|---|
| Normal | $\phi((x-\mu)/\sigma)/\sigma$ | (295) |
| Student’s t | $\frac{\Gamma((\nu+1)/2)}{\Gamma(\nu/2)\sqrt{\nu\pi}\,s}\,(1 + z^2/\nu)^{-(\nu+1)/2}$ | (296) |
| Logistic | $e^{-z}/[s(1 + e^{-z})^2]$ | (297) |
| Laplace | $e^{-\lvert z\rvert}/(2s)$ | (298) |
| Cauchy | $1/[\pi s(1 + z^2)]$ | (299) |
| Gumbel, largest value | $\exp(-z - e^{-z})/s$ | (300) |
| Gumbel, smallest value | $\exp(z - e^{z})/s$ | (301) |
| Generalized extreme value | $t^{1+\xi}e^{-t}/s,\; t = (1 + \xi z)^{-1/\xi}$ | (302) |
| Skew normal (Azzalini 1985) | $2\phi(z)\Phi(\alpha z)/s$ | (303) |
| Uniform | $1/(b - a)$ | (304) |
| Johnson SU (Johnson 1949) | $\frac{\delta}{s\sqrt{1 + z^2}}\,\phi(\gamma + \delta\sinh^{-1}z)$ | (305) |
| Hyperbolic secant | $1/(\pi s\cosh z)$ | (306) |
| Asymmetric Laplace (Kotz et al. 2001) | $\frac{1}{s(\kappa + 1/\kappa)}\,e^{-\kappa z} \text{ for } z \ge 0,\; e^{z/\kappa} \text{ for } z < 0$ | (307) |
| Exponentially modified normal | $\frac1\tau\exp\Bigl(\frac{\sigma^2}{2\tau^2} - \frac{x-\mu}{\tau}\Bigr)\Phi\Bigl(\frac{x-\mu}{\sigma} - \frac\sigma\tau\Bigr)$ | (308) |
| Generalized logistic, type I | $c\,e^{-z}/[s(1 + e^{-z})^{c+1}]$ | (309) |

### Positive values

| Distribution | Density | |
|---|---|---|
| Exponential | $e^{-y}/s$ | (310) |
| Gamma | $y^{k-1}e^{-y}/[s\,\Gamma(k)]$ | (311) |
| Weibull | $(k/s)\,y^{k-1}\exp(-y^k)$ | (312) |
| Lognormal | $\phi((\log x - \mu)/\sigma)/(\sigma x)$ | (313) |
| Log-logistic | $(k/s)\,y^{k-1}/(1 + y^k)^2$ | (314) |
| Inverse Gaussian | $\sqrt{\lambda/(2\pi x^3)}\,\exp(-\lambda(x-\mu)^2/(2\mu^2x))$ | (315) |
| Rayleigh | $(x/s^2)\exp(-y^2/2)$ | (316) |
| Pareto | $\alpha m^\alpha x^{-\alpha-1} \text{ for } x \ge m$ | (317) |
| Burr XII (Burr 1942) | $(ab/s)\,y^{a-1}(1 + y^a)^{-b-1}$ | (318) |
| Dagum, Burr III (Dagum 1977) | $(ab/s)\,y^{-a-1}(1 + y^{-a})^{-b-1}$ | (319) |
| Half-normal | $2\phi(y)/s$ | (320) |
| Maxwell | $\sqrt{2/\pi}\,(y^2/s)\exp(-y^2/2)$ | (321) |
| Generalized gamma (Stacy 1962) | $k\,y^{ak-1}\exp(-y^k)/[s\,\Gamma(a)]$ | (322) |
| Inverse gamma | $y^{-k-1}e^{-1/y}/[s\,\Gamma(k)]$ | (323) |
| Fréchet | $(k/s)\,y^{-k-1}\exp(-y^{-k})$ | (324) |
| Nakagami | $\frac{2m^m}{s\,\Gamma(m)}\,y^{2m-1}\exp(-my^2)$ | (325) |
| Birnbaum–Saunders (1969) | $\frac{y + 1}{2\alpha s\,y^{3/2}}\,\phi\Bigl(\frac{\sqrt y - 1/\sqrt y}{\alpha}\Bigr)$ | (326) |
| Gompertz | $(c/s)\exp(y - c(e^y - 1))$ | (327) |
| Exponentiated Weibull (Mudholkar & Srivastava 1993) | $(ak/s)\,y^{k-1}\exp(-y^k)[1 - \exp(-y^k)]^{a-1}$ | (328) |
| Lévy | $\sqrt{s/(2\pi)}\,x^{-3/2}\exp(-s/(2x))$ | (329) |
| Chi-squared | $x^{\nu/2-1}e^{-x/2}/[2^{\nu/2}\Gamma(\nu/2)]$ | (330) |
| Generalized Pareto | $(1 + \xi y)^{-1/\xi-1}/s$ | (331) |
| Folded normal | $[\phi((x-\mu)/s) + \phi((x+\mu)/s)]/s$ | (332) |
| Half-Cauchy | $2/[\pi s(1 + y^2)]$ | (333) |
| Half-logistic | $2e^{-y}/[s(1 + e^{-y})^2]$ | (334) |
| Pearson VI (beta prime) | $y^{a-1}(1 + y)^{-a-b}/[s\,B(a, b)]$ | (335) |

### Between 0 and 1

| Distribution | Density | |
|---|---|---|
| Beta | $x^{a-1}(1-x)^{b-1}/B(a, b)$ | (336) |
| Kumaraswamy (1980) | $ab\,x^{a-1}(1 - x^a)^{b-1}$ | (337) |
| Logit-normal | $\phi((\log\frac{x}{1-x} - \mu)/\sigma)/[\sigma x(1-x)]$ | (338) |

### Counts

| Distribution | Probability | |
|---|---|---|
| Poisson | $e^{-\lambda}\lambda^x/x!$ | (339) |
| Negative binomial | $\frac{\Gamma(x+r)}{\Gamma(r)\,x!}\Bigl(\frac{r}{r+\mu}\Bigr)^r\Bigl(\frac{\mu}{r+\mu}\Bigr)^x$ | (340) |
| Geometric | $p(1-p)^x$ | (341) |
| Binomial | $\binom Nx p^x(1-p)^{N-x}$ | (342) |
| Zero-inflated Poisson | $\pi[x = 0] + (1-\pi)\,e^{-\lambda}\lambda^x/x!$ | (343) |
| Zero-inflated negative binomial | $\pi[x = 0] + (1-\pi)\,f_{NB}(x; r, \mu)$ | (344) |
| Logarithmic, from 1 | $-p^x/[x\log(1-p)]$ | (345) |
| Zeta, from 1 | $x^{-s}/\zeta(s)$ | (346) |
| Yule–Simon, from 1 | $\rho\,B(x, \rho+1)$ | (347) |
| Zero-truncated Poisson, from 1 | $\lambda^x/[x!\,(e^\lambda - 1)]$ | (348) |
| Discrete uniform | $1/(b - a + 1)$ | (349) |

### Estimation

The estimates maximize $\ell(\theta) = \sum_i\log f(x_i; \theta)$. The search uses the logarithm of positive parameters, the log odds of probabilities and $\log(s - 1)$ of the zeta distribution, with Newton's method and the exact first and second derivatives, which the program works out with the density itself (forward differentiation). Distributions with more than one possible peak are searched from up to three starting points, and the highest peak counts. Standard errors come from the curvature at the maximum, and the 95% intervals are symmetric on the scale of the search.

Some estimates have a formula instead. Uniform: the smallest and the largest value. Pareto: $\hat m = \min x_i$, $\hat\alpha = n/\sum\log(x_i/\hat m)$ with standard error $\hat\alpha/\sqrt n$. Laplace: $\hat\mu$ is the median and $\hat s$ the mean distance from it, both with standard error $\hat s/\sqrt n$. Asymmetric Laplace (Kotz, Kozubowski & Podgórski 2001): with $a(m)$ and $b(m)$ the means of $\max(x_i - m, 0)$ and $\max(m - x_i, 0)$,

$$\hat\mu = \arg\min_{m \in \{x_i\}}\bigl(\sqrt{a(m)} + \sqrt{b(m)}\bigr), \qquad \hat\kappa = (b/a)^{1/4}, \qquad \hat s = \hat\kappa a + b/\hat\kappa \tag{350}$$

Binomial: $\hat p = \bar x/N$ for the whole number $N \ge \max x_i$ with the highest likelihood, which exists only if the variance is below the mean. The standard error of $\hat p$ takes $N$ as known.

Limits of a range that are estimated, and a shape $\xi \le -1/2$ of the generalized extreme value and Pareto distributions (Smith 1985), get no standard errors. A fit at $\xi \le -1$ is refused, as the likelihood has no maximum there. If the likelihood keeps rising while a parameter moves towards a limit, such as $\nu \to \infty$ for Student's t, the distribution has no best fit of its own and is listed with this reason.

### Comparison

With $k$ parameters,

$$\mathrm{AICc} = -2\ell(\hat\theta) + 2k + \frac{2k(k+1)}{n - k - 1}, \qquad w_j = \frac{e^{-\Delta_j/2}}{\sum_i e^{-\Delta_i/2}}, \quad \Delta_j = \mathrm{AICc}_j - \min_i\mathrm{AICc}_i \tag{351}$$

(Hurvich & Tsai 1989; Burnham & Anderson 2002). With $u_i = F(x_{(i)}; \hat\theta)$ of the ordered values,

$$D = \max_i\max\Bigl(\frac in - u_i,\; u_i - \frac{i-1}n\Bigr), \qquad W^2 = \frac1{12n} + \sum_i\Bigl(u_i - \frac{2i-1}{2n}\Bigr)^2 \tag{352}$$

$$A^2 = -n - \frac1n\sum_i(2i - 1)\bigl[\log u_i + \log(1 - u_{n+1-i})\bigr] \tag{353}$$

(Stephens 1974). $A^2$ is infinite, and not shown, where an end of the distribution is estimated by a value.

### p-values

The usual distributions of $D$, $W^2$ and $A^2$ hold only for parameters known beforehand. With estimated ones the app uses the parametric bootstrap (Stute, González Manteiga & Presedo Quindimil 1993): $B = 999$ samples of size $n$ are drawn from $F(\cdot; \hat\theta)$, the distribution is fitted to each of them, and with the statistic $T_b$ of sample $b$

$$p = \frac{1 + \#\{b : T_b \ge T\}}{B + 1} \tag{354}$$

If more than a tenth of the samples cannot be used, no p-value is given. The random numbers are the same in every run.

For counts, Pearson's $X^2 = \sum_c(O_c - E_c)^2/E_c$ compares observed and expected numbers of rows. Starting from the smallest count, neighboring counts are joined until $E_c \ge 5$, and the last cell takes everything that is left once less than 5 are expected beyond it. The p-value is that of $\chi^2$ with (number of cells) $- 1 - k$ degrees of freedom. As the estimates come from the single counts and not from the cells, it is slightly too small (Chernoff & Lehmann 1954).

### Simulation study

Samples were drawn from each of the 44 distributions of measurements, fitted and tested, 200 times each with 99 bootstrap samples (`oas-study distributions data/distributions.csv size 200`). Means over the distributions:

| Values in a sample | Rejected at 5% | Rejected at 10% | 95% intervals that hold the true value |
|---|---|---|---|
| 30 | 4.0% | 8.2% | 94.5% |
| 200 | 4.6% | 9.2% | 93.9% |

With 30 values the test is careful for flexible distributions: for the skew normal it rejected 0.6% at the 5% level. Distributions with three or four parameters often have no best fit of their own in such small samples: the asymmetric Laplace was fitted and tested in 62 of 200 samples, and Johnson SU in 88. The intervals of some shape parameters are then too short, such as 85% for the generalized gamma. With 200 values at least 184 of 200 samples could be used for every distribution.

### Left out

The beta-binomial needs a known number of trials. Forms with a free location, such as the three-parameter Weibull, gamma (Pearson III) and lognormal, and Johnson SB have likelihoods without a maximum. The Lomax distribution is the generalized Pareto with $\xi > 0$, and the Erlang a gamma with a whole-number shape.


### References

- Azzalini, A. (1985). A class of distributions which includes the normal ones. *Scandinavian Journal of Statistics*, 12(2), 171–178.
- Birnbaum, Z. W. & Saunders, S. C. (1969). A new family of life distributions. *Journal of Applied Probability*, 6(2), 319–327.
- Burnham, K. P. & Anderson, D. R. (2002). *Model Selection and Multimodel Inference* (2nd ed.). Springer.
- Burr, I. W. (1942). Cumulative frequency functions. *Annals of Mathematical Statistics*, 13(2), 215–232.
- Chernoff, H. & Lehmann, E. L. (1954). The use of maximum likelihood estimates in χ² tests for goodness of fit. *Annals of Mathematical Statistics*, 25(3), 579–586.
- Dagum, C. (1977). A new model of personal income distribution: specification and estimation. *Économie Appliquée*, 30(3), 413–437.
- Hurvich, C. M. & Tsai, C.-L. (1989). Regression and time series model selection in small samples. *Biometrika*, 76(2), 297–307.
- Johnson, N. L. (1949). Systems of frequency curves generated by methods of translation. *Biometrika*, 36(1–2), 149–176.
- Johnson, N. L., Kemp, A. W. & Kotz, S. (2005). *Univariate Discrete Distributions* (3rd ed.). Wiley.
- Johnson, N. L., Kotz, S. & Balakrishnan, N. (1994, 1995). *Continuous Univariate Distributions* (2nd ed., Vols. 1 and 2). Wiley.
- Kotz, S., Kozubowski, T. J. & Podgórski, K. (2001). *The Laplace Distribution and Generalizations*. Birkhäuser.
- Kumaraswamy, P. (1980). A generalized probability density function for double-bounded random processes. *Journal of Hydrology*, 46(1–2), 79–88.
- Marsaglia, G. & Tsang, W. W. (2000). A simple method for generating gamma variables. *ACM Transactions on Mathematical Software*, 26(3), 363–372.
- Michael, J. R., Schucany, W. R. & Haas, R. W. (1976). Generating random variates using transformations with multiple roots. *The American Statistician*, 30(2), 88–90.
- Mudholkar, G. S. & Srivastava, D. K. (1993). Exponentiated Weibull family for analyzing bathtub failure-rate data. *IEEE Transactions on Reliability*, 42(2), 299–302.
- Owen, D. B. (1956). Tables for computing bivariate normal probabilities. *Annals of Mathematical Statistics*, 27(4), 1075–1090.
- Smith, R. L. (1985). Maximum likelihood estimation in a class of nonregular cases. *Biometrika*, 72(1), 67–90.
- Stacy, E. W. (1962). A generalization of the gamma distribution. *Annals of Mathematical Statistics*, 33(3), 1187–1192.
- Stephens, M. A. (1974). EDF statistics for goodness of fit and some comparisons. *Journal of the American Statistical Association*, 69(347), 730–737.
- Stute, W., González Manteiga, W. & Presedo Quindimil, M. (1993). Bootstrap based goodness-of-fit-tests. *Metrika*, 40, 243–256.
