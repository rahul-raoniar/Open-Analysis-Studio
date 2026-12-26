# Maths notes

The equations behind the models with random effects, one section per model. Each was written before its code.

- An equation number in brackets after a source, such as "eq. (5)", is that paper's own number. It is given only
  where the paper was opened and the number read there.
- The scripts in [Validation/maths](../Validation/maths) check the derivatives, symbolically with SymPy and
  numerically with `numDeriv` in R.

| Section | State |
| --- | --- |
| [1. Binary logit and probit with a random intercept](#1-binary-logit-and-probit-with-a-random-intercept) | In the app |
| [2. Random intercept for counts, ordered categories and durations](#2-random-intercept-for-counts-ordered-categories-and-durations) | In the app |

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

All were opened and the cited equations read there.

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
| Poisson–Lindley | Sankaran (1970): the distribution is his eq. (2), its mean is on p. 146, not numbered | He has no variables and no random effects. The random intercept is added here in the same way as for the other counts. No paper with this combination was looked for |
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
epilepsy data of Thall & Vail (1990), which R ships as `MASS::epil`. The equations above, maximised in the R script, give every
printed value to within 0.01. The row they label $\sqrt{\sigma_1^2}$ holds the variance $\sigma^2$: 0.22 (0.06) in print, 0.219 (0.059) here, while
$\sigma$ is 0.468. The app gives the same.

**The app.** It is checked by its unit tests, by `Validation/run.sh`, which compares all nine models with separate programs in R and Python,
and by `Validation/real_data.R`, which fits them to seven data sets that come with R packages. There a likelihood written in R is evaluated at
the app's estimates, and the estimates are compared with `lme4` where it can fit the model: directly for the Poisson and the uncensored
log-normal, and for the exponential, Weibull and log-logistic at the app's shape, as Poisson and binomial models with an offset. `glmmTMB`
approximates the integral for the negative binomial, so it agrees less closely. For the ordered models and the Poisson–Lindley no package used
here has the random intercept, and no published table was found.

### References

All were opened and the cited equations read there.

- Booth, J. G., Casella, G., Friedl, H., & Hobert, J. P. (2003). Negative binomial loglinear mixed models. *Statistical
  Modelling*, 3(3), 179–191.
- Hedeker, D., & Gibbons, R. D. (1994). A random-effects ordinal regression model for multilevel analysis.
  *Biometrics*, 50(4), 933–944.
- Lambert, P., Collett, D., Kimber, A., & Johnson, R. (2004). Parametric accelerated failure time models with random
  effects and an application to kidney transplant survival. *Statistics in Medicine*, 23(20), 3177–3192.
- Pratt, J. W. (1981). Concavity of the log likelihood. *Journal of the American Statistical Association*, 76(373),
  103–106.
- Sankaran, M. (1970). 275. Note: The discrete Poisson–Lindley distribution. *Biometrics*, 26(1), 145–149.

Thall & Vail (1990) was not opened. It is named only as Booth et al. name it.
