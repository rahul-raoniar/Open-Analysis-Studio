<p align="center"><img src="Images/icon.png" width="128" alt="Open Analysis Studio icon"></p>

<h1 align="center">Open Analysis Studio</h1>

<p align="center">A free, open-source app for Mac and Windows that brings statistical models together in one place, for any field of research.</p>

<p align="center">
  <a href="https://github.com/rahul-raoniar/Open-Analysis-Studio/releases/latest/download/OpenAnalysisStudio.dmg"><img src="Images/download.svg" width="320" alt="Download Open Analysis Studio 0.12.0 for Mac"></a>
  <a href="https://github.com/rahul-raoniar/Open-Analysis-Studio/releases/latest/download/OpenAnalysisStudioSetup.exe"><img src="Images/download-windows.svg" width="320" alt="Download Open Analysis Studio 0.12.0 for Windows"></a>
</p>

<p align="center">
  <b>Version 0.12.0</b><br>
  <b>Mac:</b> macOS 15 (Sequoia) or later, Apple silicon and Intel · <sub>11.2 MB, notarised by Apple</sub><br>
  <b>Windows:</b> 64-bit Windows 11 · <sub>75 MB, not signed yet</sub>
</p>

<p align="center">
  <a href="#models">Models</a> ·
  <a href="#time-series">Time series</a> ·
  <a href="#distribution-fitter">Distribution fitter</a> ·
  <a href="#hypothesis-tests">Hypothesis tests</a> ·
  <a href="#plots">Plots</a> ·
  <a href="#how-the-results-were-checked">How the results were checked</a> ·
  <a href="#cite-this-software">Cite</a>
</p>

Open an Excel or CSV file, check how each variable was read, look at the descriptive statistics, draw plots, run
hypothesis tests, fit a model and read the results. No code is needed, and your data never leave your computer.

## Why I built it

I am a transportation researcher. The models used in transportation research are spread over many packages, and each
wants the data in its own format. I was curious whether all of them could work in one free, open-source app, where one
Excel or CSV file is enough and the results are as accurate as possible. The fast development of AI tools made it
possible for me to build it.

## Screenshots

**Choose a model.** Each kind of outcome has its own group and colour.

<p align="center"><img src="Images/models.png" width="760" alt="The Model page, with its models in seven coloured groups"></p>

**Test a hypothesis.** Each test says what it is for, what it assumes and whether it is parametric.

<p align="center"><img src="Images/tests.png" width="760" alt="The Hypothesis Tests page, with the tests in coloured groups"></p>

**Draw and adjust a plot.** Point at a plot, or drag over a part of it, to read its values.

<p align="center"><img src="Images/visualize.png" width="760" alt="The Visualize page, with a plot and its options"></p>

**Compare models.** Fit several models of a group to the same rows and rank them.

<p align="center"><img src="Images/comparison.png" alt="The model comparison page, with six count models ranked by AIC"></p>

**Find the distribution.** Fit many distributions to one variable and see which describes it best.

<p align="center"><img src="Images/distributions.png" width="760" alt="The Distribution Fitter page, with distributions ranked by AICc"></p>

**Compare before and after.** Estimate how much an intervention changed a number of events.

<p align="center"><img src="Images/before-after.png" width="760" alt="The Before and After page, with the effect of an intervention and a plot over time"></p>

*The screenshots use simulated data.*

## Install

### Mac

1. Download [OpenAnalysisStudio.dmg](https://github.com/rahul-raoniar/Open-Analysis-Studio/releases/latest/download/OpenAnalysisStudio.dmg).
2. Open it and drag **Open Analysis Studio** into Applications.

It needs macOS 15 or later and runs on Apple silicon and Intel Macs. The app is notarised by Apple.

### Windows

1. Download [OpenAnalysisStudioSetup.exe](https://github.com/rahul-raoniar/Open-Analysis-Studio/releases/latest/download/OpenAnalysisStudioSetup.exe).
2. Open it and follow the steps. You do not need administrator rights or any other software.

It needs 64-bit Windows 11. The app is not signed yet, so Windows may say that it "protected your PC". If you downloaded the file
from this page, click **More info**, then **Run anyway**.

## Models

The app has 20 models for outcomes of six kinds, and 14 more for [time series](#time-series). This table shows which of the 20 can have random effects:

<table>
  <thead>
    <tr><th align="left">Outcome</th><th align="left">Model</th><th>Random<br>intercept</th><th>Random<br>slopes</th><th>Random<br>parameters</th></tr>
  </thead>
  <tbody>
    <tr><th align="left" valign="top">Continuous</th><td>Linear regression</td><td align="center">✅</td><td align="center">✅</td><td align="center">✅</td></tr>
    <tr><th align="left" valign="top" rowspan="2">Yes or no</th><td>Binary logit</td><td align="center">✅</td><td align="center">✅</td><td align="center">✅</td></tr>
    <tr><td>Binary probit</td><td align="center">✅</td><td align="center">✅</td><td align="center">✅</td></tr>
    <tr><th align="left" valign="top" rowspan="8">Counts, with optional exposure</th><td>Poisson</td><td align="center">✅</td><td align="center">✅</td><td align="center">✅</td></tr>
    <tr><td>Negative binomial (NB2)</td><td align="center">✅</td><td align="center">✅</td><td align="center">✅</td></tr>
    <tr><td>Poisson–Lindley</td><td align="center">✅</td><td align="center">✅</td><td align="center">✅</td></tr>
    <tr><td>Zero-inflated Poisson</td><td align="center">✅ <sup>1</sup></td><td align="center">✅ <sup>1</sup></td><td align="center">✅ <sup>2</sup></td></tr>
    <tr><td>Zero-inflated negative binomial</td><td align="center">✅ <sup>1</sup></td><td align="center">✅ <sup>1</sup></td><td align="center">✅ <sup>2</sup></td></tr>
    <tr><td>Negative binomial–Lindley</td><td align="center">✅</td><td align="center">✅</td><td align="center">✅</td></tr>
    <tr><td>Conway–Maxwell–Poisson (CMP)</td><td align="center">✅</td><td align="center">✅</td><td align="center">✅</td></tr>
    <tr><td>CMP with varying dispersion</td><td align="center">✅</td><td align="center">✅</td><td align="center">✅</td></tr>
    <tr><th align="left" valign="top" rowspan="2">Ordered categories</th><td>Ordered logit</td><td align="center">✅</td><td align="center">✅</td><td align="center">✅</td></tr>
    <tr><td>Ordered probit</td><td align="center">✅</td><td align="center">✅</td><td align="center">✅</td></tr>
    <tr><th align="left" valign="top" rowspan="2">Unordered categories</th><td>Multinomial logit</td><td align="center">✅ <sup>3</sup></td><td align="center">✅ <sup>3</sup></td><td align="center">✅ <sup>3</sup></td></tr>
    <tr><td>Multinomial probit</td><td align="center">✅ <sup>3</sup></td><td align="center">✅ <sup>3</sup></td><td align="center">✅ <sup>3</sup></td></tr>
    <tr><th align="left" valign="top" rowspan="5">Durations, with censoring</th><td>Exponential</td><td align="center">✅</td><td align="center">✅</td><td align="center">✅</td></tr>
    <tr><td>Weibull</td><td align="center">✅</td><td align="center">✅</td><td align="center">✅</td></tr>
    <tr><td>Log-normal</td><td align="center">✅</td><td align="center">✅</td><td align="center">✅</td></tr>
    <tr><td>Log-logistic</td><td align="center">✅</td><td align="center">✅</td><td align="center">✅</td></tr>
    <tr><td>Cox</td><td align="center">✅ <sup>4</sup></td><td align="center">–</td><td align="center">–</td></tr>
  </tbody>
</table>

<sup>1</sup> In the expected count, in the chance of an extra zero, or in both.<br>
<sup>2</sup> Of the expected count only.<br>
<sup>3</sup> Chosen for each outcome category. Random constants as random parameters need a panel.<br>
<sup>4</sup> Also called a shared frailty.

- **Random intercept and slopes.** When several rows come from the same person, site or other group, each group can have
  its own intercept, and the effects of variables (slopes) can differ between groups. Up to three random effects in
  all, correlated or independent.
- **Random parameters.** Coefficients differ between rows, or between the units of a panel. Choose a normal, uniform,
  triangular or lognormal distribution for each, up to five, or ten with a panel, independent or correlated. They are
  estimated by simulation, and you choose how many draws. Halton draws are the usual choice; placed draws, which lie around
  the values that fit each unit, need fewer, and the zero-inflated, CMP and negative binomial–Lindley models start with them. Linear regression always uses them. The app warns when there
  are too few, and when the data say little about a correlation. In the multinomial models, each category has its own random coefficients, and random constants need a
  panel, because single rows say too little about them. Poisson with random parameters can need 5,000 Halton draws, or
  placed draws; random intercept and slopes need none.

- **Before and after.** Estimate the effect of an intervention that only some units got, by comparing their change with that of
  the others (difference-in-differences), for linear, logit, probit, Poisson and negative binomial models. The app shows both
  groups over time, checks whether they were already moving apart before the start, and warns when there are too few units.
  For one place or one total over time, use an interrupted [time series](#time-series).
- **Counts before and after.** The Before and After screen estimates how many crashes, falls or other events an intervention
  prevented: with a comparison group, or with the Empirical Bayes method (Hauer 1997; Hauer et al. 2002) for places that were chosen because their
  counts were high. The model of what is usual can come from the other places, or from all places before the start, for when the
  others come from the same list. Limits can include the error of that model, which the usual method leaves out. The variance
  formulas of Hauer and of the *Highway Safety Manual* (AASHTO 2010) are both there. The app is independent, not affiliated with or
  endorsed by AASHTO, and has no crash prediction models of its own: you fit one to your data or bring its expected numbers.
- **Interactions.** Let the effect of a variable depend on another in the same five models, with average effects on the scale of the outcome.
- **Related rows.** Standard errors that allow for several rows from one person or place, without random effects.
- **Help with the choice.** One question, whether several rows come from the same person, place or group, leads to the
  right kind of random effects. If counts vary more or less than a Poisson model allows, the app says so and offers a
  model that fits better.
- **Compare models.** Fit several models of one group to the same rows and rank them by AIC, BIC or log-likelihood.
- **Read the results.** Coefficients, likelihood ratio or F tests, VIF, plots and predictions, with average
  marginal effects, as tables and as a plot, for probability and count models. Cox comes with a test of proportional hazards, and
  the ordered models with one of parallel lines.
- **Keep your work.** Save the fitted models to a file and open it later for tables, plots and predictions. The file
  also holds the data the models were fitted to. Reports go to Word or PDF, tables to Excel or CSV.
- **Learn as you go.** Help has a step-by-step guide for every model, test and plot, with an example data sheet. **Try This
  Example** opens it in the app with all choices filled in.
- **No hidden choices.** You set the order of outcome categories and the reference category, and the app says
  how many rows were left out and why. If a model has no valid estimate for your data, it explains the reason.

## Time series

For one or several variables measured at regular times, with forecasts and their 80% and 95% intervals. These models are a group of their own on the **Model** screen. The regression with
Newey–West errors explains a series and does not forecast it.

| Group | Models |
| --- | --- |
| ARIMA | AR, MA, ARMA, ARIMA, seasonal ARIMA, ARIMA with predictors (ARIMAX), and an automatic choice |
| Exponential smoothing | Simple, Holt, damped trend, Holt–Winters, every other form of ETS with added trends, and an automatic choice |
| Regression over time | Regression with autocorrelated errors, regression with Newey–West errors, ARDL with long-run effects and the bounds test, error correction model |
| Effect of an intervention | Interrupted time series: the change in level and slope at a known time, with related, Newey–West or independent errors, a season, and a series without the intervention to compare with |
| Several series | Vector autoregression (VAR) and vector error correction (VECM), with the Johansen test, Granger tests, responses to shocks and variance decomposition |
| Parts that change | Structural models in state space form: local level, trend, season, and coefficients that change over time |
| Volatility | ARCH, GARCH, GJR-GARCH and EGARCH, with normal or Student's t errors, and an automatic choice |
| Regimes | Markov switching with two or three regimes, threshold autoregression with Hansen's test |
| Counts | INGARCH, linear and log-linear, Poisson or negative binomial, with predictors |

- **Time.** The app finds out from the dates whether the rows are hours, days, weeks, months, quarters or years, puts rows of
  one period together if you ask for it, and says which values are missing.
- **Check the forecasts.** Keep the last values aside, and the app compares its forecasts with them. **Find the best forecast
  model** does this for ARIMA and exponential smoothing together and ranks them.
- **See what is left.** Residuals over time, their autocorrelations and the Ljung–Box test.

## Distribution fitter

Fits up to 55 distributions to one variable, ranks them, and tests how well each one fits:

| Values | Distributions |
| --- | --- |
| Any value | Normal, Student's t, logistic, Laplace, Cauchy, Gumbel (largest and smallest value), generalized extreme value, skew normal, uniform, Johnson SU, hyperbolic secant, asymmetric Laplace, exponentially modified normal, generalized logistic |
| Positive values | Exponential, gamma, Weibull, lognormal, log-logistic, inverse Gaussian, Rayleigh, Pareto, Burr XII, half-normal, Maxwell, Dagum, generalized gamma, inverse gamma, Fréchet, Nakagami, Birnbaum–Saunders, Gompertz, exponentiated Weibull, Lévy, chi-squared, generalized Pareto, folded normal, half-Cauchy, half-logistic, Pearson VI |
| Between 0 and 1 | Beta, Kumaraswamy, logit-normal |
| Counts | Poisson, negative binomial, geometric, binomial, zero-inflated Poisson and negative binomial, logarithmic, zeta, Yule–Simon, zero-truncated Poisson, discrete uniform |

- **Choose what to compare.** The popular ones, all that suit the values, or your own selection.
- **Ranking.** By AICc, AIC, BIC, log-likelihood, Anderson–Darling, Cramér–von Mises or Kolmogorov–Smirnov, with a mark on
  those that the data cannot clearly tell apart.
- **p-values** from simulated samples, because those of printed tables are wrong when the parameters come from the same data.
  Counts use the chi-squared test.
- **Plots.** Histogram with densities, Q–Q, P–P and cumulative distribution.

## Hypothesis tests

77 tests, most of them labelled parametric or nonparametric:

| Group | Tests |
| --- | --- |
| One sample | z, t, equivalence, Wilcoxon signed-rank, sign, proportion, exact binomial, goodness of fit, variance, Poisson rate |
| Two samples | z, t, Welch, equivalence, Mann–Whitney, Brunner–Munzel, Kolmogorov–Smirnov, paired tests, two proportions, McNemar, F, Ansari–Bradley, Mood, two rates |
| More than two samples | ANOVA (one-way, Welch, two-way, repeated measures), Kruskal–Wallis, median, Jonckheere–Terpstra, Friedman, Quade, Page, Cochran's Q, proportions and their trend, Levene, Brown–Forsythe, Bartlett, Fligner–Killeen |
| Relationships | Pearson, partial, Spearman, Kendall, chi-squared, G, Fisher's exact, Cramér's V, Theil's U, Cochran–Mantel–Haenszel, Cohen's kappa |
| Checks of the data | Shapiro–Wilk, Anderson–Darling, Lilliefors, D'Agostino–Pearson, Jarque–Bera |
| Time series | Augmented Dickey–Fuller, Phillips–Perron, KPSS, Mann–Kendall, Pettitt, runs, Ljung–Box, Durbin–Watson, ARCH effects, Granger causality, Engle–Granger cointegration |
| Several outcomes and survival | Hotelling's T² (one and two samples), MANOVA, Box's M, Bartlett's sphericity, log-rank |

## Plots

- **One variable:** histogram, density, cumulative share, normal Q–Q, box, violin, strip, bar and pie.
- **Two or more:** scatter with a trend, bubble, line, means with limits, heat map, and colour matrices of correlations,
  Cramér's V and Theil's U.
- **Over time:** counts, sums or means by hour, day, week, month, quarter or year, with a moving average.

Colours, titles, axes and the numbers on bars can be changed. For publication, set the size, the resolution and the size
of the labels when saving.

## How the results were checked

The same data go through R, Python and the app's own engine, and a script compares every number.

**Latest run: 29,868 quantities, 0 mismatches.** Two numbers count as equal only if they differ by no more than
0.000001 (relative to their size for values above 1 or below 0.001).

The quantities include coefficients, standard errors, confidence intervals, p-values, log-likelihoods, AIC, BIC,
tests, VIF, marginal effects and predictions. A few of them:

| Quantity | R | Open Analysis Studio |
| --- | ---: | ---: |
| Linear regression, `speed_limit` coefficient | 0.7205284626 | 0.7205284626 |
| Binary logit, `speed_limit` coefficient | 0.03578906902 | 0.03578906902 |
| Binary logit, area under the ROC curve | 0.7543515678 | 0.7543515678 |
| Negative binomial, `curvature` standard error | 0.02544760774 | 0.02544760772 |
| Zero-inflated negative binomial, log-likelihood | −571.939038 | −571.939038 |
| Heterogeneous CMP, log-likelihood | −913.3147051 | −913.3147051 |
| Cox, log-likelihood | −1677.415638 | −1677.415638 |

The full table, with the Python column, is in
[Validation/reference/comparison.txt](Validation/reference/comparison.txt).

| Models | Checked in R with |
| --- | --- |
| Linear regression, logit, probit, Poisson | `lm`, `glm` |
| Negative binomial, ordered logit and probit | `MASS` (`glm.nb`, `polr`) |
| Multinomial logit | `nnet` (`multinom`) |
| Multinomial probit, also with random effects or parameters | Separately written likelihoods in R and Python, each with its own way of computing the probabilities |
| Zero-inflated models, CMP, heterogeneous CMP | `glmmTMB` |
| Duration models, Cox | `survival` (`survreg`, `coxph`) |
| Linear regression with random effects | `nlme` (`lme`) |
| Models with a random intercept or slopes | `lme4`, `nlme` and `glmmTMB` where they have the model; for all of them, separately written likelihoods in R and Python |
| Models with random parameters, also linear regression, zero-inflated, CMP and negative binomial–Lindley | Separately written simulated likelihoods in R and Python, with exactly the same draws |
| Zero-inflated models with random intercepts and slopes | Separately written likelihoods in R and Python, and the packages `GLMMadaptive` and `glmmTMB` |
| CMP and negative binomial–Lindley with random intercepts and slopes | Separately written likelihoods in R and Python, and the packages `glmmTMB` (CMP) and `GLMMadaptive` (negative binomial–Lindley) |
| Cox with a random intercept | The penalized fits of `survival` (`coxph`) in R, and a separately written likelihood in Python |
| Multinomial logit with random intercepts and slopes | Separately written likelihoods in R and Python |
| Multinomial logit with random parameters | Separately written simulated likelihoods in R and Python and the package `mlogit`, all with exactly the same draws |
| ARIMA, seasonal ARIMA, ARIMA with predictors | A separately written likelihood in R with the whole covariance matrix, started from `arima`, and statsmodels (`SARIMAX`) in Python |
| Exponential smoothing | Separately written recursions in R, started from `ets` of the package `forecast`, and statsmodels (`ETSModel`) in Python |
| Regression with autocorrelated errors | The whole covariance matrix in R, `gls` of the package `nlme`, and statsmodels (`SARIMAX`) in Python |
| Newey–West errors, ARDL, error correction model | `lm` with the packages `sandwich` and `lmtest` in R, and statsmodels (HAC errors, `ARDL`, `UECM`, `coint`) in Python |
| Interactions | `lm`, `glm` and `MASS`, with effects and errors written separately in R and Python, and the package `marginaleffects` |
| Standard errors for related rows | Separately written in R and Python, and the packages `sandwich` and `fixest` |
| Interrupted time series | `gls` of the package `nlme` and `NeweyWest` of `sandwich` in R, separately written likelihoods in Python, and the printed results of Linden (2015) |
| Difference-in-differences | Separately written in R and Python, and the packages `fixest`, `marginaleffects` and `sandwich` |
| Counts before and after, Empirical Bayes | Separately written in R and Python, with the negative binomial model of `MASS` and statsmodels |
| ARCH, GARCH, GJR-GARCH, EGARCH | Separately written likelihoods in R and Python, set beside the packages `rugarch` and `arch` |
| VAR, VECM, Johansen test | The published formulas in R, set beside the packages `vars` and `urca`, and statsmodels (`VAR`, `VECM`) in Python |
| Structural models | The normal distribution of the whole series in R, without a Kalman filter, set beside the package `KFAS`, and the exact diffuse filter of statsmodels in Python |
| Markov switching, threshold autoregression, INGARCH | Separately written in R, set beside the packages `MSwM`, `tsDyn` and `tscount`, and in Python, with the filter of statsmodels for Markov switching |
| Tests of proportional hazards and parallel lines | `cox.zph` of `survival` and separately written formulas in R and Python, set beside the package `brant` |
| Distributions of one variable | The densities of `scipy.stats` in Python, or written separately where it has none, and separately written ones in R, each with its own search for the best fit. Set beside SciPy's `fit` and, for twelve of them, `goodness_of_fit` |
| Hypothesis tests, numbers behind the plots | The functions of R, SciPy and statsmodels where they have the test, otherwise the published formula, written separately in R and Python |
| Poisson–Lindley, negative binomial–Lindley | Separately written likelihoods in R and Python, and the probabilities of `flexCountReg` |

Some R functions stop early or use another kind of standard error. For those models, `validate.R` starts from the
R function's estimates, refines them with a separately written likelihood, and takes the standard errors from it.
The Python side uses statsmodels, SciPy and scikit-learn. The test data are simulated, apart from the classic
Longley data set, and are in [Validation/data](Validation/data).

The random intercept models were also fitted to real data sets that come with R packages, on epilepsy, grouse ticks, owls,
questionnaires, kidney infections, eye disease and sleep ([Validation/real_data.R](Validation/real_data.R)). The negative
binomial agrees with the estimates printed by Booth et al. (2003). The equations and their sources are in
[Docs/Maths.md](Docs/Maths.md).

Some models were also compared with specialized packages ([packages_choice.R](Validation/packages_choice.R), [packages_zero_inflated.R](Validation/packages_zero_inflated.R),
[packages_cmp_slopes.R](Validation/packages_cmp_slopes.R), [packages_cmp_parameters.R](Validation/packages_cmp_parameters.R), [packages_lindley.R](Validation/packages_lindley.R),
[packages_linear_parameters.R](Validation/packages_linear_parameters.R), [probit_scipy.py](Validation/probit_scipy.py)), on the simulated test data:

| Model | Compared with | Log-likelihood, app | Log-likelihood, package | Largest difference of an estimate |
| --- | --- | --- | --- | --- |
| Poisson–Lindley | `flexCountReg`, its probabilities | −609.17663279 | −609.17663279 | 0.000003 of a standard error |
| Negative binomial–Lindley | `flexCountReg`, its probabilities | −603.51493767 | −603.51493767 | 0.000002 of a standard error |
| Multinomial logit | `mlogit` | −1250.092 | −1250.092 | 0.00003 of a standard error |
| Multinomial logit, random parameters by row | `mlogit`, same draws | −1240.593 | −1240.593 | 0.000001 of a standard error |
| Multinomial logit, random parameters by person | `mlogit`, same draws | −1148.489 | −1148.489 | 0.000002 of a standard error |
| Multinomial logit, correlated random parameters | `mlogit`, same draws | −1156.057 | −1156.057 | 0.000007 of a standard error |
| Multinomial probit | `mlogit`, 1,000 draws | −1265.834 | −1265.660, simulated | 0.007 of a standard error |
| Multinomial probit, random intercepts | SciPy, multivariate normal probabilities at the app's estimates | −1177.1810 | −1177.1815, simulation error 0.0006 | – |
| Multinomial probit, random parameters | The same, exact where the app uses 5,000 draws | −1251.972 | −1251.992 | – |
| Linear regression, two random parameters by group | `nlme`, no simulation | −3290.745 | −3290.727 | 0.013 of a standard error |
| Linear regression, two correlated random parameters by group | `nlme`, no simulation | −3290.287 | −3290.268 | 0.002 of a standard error |
| Linear regression, six random parameters by group | `nlme`, no simulation | −5996.2252 | −5996.2258 | 0.043 of a standard error |
| Poisson, random parameter by group | `flexCountReg`, other draws | −1506.309 | −1506.358; without simulation −1506.320 | 0.17 of a standard error |
| Negative binomial, random parameter by group | `flexCountReg`, other draws | −1242.326 | −1242.338 | 0.01 of a standard error |
| Zero-inflated Poisson, random intercept of the count | `GLMMadaptive`, 21 points | −1272.220912 | −1272.220914 | 0.002 of a standard error |
| Zero-inflated negative binomial, random intercept of the count | `GLMMadaptive`, 21 points | −1193.600381 | −1193.600381 | 0.0007 of a standard error |
| Zero-inflated Poisson, random intercept and slope of the count | `GLMMadaptive`, 21 points | −2710.609498 | −2710.609498 | 0.0002 of a standard error |
| Zero-inflated negative binomial, random intercept and slope of the count | `GLMMadaptive`, 21 points | −2586.323178 | −2586.323181 | 0.0001 of a standard error |
| Zero-inflated Poisson, correlated random parameters by group | `GLMMadaptive`, no simulation | −2710.6253 with 512 placed draws; −2710.6097 with 4,096 | −2710.6095 | – |
| Zero-inflated Poisson, random slopes in both parts | `GLMMadaptive`, 15 points | −3003.450387 | −3003.450387 | 0.0004 of a standard error |
| Zero-inflated Poisson, random intercept and slope of the extra zeros | `glmmTMB`, Laplace approximation | −3430.945 | −3432.812 | 0.44 of a standard error |
| CMP, random intercept and slope | `glmmTMB`, Laplace approximation | −846.809 | −846.876 | 0.008 of a standard error |
| CMP with varying dispersion, random intercept and slope | `glmmTMB`, Laplace approximation | −846.289 | −846.356 | 0.008 of a standard error |
| CMP, random parameter by row | `flexCountReg`, other draws | −938.8035 | −938.8542 | 0.016 of a standard error |
| Negative binomial–Lindley, random intercept | `GLMMadaptive`, 21 points, with our probabilities | −2702.1798 | −2702.1798 | 0.0005 of a standard error |
| Negative binomial–Lindley, random intercept and slope | `GLMMadaptive`, 21 points, with our probabilities | −2690.0338 | −2690.0338 | 0.0005 of a standard error |

`glmmTMB` replaces the integral over the groups by an approximation, which is rough where the groups say little, as with extra
zeros. There the app, R and Python integrate fully and agree with each other. More of these comparisons are in sections 13,
15 and 17 to 21 of [Docs/Maths.md](Docs/Maths.md).

Interactions, related rows, interrupted time series and difference-in-differences are compared with packages in
[packages_interactions.R](Validation/packages_interactions.R), [packages_clusters.R](Validation/packages_clusters.R),
[packages_clusters.py](Validation/packages_clusters.py), [packages_interrupted.R](Validation/packages_interrupted.R) and
[packages_before_after.R](Validation/packages_before_after.R), the last two on real data. Simulations of how often their 95%
limits hold the true effect are in sections 32 to 36 of the same file.

To run the check yourself:

    ./Validation/run.sh

It takes several hours, mostly for random slopes and random parameters. It needs R with the packages `glmmTMB`, `lme4`, `urca`, `lmtest`, `forecast`, `sandwich` and `nlme`, for the comparison with specialized packages also `GLMMadaptive`, `flexCountReg`, `mlogit`, `marginaleffects`, `fixest`, `brant`, `rugarch`, `vars`, `KFAS`, `MSwM`, `tsDyn` and `tscount`, and Python with NumPy, SciPy, statsmodels, scikit-learn and openpyxl. It
prints the table and fails if any number differs. The engine's own tests repeat the comparison against the saved
R and Python results, so they need neither installed:

    cd Engine && swift test -c release -Xswiftc -enable-testing

GitHub runs these tests on every push and pull request, without the slowest ones, on models with random parameters.
Those, and the full comparison with R and Python, are run by hand before each release.

If you find a result that does not match, please [open an issue](https://github.com/rahul-raoniar/Open-Analysis-Studio/issues).

## Use of AI tools

AI tools have been utilised for the implementation of this software. The author chose the models, reviewed the equations
and is responsible for the software. Results are checked against independent R and Python code, established packages where
available, and simulation studies. The scripts and results are in the [Validation](Validation) folder. If you find a result
that does not match, please open an issue.

## Cite this software

If you use Open Analysis Studio in your work, please credit it with this citation:

> Raoniar, R. (2027). *Open Analysis Studio* (version 0.12.0) [Computer software].
> https://github.com/rahul-raoniar/Open-Analysis-Studio

```bibtex
@software{raoniar2027openanalysisstudio,
  author  = {Raoniar, Rahul},
  title   = {{Open Analysis Studio}},
  year    = {2027},
  version = {0.12.0},
  url     = {https://github.com/rahul-raoniar/Open-Analysis-Studio}
}
```

GitHub's **Cite this repository** button gives the same details.

## Layout

- `App/` – the SwiftUI app (macOS 15 or later). Open `App/OpenAnalysisStudio.xcodeproj`.
- `Windows/` – the Windows app (WPF, .NET 10), its installer and their tests. It calls the same engine.
- `Engine/` – a Swift package with no UI code.
  - `OASCore` – matrices, the swappable linear algebra backend, the optimiser.
  - `OASData` – the `.xlsx` and `.csv` readers, variable type detection and descriptive statistics.
  - `oas-validate` – prints engine results for comparison with R and Python.
  - `oas-study` – runs the simulation study, and fits a model to a CSV file from the command line.
  - `OASModels` – the statistical models.
  - `OASDistributions` – the distributions of one variable and their fits.
  - `OASValidation` – every quantity compared with R and Python, used by the tests and `oas-validate`.
- `Validation/` – test data (simulated, not real crashes) and the R and Python scripts.
- `Docs/` – the equations of the models with random effects and the time series models, and the methods behind the plots and tests, with their sources.

## Build it yourself

Open `App/OpenAnalysisStudio.xcodeproj` in Xcode, or run `./make-release.sh` to put the app and a DMG in `dist/`.

On Windows, with Swift, the .NET 10 SDK and Inno Setup installed, run `Windows\build-app.ps1 -Installer` to put the app and its
installer in `Windows\dist`.

Long fits run on several cores and leave two free (one on Macs with four or fewer). Results are the same to the last
bit however many are used, except for CMP with random slopes, where the last digits can differ (from about the 12th on). `OAS_WORKERS=1` turns this off for comparison.

## Conventions

- Standard errors come from the observed Hessian. For probit, R's `glm()` uses the expected
  information instead, so its standard errors differ slightly; statsmodels agrees with ours.
- AIC and BIC for linear regression count the error variance as a parameter, as R does.
  statsmodels does not, so its AIC is 2 lower and its BIC log(n) lower.
- Quartiles use linear interpolation, the default in R, NumPy and Excel. Other rules differ slightly.
  Skewness is the moment ratio, as in SciPy.
- The order of outcome categories is never assumed. The user sets it for ordered models.
- The exponential, Weibull, log-normal and log-logistic models use the accelerated failure time form,
  as R's `survreg()` does. Some programs show the first two as effects on the hazard instead, and
  their log-likelihoods can differ by a constant.
- CMP is parameterised by its mean, so its coefficients compare with Poisson's. ν above 1 means less
  variation than Poisson. `glmmTMB` reports 1/ν. It checks our estimates on the R side. No Python
  package has this model, so the Python side uses a likelihood written in `validate.py`.
- Poisson–Lindley is also parameterised by its mean. No package we use has it, so R and Python each
  use a likelihood written here: a mixture of negative binomials in R, the closed form in Python.
- Negative binomial–Lindley holds the mean of the Lindley part at 1, so θ = √2, and estimates α by
  maximum likelihood. θ is not estimated: with 3,000 simulated rows, moving it from 0.01 to 100
  changed the log-likelihood by 0.11. Published studies are usually Bayesian, with a prior that keeps
  that mean near 1. No package we use has this model, so R and Python integrate likelihoods written
  here, in opposite orders.
- Cox uses Efron's method for tied durations, as R does. Some programs use Breslow's by default.
- Linear regression with random effects (linear mixed effects) is estimated by maximum likelihood. `lme4` uses REML by default.
- Models with a random intercept or slopes integrate over the groups numerically and to full accuracy. Programs that use the
  Laplace approximation or few quadrature points give slightly different results. Predictions and marginal effects are
  averages over the groups. The Cox model is the exception: its random intercept uses the Laplace approximation.
- Linear regression with random parameters that are all normal is the same model as with random intercept and slopes, which
  need no draws. The results differ only by the small error of the simulation.
- Models with random parameters are simulated, so their log-likelihood depends a little on the number of draws. Compare
  such models only with the same rows and the same draws.
- ARIMA models with differences use the exact likelihood of the differenced series. R's `arima()` gives the first values a very
  wide distribution instead, so its log-likelihood differs a little, by 0.0002 for the seasonal model of the test data.
- The log-likelihood of exponential smoothing includes all constants. R's `ets()` leaves some out, so its AICc differs by a number
  that depends only on the length of the series.
- Newey–West standard errors use the lags you choose, or 4(n/100)^(2/9), and no prewhitening. `NeweyWest()` of the package `sandwich`
  prewhitens and chooses other lags unless you set `prewhite = FALSE` and `lag`.
- Regression with autocorrelated errors: `gls()` gives the same coefficients. Its standard errors take the autocorrelation as
  known, and ours do not, so they differ.
- Volatility models start from the mean of the squared errors, as `rugarch` does. The package `arch` starts from a weighted mean of the
  first ones, so its estimates differ a little.
- Structural models count their unknown first states as parameters in AIC and BIC. `KFAS` leaves the constant ½ log 2π of each of these
  states out of the log-likelihood.
- Count series start from the mean of the series, and the negative binomial φ is estimated together with the coefficients. `tscount`
  starts in other ways and estimates φ in a second step, so its estimates differ a little.
- The intervals of models with regimes and of count series come from 10,000 simulated futures with fixed random numbers, so
  they are the same each time.
- Distributions of positive values have no location parameter here. SciPy's `fit` adds one unless you set `floc=0`.
- Hypothesis tests: the choices where programs differ, such as continuity corrections and exact p-values, are listed in
  [Docs/Maths.md](Docs/Maths.md#9-hypothesis-tests).
- Rows with a missing value in any chosen variable are left out, and the app says how many.

## Contributing models

Write models from published equations and cite the source. Do not copy or translate code from
R packages: many are GPL, and this project is MIT licensed. A model is finished only when it
matches R and Python in `Validation/`.

## Licence

[MIT](LICENSE) © 2026 Rahul Raoniar. You may use, change and share this software, including in commercial work, as
long as you keep the copyright and licence notice. In publications, please also give credit with the
[citation above](#cite-this-software).

Made by [Dr. Rahul Raoniar](https://www.rahulraoniar.com/software/open-analysis-studio/).
Contributor: [Dr. Monika](https://drmonikamahajan.com/).
