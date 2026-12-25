# Open Analysis Studio

A macOS app for the statistical models used in transportation engineering research.
Load a plain Excel sheet or CSV file, check the variable types,
look at the descriptive statistics, choose a model, read the results.

**Status.** These models work and match R and Python:

| Outcome | Models |
| --- | --- |
| Continuous | Linear regression; mixed effects (random intercept for one grouping variable) |
| Yes or no | Binary logit, binary probit |
| Counts | Poisson, negative binomial (NB2), Poisson–Lindley, negative binomial–Lindley, zero-inflated Poisson and negative binomial, Conway–Maxwell–Poisson (CMP) with constant or varying dispersion, all with optional exposure |
| Ordered categories | Ordered logit, ordered probit |
| Unordered categories | Multinomial logit |
| Durations | Exponential, Weibull, log-normal, log-logistic, Cox, all with censoring |

Several models of one outcome type can be compared on the same rows and ranked by AIC, BIC and other
criteria. A slow fit can be stopped.

Each has likelihood ratio or F tests, VIF, predictions and plots. Models of probabilities and
counts also have average marginal effects. Random parameters models are planned.

## Layout

- `App/` – the SwiftUI app (macOS 15 or later). Open `App/OpenAnalysisStudio.xcodeproj`.
- `Engine/` – a Swift package with no UI code.
  - `OASCore` – matrices, the swappable linear algebra backend, the optimiser.
  - `OASData` – the `.xlsx` and `.csv` readers, variable type detection and descriptive statistics.
  - `oas-validate` – prints engine results for comparison with R and Python.
  - `OASModels` – the statistical models.
  - `OASValidation` – every quantity compared with R and Python, used by the tests and `oas-validate`.
- `Validation/` – test data (simulated, not real crashes) and the R and Python scripts.

## Testing

    cd Engine && swift test -c release -Xswiftc -enable-testing
    ./Validation/run.sh

`run.sh` needs R with the `glmmTMB` package, and Python with NumPy, SciPy, statsmodels,
scikit-learn and openpyxl. It runs the same
data through R, Python and the engine, prints the comparison table, and fails if any number
differs by more than 1e-6. `swift test` repeats the comparison against the saved R and Python
results in `Validation/reference/`, so it needs neither installed. Plain `swift test` works too, but the
unoptimised numerical code takes a minute or more.

## Processor use

Long fits run on several cores and leave two free (one on Macs with four or fewer). Results are the
same to the last bit however many are used. `OAS_WORKERS=1` turns this off for comparison.

## Building a release

    ./make-release.sh

This puts the app and a DMG in `dist/`.

## Conventions

- Standard errors come from the observed Hessian. For probit, R's `glm()` uses the expected
  information instead, so its standard errors differ slightly; Stata and statsmodels agree with ours.
- AIC and BIC for linear regression count the error variance as a parameter, as R does. Stata and
  statsmodels do not, so their AIC is 2 lower and their BIC log(n) lower.
- Quartiles use linear interpolation, the default in R, NumPy and Excel. Stata's differ slightly.
  Skewness is the moment ratio, as in Stata and SciPy.
- The order of outcome categories is never assumed. The user sets it for ordered models.
- The exponential, Weibull, log-normal and log-logistic models use the accelerated failure time form,
  as R's `survreg()` does. Stata's `streg` shows the first two in it with the `time` option, and its
  log-likelihoods differ by a constant.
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
- Cox uses Efron's method for tied durations, as R does. Stata uses Breslow's by default.
- Mixed effects models are estimated by maximum likelihood, as in Stata. `lme4` uses REML by default.
- Rows with a missing value in any chosen variable are left out, and the app says how many.

## Contributing models

Write models from published equations and cite the source. Do not copy or translate code from
R packages: many are GPL, and this project is MIT licensed. A model is finished only when it
matches R and Python in `Validation/`.
