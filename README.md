# Open Analysis Studio

A macOS app for the statistical models used in transportation engineering research.
Load a plain Excel sheet, check the variable types, choose a model, read the results.

**Status: Phase 2.** Linear regression, binary logit and binary probit work and match R and
Python, with likelihood ratio and F tests, VIF, average marginal effects, predictions and plots.

## Layout

- `App/` – the SwiftUI app (macOS 15 or later). Open `App/OpenAnalysisStudio.xcodeproj`.
- `Engine/` – a Swift package with no UI code.
  - `OASCore` – matrices, the swappable linear algebra backend, the optimiser.
  - `OASData` – the `.xlsx` reader and variable type detection.
  - `oas-validate` – prints engine results for comparison with R and Python.
  - `OASModels` – the statistical models.
  - `OASValidation` – every quantity compared with R and Python, used by the tests and `oas-validate`.
- `Validation/` – test data (simulated, not real crashes) and the R and Python scripts.

## Testing

    cd Engine && swift test
    ./Validation/run.sh

`run.sh` needs R, and Python with NumPy, SciPy, statsmodels,
scikit-learn and openpyxl. It runs the same
data through R, Python and the engine, prints the comparison table, and fails if any number
differs by more than 1e-6. `swift test` repeats the comparison against the saved R and Python
results in `Validation/reference/`, so it needs neither installed.

## Building a release

    ./make-release.sh

This puts the app and a DMG in `dist/`.

## Conventions

- Standard errors come from the observed Hessian. For probit, R's `glm()` uses the expected
  information instead, so its standard errors differ slightly; Stata and statsmodels agree with ours.
- AIC and BIC for linear regression count the error variance as a parameter, as R does. Stata and
  statsmodels do not, so their AIC is 2 lower and their BIC log(n) lower.
- Rows with a missing value in any chosen variable are left out, and the app says how many.

## Contributing models

Write models from published equations and cite the source. Do not copy or translate code from
R packages: many are GPL, and this project is MIT licensed. A model is finished only when it
matches R and Python in `Validation/`.
