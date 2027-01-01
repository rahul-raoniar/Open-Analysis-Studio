# Compares regression with related errors with gls() of the package nlme. Usage: Rscript packages_dynamic.R
suppressPackageStartupMessages(library(nlme))
get <- function(f) { d <- read.csv(file.path("data", f)); d[order(d$month), ] }
d <- get("demand.csv"); s <- get("series.csv"); d <- d[!is.na(d$trips), ]
show <- function(name, f) { cat(sprintf("%s: logLik %.6f\n", name, as.numeric(logLik(f)))); print(summary(f)$tTable[, 1:2], digits = 9); print(coef(f$modelStruct$corStruct, unconstrained = FALSE), digits = 9) }
set <- glsControl(tolerance = 1e-12, msTol = 1e-14, msMaxIter = 500, maxIter = 500)
show("trips, AR(1)", gls(trips ~ price + warmth, d, correlation = corAR1(), method = "ML", control = set))
show("effect, ARMA(1, 1)", gls(effect ~ stable, s, correlation = corARMA(p = 1, q = 1), method = "ML", control = set))
