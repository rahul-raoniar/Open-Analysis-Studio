# Fits the negative binomial-Lindley models with random effects with GLMMadaptive (Docs/Maths.md, section 19). This is separate from the table of
# compare.py, because the package uses adaptive Gauss-Hermite points and its own search and stopping rule.
#   Rscript --vanilla packages_lindley.R <path to oas-study>
# The package has no such distribution, but takes one from the user: the logarithm of the probability and its derivatives are those of lindley_table.R.
suppressPackageStartupMessages(library(GLMMadaptive)); study <- commandArgs(TRUE)[1]; rows <- new.env(); source("lindley_table.R", local = rows)
D <- read.csv("data/clinic_visits.csv"); D$plan <- relevel(factor(D$plan), ref = "Basic"); D$logmonths <- log(D$months)
one <- rows$negativeBinomialLindley
lindley <- structure(list(family = "NB-Lindley", link = "log", linkfun = log, linkinv = exp,
  log_dens = function(y, eta, mu_fun, phis, eta_zi) { eta <- as.matrix(eta); matrix(one$l(rep(y, ncol(eta)), as.vector(eta), phis), nrow(eta)) },
  score_eta_fun = function(y, mu, phis, eta_zi) { mu <- as.matrix(mu); matrix(one$d(rep(y, ncol(mu)), log(as.vector(mu)), phis)$e, nrow(mu)) },
  score_phis_fun = function(y, mu, phis, eta_zi) { mu <- as.matrix(mu); matrix(one$d(rep(y, ncol(mu)), log(as.vector(mu)), phis)$r, nrow(mu)) }), class = "family")
app <- function(options) { out <- system2(study, c("fit data/clinic_visits.csv negativeBinomialLindley visits clinic --exposure months", options, "--no-tests age_score plan=Basic"), stdout = TRUE)
  cells <- strsplit(out[grepl(",", out)], ","); a <- t(sapply(cells, function(x) as.numeric(x[2:3]))); rownames(a) <- sapply(cells, `[`, 1); a }
compare <- function(name, random, options) {
  f <- mixed_model(visits ~ age_score + plan + offset(logmonths), random = random, data = D, family = lindley, n_phis = 1, initial_values = list(phis = -0.5, betas = poisson()),
                   control = list(nAGQ = 21, tol1 = 1e-9, tol2 = 1e-9, tol3 = 1e-12, iter_EM = 30, iter_qN_outer = 60))
  a <- app(options); d <- sqrt(diag(as.matrix(f$D))); mine <- c(a[1:3, 1], a["overdispersion", 1], a[grepl("^sigma", rownames(a)), 1], a["loglik", 1])
  theirs <- c(f$coefficients, exp(f$phis), d, as.numeric(logLik(f))); se <- c(a[1:3, 2], a["overdispersion", 2], a[grepl("^sigma", rownames(a)), 2], NA)
  t <- data.frame(app = mine, package = theirs, standard_errors_apart = abs(mine - theirs) / se); cat("\n", name, "\n", sep = ""); print(t, digits = 7)
}
compare("Random intercept", ~ 1 | clinic, "")
compare("Intercept and slope, correlated", ~ age_score | clinic, "--slope age_score")
compare("Intercept and slope, independent", ~ age_score || clinic, "--slope age_score --independent")
