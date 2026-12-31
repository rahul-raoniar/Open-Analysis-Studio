# Section 15 of Docs/Maths.md compared with glmmTMB (Laplace approximation) and GLMMadaptive (adaptive quadrature).
# GLMMadaptive needs a random effect in the count part and lets the two parts be correlated, so it has only the first model.
# See zero_inflated_slopes_packages.py for the data and the usage.
suppressMessages({library(glmmTMB); library(GLMMadaptive)})
folder <- commandArgs(TRUE)[1]
spread <- function(S) { s <- sqrt(diag(as.matrix(S))); c(log(s), if (length(s) == 2) atanh(S[1, 2] / prod(s))) }
count <- list(~ (1 + x1 | g), ~ 1, ~ (1 + x1 | g), ~ (1 | g))
zeros <- list(~ z1, ~ z1 + (1 + z1 | g), ~ z1 + (1 | g), ~ z1 + (1 + z1 | g))
for (k in 1:4) {
  d <- read.csv(file.path(folder, sprintf("data%d.csv", k))); own <- read.csv(file.path(folder, sprintf("own%d.csv", k)))
  d$g <- factor(d$g)
  fit <- glmmTMB(update(count[[k]], y ~ . + x1 + x2), ziformula = zeros[[k]], family = poisson, data = d)
  V <- VarCorr(fit); b <- fixef(fit); se <- summary(fit)$coefficients
  out <- data.frame(own, glmmTMB = c(logLik(fit), b$cond, b$zi, if (length(V$cond)) spread(V$cond$g), if (length(V$zi)) spread(V$zi$g)))
  out$tmb.se <- c(NA, se$cond[, 2], se$zi[, 2], rep(NA, nrow(own) - 6))
  if (k == 1) {
    fit <- mixed_model(y ~ x1 + x2, random = ~ x1 | g, zi_fixed = ~ z1, family = zi.poisson(), data = d, nAGQ = 21, control = list(tol1 = 1e-10, tol2 = 1e-10, tol3 = 1e-14))
    out$adaptive <- c(logLik(fit), fixef(fit), fixef(fit, "zero_part"), spread(fit$D))
    V <- vcov(fit); out$ad.se <- c(NA, sqrt(diag(V))[1:5], rep(NA, nrow(own) - 6))
  }
  cat("\nModel", k, "\n"); print(out, digits = 7, row.names = FALSE)
  for (p in intersect(c("glmmTMB", "adaptive"), names(out))) cat(sprintf("%s: largest difference %.4f of a standard error, log-likelihood %.5f\n", p, max(abs(out[[p]] - own$estimate)[-1] / own$se[-1]), out[[p]][1] - own$estimate[1]))
}
