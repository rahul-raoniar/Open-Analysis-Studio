# Compares the app's zero-inflated models with random effects with the R packages GLMMadaptive and glmmTMB.
#
# GLMMadaptive integrates over the random effects with adaptive Gauss-Hermite points, so it should agree closely. glmmTMB uses the
# Laplace approximation, one point for each group, so it can differ more.
# Usage: packages_zero_inflated.R <data folder> <file of the app's results> [model...]
suppressMessages({library(GLMMadaptive); library(glmmTMB)})
arguments <- commandArgs(trailingOnly = TRUE); a <- read.csv(arguments[2], header = FALSE); app <- setNames(a$V2, a$V1)
C <- read.csv(file.path(arguments[1], "clinic_visits.csv")); C$clinic <- factor(C$clinic)
S <- read.csv(file.path(arguments[1], "schools.csv")); S$school <- factor(S$school); S$travel <- relevel(factor(S$travel), "Walk")
show <- function(name, package, estimates, errors, loglik) {
  keys <- paste0(name, ".", names(estimates)); own <- app[keys]; se <- app[paste0(name, ".", sub("^(second\\.)?coef", "\\1se", sub("^extra\\[", "extra.se[", names(estimates))))]
  stopifnot(!anyNA(own), !anyNA(se)); k <- length(errors)
  cat(sprintf("%-26s %-22s app %.6f package %.6f; largest difference: estimates %.1e of a standard error, standard errors of coefficients %.2f%%\n", name, package,
              app[paste0(name, ".loglik")], loglik, max(abs(own - estimates) / se), 100 * max(abs(errors / se[seq_len(k)] - 1)))) }
clinics <- c("coef[Constant]", "coef[age_score]", "coef[plan=Plus]", "second.coef[Constant]", "second.coef[distance_score]")
schools <- c("coef[Constant]", "coef[distance_km]", "coef[age]", "coef[travel=Bus]", "coef[travel=Car]", "second.coef[Constant]", "second.coef[distance_km]", "second.coef[club=Yes]")
spreads <- function(S, names) { s <- sqrt(diag(S)); out <- setNames(s, names$sd); if (length(names$cor)) out <- c(out, setNames(S[1, 2] / prod(s[1:2]), names$cor)); out }
counts <- list(sd = c("extra[groupDeviation]", "extra[sd age_score]"), cor = "extra[cor intercept;age_score]")
zeros <- list(sd = c("extra[extraZeroDeviation]", "extra[zeros sd distance_score]"), cor = "extra[zeros cor intercept;distance_score]")

adaptive <- function(name, fixed, random, zi, family, data, coefficients, spread, points, zi_random = NULL) {
  f <- mixed_model(fixed, random = random, zi_fixed = zi, zi_random = zi_random, data = data, family = family, nAGQ = points,
                   control = list(tol1 = 1e-10, tol2 = 1e-10, tol3 = 1e-12, iter_EM = 0, iter_qN_outer = 60, update_GH_every = 5, numeric_deriv = "cd"))
  V <- vcov(f); b <- c(fixef(f), fixef(f, "zero_part")); se <- sqrt(diag(V)); names(se) <- rownames(V)
  se <- se[c(names(fixef(f)), paste0("zi_", names(fixef(f, "zero_part"))))]; stopifnot(!anyNA(se))
  out <- c(setNames(b, coefficients), spread(f)); if (!is.null(f$phis)) out <- c(out, setNames(exp(-f$phis), "extra[overdispersion]"))
  show(name, paste0("GLMMadaptive, ", points), out, se, as.numeric(logLik(f))) }
laplace <- function(name, formula, zi, family, data, coefficients, spread) {
  f <- glmmTMB(formula, ziformula = zi, family = family, data = data); V <- vcov(f); v <- VarCorr(f)
  out <- c(setNames(c(fixef(f)$cond, fixef(f)$zi), coefficients), spread(v)); if (family == "nbinom2") out <- c(out, setNames(1 / sigma(f), "extra[overdispersion]"))
  show(name, "glmmTMB, Laplace", out, sqrt(c(diag(V$cond), diag(V$zi))), as.numeric(logLik(f))) }

visits <- visits ~ age_score + plan + offset(log(months)); ziC <- ~ distance_score
days <- days_absent ~ distance_km + age + travel + offset(log(months)); ziS <- ~ distance_km + club
one <- function(key) function(f) setNames(sqrt(f$D[1, 1]), key)
jobs <- list(
  zip.clinics.count = function(n) { adaptive(n, visits, ~ age_score | clinic, ziC, zi.poisson(), C, clinics, function(f) spreads(f$D, counts), 21)
    laplace(n, update(visits, . ~ . + (age_score | clinic)), ziC, "poisson", C, clinics, function(v) spreads(v$cond$clinic, counts)) },
  zinb.clinics.count = function(n) { adaptive(n, visits, ~ age_score | clinic, ziC, zi.negative.binomial(), C, clinics, function(f) spreads(f$D, counts), 21)
    laplace(n, update(visits, . ~ . + (age_score | clinic)), ziC, "nbinom2", C, clinics, function(v) spreads(v$cond$clinic, counts)) },
  zip.clinics.zeros = function(n) laplace(n, visits, ~ distance_score + (distance_score | clinic), "poisson", C, clinics, function(v) spreads(v$zi$clinic, zeros)),
  zinb.clinics.zeros = function(n) laplace(n, visits, ~ distance_score + (distance_score | clinic), "nbinom2", C, clinics, function(v) spreads(v$zi$clinic, zeros)),
  zip.clinics.three = function(n) laplace(n, update(visits, . ~ . + (1 | clinic)), ~ distance_score + (distance_score | clinic), "poisson", C, clinics,
    function(v) c(setNames(sqrt(v$cond$clinic[1, 1]), "extra[groupDeviation]"), spreads(v$zi$clinic, zeros))),
  zip.clinics.each = function(n) for (points in c(7, 11, 15)) adaptive(n, visits, ~ 0 + age_score || clinic, ziC, zi.poisson(), C, clinics,
    function(f) setNames(sqrt(if (is.matrix(f$D)) diag(f$D) else f$D), c("extra[sd age_score]", "extra[zeros sd distance_score]")), points, ~ 0 + distance_score | clinic),
  zip.schools.count = function(n) { adaptive(n, days, ~ 1 | school, ziS, zi.poisson(), S, schools, one("extra[groupDeviation]"), 21)
    laplace(n, update(days, . ~ . + (1 | school)), ziS, "poisson", S, schools, function(v) setNames(sqrt(v$cond$school[1, 1]), "extra[groupDeviation]")) },
  zinb.schools.count = function(n) { adaptive(n, days, ~ 1 | school, ziS, zi.negative.binomial(), S, schools, one("extra[groupDeviation]"), 21)
    laplace(n, update(days, . ~ . + (1 | school)), ziS, "nbinom2", S, schools, function(v) setNames(sqrt(v$cond$school[1, 1]), "extra[groupDeviation]")) },
  zip.schools.both = function(n) laplace(n, update(days, . ~ . + (1 | school)), ~ distance_km + club + (1 | school), "poisson", S, schools,
    function(v) c(setNames(sqrt(v$cond$school[1, 1]), "extra[groupDeviation]"), setNames(sqrt(v$zi$school[1, 1]), "extra[extraZeroDeviation]"))))
for (name in if (length(arguments) > 2) arguments[-(1:2)] else names(jobs)) tryCatch(jobs[[name]](name), error = function(e) cat(name, "error:", conditionMessage(e), "\n"))
