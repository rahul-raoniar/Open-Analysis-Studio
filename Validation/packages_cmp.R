# Compares the app's CMP models with a random intercept with the R package glmmTMB.
#
# glmmTMB has the same distribution with the same mean, but it uses the Laplace approximation, one point for each group, so small
# differences are expected. Its dispersion parameter is 1 / nu.
# Usage: packages_cmp.R <data folder> <file of the app's results> [model]
suppressMessages(library(glmmTMB))
arguments <- commandArgs(trailingOnly = TRUE); a <- read.csv(arguments[2], header = FALSE); app <- setNames(a$V2, a$V1)
D <- read.csv(file.path(arguments[1], "workshops.csv")); D$shift <- relevel(factor(D$shift), "Day"); D$trained <- relevel(factor(D$trained), "No"); D$workshop <- factor(D$workshop)
terms <- c("Constant", "experience", "shift=Evening", "shift=Night", "trained=Yes")
one <- function(name, outcome, dispersion, second) {
  f <- glmmTMB(reformulate(c("experience", "shift", "trained", "offset(log(hours))", "(1 | workshop)"), outcome), dispformula = dispersion, family = compois, data = D)
  V <- vcov(f); b <- fixef(f)$cond; se <- sqrt(diag(V$cond)); own <- app[paste0(name, ".coef[", terms, "]")]; error <- app[paste0(name, ".se[", terms, "]")]
  s <- sqrt(VarCorr(f)$cond$workshop[1, 1]); sown <- app[paste0(name, ".extra[groupDeviation]")]; serror <- app[paste0(name, ".extra.se[groupDeviation]")]
  d <- -fixef(f)$disp; if (length(second)) { down <- app[paste0(name, ".second.coef[", second, "]")]; derror <- app[paste0(name, ".second.se[", second, "]")] } else {
    nu <- app[paste0(name, ".extra[cmpDispersion]")]; down <- log(nu); derror <- app[paste0(name, ".extra.se[cmpDispersion]")] / nu }
  stopifnot(!anyNA(own), !anyNA(error), !anyNA(down), !anyNA(sown))
  cat(sprintf("%-24s log-likelihood: app %.5f, glmmTMB %.5f; sigma: app %.5f, glmmTMB %.5f\n  largest difference in standard errors of the estimate: coefficients %.1e, log nu %.1e, sigma %.1e; standard errors %.2f%%\n",
              name, app[paste0(name, ".loglik")], as.numeric(logLik(f)), sown, s, max(abs(own - b) / error), max(abs(down - d) / derror), abs(sown - s) / serror, 100 * max(abs(se / error - 1)))) }
jobs <- list(cmp.workshops.boxes = list("boxes", ~ 1, character()), cmp.workshops.faults = list("faults", ~ 1, character()),
             hcmp.workshops.boxes = list("boxes", ~ experience + trained, c("Constant", "experience", "trained=Yes")), hcmp.workshops.faults = list("faults", ~ trained, c("Constant", "trained=Yes")))
for (name in if (length(arguments) > 2) arguments[3] else names(jobs)) do.call(one, c(list(name), jobs[[name]]))
