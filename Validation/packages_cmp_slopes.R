# Compares the app's CMP models with random slopes with the R package glmmTMB.
#
# glmmTMB has the same distribution with the same mean, but it uses the Laplace approximation, one point for each group, so small
# differences are expected. Its dispersion parameter is 1 / nu.
# Usage: packages_cmp_slopes.R <data folder> <file of the app's results>
suppressMessages(library(glmmTMB))
arguments <- commandArgs(trailingOnly = TRUE); a <- read.csv(arguments[2], header = FALSE); app <- setNames(a$V2, a$V1)
D <- read.csv(file.path(arguments[1], "kitchens.csv")); D$helper <- relevel(factor(D$helper), "No"); D$kitchen <- factor(D$kitchen)
jobs <- list(cmp.kitchens.meals = list("meals", "(demand_score | kitchen)", ~ 1), cmp.kitchens.spills = list("spills", "(demand_score | kitchen)", ~ 1),
             cmp.kitchens.independent = list("meals", "(demand_score || kitchen)", ~ 1), cmp.kitchens.slope = list("spills", "(0 + demand_score | kitchen)", ~ 1),
             hcmp.kitchens.meals = list("meals", "(demand_score | kitchen)", ~ helper))
for (name in names(jobs)) {
  job <- jobs[[name]]; own <- function(key) { v <- app[paste0(name, ".", key)]; stopifnot(!anyNA(v)); v }
  f <- glmmTMB(reformulate(c("demand_score", "helper", "offset(log(days))", job[[2]]), job[[1]]), dispformula = job[[3]], family = compois, data = D)
  terms <- paste0("[", c("Constant", "demand_score", "helper=Yes"), "]"); b <- fixef(f)$cond; se <- sqrt(diag(vcov(f)$cond))
  sds <- unlist(lapply(VarCorr(f)$cond, function(v) sqrt(diag(v)))); keys <- if (length(sds) == 2) c("[groupDeviation]", "[sd demand_score]") else "[sd demand_score]"
  cat(sprintf("%-26s log-likelihood: app %.4f, glmmTMB %.4f | largest difference in standard errors: coefficients %.1e, standard deviations %.1e | their standard errors %.2f%%\n", name, own("loglik"), as.numeric(logLik(f)),
              max(abs(own(paste0("coef", terms)) - b) / own(paste0("se", terms))), max(abs(own(paste0("extra", keys)) - sds) / own(paste0("extra.se", keys))), 100 * max(abs(se / own(paste0("se", terms)) - 1)))) }
