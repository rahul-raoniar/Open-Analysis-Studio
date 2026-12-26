# Compares the random intercept models with lme4, on two data sets. This is separate from the table of
# compare.py: lme4 uses adaptive Gauss-Hermite quadrature with 25 points and stops its search earlier, so
# small differences are expected. Run it from this folder:  Rscript --vanilla packages.R <path to oas-study>
suppressPackageStartupMessages(library(lme4))
study <- commandArgs(TRUE)[1]
crossings <- read.csv("data/crossings.csv", na.strings = "NA")
crossings$vehicle_type <- relevel(factor(crossings$vehicle_type), "Car")
crossings$raised <- relevel(factor(crossings$raised), "No")
# Contagious bovine pleuropneumonia in 15 herds (Lesnoff et al., 2004), which comes with lme4: one row per animal.
animals <- do.call(rbind, lapply(seq_len(nrow(cbpp)), function(i) data.frame(
  sick = rep(c("Yes", "No"), c(cbpp$incidence[i], cbpp$size[i] - cbpp$incidence[i])),
  herd = paste0("H", cbpp$herd[i]), period = paste0("P", cbpp$period[i]))))
herds <- tempfile(fileext = ".csv")
write.csv(animals, herds, row.names = FALSE)
cases <- list(
  list(name = "crossings", data = crossings, formula = yielded == "Yes" ~ approach_speed + gap_s + vehicle_type + raised + (1 | crossing),
       run = c("data/crossings.csv", "yielded", "crossing", "--event", "Yes", "approach_speed", "gap_s", "vehicle_type=Car", "raised=No")),
  list(name = "cbpp", data = animals, formula = sick == "Yes" ~ period + (1 | herd), run = c(herds, "sick", "herd", "--event", "Yes", "period=P1")))
for (case in cases) for (link in c("logit", "probit")) {
  app <- read.csv(text = system2(study, c("fit", case$run[1], link, case$run[-1]), stdout = TRUE), header = FALSE)
  fit <- glmer(case$formula, case$data, binomial(link), nAGQ = 25,
               control = glmerControl(optimizer = "bobyqa", optCtrl = list(rhoend = 1e-9, maxfun = 1e5), check.scaleX = "ignore"))
  k <- nrow(app) - 2
  table <- data.frame(row.names = app[, 1], app = app[, 2], lme4 = c(fixef(fit), getME(fit, "theta"), logLik(fit)),
                      app.se = c(app[1:(k), 3], app[k + 1, 3], NA), lme4.se = c(sqrt(diag(as.matrix(vcov(fit)))), NA, NA))
  cat("\n", case$name, ", ", link, "\n", sep = "")
  print(table, digits = 8)
  cat(sprintf("largest difference: estimates %.1e, standard errors %.1e, log-likelihood %.1e\n",
              max(abs(table$app - table$lme4)[1:(k + 1)]), max(abs(table$app.se - table$lme4.se), na.rm = TRUE),
              abs(table$app - table$lme4)[k + 2]))
}
