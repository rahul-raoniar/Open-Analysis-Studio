# The models with regimes and of counts from the packages MSwM, tsDyn and tscount, to set beside the results of the app. Usage: Rscript packages_regimes.R <data folder>
suppressPackageStartupMessages({ library(MSwM); library(tsDyn); library(tscount) })
d <- read.csv(file.path(commandArgs(trailingOnly = TRUE)[1], "markets.csv")); d <- d[order(d$day), ]; set.seed(1)
cat("== MSwM: switching\n"); m <- msmFit(lm(pulse ~ 1, d), k = 2, p = 1, sw = c(TRUE, FALSE, TRUE), control = list(parallel = FALSE, tol = 1e-10, maxiter = 500))
print(m@Coef, digits = 6); cat("std", m@std, " log-likelihood", m@Fit@logLikel, "\n"); print(m@transMat)
cat("== tsDyn: threshold\n"); for (x in list(list(d$turn, 2, 1), list(d$turn, 1, 0), list(d$arrivals, 1, 0))) { s <- tryCatch(setar(x[[1]], m = max(2, x[[2]]), mL = x[[2]], mH = x[[2]], thDelay = x[[3]], trim = .15), error = function(e) e); print(coef(s)); cat("sum of squares", sum(residuals(s)^2, na.rm = TRUE), "\n") }
cat("== tscount\n"); for (x in list(list("log", "nbinom", TRUE), list("log", "poisson", FALSE), list("identity", "poisson", FALSE))) {
  f <- tsglm(d$arrivals, model = list(past_obs = 1, past_mean = 1), link = x[[1]], distr = x[[2]], xreg = if (x[[3]]) as.matrix(d["heat"]), init.method = "marginal"); cat(x[[1]], x[[2]], ":", format(coef(f), digits = 6), " log-likelihood", format(logLik(f), digits = 9), if (x[[2]] == "nbinom") paste(" size", format(f$distrcoefs, digits = 5)), "\n") }
