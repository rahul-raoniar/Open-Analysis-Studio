# The same structural models with the package KFAS (Helske 2017), to compare by eye. Usage: Rscript packages_structural.R <data folder>
suppressMessages(library(KFAS))
folder <- commandArgs(trailingOnly = TRUE)[1]
read <- function(file) { d <- read.csv(file.path(folder, file)); d[order(d$month), ] }
series <- read("series.csv"); demand <- read("demand.csv"); demand <- demand[!is.na(demand$sales), ]
show <- function(name, model, start) {
  f <- fitSSM(model, start, method = "BFGS", control = list(reltol = 1e-14)); k <- KFS(f$model, smoothing = "state"); n <- nrow(k$alphahat)
  cat(name, ": log-likelihood", format(logLik(f$model), digits = 9), "\n deviations (error, states)", format(sqrt(c(f$model$H, diag(f$model$Q[, , 1, drop = TRUE] * diag(dim(f$model$Q)[1])))), digits = 6),
      "\n last states", format(k$alphahat[n, ], digits = 7), "\n their errors", format(sqrt(diag(k$V[, , n, drop = TRUE] * diag(ncol(k$alphahat)))), digits = 6), "\n")
}
show("level", SSModel(stable ~ SSMtrend(1, Q = NA), H = NA, data = series), c(0, -2))
show("level.effect", SSModel(effect ~ stable + SSMtrend(1, Q = NA), H = NA, data = series), c(0, -2))
show("trend", SSModel(walk ~ SSMtrend(2, Q = list(NA, NA)), H = NA, data = series), c(-1, 0, -4))
sales <- head(demand$sales, -12)
show("seasonal", SSModel(sales ~ SSMtrend(2, Q = list(NA, NA)) + SSMseasonal(12, Q = NA, sea.type = "dummy"), H = NA), c(2, 2, -3, 0))
