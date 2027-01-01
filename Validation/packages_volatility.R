# The volatility models from the package rugarch, to set beside the results of the app. Usage: Rscript packages_volatility.R <data folder>
suppressPackageStartupMessages(library(rugarch))
d <- read.csv(file.path(commandArgs(trailingOnly = TRUE)[1], "markets.csv")); d <- d[order(d$day), ]
show <- function(name, y, model, order, t = FALSE) {
  spec <- ugarchspec(list(model = model, garchOrder = order), list(armaOrder = c(0, 0)), if (t) "std" else "norm")
  fit <- ugarchfit(spec, y, solver = "hybrid", solver.control = list(tol = 1e-12))
  cat(name, sprintf("%s=%.5f", names(coef(fit)), coef(fit)), sprintf("loglik=%.5f", likelihood(fit)), sprintf("sigma12=%.5f", sigma(ugarchforecast(fit, n.ahead = 12))[12]), "\n")
}
show("arch", d$calm, "sGARCH", c(2, 0))
show("garch", d$calm, "sGARCH", c(1, 1))
show("garch.t", d$returns, "sGARCH", c(1, 1), TRUE)
show("gjr", d$returns, "gjrGARCH", c(1, 1))
show("egarch", d$returns, "eGARCH", c(1, 1))
show("egarch.t", d$returns, "eGARCH", c(1, 1), TRUE)
