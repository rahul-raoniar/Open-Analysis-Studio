# Compares the automatic choices and some fits with the package forecast. Usage: Rscript packages_series.R
suppressPackageStartupMessages(library(forecast))
get <- function(f) { d <- read.csv(file.path("data", f)); d[order(d$month), ] }
d <- get("demand.csv"); s <- get("series.csv"); d <- d[!is.na(d$sales), ]; y <- ts(d$sales, frequency = 12)
show <- function(name, f) cat(sprintf("%-10s %-32s logLik %.6f  AICc %.6f\n", name, if (!is.null(f$method)) f$method else paste0("ARIMA(", paste(arimaorder(f), collapse = ","), ")"), as.numeric(logLik(f)), f$aicc))
pick <- function(name, x, m, ...) show(name, auto.arima(x, max.p = 3, max.q = 3, max.P = 1, max.Q = 1, max.order = 5, stepwise = FALSE, approximation = FALSE, ...))
pick("sales", y, 12); pick("walk", ts(s$walk), 1); pick("stable", ts(s$stable), 1); pick("effect", ts(s$effect), 1)
# ets() leaves out the constants of the normal likelihood, so they are added here.
for (n in c("sales", "walk")) { x <- if (n == "sales") y else ts(s$walk); f <- ets(x, ic = "aicc"); N <- length(x); show(n, f); cat("           with constants:", f$loglik - N / 2 * (log(2 * pi / N) + 1), "\n") }
