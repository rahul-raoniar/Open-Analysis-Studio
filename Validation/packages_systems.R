# The models of several series from the packages vars and urca, to set beside the results of the app. Usage: Rscript packages_systems.R <data folder>
suppressPackageStartupMessages({ library(vars); library(urca) })
d <- read.csv(file.path(commandArgs(trailingOnly = TRUE)[1], "system.csv")); d <- d[order(d$month), ]
f <- VAR(d[c("output", "prices", "interest")], p = 2, type = "const")
cat("var loglik", logLik(f), " largest root", max(roots(f)), " output on prices lag 1", coef(f)$output["prices.l1", 1:2], "\n")
cat("var response prices to output at 4", irf(f, impulse = "prices", response = "output", n.ahead = 12, boot = FALSE, ortho = TRUE)$irf$prices[5], " share", fevd(f, 12)$output[12, ], "\n")
cat("var portmanteau", serial.test(f, lags.pt = 10, type = "PT.adjusted")$serial$statistic, " forecast at 12", predict(f, n.ahead = 12)$fcst$output[12, c(1, 3)], "\n")
for (x in list(list("vecm", c("wages", "rents", "fares"), 2), list("vecm.one", c("fares", "wages", "rents"), 3))) {
  # urca takes the number of lags in levels, and lists the tests from the last rank to the first.
  j <- ca.jo(d[x[[2]]], type = "trace", ecdet = "none", K = x[[3]], spec = "transitory"); e <- ca.jo(d[x[[2]]], type = "eigen", ecdet = "none", K = x[[3]], spec = "transitory")
  cat(x[[1]], "trace", rev(j@teststat), " largest", rev(e@teststat), "\n"); print(cajorls(j, r = if (x[[1]] == "vecm") 2 else 1)$beta)
}
