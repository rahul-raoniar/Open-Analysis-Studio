# The penalized fit of cox_frailty.py at a fixed frailty variance, against coxph of the survival package.
#   python3 -B cox_frailty.py write DIR; Rscript --vanilla cox_frailty.R DIR
library(survival); dir <- commandArgs(TRUE)[1]
for (name in c("plain", "tied")) {
  d <- read.csv(file.path(dir, paste0("cox_", name, ".csv"))); r <- scan(file.path(dir, paste0("cox_", name, "_result.csv")), quiet = TRUE)
  f <- coxph(Surv(time, event) ~ x1 + x2 + frailty.gaussian(g, theta = r[1]^2, sparse = FALSE), d, ties = "efron",
             control = coxph.control(eps = 1e-14, iter.max = 200, toler.chol = 1e-16))
  b <- unname(coef(f)); v <- b[-(1:2)]
  # coxph gives the partial log-likelihood without the penalty.
  penalized <- f$loglik[2]; cat(name, ": sigma", r[1], " coefficients", max(abs(b[1:2] - r[2:3])), " standard errors", max(abs(sqrt(diag(vcov(f)))[1:2] - r[4:5])),
    " group effects", max(abs(v - r[-(1:7)])), " log-likelihood, with and without the penalty", abs(penalized - r[6]), abs(penalized - r[6] - sum(v^2) / 2 / r[1]^2), "\n")
}
