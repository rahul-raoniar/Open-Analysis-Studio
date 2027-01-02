# Compares the app's interrupted time series with nlme and sandwich, on car drivers killed or seriously injured in Great Britain,
# before and after seat belts became compulsory on 31 January 1983 (Seatbelts, which comes with R). Run it from this folder:
#   Rscript --vanilla packages_interrupted.R <path to oas-study>
suppressWarnings(suppressPackageStartupMessages({ library(nlme); library(sandwich) }))
study <- commandArgs(TRUE)[1]
failures <- 0
check <- function(name, a, b, tolerance = 1e-5) {
  worst <- if (length(a) == length(b)) max(abs(a - b) / pmax(abs(b), 1e-3)) else Inf
  if (!(worst <= tolerance)) failures <<- failures + 1
  cat(sprintf("  %s %-46s %.1e\n", if (worst <= tolerance) "ok  " else "FAIL", name, worst))
}
d <- data.frame(month = seq(as.Date("1969-01-01"), by = "month", length.out = 192), drivers = as.numeric(Seatbelts[, "drivers"]), petrol = 100 * as.numeric(Seatbelts[, "PetrolPrice"]))
file <- tempfile(fileext = ".csv"); write.csv(d, file, row.names = FALSE)
run <- function(errors, season) {
  a <- read.csv(text = system2(study, shQuote(c("interrupt", file, "drivers", "month", "1983-02", errors, season, "petrol")), stdout = TRUE), header = FALSE, col.names = c("name", "value", "se"))
  a[!grepl("^(effect|share|arma) ", a$name), ]
}
d$t <- 1:192; d$law <- as.numeric(d$t >= 170); d$since <- pmax(0, d$t - 170); d$place <- factor((d$t - 1) %% 12)
f <- drivers ~ t + law + since + place + petrol
m <- lm(f, d); a <- run("independent", 12)
check("independent errors: coefficients, lm", a$value, unname(coef(m))); check("independent errors: standard errors, lm", a$se, unname(sqrt(diag(vcov(m)))))
a <- run("neweyWest", 12); v <- NeweyWest(m, lag = floor(4 * 1.92^(2 / 9)), prewhite = FALSE, adjust = TRUE)
check("Newey-West: standard errors, sandwich", a$se, unname(sqrt(diag(v))))
g <- gls(f, d, correlation = corAR1(form = ~ t), method = "REML", control = glsControl(tolerance = 1e-12, msTol = 1e-12, msMaxIter = 500))
a <- run("related", 12)
check("related errors: coefficients, nlme", a$value, unname(coef(g)), 1e-4); check("related errors: standard errors, nlme", a$se, unname(sqrt(diag(vcov(g)))), 1e-4)
cat(failures, "failed\n")
quit(status = failures > 0)
