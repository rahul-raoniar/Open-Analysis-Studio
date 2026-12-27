# Reference results from R for the time series tests, with all rows and with the first 40 months. Prints key,value pairs.
# Where R, urca or lmtest has the test, its own function is used. The others follow their published formulas.
# Usage: Rscript validate_series.R <data folder>
suppressPackageStartupMessages({ library(urca); library(lmtest) })
whole <- read.csv(file.path(commandArgs(TRUE)[1], "series.csv")); whole <- whole[order(whole$month), ]
# MacKinnon (1994), table 3, with the coefficients of 2010: -Inf to middle, and middle to the end.
P <- list(level1 = list(-1.61, c(2.1659, 1.4412, .038269), c(1.7339, .93202, -.12745, -.010368), 2.74, -18.83), trend1 = list(-2.89, c(3.2512, 1.6047, .049588), c(2.5261, .61654, -.37956, -.060285), .7, -16.18),
          level2 = list(-2.62, c(2.92, 1.5012, .039796), c(2.1945, .64695, -.29198, -.042377), .92, -18.86), trend2 = list(-3.19, c(3.6646, 1.5419, .036448), c(2.85, .5272, -.36622, -.051695), .63, -21.15))
unit <- function(t, trend, k) { a <- P[[paste0(if (trend) "trend" else "level", k)]]; if (t > a[[4]]) return(1); if (t < a[[5]]) return(0)
  b <- if (t <= a[[1]]) a[[2]] else a[[3]]; pnorm(sum(b * t^(seq_along(b) - 1))) }
# P(D < d) and P(D > d) of the Durbin-Watson statistic (Rice 1980): the moment generating function along a path through its lowest point.
dw <- function(d, n) { w <- 2 - 2 * cos(pi * 1:(n - 1) / n) - d
  above <- function(w) { h <- function(c) -sum(log(1 - 2 * w * c)) / 2 - log(c); c <- optimize(h, c(0, 0.5 / max(w)), tol = 1e-12)$minimum
    f <- function(y) sapply(y, function(y) { s <- complex(real = c, imaginary = y); Re(exp(-sum(log(1 - 2 * w * s)) / 2 - log(s) - h(c))) }); u <- c
    exp(h(c)) / pi * sum(mapply(function(a, b) integrate(f, a * u, b * u, rel.tol = 1e-11, abs.tol = 1e-13 * u, subdivisions = 2000)$value, c(0, .3, 1, 3, 30, 1e3, 1e5), c(.3, 1, 3, 30, 1e3, 1e5, 1e7))) }
  if (sum(w) > 0) { p <- above(-w); c(p, 1 - p) } else { p <- above(w); c(1 - p, p) } }
short <- function(n) trunc(4 * (n / 100)^0.25)
# The Dickey-Fuller regression over the changes from `from` on.
adf <- function(x, lags, type, from = lags + 1) { d <- diff(x); i <- from:length(d); Z <- cbind(x[i]); for (k in seq_len(lags)) Z <- cbind(Z, d[i - k]); t <- seq_along(i)
  if (type == "none") lm(d[i] ~ Z - 1) else if (type == "level") lm(d[i] ~ Z) else lm(d[i] ~ Z + t) }
best <- function(x, type) { n <- length(x); most <- min(n %/% 2 - c(none = 0, level = 1, trend = 2)[[type]] - 1, ceiling(12 * (n / 100)^0.25))
  which.min(sapply(0:most, function(k) AIC(adf(x, k, type, most + 1)))) - 1 }
tau <- function(x, lags, type) summary(adf(x, lags, type))$coefficients[if (type == "none") 1 else 2, 3]
for (size in c("all", "small")) {
  d <- if (size == "all") whole else whole[whole$month <= 40, ]; n <- nrow(d)
  put <- function(key, value) cat(sprintf("series.%s.%s,%.17g\n", size, key, as.numeric(value)), sep = "")
  stat <- function(test, i, value, df = NULL, p = NULL, side = "two.sided") { k <- paste0(test, "[", side, "]"); put(paste0(k, ".stat", i), value)
    for (j in seq_along(df)) put(paste0(k, ".df", i, ".", j), df[j]); if (!is.null(p)) put(paste0(k, ".p", i), p) }
  est <- function(test, ...) { v <- c(...); for (i in seq_along(v)) put(paste0(test, ".est", i - 1), v[i]) }
  for (v in c("walk", "stable", "rising", "bursts", "count")) {
    x <- as.numeric(d[[v]])
    if (v != "count") {
      for (trend in c(FALSE, TRUE)) for (lags in c("auto", "0", "3")) {
        name <- paste0(v, ".", lags, if (trend) ".trend"); type <- if (trend) "trend" else "level"; k <- if (lags == "auto") best(x, type) else as.numeric(lags)
        t <- if (k > 0) ur.df(x, if (trend) "trend" else "drift", k)@teststat[1] else tau(x, 0, type)
        stat(paste0("dickeyFuller.", name), 0, t, p = unit(t, trend, 1)); est(paste0("dickeyFuller.", name), k)
        k <- if (lags == "auto") short(n - 1) else as.numeric(lags); y <- x[-1]; z <- x[-n]; u <- seq_along(y); f <- if (trend) lm(y ~ z + u) else lm(y ~ z); e <- residuals(f); m <- n - 1
        g <- sapply(0:k, function(j) sum(e[(j + 1):m] * e[1:(m - j)]) / m); L <- g[1] + 2 * sum((1 - seq_len(k) / (k + 1)) * g[-1]); b <- summary(f)$coefficients[2, ]
        t <- sqrt(g[1] / L) * (b[1] - 1) / b[2] - (L - g[1]) / (2 * sqrt(L)) * m * b[2] / summary(f)$sigma
        stat(paste0("phillipsPerron.", name), 0, t, p = unit(t, trend, 1)); est(paste0("phillipsPerron.", name), k)
        k <- if (lags == "auto") short(n) else as.numeric(lags); h <- ur.kpss(x, if (trend) "tau" else "mu", use.lag = k)@teststat
        stat(paste0("kpss.", name), 0, h, p = approx(if (trend) c(.119, .146, .176, .216) else c(.347, .463, .574, .739), c(.1, .05, .025, .01), h, rule = 2)$y); est(paste0("kpss.", name), k) }
      name <- paste0("durbinWatson.", v, ".auto")
      q <- dwtest(x ~ 1, exact = TRUE); p <- dw(q$statistic, n); stopifnot(abs(p[1] - q$p.value) < 1e-6)
      stat(name, 0, q$statistic, p = 2 * min(p)); stat(name, 0, q$statistic, p = p[2], side = "less"); stat(name, 0, q$statistic, p = p[1], side = "greater")
      est(name, acf(x, 1, plot = FALSE)$acf[2])
      u <- x > median(x); a <- sum(u); b <- sum(!u); r <- length(rle(u)$lengths); z <- (r - 1 - 2 * a * b / n) / sqrt(2 * a * b * (2 * a * b - n) / (n^2 * (n - 1)))
      stat(paste0("runs.", v, ".auto"), 0, z, p = 2 * pnorm(-abs(z))); stat(paste0("runs.", v, ".auto"), 1, r)
      for (k in c(1, 5)) { t <- Box.test(x, k, "Ljung-Box"); stat(paste0("ljungBox.", v, ".", k), 0, t$statistic, k, pchisq(t$statistic, k, lower.tail = FALSE))
        E <- embed((x - mean(x))^2, k + 1); q <- nrow(E) * summary(lm(E[, 1] ~ E[, -1]))$r.squared; stat(paste0("archEffect.", v, ".", k), 0, q, k, pchisq(q, k, lower.tail = FALSE)) } }
    name <- paste0("mannKendall.", v, ".auto"); D <- outer(x, x, "-"); low <- lower.tri(D); S <- sum(sign(D[low])); q <- table(x); z <- (S - sign(S)) / sqrt((n * (n - 1) * (2 * n + 5) - sum(q * (q - 1) * (2 * q + 5))) / 18)
    for (side in c("two.sided", "less", "greater")) { stat(name, 0, z, p = switch(side, two.sided = 2 * pnorm(-abs(z)), less = pnorm(z), greater = pnorm(-z)), side = side); stat(name, 1, S, side = side) }
    est(name, median(D[low] / outer(1:n, 1:n, "-")[low]), cor(x, 1:n, method = "kendall"))
    U <- sapply(1:(n - 1), function(k) sum(sign(D[(k + 1):n, 1:k]))); K <- max(abs(U)); stat(paste0("pettitt.", v, ".auto"), 0, K, p = min(1, 2 * exp(-6 * K^2 / (n^3 + n^2)))); est(paste0("pettitt.", v, ".auto"), which.max(abs(U)))
  }
  for (pair in list(c("walk", "follower"), c("stable", "effect"), c("rising", "walk"))) { a <- d[[pair[1]]]; b <- d[[pair[2]]]
    for (k in c(1, 3)) { name <- paste("granger", pair[1], pair[2], k, sep = "."); for (i in 0:1) { t <- if (i == 0) grangertest(a, b, k) else grangertest(b, a, k); stat(name, i, t$F[2], c(k, t$Res.Df[1]), t$`Pr(>F)`[2]) } }
    for (trend in c(FALSE, TRUE)) for (lags in c("auto", "1")) { u <- 1:n; f <- if (trend) lm(b ~ a + u) else lm(b ~ a); e <- unname(residuals(f)); k <- if (lags == "auto") best(e, "none") else 1; t <- tau(e, k, "none")
      name <- paste0("cointegration.", pair[2], ".", pair[1], ".", lags, if (trend) ".trend"); stat(name, 0, t, p = unit(t, trend, 2)); est(name, coef(f)[2], k) } }
}
