# Reference results from R for regressions of time series. Prints key,value pairs.
# Least squares is that of lm(); Newey-West errors come from sandwich and the Breusch-Godfrey test from lmtest. The likelihood with related errors uses the
# whole covariance matrix. Usage: Rscript validate_dynamic_models.R <data folder>
suppressPackageStartupMessages({ library(sandwich); library(lmtest) })
source("helpers.R")
folder <- commandArgs(trailingOnly = TRUE)[1]
get <- function(f) { d <- read.csv(file.path(folder, f)); d[order(d$month), ] }
whole <- get("demand.csv"); series <- get("series.csv")
say <- function(key, value) cat(paste0(name, ".", key, ",", sprintf("%.15g", as.numeric(value)), "\n"), sep = "")
lagname <- function(x, k) if (k == 0) x else paste0(x, " lag ", k)
back <- function(v, k, rows) v[rows - k]
aicc <- function(l, k, n) -2 * l + 2 * k + 2 * k * (k + 1) / (n - k - 1)

row <- function(part, what, b, se, df = Inf) {
  p <- 2 * pt(-abs(b / se), df)
  say(paste0(part, "[", what, "]"), b); say(paste0(part, ".se[", what, "]"), se)
  if (p > 1e-30) say(paste0(part, ".p[", what, "]"), p)
  say(paste0(part, ".upper[", what, "]"), b + qt(.975, df) * se)
}
quality <- function(l, k, n, v) { say("loglik", l); say("aicc", aicc(l, k, n)); say("bic", -2 * l + log(n) * k); say("variance", v) }
regression <- function(y, X, isMonthly) {
  fit <- lm.fit(X, y); n <- length(y); k <- ncol(X); rss <- sum(fit$residuals^2)
  quality(-n / 2 * (log(2 * pi * rss / n) + 1), k + 1, n, rss / (n - k))
  lags <- max(1, if (isMonthly) min(24, n %/% 5) else min(10, n %/% 5))
  test <- bgtest(y ~ X - 1, order = lags)
  say("bg.lags", lags); say("bg", test$statistic); say("bg.p", test$p.value)
  list(b = fit$coefficients, V = solve(crossprod(X)) * rss / (n - k), rss = rss, df = n - k, fitted = fit$fitted.values, e = fit$residuals)
}
split <- function(table, value, predictors, kept) {
  d <- table[!is.na(table[[value]]), ]; n <- nrow(d) - kept; X <- as.matrix(table[predictors])
  rows <- pmin(n + 1:12, nrow(X))
  list(y = d[[value]][1:n], X = X[1:n, , drop = FALSE], future = X[rows, , drop = FALSE], actual = if (kept > 0) d[[value]][n + 1:kept], n = n)
}
ahead <- function(mean, variance, actual = NULL) {
  for (h in c(1, 2, 6, 12)) { say(paste0("ahead[", h, "].mean"), mean[h]); say(paste0("ahead[", h, "].upper95"), mean[h] + qnorm(.975) * sqrt(variance[h])) }
  if (!is.null(actual)) say("kept.rmse", sqrt(mean((actual - mean)^2)))
}
# Forecast variances: the weights of the errors are those of an endless moving average.
spread <- function(phi, v) v * cumsum(c(1, ARMAtoMA(phi, 0, 11))^2)

neweywest <- function(table, value, predictors, lags) {
  s <- split(table, value, predictors, 0); X <- cbind(1, s$X)
  if (is.null(lags)) lags <- floor(4 * (s$n / 100)^(2 / 9))
  fit <- lm(s$y ~ s$X); V <- NeweyWest(fit, lag = lags, prewhite = FALSE, adjust = TRUE)
  for (i in seq_along(coef(fit))) row("coef", c("Constant", predictors)[i], coef(fit)[i], sqrt(V[i, i]), s$n - ncol(X))
  r <- regression(s$y, X, identical(table, whole))
  say("r2", summary(fit)$r.squared); say("lags", lags); say("fitted[40]", r$fitted[40])
}

related <- function(table, value, predictors, p, q) {
  s <- split(table, value, predictors, 0); X <- cbind(1, s$X); n <- s$n; k <- ncol(X)
  # Covariances of the errors from a long moving average.
  gamma <- function(a, N) { w <- c(1, ARMAtoMA(if (p > 0) a[1:p] else numeric(0), if (q > 0) a[p + 1:q] else numeric(0), 1200)); sapply(0:(N - 1), function(j) sum(w[1:(1201 - j)] * w[(1 + j):1201])) }
  parts <- function(t) { U <- chol(toeplitz(gamma(t[-(1:k)], n))); e <- backsolve(U, s$y - X %*% t[1:k], transpose = TRUE); list(s2 = sum(e^2) / n, logs = 2 * sum(log(diag(U)))) }
  f <- function(t) { if (any(abs(t[-(1:k)]) > .97)) return(-1e10); a <- parts(t); -n / 2 * (log(2 * pi * a$s2) + 1) - a$logs / 2 }
  start <- c(lm.fit(X, s$y)$coefficients, rep(.4, p), rep(.1, q))
  for (i in 1:3) start <- optim(start, f, method = "BFGS", control = list(fnscale = -1, maxit = 500, reltol = 1e-14, parscale = pmax(abs(start), .05)))$par
  a <- polish(f, start); t <- a$par; se <- sqrt(diag(a$V))
  what <- c("Mean", predictors, if (p > 0) paste("AR", 1:p), if (q > 0) paste("MA", 1:q))
  for (i in seq_along(t)) row("coef", what[i], t[i], se[i])
  s2 <- parts(t)$s2; quality(f(t), length(t) + 1, n, s2)
  V <- toeplitz(gamma(t[-(1:k)], n + 12)); u <- s$y - X %*% t[1:k]; A <- V[n + 1:12, 1:n] %*% solve(V[1:n, 1:n])
  ahead(as.vector(cbind(1, s$future) %*% t[1:k] + A %*% u), s2 * diag(V[n + 1:12, n + 1:12] - A %*% V[1:n, n + 1:12]))
  B <- V[40, 1:39] %*% solve(V[1:39, 1:39]); say("fitted[40]", X[40, ] %*% t[1:k] + B %*% u[1:39])
}

design <- function(s, p, q, first) {
  rows <- first:s$n
  cbind(1, sapply(1:p, function(i) back(s$y, i, rows)), do.call(cbind, lapply(seq_along(q), function(j) sapply(0:q[j], function(i) back(s$X[, j], i, rows)))))
}
ardl <- function(table, value, predictors, p = NULL, q = NULL, kept = 0, search = NULL) {
  s <- split(table, value, predictors, kept); m <- length(predictors)
  if (!is.null(search)) {
    forms <- as.matrix(expand.grid(c(list(1:search), rep(list(0:search), m)))); y <- s$y[(search + 1):s$n]
    score <- apply(forms, 1, function(g) { X <- design(s, g[1], g[-1], search + 1); N <- length(y); aicc(-N / 2 * (log(2 * pi * sum(lm.fit(X, y)$residuals^2) / N) + 1), ncol(X) + 1, N) })
    say("tried", nrow(forms)); best <- order(score); for (i in 1:3) say(paste0("rank[", i, "]"), score[best[i]])
    p <- forms[best[1], 1]; q <- forms[best[1], -1]
  }
  for (i in seq_along(c(p, q))) say(paste0("lags[", i - 1, "]"), c(p, q)[i])
  first <- max(p, q) + 1; X <- design(s, p, q, first); y <- s$y[first:s$n]
  r <- regression(y, X, identical(table, whole)); b <- r$b; V <- r$V
  what <- c("Constant", sapply(1:p, function(i) lagname(value, i)), unlist(lapply(1:m, function(j) sapply(0:q[j], function(i) lagname(predictors[j], i)))))
  for (i in seq_along(b)) row("coef", what[i], b[i], sqrt(V[i, i]), r$df)
  say("r2", 1 - r$rss / sum((y - mean(y))^2))
  ends <- p + 1 + cumsum(q + 1); G <- rbind(as.numeric(seq_along(b) %in% (1 + 1:p)), t(sapply(1:m, function(j) as.numeric(seq_along(b) %in% ((ends[j] - q[j]):ends[j])))))
  pull <- sum(G[1, ] * b) - 1; row("pull", "Speed of adjustment", pull, sqrt(G[1, ] %*% V %*% G[1, ]), r$df)
  # The long-run effects again by instrumental variables (Bewley 1979), which gives the same estimates and standard errors as the delta method.
  rows <- first:s$n; now <- s$y[rows]; changes <- sapply(1:p, function(i) s$y[rows - i + 1] - s$y[rows - i])
  W <- cbind(1, s$X[rows, , drop = FALSE], changes, do.call(cbind, lapply(1:m, function(j) if (q[j] > 0) sapply(1:q[j], function(i) s$X[rows - i + 1, j] - s$X[rows - i, j]))))
  H <- X %*% solve(crossprod(X), crossprod(X, W)); g <- solve(crossprod(H, W), crossprod(H, now)); u <- now - W %*% g
  VB <- solve(crossprod(H)) * sum(u^2) / r$df
  for (i in 1:(m + 1)) row("long", c("Constant", predictors)[i], g[i], sqrt(VB[i, i]), r$df)
  # The bounds test by leaving the levels out of the model in changes.
  D <- cbind(1, if (p > 1) changes[, -1, drop = FALSE], do.call(cbind, lapply(1:m, function(j) if (q[j] > 0) sapply(0:(q[j] - 1), function(i) s$X[rows - i, j] - s$X[rows - i - 1, j]))))
  say("bounds", ((sum(lm.fit(D, changes[, 1])$residuals^2) - r$rss) / (m + 1)) / (r$rss / r$df))
  Y <- s$y; Z <- rbind(s$X, s$future)
  for (t in s$n + 1:12) Y[t] <- sum(b * c(1, Y[t - 1:p], unlist(lapply(1:m, function(j) Z[t - 0:q[j], j]))))
  ahead(Y[s$n + 1:12], spread(b[1 + 1:p], r$rss / r$df), s$actual); say("fitted[40]", r$fitted[40 - first + 1])
}

# MacKinnon's approximate p-values for the errors of a regression with a constant on one or two others.
chance <- function(t, series) {
  a <- list(list(-2.62, c(2.92, 1.5012, .039796), c(2.1945, .64695, -.29198, -.042377)), list(-3.13, c(3.4699, 1.4856, .03164), c(2.5893, .45168, -.36529, -.050074)))[[series - 1]]
  z <- if (t <= a[[1]]) a[[2]] else a[[3]]; pnorm(sum(z * t^(seq_along(z) - 1)))
}
correction <- function(table, value, predictors, lags, kept = 0) {
  s <- split(table, value, predictors, kept); n <- s$n; m <- length(predictors); long <- lm.fit(cbind(1, s$X), s$y); e <- long$residuals
  steps <- function(v, k, rows) v[rows - k] - v[rows - k - 1]
  make <- function(p, rows) cbind(1, e[rows - 1], if (p > 0) sapply(1:p, function(i) steps(s$y, i, rows)), do.call(cbind, lapply(1:m, function(j) sapply(0:p, function(i) steps(s$X[, j], i, rows)))))
  if (is.null(lags)) {
    most <- min(4, (n - 8) %/% (2 * m + 3)); rows <- (most + 2):n; N <- length(rows)
    lags <- which.min(sapply(0:most, function(p) { X <- make(p, rows); aicc(-N / 2 * (log(2 * pi * sum(lm.fit(X, steps(s$y, 0, rows))$residuals^2) / N) + 1), ncol(X) + 1, N) })) - 1
  }
  say("lags", lags); rows <- (lags + 2):n; X <- make(lags, rows); r <- regression(steps(s$y, 0, rows), X, identical(table, whole)); b <- r$b
  what <- c("Constant", "Speed of adjustment", if (lags > 0) sapply(1:lags, function(i) lagname(paste("Change of", value), i)), unlist(lapply(predictors, function(x) sapply(0:lags, function(i) lagname(paste("Change of", x), i)))))
  for (i in seq_along(b)) row(if (i == 2) "pull" else "short", what[i], b[i], sqrt(r$V[i, i]), r$df)
  for (i in 1:(m + 1)) say(paste0("long[", c("Constant", predictors)[i], "]"), long$coefficients[i])
  y <- s$y[rows]; say("r2", 1 - r$rss / sum((y - mean(y))^2))
  adf <- function(l, first) { rows <- first:n; f <- summary(lm(steps(e, 0, rows) ~ cbind(e[rows - 1], if (l > 0) sapply(1:l, function(i) steps(e, i, rows))) - 1)); N <- length(rows); c(f$coefficients[1, 3], N * log(sum(f$residuals^2) / N) + 2 * (l + 1)) }
  most <- min(n %/% 2 - 1, ceiling(12 * (n / 100)^.25)); l <- which.min(sapply(0:most, function(l) adf(l, most + 2)[2])) - 1; tau <- adf(l, l + 2)[1]
  say("adf", tau); say("adf.lags", l); say("adf.p", chance(tau, m + 1))
  # The model in levels, as a vector of earlier values and errors.
  A <- long$coefficients; Y <- s$y; Z <- rbind(s$X, s$future); g <- if (lags > 0) b[2 + 1:lags] else numeric(0); d <- matrix(b[-(1:(2 + lags))], lags + 1)
  for (t in n + 1:12) Y[t] <- Y[t - 1] + b[1] + b[2] * (Y[t - 1] - sum(A * c(1, Z[t - 1, ]))) + sum(g * (Y[t - seq_along(g)] - Y[t - seq_along(g) - 1])) + sum(d * (Z[t - 0:lags, , drop = FALSE] - Z[t - 0:lags - 1, , drop = FALSE]))
  phi <- c(1 + b[2], rep(0, lags)) + c(g, 0) - c(0, g)
  ahead(Y[n + 1:12], spread(phi, r$rss / r$df), s$actual); say("fitted[40]", s$y[39] + r$fitted[40 - lags - 1])
}

name <- "neweywest"; neweywest(whole, "trips", c("price", "warmth"), NULL)
name <- "neweywest.9"; neweywest(whole, "trips", c("price", "warmth"), 9)
name <- "neweywest.0"; neweywest(series, "effect", "stable", 0)
name <- "related.ar"; related(whole, "trips", c("price", "warmth"), 1, 0)
name <- "related.arma"; related(series, "effect", "stable", 1, 1)
name <- "ardl"; ardl(series, "effect", "stable", 1, 2)
name <- "ardl.two"; ardl(whole, "trips", c("price", "warmth"), 2, c(1, 0))
name <- "ardl.kept"; ardl(series, "follower", "walk", 2, 2, kept = 12)
name <- "ardl.automatic"; ardl(whole, "trips", c("price", "warmth"), search = 3)
name <- "correction"; correction(series, "follower", "walk", NULL)
name <- "correction.0"; correction(series, "follower", "walk", 0)
name <- "correction.two"; correction(whole, "trips", c("price", "warmth"), 2, kept = 12)
