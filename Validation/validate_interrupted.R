# Reference results from R for interrupted time series. Prints key,value pairs.
#   Rscript --vanilla validate_interrupted.R <folder with programme.csv>
#
# The coefficients and errors come from nlme::gls with restricted maximum likelihood, and from lm with sandwich::NeweyWest. Effects are
# combinations of the coefficients. Satterthwaite's degrees of freedom use numerical derivatives of the likelihood (272) and of the variance of each
# effect, where the app uses the formulas of Docs/Maths.md, section 33.
suppressWarnings(suppressPackageStartupMessages({ library(nlme); library(numDeriv); library(sandwich) }))
d <- read.csv(file.path(commandArgs(TRUE)[1], "programme.csv")); n <- nrow(d); t <- 1:n; month <- substr(d$month, 1, 7)
report <- function(name, change, errors, lags = NULL, transition = 0, season = NULL, predictors = NULL, comparison = FALSE, log = FALSE) {
  put <- function(key, v) cat(sprintf("%s.%s,%.17g\n", name, gsub(", ", " ", key), v))
  turn <- if (log) base::log else identity; back <- if (log) exp else identity
  other <- if (comparison) turn(d$elsewhere) else 0; y <- turn(d$admissions) - other
  first <- which(month == "2020-07"); s <- first + transition; D <- as.numeric(t >= s)
  X <- cbind("Constant" = 1, "Trend before" = t)
  if (change != "slope") X <- cbind(X, "Change in level" = D)
  if (change != "level") X <- cbind(X, "Change in slope" = pmax(0, t - s))
  own <- 3:ncol(X)
  if (!is.null(season)) for (j in 1:(season - 1)) { X <- cbind(X, (t - 1) %% season == j); colnames(X)[ncol(X)] <- paste("Season", j + 1) }
  for (v in predictors) { X <- cbind(X, d[[v]]); colnames(X)[ncol(X)] <- v }
  if (transition) for (j in first:(s - 1)) { X <- cbind(X, t == j); colnames(X)[ncol(X)] <- paste("Introduction", month[j]) }
  k <- ncol(X); rho <- 0
  # The columns on one scale, so that the optimizer and the derivatives are exact.
  R <- qr.R(qr(X)); Q <- X %*% solve(R)
  if (errors == "related") {
    g <- gls(y ~ Q - 1, correlation = corAR1(form = ~ t), method = "REML", control = glsControl(tolerance = 1e-13, msTol = 1e-14, msMaxIter = 500))
    rho <- coef(g$modelStruct$corStruct, unconstrained = FALSE)
    P <- function(r) { m <- diag(c(1, rep(1 + r^2, n - 2), 1)); m[abs(row(m) - col(m)) == 1] <- -r; m }
    likelihood <- function(p) {
      I <- crossprod(Q, P(p[1]) %*% Q); u <- y - Q %*% solve(I, crossprod(Q, P(p[1]) %*% y))
      -((n - k) * (base::log(2 * pi) + p[2]) + sum(u * (P(p[1]) %*% u)) / exp(p[2]) - base::log(1 - p[1]^2) + as.numeric(determinant(I)$modulus)) / 2
    }
    p <- c(rho, base::log(sigma(g)^2 * (1 - rho^2)))
    for (i in 1:3) p <- p - solve(hessian(likelihood, p), grad(likelihood, p))
    rho <- p[1]; variance <- exp(p[2]); I <- crossprod(Q, P(rho) %*% Q); b <- drop(solve(I, crossprod(Q, P(rho) %*% y))); V <- variance * solve(I)
    stopifnot(max(abs(b - coef(g))) < 1e-5 * max(abs(b)), max(abs(V - vcov(g))) < 1e-4 * max(abs(V)))
    A <- solve(-hessian(likelihood, p)); put("loglik", likelihood(p)); put("rho[Autocorrelation ρ]", rho); put("rho.se[Autocorrelation ρ]", sqrt(A[1, 1]))
    degrees <- function(w) { f <- function(p) exp(p[2]) * drop(w %*% solve(crossprod(Q, P(p[1]) %*% Q), w)); v <- grad(f, p); min(n - k, max(2, 2 * f(p)^2 / drop(v %*% A %*% v))) }
  } else {
    m <- lm(y ~ Q - 1); b <- coef(m); variance <- sum(resid(m)^2) / (n - k); V <- vcov(m); degrees <- function(w) n - k
    if (errors == "newey") { if (is.null(lags)) lags <- floor(4 * (n / 100)^(2 / 9)); V <- NeweyWest(m, lag = lags, prewhite = FALSE, adjust = TRUE); put("lags", lags) }
    put("loglik", as.numeric(logLik(m))); put("r2", 1 - sum(resid(m)^2) / sum((y - mean(y))^2))
  }
  put("variance", variance)
  one <- function(w) { w <- drop(solve(base::t(R), w)); v <- sum(w * b); s <- sqrt(drop(w %*% V %*% w)); f <- degrees(w); c(v, s, 2 * pt(-abs(v / s), f), v - qt(0.975, f) * s, f, v + qt(0.975, f) * s) }

  show <- function(part, label, e) { l <- paste0("[", label, "]"); put(paste0(part, l), e[1]); put(paste0(part, ".se", l), e[2]); if (is.finite(e[3]) && e[3] > 1e-30) put(paste0(part, ".p", l), e[3]); put(paste0(part, ".lower", l), e[4]); put(paste0(part, ".df", l), e[5]) }
  for (j in 1:k) show("coef", colnames(X)[j], one(diag(k)[j, ]))
  if (change != "level") { w <- numeric(k); w[c(2, max(own))] <- 1; show("effect", "Trend after", one(w)) }
  without <- function(z) { z[own] <- 0; z }
  average <- colMeans(X[s:n, ]); rows <- list()
  if (change != "slope") rows[[if (change == "level") "Effect" else paste("Effect at", month[s])]] <- X[s, ]
  if (change != "level") { rows[[paste0("Average effect, ", month[s], " to ", month[n])]] <- average; rows[[paste("Effect at", month[n])]] <- X[n, ] }
  for (r in names(rows)) {
    z <- rows[[r]]; w <- z - without(z); e <- one(w); show("effect", r, e)
    if (log) show("share", r, c(100 * (exp(e[1]) - 1), 100 * exp(e[1]) * e[2], NA, 100 * (exp(e[4]) - 1), e[5]))
    else if (!comparison) {
      base <- without(if (change == "level") average else z); beta <- drop(solve(R, b)); share <- function(beta) 100 * sum(w * beta) / sum(base * beta)
      e <- one(grad(share, beta, method.args = list(r = 6))); v <- share(beta); show("share", r, c(v, e[2], NA, v - qt(0.975, e[5]) * e[2], e[5]))
    }
  }
  fit <- drop(Q %*% b); u <- y - fit; other <- rep(other, length.out = n)
  for (i in c(1, 60, 96)) { put(sprintf("fitted[%d]", i), back(fit[i] + other[i])); put(sprintf("residual[%d]", i), if (i == 1) u[1] * sqrt(1 - rho^2) else u[i] - rho * u[i - 1]) }
  for (i in c(60, 96)) {
    e <- one(without(X[i, ])); put(sprintf("expected[%d]", i), back(e[1] + other[i])); if (!comparison) put(sprintf("expected.lower[%d]", i), back(e[4]))
    e <- one(X[i, ] - without(X[i, ])); put(sprintf("path[%d]", i), e[1]); put(sprintf("path.upper[%d]", i), e[6])
  }
}
report("plain", "both", "related")
report("season", "both", "related", season = 12, predictors = "temperature")
report("transition", "level", "related", transition = 3, predictors = "temperature")
report("newey", "both", "newey", season = 12)
report("newey.7", "both", "newey", lags = 7, transition = 2)
report("independent", "slope", "none", season = 4)
report("log", "both", "related", season = 12, log = TRUE)
report("log.comparison", "both", "related", comparison = TRUE, log = TRUE)
report("comparison", "both", "newey", comparison = TRUE)
report("comparison.related", "slope", "related", comparison = TRUE)
