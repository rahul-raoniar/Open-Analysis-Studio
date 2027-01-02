# Numerical checks of the section on interrupted time series in Docs/Maths.md. Needs numDeriv, sandwich and nlme.
#
# Reproduces the single-group example printed in Linden (2015, pp. 489-490), then compares the formulas in the notes with the packages
# and with numerical derivatives. The script fails if they differ by more than the tolerance.
suppressWarnings({library(numDeriv); library(sandwich); library(nlme)})
set.seed(35)
failures <- 0
check <- function(name, a, b, tolerance = 1e-6) {
  worst <- max(abs(a - b) / pmax(1, abs(b)))
  if (!(worst <= tolerance)) failures <<- failures + 1
  cat(sprintf("%s %-78s largest difference %.1e\n", if (worst <= tolerance) "ok  " else "FAIL", name, worst))
}
columns <- function(n, start) { t <- 1:n; D <- as.numeric(t >= start); cbind(one = 1, t, D, since = (t - start) * D) }
newey <- function(X, u, L) {
  n <- nrow(X); s <- X * u; M <- crossprod(s)
  for (j in seq_len(L)) { C <- crossprod(s[(j + 1):n, ], s[1:(n - j), ]); M <- M + (1 - j / (L + 1)) * (C + t(C)) }
  B <- solve(crossprod(X)); n / (n - ncol(X)) * B %*% M %*% B
}

# Packs of cigarettes sold per head in California, 1970 to 2000 (Abadie, Diamond & Hainmueller, 2010). Proposition 99 took effect in 1989.
packs <- c(123, 121, 123.5, 124.4, 126.7, 127.1, 128, 126.4, 126.1, 121.9, 120.2, 118.6, 115.4, 110.8, 104.8, 102.8, 99.7, 97.5, 90.1,
           82.4, 77.8, 68.7, 67.5, 63.4, 58.6, 56.4, 54.5, 53.8, 52.3, 47.2, 41.6)
X <- columns(31, 20); m <- lm.fit(X, packs); b <- m$coefficients; V <- newey(X, m$residuals, 1)
check("Linden (2015): coefficients, all 7 printed digits", signif(b, 7), c(134.0053, -1.779474, -20.0581, -1.494652), 1e-7)
check("Linden (2015): Newey-West standard errors, all 7 printed digits", signif(sqrt(diag(V)), 7), c(4.600271, 0.3834188, 4.724395, 0.4368201), 5e-7)
after <- c(0, 1, 0, 1)
check("Linden (2015): slope after the start and its standard error, 4 decimals", round(c(sum(after * b), sqrt(after %*% V %*% after)), 4), c(-3.2741, 0.2688), 1e-9)
check("Linden (2015): F test of all three, 2 decimals", round(drop(b[-1] %*% solve(V[-1, -1]) %*% b[-1]) / 3, 2), 331.45, 1e-9)

n <- 60; X <- columns(n, 33); y <- drop(X %*% c(20, 0.1, -2, -0.15)) + as.numeric(arima.sim(list(ar = 0.5), n))
m <- lm(y ~ X - 1); b <- coef(m); V <- newey(X, resid(m), 3)
check("Newey-West covariance, sandwich", V, NeweyWest(m, lag = 3, prewhite = FALSE, adjust = TRUE), 1e-10)

# The effects and their errors.
z1 <- X[45, ]; z0 <- z1 * c(1, 1, 0, 0); share <- function(b) sum((z1 - z0) * b) / sum(z0 * b)
check("change in per cent: gradient in the notes", ((z1 - z0) - share(b) * z0) / sum(z0 * b), grad(share, b), 1e-8)
rows <- 33:n; Z1 <- colMeans(X[rows, ]); Z0 <- Z1 * c(1, 1, 0, 0); share <- function(b) sum((Z1 - Z0) * b) / sum(Z0 * b)
check("average change in per cent: gradient in the notes", ((Z1 - Z0) - share(b) * Z0) / sum(Z0 * b), grad(share, b), 1e-8)
check("average effect over the times after the start", sum((Z1 - Z0) * b), b[3] + b[4] * (length(rows) - 1) / 2, 1e-10)

# First-order autoregressive errors.
a <- arima(y, c(1, 0, 0), xreg = X, include.mean = FALSE, method = "ML", optim.control = list(reltol = 1e-15, maxit = 1000))
time <- 1:n; g <- gls(y ~ X - 1, correlation = corAR1(form = ~ time), method = "ML", control = glsControl(tolerance = 1e-12, msTol = 1e-12))
check("AR(1) errors: coefficients, arima and gls", coef(a)[-1], coef(g), 1e-4)
loglik <- function(p) { r <- tanh(p[5]); S <- exp(p[6]) * r^abs(outer(time, time, "-")) / (1 - r^2); u <- y - drop(X %*% p[1:4])
  -(n * log(2 * pi) + determinant(S)$modulus + sum(u * solve(S, u))) / 2 }
p <- c(coef(a)[-1], atanh(coef(a)[1]), log(a$sigma2)); for (i in 1:4) p <- p - solve(hessian(loglik, p), grad(loglik, p))
check("AR(1) errors: likelihood in the notes, arima", loglik(p), a$loglik, 1e-6)
curved <- sqrt(diag(solve(-hessian(loglik, p))))[1:4]
S <- tanh(p[5])^abs(outer(time, time, "-")) / (1 - tanh(p[5])^2); exact <- sqrt(diag(solve(crossprod(X, solve(S, X))) * exp(p[6])))
cat("     standard errors, curvature:                ", sprintf("%.5f", curved), "\n     standard errors, generalized least squares:", sprintf("%.5f", exact), "\n")

# The same by restricted maximum likelihood, with the determinant and the inverse of the correlations written out.
restricted <- function(r, all = FALSE) {
  P <- diag(c(1, rep(1 + r^2, n - 2), 1)); P[abs(row(P) - col(P)) == 1] <- -r
  I <- crossprod(X, P %*% X); h <- solve(I, crossprod(X, P %*% y)); u <- drop(y - X %*% h); s2 <- sum(u * (P %*% u)) / (n - 4)
  l <- -((n - 4) * (log(2 * pi * s2) + 1) - log(1 - r^2) + determinant(I)$modulus - determinant(crossprod(X))$modulus) / 2
  if (all) list(b = h, V = s2 * solve(I), l = l, s2 = s2) else as.numeric(l)
}
r <- optimize(restricted, c(-0.99, 0.99), maximum = TRUE, tol = 1e-12)$maximum
for (i in 1:3) r <- r - grad(restricted, r) / drop(hessian(restricted, r))
fit <- restricted(r, TRUE)
g <- gls(y ~ X - 1, correlation = corAR1(form = ~ time), method = "REML", control = glsControl(tolerance = 1e-13, msTol = 1e-14, msMaxIter = 500))
check("AR(1) by restricted likelihood: autocorrelation, gls", r, coef(g$modelStruct$corStruct, unconstrained = FALSE), 1e-6)
# The package leaves out the constant log|X'X| / 2.
check("AR(1) by restricted likelihood: value, gls", fit$l - determinant(crossprod(X))$modulus / 2, as.numeric(logLik(g)))
check("AR(1) by restricted likelihood: coefficients, gls", fit$b, coef(g))
check("AR(1) by restricted likelihood: standard errors, gls", sqrt(diag(fit$V)), sqrt(diag(vcov(g))))
# Satterthwaite's degrees of freedom, with the gradient of the variance written out in the notes and by numerical derivatives.
both <- function(p) { r <- p[1]; P <- diag(c(1, rep(1 + r^2, n - 2), 1)); P[abs(row(P) - col(P)) == 1] <- -r
  I <- crossprod(X, P %*% X); u <- drop(y - X %*% solve(I, crossprod(X, P %*% y)))
  -((n - 4) * (log(2 * pi) + p[2]) + sum(u * (P %*% u)) / exp(p[2]) - log(1 - r^2) + determinant(I)$modulus) / 2 }
p <- c(r, log(fit$s2)); A <- solve(-hessian(both, p)); w <- c(0, 0, 1, 12)
dP <- diag(c(0, rep(2 * r, n - 2), 0)); dP[abs(row(dP) - col(dP)) == 1] <- -1
value <- drop(w %*% fit$V %*% w); slope <- c(-drop(w %*% fit$V %*% crossprod(X, dP %*% X) %*% fit$V %*% w) / fit$s2, value)
variance <- function(p) { P <- diag(c(1, rep(1 + p[1]^2, n - 2), 1)); P[abs(row(P) - col(P)) == 1] <- -p[1]; exp(p[2]) * drop(w %*% solve(crossprod(X, P %*% X), w)) }
check("variance of an effect: gradient in the notes", slope, grad(variance, p), 1e-8)
cat(sprintf("     degrees of freedom of the effect 12 steps after the start: %.1f, against n - k = %d\n", 2 * value^2 / drop(slope %*% A %*% slope), n - 4))
cat(failures, "failed\n")
quit(status = failures > 0)
