# Numerical checks of section 13 of Docs/Maths.md: zero-inflated counts with random intercepts. Needs numDeriv and GLMMadaptive.
#
# The log-likelihood is a plain sum over a fixed, fine grid, written from (146) to (148) with R's own dpois and dnbinom. It is
# differentiated by numDeriv and compared with the formulas of the notes. The script fails if they differ by more than the tolerance.
library(numDeriv)
library(parallel)
set.seed(31)
workers <- max(1, detectCores() - 3)
failures <- 0
check <- function(name, a, b, tolerance) {
  worst <- max(abs(a - b) / pmax(1, abs(b)))
  if (!(worst <= tolerance)) failures <<- failures + 1
  cat(sprintf("%s %-86s largest difference %.1e\n", if (isTRUE(worst <= tolerance)) "ok  " else "FAIL", name, worst))
}
shift <- function(f, p) function(d) f(p + d - 1)
near <- function(p) rep(1, length(p))

logCount <- function(y, eta, r) if (is.null(r)) dpois(y, exp(eta), log = TRUE) else dnbinom(y, size = exp(-r), mu = exp(eta), log = TRUE)
rowLog <- function(y, eta, zeta, r) ifelse(y == 0, log(plogis(zeta) + plogis(-zeta) * exp(logCount(0, eta, r))),
                                           plogis(-zeta, log.p = TRUE) + logCount(y, eta, r))

# Order of the parameters: b, g, r (negative binomial), then log sigma of the count part and of the extra-zero part.
unpack <- function(p, d) { k <- ncol(d$X); m <- ncol(d$Z); q <- d$nb; at <- k + m + q
  list(b = p[1:k], g = p[k + 1:m], r = if (q) p[k + m + 1], s = c(if (d$parts[1]) exp(p[at + 1]) else 0, if (d$parts[2]) exp(p[length(p)]) else 0)) }
nodes <- function(parts, step = 0.05, end = 9) { v <- seq(-end, end, by = step)
  V <- as.matrix(expand.grid(if (parts[1]) v else 0, if (parts[2]) v else 0)); list(V = V, w = sum(parts) * log(step)) }
joint <- function(i, P, d, V) { e <- drop(d$X[i, , drop = FALSE] %*% P$b) + d$o[i]; g <- drop(d$Z[i, , drop = FALSE] %*% P$g); k <- nrow(V); n <- length(i)
  l <- rowLog(rep(d$y[i], k), rep(e, k) + rep(P$s[1] * V[, 1], each = n), rep(g, k) + rep(P$s[2] * V[, 2], each = n), P$r)
  colSums(matrix(l, n)) - rowSums(V^2) / 2 - sum(d$parts) / 2 * log(2 * pi) }
loglik <- function(p, d, N) { P <- unpack(p, d)
  sum(sapply(split(seq_along(d$y), d$group), function(i) { G <- joint(i, P, d, N$V); max(G) + log(sum(exp(G - max(G)))) + N$w })) }

# Derivatives of the count's own log-probability, eq. (22) and (24) to (26).
counts <- function(y, eta, r) { mu <- exp(eta)
  if (is.null(r)) return(list(e = y - mu, ee = -mu, r = 0 * y, er = 0 * y, rr = 0 * y))
  a <- exp(r); D <- 1 + a * mu; S <- function(f) sapply(y, function(v) sum(f(seq_len(max(v, 1)) - 1)))
  list(e = (y - mu) / D, ee = -mu * (1 + a * y) / D^2, er = -a * mu * (y - mu) / D^2,
       r = S(function(k) a * k / (1 + a * k)) + log(D) / a - (1 + a * y) * mu / D,
       rr = S(function(k) a * k / (1 + a * k)^2) + mu / D - log(D) / a - a * mu * (y - mu) / D^2) }
# Eq. (150).
rows <- function(y, eta, zeta, r) { d <- counts(y, eta, r); p <- plogis(zeta)
  R <- ifelse(y == 0, plogis(zeta - logCount(0, eta, r)), 0); Q <- 1 - R
  list(`1` = Q * d$e, `2` = R - p, `3` = Q * d$r, `11` = Q * d$ee + R * Q * d$e^2, `12` = -R * Q * d$e, `13` = Q * d$er + R * Q * d$e * d$r,
       `22` = R * Q - p * (1 - p), `23` = -R * Q * d$r, `33` = Q * d$rr + R * Q * d$r^2) }
# Eq. (151) and (152).
derivatives <- function(p, d, N) {
  P <- unpack(p, d); k <- ncol(d$X); m <- ncol(d$Z); n <- length(p); G <- numeric(n); H <- matrix(0, n, n)
  lc <- if (d$parts[1]) k + m + d$nb + 1; lz <- if (d$parts[2]) n
  for (i in split(seq_along(d$y), d$group)) {
    J <- joint(i, P, d, N$V); w <- exp(J - max(J)); w <- w / sum(w); Es <- numeric(n); Eh <- matrix(0, n, n)
    for (h in which(w > 1e-15)) {
      u <- P$s * N$V[h, ]; W1 <- W2 <- W3 <- matrix(0, length(i), n)
      W1[, 1:k] <- d$X[i, ]; W2[, k + 1:m] <- d$Z[i, ]; if (d$nb) W3[, k + m + 1] <- 1
      if (d$parts[1]) W1[, lc] <- u[1]; if (d$parts[2]) W2[, lz] <- u[2]
      f <- rows(d$y[i], drop(d$X[i, , drop = FALSE] %*% P$b) + d$o[i] + u[1], drop(d$Z[i, , drop = FALSE] %*% P$g) + u[2], P$r)
      s <- drop(t(W1) %*% f$`1` + t(W2) %*% f$`2` + t(W3) %*% f$`3`)
      two <- function(A, B, v) { M <- t(A) %*% (B * v); M + t(M) }
      M <- t(W1) %*% (W1 * f$`11`) + t(W2) %*% (W2 * f$`22`) + t(W3) %*% (W3 * f$`33`) + two(W1, W2, f$`12`) + two(W1, W3, f$`13`) + two(W2, W3, f$`23`)
      for (j in c(lc, lz)) M[j, j] <- M[j, j] + s[j]
      Es <- Es + w[h] * s; Eh <- Eh + w[h] * (M + tcrossprod(s))
    }
    G <- G + Es; H <- H + Eh - tcrossprod(Es)
  }
  list(G = G, H = H)
}

make <- function(parts, nb, J = 6, size = 1:7) {
  group <- rep(seq_len(J), sample(size, J, TRUE)); n <- length(group); x <- rnorm(n); z <- rbinom(n, 1, 0.5); o <- log(runif(n, 0.5, 2))
  v <- matrix(rnorm(2 * J), J); eta <- 0.8 + 0.4 * x + o + 0.7 * parts[1] * v[group, 1]; zeta <- -0.5 + 0.6 * z + 0.9 * parts[2] * v[group, 2]
  y <- rbinom(n, 1, plogis(-zeta)) * if (nb) rnbinom(n, size = 2, mu = exp(eta)) else rpois(n, exp(eta))
  list(y = y, X = cbind(1, x), Z = cbind(1, z, x), o = o, group = group, parts = parts, nb = nb)
}
cases <- expand.grid(part = c("count part", "extra-zero part", "both parts"), nb = c(FALSE, TRUE), stringsAsFactors = FALSE)
data <- lapply(seq_len(nrow(cases)), function(k) make(list(c(TRUE, FALSE), c(FALSE, TRUE), c(TRUE, TRUE))[[(k - 1) %% 3 + 1]], cases$nb[k], if (k %% 3) 6 else 4))
results <- mclapply(seq_along(data), function(k) {
  d <- data[[k]]; p <- c(0.7, 0.3, -0.6, 0.5, 0.2, if (d$nb) -0.4, if (d$parts[1]) log(0.8), if (d$parts[2]) log(1.1))
  N <- nodes(d$parts, if (all(d$parts)) 0.2 else 0.05); f <- function(q) loglik(q, d, N); D <- derivatives(p, d, N)
  # On a fixed grid the formulas are exact for the sum itself, so the coarser grid of two effects is no approximation here.
  list(G = D$G, H = D$H, g = grad(shift(f, p), near(p)), h = hessian(shift(f, p), near(p)))
}, mc.cores = workers)
for (k in seq_along(results)) { r <- results[[k]]; name <- paste(if (cases$nb[k]) "Negative binomial," else "Poisson,", cases$part[k])
  check(paste("(151) gradient:", name), r$G, r$g, 1e-7); check(paste("(152) Hessian:", name), r$H, r$h, 1e-6) }

# Eq. (155): small standard deviations around the ordinary model, at any b, g and r.
for (part in 1:2) for (nb in c(FALSE, TRUE)) {
  d <- make(c(part == 1, part == 2), nb, J = 8); p <- c(0.7, 0.3, -0.6, 0.5, 0.2, if (nb) -0.4)
  f <- rows(d$y, drop(d$X %*% p[1:2]) + d$o, drop(d$Z %*% p[3:5]), if (nb) p[6]); one <- f[[part]]; two <- f[[c("11", "22")[part]]]
  T <- sum(tapply(one, d$group, sum)^2 + tapply(two, d$group, sum)); N <- nodes(d$parts, 0.05)
  zero <- sum(rowLog(d$y, drop(d$X %*% p[1:2]) + d$o, drop(d$Z %*% p[3:5]), if (nb) p[6]))
  slope <- function(s) (loglik(c(p, log(s)), d, N) - zero) / (s^2 / 2)
  check(sprintf("(155) %s, %s", if (part == 1) "count part" else "extra-zero part", if (nb) "negative binomial" else "Poisson"), (4 * slope(0.01) - slope(0.02)) / 3, T, 1e-5)
}

# Eq. (156) to (159): averages over the groups by numerical integration.
s <- c(0.7, 1.1); b <- c(0.4, 0.3); g <- c(-0.8, 0.5); x <- 0.6
average <- function(f, sd) integrate(function(v) f(sd * v) * dnorm(v), -12, 12, rel.tol = 1e-12, subdivisions = 1000)$value
mean2 <- function(p, x) { e <- p[1] + p[2] * x; z <- p[3] + p[4] * x
  average(function(u) exp(e + u), exp(p[5])) * average(function(u) plogis(-(z + u)), exp(p[6])) }
M <- function(z, sd, k) average(function(u) { F <- plogis(z + u); f <- F * (1 - F); switch(k + 1, F, f, f * (1 - 2 * F), f * (1 - 6 * f)) }, sd)
p <- c(b, g, log(s)); e <- b[1] + b[2] * x; z <- g[1] + g[2] * x; E <- exp(e + s[1]^2 / 2); m <- sapply(0:3, function(k) M(z, s[2], k))
double <- integrate(Vectorize(function(a) dnorm(a) * integrate(function(c) dnorm(c) * exp(e + s[1] * a) * plogis(-(z + s[2] * c)), -12, 12, rel.tol = 1e-11)$value), -9, 9, rel.tol = 1e-11)$value
check("(156) mean over both random intercepts", (1 - m[1]) * E, double, 1e-9)
check("(157) derivatives of log m", c(1, x, -m[2] / (1 - m[1]) * c(1, x), s[1]^2, -s[2]^2 * m[3] / (1 - m[1])),
      grad(shift(function(q) log(mean2(q, x)), p), near(p)), 1e-7)
effect <- function(q) { e <- q[1] + q[2] * x + exp(2 * q[5]) / 2; z <- q[3] + q[4] * x; exp(e) * ((1 - M(z, exp(q[6]), 0)) * q[2] - M(z, exp(q[6]), 1) * q[4]) }
check("(158) effect of a variable in both parts", effect(p), grad(function(t) mean2(p, t), x), 1e-7)
A <- effect(p); own <- m[2] * b[2] + m[3] * g[2]
check("(159) its derivatives", c(A, A * x + E * (1 - m[1]), -E * own, -E * own * x - E * m[2], s[1]^2 * A, -s[2]^2 * E * (m[3] * b[2] + m[4] * g[2])), grad(shift(effect, p), near(p)), 1e-7)
check("(160) chance of a zero", { f0 <- average(function(u) exp(-exp(e + u)), s[1]); m[1] + (1 - m[1]) * f0 },
      integrate(Vectorize(function(a) dnorm(a) * integrate(function(c) { q <- plogis(z + s[2] * c); dnorm(c) * (q + (1 - q) * exp(-exp(e + s[1] * a))) }, -12, 12, rel.tol = 1e-11)$value), -9, 9, rel.tol = 1e-11)$value, 1e-9)

# When every group is all zeros or all positive, the likelihood keeps rising with the standard deviation of the extra-zero part.
d <- make(c(FALSE, TRUE), FALSE, J = 10, size = 3:6); all0 <- rep(1:10, length.out = 10) %% 2 == 0
d$y <- ifelse(all0[d$group], 0, pmax(d$y, 1)); d$Z <- d$Z[, 1, drop = FALSE]; N <- nodes(d$parts, 0.002, 9)
best <- function(s) -optim(c(0.8, 0.3, 0), function(q) -loglik(c(q, log(s)), d, N), method = "BFGS")$value
rise <- unlist(mclapply(c(1, 3, 10, 30), best, mc.cores = 4)); cat("     Largest log-likelihood at a standard deviation of 1, 3, 10 and 30:", sprintf("%.3f", rise), "\n")
check("It rises at every step", as.numeric(all(diff(rise) > 0)), 1, 0)

# An existing package: GLMMadaptive fits the count-part model by adaptive Gauss-Hermite quadrature.
suppressPackageStartupMessages(library(GLMMadaptive))
set.seed(5); d <- make(c(TRUE, FALSE), FALSE, J = 60, size = 6:12); frame <- data.frame(y = d$y, x = d$X[, 2], z = d$Z[, 2], id = d$group); d$o[] <- 0; d$Z <- d$Z[, 1:2]
fit <- mixed_model(y ~ x, random = ~1 | id, data = frame, family = zi.poisson(), zi_fixed = ~z, nAGQ = 31,
                   control = list(tol1 = 1e-10, tol2 = 1e-10, tol3 = 1e-14, iter_qN_outer = 100))  # its usual rule stops before the maximum
N <- nodes(d$parts, 0.05, 8); p <- c(fixef(fit, "main"), fixef(fit, "zero_part"), log(sqrt(fit$D[1, 1])))
check("GLMMadaptive: its log-likelihood at its own estimates", loglik(p, d, N), as.numeric(logLik(fit)), 1e-6)
for (k in 1:4) { D <- derivatives(p, d, N); p <- p - solve(D$H, D$G) }
check("GLMMadaptive: its estimates, against the maximum found with (151) and (152)", c(fixef(fit, "main"), fixef(fit, "zero_part"), sqrt(fit$D[1, 1])), c(p[1:4], exp(p[5])), 1e-5)
cat(if (failures) paste(failures, "failed\n") else "All checks passed\n")
quit(status = failures > 0)
