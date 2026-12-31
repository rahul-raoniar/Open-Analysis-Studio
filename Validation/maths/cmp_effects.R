# Numerical checks of section 14 of Docs/Maths.md: Conway-Maxwell-Poisson counts with a random intercept. Needs numDeriv and glmmTMB.
#
# The log-likelihood is a plain sum over a fixed, fine grid, written from (161) with a separate computation of the distribution. It is
# differentiated by numDeriv and compared with the formulas of the notes; the Hessian is compared with the derivatives of the gradient,
# because second differences of the likelihood lose too many digits when nu is large. The script fails if they differ by more than the tolerance.
library(numDeriv)
library(parallel)
set.seed(41)
workers <- max(1, detectCores() - 4)
failures <- 0
check <- function(name, a, b, tolerance) {
  worst <- max(abs(a - b) / pmax(1, abs(b)))
  if (!(worst <= tolerance)) failures <<- failures + 1
  cat(sprintf("%s %-84s largest difference %.1e\n", if (isTRUE(worst <= tolerance)) "ok  " else "FAIL", name, worst))
}
shift <- function(f, p) function(d) f(p + d - 1)
near <- function(p) rep(1, length(p))
K <- 0:1000
LF <- lgamma(K + 1)

# log lambda, log Z and the moments, for one mean and one nu: the root is bracketed, then polished by Newton steps.
cmp <- function(mu, nu) {
  s <- function(t) { a <- K * t - nu * LF; m <- max(a); w <- exp(a - m); list(Z = m + log(sum(w)), p = w / sum(w)) }
  f <- function(t) sum(K * s(t)$p) - mu
  hi <- nu * log(mu + 5) + 3; if (nu < 1) hi <- min(hi, nu * log(700))
  t <- uniroot(f, c(log(mu) - 40, hi), tol = 1e-9)$root
  for (i in 1:4) { p <- s(t)$p; m <- sum(K * p); t <- t - (m - mu) / sum((K - m)^2 * p) }
  z <- s(t); p <- z$p; m <- sum(K * p); L <- sum(LF * p); M <- function(i, j) sum((K - m)^i * (LF - L)^j * p)
  c(t = t, Z = z$Z, L = L, V = M(2, 0), C = M(1, 1), W = M(0, 2), k3 = M(3, 0), k21 = M(2, 1), k12 = M(1, 2))
}
many <- function(eta, zeta) mapply(function(e, z) cmp(exp(e), exp(z)), eta, zeta)
rowLog <- function(y, eta, zeta) { m <- many(eta, zeta); y * m["t", ] - exp(zeta) * lgamma(y + 1) - m["Z", ] }
# Eq. (163).
rows <- function(y, eta, zeta) {
  q <- many(eta, zeta); g <- function(n) q[n, ]; mu <- exp(eta); nu <- exp(zeta); a <- mu / g("V"); b <- g("C") / g("V"); r <- y - mu
  D <- r * b - (lgamma(y + 1) - g("L"))
  list(`1` = r * a, `2` = nu * D, `11` = -mu * a + r * a * (1 - a * g("k3") / g("V")), `12` = -nu * r * a * (b * g("k3") - g("k21")) / g("V"),
       `22` = nu * D + nu^2 * (r * (b * g("k21") - g("k12") - b * (b * g("k3") - g("k21"))) / g("V") + b * g("C") - g("W")))
}
# Parameters: b, g, log sigma.
v <- seq(-6, 6, by = 0.25); base <- dnorm(v, log = TRUE) + log(0.25)
loglik <- function(p, d) { k <- ncol(d$X); m <- ncol(d$Z); e <- drop(d$X %*% p[1:k]) + d$o; z <- drop(d$Z %*% p[k + 1:m]); s <- exp(p[k + m + 1])
  G <- sapply(v, function(u) rowsum(rowLog(d$y, e + s * u, z), d$group)); G <- sweep(rbind(G), 2, base, "+"); top <- apply(G, 1, max); sum(top + log(rowSums(exp(G - top)))) }
derivatives <- function(p, d) {
  k <- ncol(d$X); m <- ncol(d$Z); n <- k + m + 1; e <- drop(d$X %*% p[1:k]) + d$o; z <- drop(d$Z %*% p[k + 1:m]); s <- exp(p[n]); J <- max(d$group)
  f <- lapply(v, function(u) rows(d$y, e + s * u, z)); l <- sapply(v, function(u) rowLog(d$y, e + s * u, z)); G <- numeric(n); H <- matrix(0, n, n)
  for (j in seq_len(J)) { i <- which(d$group == j); g <- colSums(l[i, , drop = FALSE]) + base; w <- exp(g - max(g)); w <- w / sum(w); Es <- numeric(n); Eh <- matrix(0, n, n)
    for (q in seq_along(v)) {
      W1 <- cbind(d$X[i, , drop = FALSE], matrix(0, length(i), m), s * v[q]); W2 <- cbind(matrix(0, length(i), k), d$Z[i, , drop = FALSE], 0); r <- lapply(f[[q]], `[`, i)
      S <- drop(t(W1) %*% r$`1` + t(W2) %*% r$`2`); X <- t(W1) %*% (W2 * r$`12`); h <- t(W1) %*% (W1 * r$`11`) + t(W2) %*% (W2 * r$`22`) + X + t(X); h[n, n] <- h[n, n] + S[n]
      Es <- Es + w[q] * S; Eh <- Eh + w[q] * (h + tcrossprod(S)) }
    G <- G + Es; H <- H + Eh - tcrossprod(Es) }
  list(G = G, H = H)
}
make <- function(J, size, nu, varying) { group <- rep(seq_len(J), sample(size, J, TRUE)); n <- length(group); x <- rnorm(n); o <- log(runif(n, 0.6, 1.6)); eta <- 0.7 + 0.3 * x + o + 0.5 * rnorm(J)[group]
  zeta <- log(nu) + if (varying) 0.4 * x else 0; q <- many(eta, rep_len(zeta, n)); y <- sapply(seq_len(n), function(i) sample(K, 1, prob = exp(K * q["t", i] - exp(rep_len(zeta, n)[i]) * LF - q["Z", i])))
  list(y = y, X = cbind(1, x), Z = if (varying) cbind(1, x) else matrix(1, n, 1), o = o, group = group) }

cases <- list(list("nu 0.5, one dispersion", 0.5, FALSE), list("nu 2, one dispersion", 2, FALSE), list("nu 0.6, dispersion varies", 0.6, TRUE), list("nu 3, dispersion varies", 3, TRUE))
data <- lapply(cases, function(a) make(3, 1:4, a[[2]], a[[3]]))
out <- mclapply(seq_along(cases), function(k) { d <- data[[k]]; p <- c(0.6, 0.2, log(cases[[k]][[2]]) + 0.1, if (cases[[k]][[3]]) 0.3, log(0.6)); D <- derivatives(p, d); f <- function(q) loglik(q, d)
  list(G = D$G, H = D$H, g = grad(shift(f, p), near(p)), h = jacobian(shift(function(q) derivatives(q, d)$G, p), near(p))) }, mc.cores = workers)
for (k in seq_along(cases)) { check(paste("(151) with (163), gradient:", cases[[k]][[1]]), out[[k]]$G, out[[k]]$g, 1e-7); check(paste("(152) with (163), Hessian:", cases[[k]][[1]]), out[[k]]$H, out[[k]]$h, 1e-6) }

# (155) for this model, at any coefficients.
for (nu in c(0.6, 2)) { d <- make(5, 2:4, nu, FALSE); e <- drop(d$X %*% c(0.6, 0.2)) + d$o; z <- rep(log(nu), length(e)); f <- rows(d$y, e, z); zero <- sum(rowLog(d$y, e, z))
  slope <- function(s) (loglik(c(0.6, 0.2, log(nu), log(s)), d) - zero) / (s^2 / 2)
  check(sprintf("(155) at sigma 0, nu %.1f", nu), { a <- slope(0.01); b <- slope(0.02); c <- slope(0.04); (16 * (4 * a - b) / 3 - (4 * b - c) / 3) / 15 }, sum(tapply(f$`1`, d$group, sum)^2 + tapply(f$`11`, d$group, sum)), 1e-4) }

# (167): the group effect multiplies the mean, so the mean over the groups is that of the other counts; the variance adds both sources.
e <- 0.8; s <- 0.5; nu <- 1.7; u <- seq(-9, 9, by = 0.05); w <- dnorm(u) * 0.05; q <- many(e + s * u, rep(log(nu), length(u))); mu <- exp(e + s * u)
P <- sapply(seq_along(u), function(i) exp(K * q["t", i] - nu * LF - q["Z", i])); p <- drop(P %*% w)
check("(167) mean over the groups", sum(K * p), exp(e + s^2 / 2), 1e-9)
check("(168) variance over the groups", sum(K^2 * p) - sum(K * p)^2, sum(w * q["V", ]) + exp(2 * e + s^2) * (exp(s^2) - 1), 1e-9)

# nu = 1 is the Poisson model with a random intercept.
d <- data[[1]]; b <- c(0.6, 0.2); s <- 0.6; e <- drop(d$X %*% b) + d$o
poisson <- sum(sapply(split(seq_along(d$y), d$group), function(i) log(sum(exp(sapply(v, function(u) sum(dpois(d$y[i], exp(e[i] + s * u), log = TRUE))) + base)))))
check("nu = 1 is Poisson with a random intercept", loglik(c(b, 0, log(s)), d), poisson, 1e-10)

# glmmTMB has the same distribution with 1/nu as its dispersion. It uses the Laplace approximation, so the values are close, not equal.
suppressWarnings(suppressPackageStartupMessages(library(glmmTMB)))
tmb <- mclapply(c(0.6, 2), function(nu) { set.seed(7); d <- make(25, 8:10, nu, FALSE); fr <- data.frame(y = d$y, x = d$X[, 2], o = d$o, id = factor(d$group))
  f <- suppressWarnings(glmmTMB(y ~ x + offset(o) + (1 | id), family = compois, data = fr)); p <- c(fixef(f)$cond, -log(sigma(f)), log(sqrt(VarCorr(f)$cond$id[1]))); q <- p
  for (k in 1:5) { D <- derivatives(q, d); q <- q - solve(D$H, D$G) }
  c(as.numeric(logLik(f)), loglik(p, d), loglik(q, d), max(abs(derivatives(q, d)$G)), exp(p[4]), exp(q[4]), exp(p[3]), exp(q[3])) }, mc.cores = 2)
for (k in 1:2) { r <- tmb[[k]]; cat(sprintf("     glmmTMB, nu %s: Laplace %.4f, the integral there %.4f, highest %.4f (gradient %.0e); sigma %.4f and %.4f, nu %.4f and %.4f\n", c("0.6", "2")[k], r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8]))
  check("glmmTMB: its log-likelihood is close to the integral", r[1], r[2], 1e-3) }
cat(if (failures) paste(failures, "failed\n") else "All checks passed\n")
quit(status = failures > 0)
