# Numerical checks of the random intercept section of Docs/Maths.md. Needs numDeriv.
#
# The log-likelihood is integrated by R's integrate(), group by group, and differentiated by
# numDeriv. The formulas in the notes are evaluated separately, with averages over a fine grid.
# The script fails if they differ by more than the tolerance.
library(numDeriv)
set.seed(20)
failures <- 0
check <- function(name, a, b, tolerance) {
  worst <- max(abs(a - b) / pmax(1, abs(b)))
  if (!(worst <= tolerance)) failures <<- failures + 1
  cat(sprintf("%s %-52s largest difference %.1e\n", if (worst <= tolerance) "ok  " else "FAIL", name, worst))
}

# numDeriv takes a much smaller step where a coordinate is exactly zero, as log(sigma) is at sigma = 1, and
# loses digits. Measuring from the point itself, with every coordinate at 1, avoids that.
near <- function(f, p) function(d) f(p + d - 1)
ones <- function(p) rep(1, length(p))

# Row models: value and derivatives in the index and in the extra parameters.
binary <- function(link) list(
  extra = 0,
  l = function(y, eta, r) { z <- (2 * y - 1) * eta; if (link == "logit") plogis(z, log.p = TRUE) else pnorm(z, log.p = TRUE) },
  d = function(y, eta, r) {
    q <- 2 * y - 1; z <- q * eta
    if (link == "logit") return(list(e = q * plogis(-z), ee = -dlogis(eta)))
    m <- exp(dnorm(z, log = TRUE) - pnorm(z, log.p = TRUE))
    list(e = q * m, ee = -m * (m + z))
  })
# Ordered logit with three categories tests the terms for two extra parameters: its cut-points.
ordered <- list(
  extra = 2,
  l = function(y, eta, r) log(plogis(c(-Inf, r, Inf)[y + 2] - eta) - plogis(c(-Inf, r, Inf)[y + 1] - eta)),
  d = function(y, eta, r) {
    cuts <- c(-Inf, r, Inf); high <- cuts[y + 2] - eta; low <- cuts[y + 1] - eta
    slope <- function(z) ifelse(is.finite(z), dlogis(z) * (1 - 2 * plogis(z)), 0)
    p <- plogis(high) - plogis(low); u <- dlogis(high) / p; w <- -dlogis(low) / p
    uu <- slope(high) / p - u^2; ww <- -slope(low) / p - w^2; uw <- -u * w
    # Which cut-point is the upper limit of the row, and which the lower.
    U <- outer(y, 0:1, `==`); L <- outer(y, 1:2, `==`)
    list(e = -(u + w), ee = uu + ww + 2 * uw, r = u * U + w * L, er = -((uu + uw) * U + (ww + uw) * L),
         rr = function(j, k) sum(uu * U[, j] * U[, k] + ww * L[, j] * L[, k] + uw * (U[, j] * L[, k] + L[, j] * U[, k])))
  })

parts <- function(p, k, model) list(b = p[1:k], r = if (model$extra) p[k + 1:model$extra], s = exp(p[length(p)]))
logJoint <- function(v, i, X, y, P, model) sapply(v, function(v)
  dnorm(v, log = TRUE) + sum(model$l(y[i], drop(X[i, , drop = FALSE] %*% P$b) + P$s * v, P$r)))

loglik <- function(p, X, y, groups, model) {
  P <- parts(p, ncol(X), model)
  sum(sapply(groups, function(i) {
    f <- function(v) logJoint(v, i, X, y, P, model)
    top <- optimize(f, c(-9, 9), maximum = TRUE, tol = 1e-10)
    pieces <- sapply(list(c(-14, -3), c(-3, 0), c(0, 3), c(3, 14)), function(r) integrate(
      function(v) exp(f(top$maximum + v) - top$objective), r[1], r[2], rel.tol = 1e-13, abs.tol = 1e-15, subdivisions = 1000)$value)
    top$objective + log(sum(pieces))
  }))
}

# Eq. 9 to 13.
derivatives <- function(p, X, y, groups, model) {
  k <- ncol(X); q <- model$extra; n <- length(p); P <- parts(p, k, model)
  G <- numeric(n); H <- matrix(0, n, n); grid <- seq(-12, 12, by = 0.02)
  for (i in groups) {
    L <- logJoint(grid, i, X, y, P, model); w <- exp(L - max(L)); w <- w / sum(w)
    Es <- numeric(n); Eh <- matrix(0, n, n)
    Xi <- X[i, , drop = FALSE]
    for (g in which(w > 1e-19)) {
      u <- P$s * grid[g]
      d <- model$d(y[i], drop(Xi %*% P$b) + u, P$r)
      s <- c(drop(t(Xi) %*% d$e), if (q) colSums(d$r), u * sum(d$e))
      h <- matrix(0, n, n)
      h[1:k, 1:k] <- t(Xi) %*% (Xi * d$ee)
      h[1:k, n] <- h[n, 1:k] <- u * drop(t(Xi) %*% d$ee)
      h[n, n] <- u^2 * sum(d$ee) + u * sum(d$e)
      if (q) {
        own <- k + 1:q
        h[1:k, own] <- t(Xi) %*% d$er; h[own, 1:k] <- t(h[1:k, own])
        h[own, own] <- outer(1:q, 1:q, Vectorize(d$rr))
        h[own, n] <- h[n, own] <- u * colSums(d$er)
      }
      Es <- Es + w[g] * s; Eh <- Eh + w[g] * (h + tcrossprod(s))
    }
    G <- G + Es; H <- H + Eh - tcrossprod(Es)
  }
  list(G = G, H = H)
}

g <- rep(1:8, c(1, 2, 3, 4, 5, 6, 8, 11)); n <- length(g)
groups <- split(seq_len(n), g)
X <- cbind(1, rnorm(n), rbinom(n, 1, 0.4))
u <- rnorm(8)[g]
latent <- drop(X %*% c(-0.3, 0.8, 0.5)) + u + rlogis(n)
for (case in list(list("logit", binary("logit"), as.numeric(latent > 0), NULL), list("probit", binary("probit"), as.numeric(latent > 0), NULL),
                  list("ordered logit", ordered, (latent > -0.5) + (latent > 1), c(-0.6, 0.9)))) {
  model <- case[[2]]; y <- case[[3]]; Z <- if (model$extra) X[, -1] else X
  for (sigma in c(0.2, 1, 3)) {
    p <- c(if (!model$extra) -0.2, 0.7, 0.4, case[[4]], log(sigma))
    f <- function(p) loglik(p, Z, y, groups, model)
    D <- derivatives(p, Z, y, groups, model)
    check(sprintf("%s, sigma = %g: gradient", case[[1]], sigma), D$G, grad(near(f, p), ones(p)), 1e-7)
    check(sprintf("%s, sigma = %g: Hessian", case[[1]], sigma), D$H, hessian(near(f, p), ones(p)), 1e-6)
  }
}

# Near sigma = 0, eq. 15: the gain over the ordinary model is sigma^2 T / 2.
for (link in c("logit", "probit")) {
  y <- as.numeric(latent > 0); b <- c(-0.2, 0.7, 0.4); model <- binary(link)
  d <- model$d(y, drop(X %*% b), NULL)
  T <- sum(tapply(d$e, g, sum)^2 + tapply(d$ee, g, sum))
  gain <- function(s2) (loglik(c(b, log(s2) / 2), X, y, groups, model) - sum(model$l(y, drop(X %*% b), NULL))) / s2
  check(sprintf("%s: slope at sigma = 0", link), 2 * gain(1e-4) - gain(2e-4), T / 2, 1e-5)
}

# Averages over the random intercept, eq. 17 to 21, for the probability and its slope in the index.
over <- function(f, eta, s) sum(sapply(-6:5 * 2, function(a)
  integrate(function(v) f(eta + s * v) * dnorm(v), a, a + 2, rel.tol = 1e-10, abs.tol = 1e-15)$value))
slopes <- list(
  logit = list(plogis, dlogis, function(z) dlogis(z) * (1 - 2 * plogis(z)), function(z) dlogis(z) * (1 - 6 * dlogis(z)), dlogis, qlogis),
  probit = list(pnorm, dnorm, function(z) -z * dnorm(z), function(z) (z^2 - 1) * dnorm(z), dnorm, qnorm))
for (link in names(slopes)) {
  F <- slopes[[link]]; worst <- c(0, 0, 0)
  for (eta in c(-2.5, 0.3, 4)) for (l in log(c(0.3, 1, 2.5))) {
    M <- function(q) over(F[[1]], q[1], exp(q[2]))
    J <- c(over(F[[2]], eta, exp(l)), exp(2 * l) * over(F[[3]], eta, exp(l)))
    J1 <- c(over(F[[3]], eta, exp(l)), exp(2 * l) * over(F[[4]], eta, exp(l)))
    Z <- function(q) F[[6]](M(q))
    worst <- pmax(worst, c(max(abs(J - grad(near(M, c(eta, l)), c(1, 1)))), max(abs(J1 - grad(near(function(q) over(F[[2]], q[1], exp(q[2])), c(eta, l)), c(1, 1)))),
                           max(abs(J / F[[5]](Z(c(eta, l))) - grad(near(Z, c(eta, l)), c(1, 1))))))
  }
  check(paste0(link, ": derivatives of the average probability"), worst[1], 0, 1e-8)
  check(paste0(link, ": derivatives of its slope"), worst[2], 0, 1e-8)
  check(paste0(link, ": derivatives on the scale of the limits"), worst[3], 0, 1e-7)
}
check("probit: average probability in closed form", over(pnorm, 0.7, 1.3), pnorm(0.7 / sqrt(1 + 1.3^2)), 1e-12)
cat(sprintf("\n%d failures\n", failures))
quit(status = failures > 0)
