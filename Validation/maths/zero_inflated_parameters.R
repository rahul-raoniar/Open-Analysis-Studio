# Numerical checks of section 16 of Docs/Maths.md: zero-inflated counts with random parameters. Needs numDeriv.
#
# The simulated log-likelihood is written as a plain sum over the draws, from dpois, dnbinom and plogis, and differentiated by numDeriv.
# The formulas of the notes are written separately and compared with it. The script fails if they differ by more than the tolerance.
library(numDeriv)
set.seed(16); failures <- 0
check <- function(name, a, b, tolerance) {
  worst <- max(abs(a - b) / pmax(1, abs(b))); if (!(worst <= tolerance)) failures <<- failures + 1
  cat(sprintf("%s %-88s largest difference %.1e\n", if (worst <= tolerance) "ok  " else "FAIL", name, worst)) }
halton <- function(t, p) { value <- 0; place <- 1 / p; while (any(t > 0)) { value <- value + (t %% p) * place; t <- t %/% p; place <- place / p }; value }
transform <- list(normal = qnorm, lognormal = qnorm, uniform = function(u) sqrt(3) * (2 * u - 1),
                  triangular = function(u) sqrt(6) * ifelse(u < 0.5, sqrt(2 * u) - 1, 1 - sqrt(2 * (1 - u))))

# Order: b, then the centres of the random coefficients, g, r for NB2, then the entries of the factor row by row.
split <- function(p, m) { K <- m$K; at <- c(0, cumsum(c(ncol(m$X), K, ncol(m$T), m$nb, nrow(m$entries))))
  v <- lapply(1:5, function(i) p[seq_len(at[i + 1] - at[i]) + at[i]]); F <- matrix(0, K, K)
  for (e in seq_len(nrow(m$entries))) { i <- m$entries[e, 1]; j <- m$entries[e, 2]; F[i, j] <- if (i == j) exp(v[[5]][e]) else v[[5]][e] }
  list(b = v[[1]], centre = v[[2]], g = v[[3]], r = v[[4]], F = F) }
beta <- function(q, m, w) { a <- q$centre + drop(q$F %*% w); ifelse(m$kinds == "lognormal", -exp(a), a) }
loglik <- function(p, m) { q <- split(p, m); pi <- plogis(drop(m$T %*% q$g)); total <- 0
  for (u in seq_along(m$groups)) { i <- m$groups[[u]]
    each <- sapply(seq_len(m$R), function(d) { mu <- exp(drop(m$X[i, , drop = FALSE] %*% q$b + m$Z[i, , drop = FALSE] %*% beta(q, m, m$W[d, u, ])))
      f <- if (m$nb) dnbinom(m$y[i], size = exp(-q$r), mu = mu) else dpois(m$y[i], mu)
      prod(pi[i] * (m$y[i] == 0) + (1 - pi[i]) * f) })
    total <- total + log(mean(each)) }
  total }

# (88) and (89) with (150) and (179).
derivatives <- function(p, m) { q <- split(p, m); n <- length(p); K <- m$K; k <- ncol(m$X); h <- ncol(m$T); a <- if (m$nb) exp(q$r) else 0
  at <- k + 1:K; zeros <- k + K + 1:h; extra <- if (m$nb) k + K + h + 1; own <- k + K + h + m$nb + seq_len(nrow(m$entries)); G <- numeric(n); H <- matrix(0, n, n)
  for (u in seq_along(m$groups)) { i <- m$groups[[u]]; s <- matrix(0, m$R, n); M <- array(0, c(m$R, n, n)); value <- numeric(m$R)
    X <- m$X[i, , drop = FALSE]; Z <- m$Z[i, , drop = FALSE]; T <- m$T[i, , drop = FALSE]; y <- m$y[i]; zeta <- drop(T %*% q$g); pi <- plogis(zeta)
    for (d in seq_len(m$R)) { w <- m$W[d, u, ]; bt <- beta(q, m, w); A <- ifelse(m$kinds == "lognormal", bt, 1); curve <- ifelse(m$kinds == "lognormal", bt, 0)
      eta <- drop(X %*% q$b + Z %*% bt); mu <- exp(eta)
      if (m$nb) { v <- 1 / a; c0 <- lgamma(y + v) - lgamma(v) - lgamma(y + 1) + y * log(a * mu / (1 + a * mu)) - v * log1p(a * mu)
        c1 <- (y - mu) / (1 + a * mu); c2 <- -mu * (1 + a * y) / (1 + a * mu)^2; first <- digamma(y + v) - digamma(v) - log1p(a * mu) + (mu - y) / (v + mu)
        cr <- -v * first; c1r <- -(y - mu) * a * mu / (1 + a * mu)^2
        crr <- v * first + v^2 * (trigamma(y + v) - trigamma(v) + a * mu / (v + mu) - (mu - y) / (v + mu)^2) } else {
        c0 <- dpois(y, mu, log = TRUE); c1 <- y - mu; c2 <- -mu; cr <- c1r <- crr <- 0 * y }
      R <- ifelse(y == 0, 1 / (1 + exp(c0 - zeta)), 0); Q <- 1 - R
      value[d] <- sum(ifelse(y == 0, log(exp(zeta) + exp(c0)), c0) - log1p(exp(zeta)))
      l1 <- Q * c1; l2 <- R - pi; l3 <- Q * cr; l11 <- Q * c2 + R * Q * c1^2; l12 <- -R * Q * c1; l13 <- Q * c1r + R * Q * c1 * cr
      l22 <- R * Q - pi * (1 - pi); l23 <- -R * Q * cr; l33 <- Q * crr + R * Q * cr^2
      O <- matrix(0, length(i), n); O[, 1:k] <- X; O[, at] <- sweep(Z, 2, A, `*`); delta <- numeric(length(own))
      for (e in seq_along(own)) { r <- m$entries[e, 1]; j <- m$entries[e, 2]; delta[e] <- if (r == j) q$F[r, r] * w[r] else w[j]; O[, own[e]] <- Z[, r] * A[r] * delta[e] }
      s[d, ] <- crossprod(O, l1); s[d, zeros] <- crossprod(T, l2); B <- crossprod(O, O * l11); cross <- crossprod(O, T * l12)
      B[, zeros] <- B[, zeros] + cross; B[zeros, ] <- B[zeros, ] + t(cross); B[zeros, zeros] <- crossprod(T, T * l22)
      if (m$nb) { s[d, extra] <- sum(l3); f <- crossprod(O, l13); f[zeros] <- crossprod(T, l23); f[extra] <- sum(l33); B[, extra] <- f; B[extra, ] <- f }
      # Second derivatives of the index, (87) and (106).
      pull <- drop(crossprod(Z, l1)); full <- rbind(diag(K), matrix(0, length(own), K)); names <- c(at, own)
      for (e in seq_along(own)) full[K + e, m$entries[e, 1]] <- delta[e]
      B[names, names] <- B[names, names] + full %*% (curve * pull * t(full))
      for (e in seq_along(own)) if (m$entries[e, 1] == m$entries[e, 2]) { r <- m$entries[e, 1]; B[own[e], own[e]] <- B[own[e], own[e]] + pull[r] * A[r] * delta[e] }
      M[d, , ] <- B }
    weight <- exp(value - max(value)); weight <- weight / sum(weight); mean <- colSums(weight * s)
    G <- G + mean; H <- H + apply(weight * M, 2:3, sum) + crossprod(s, weight * s) - tcrossprod(mean) }
  list(G = G, H = H) }

make <- function(nb, kinds, correlated, panel, R = 25) { sizes <- if (panel) c(2, 5, 1, 4, 6, 3) else rep(1, 24); g <- rep(seq_along(sizes), sizes); n <- length(g); K <- length(kinds)
  Z <- cbind(1, rnorm(n), rbinom(n, 1, 0.5))[, if (K == 3) 1:3 else 2:3, drop = FALSE]; X <- cbind(if (K == 3) rnorm(n) else 1, rnorm(n)); T <- cbind(1, rnorm(n))
  W <- array(sapply(1:K, function(k) transform[[kinds[k]]](halton(100 + seq_len(length(sizes) * R), c(2, 3, 5)[k]))), c(R, length(sizes), K))
  y <- rnbinom(n, size = 2, mu = 3) * (runif(n) > 0.35); entries <- if (correlated) which(lower.tri(diag(K), TRUE), arr.ind = TRUE) else cbind(1:K, 1:K); entries <- entries[order(entries[, 1], entries[, 2]), , drop = FALSE]
  list(nb = as.integer(nb), kinds = kinds, K = K, X = X, Z = Z, T = T, y = y, groups = base::split(seq_len(n), g), W = W, R = R, entries = entries) }
runs <- list(list("normal, triangular", c("normal", "triangular"), FALSE), list("uniform, lognormal", c("uniform", "lognormal"), FALSE),
             list("three correlated, one lognormal", c("normal", "normal", "lognormal"), TRUE))
for (nb in c(FALSE, TRUE)) for (panel in c(FALSE, TRUE)) for (run in runs) { m <- make(nb, run[[2]], run[[3]], panel)
  logs <- run[[2]] == "lognormal"; p <- c(0.3, 0.2, ifelse(logs, -1, 0.4), -0.5, 0.4, if (nb) log(0.5), ifelse(m$entries[, 1] == m$entries[, 2], log(0.4), 0.15))
  d <- derivatives(p, m); name <- sprintf("(179) %s, %s, %s", if (nb) "NB2" else "Poisson", if (panel) "panel" else "single rows", run[[1]])
  check(paste(name, "gradient"), d$G, grad(function(p) loglik(p, m), p), 1e-7); check(paste(name, "Hessian"), d$H, hessian(function(p) loglik(p, m), p), 1e-5) }

# (183) to (185) with the draws of one row, by numDeriv, and (186) as a sum of probabilities.
m <- make(TRUE, c("normal", "lognormal"), FALSE, FALSE); w <- m$W[, 1, ]; at <- c(0.4, 1.3); p <- c(0.3, 0.4, -1, -0.5, 0.6, log(0.5), log(0.4), log(0.3))
# b, two centres, g with the second variable also in the extra-zero part, r, two lambdas.
expected <- function(p, x = at) { b1 <- p[2] + exp(p[7]) * w[, 1]; b2 <- -exp(p[3] + exp(p[8]) * w[, 2]); (1 - plogis(p[4] + p[5] * x[2])) * mean(exp(p[1] + x[1] * b1 + x[2] * b2)) }
effect <- function(p) { b2 <- -exp(p[3] + exp(p[8]) * w[, 2]); e <- exp(p[1] + at[1] * (p[2] + exp(p[7]) * w[, 1]) + at[2] * b2); pi <- plogis(p[4] + p[5] * at[2]); (1 - pi) * (mean(e * b2) - pi * p[5] * mean(e)) }
check("(184) effect of a variable in both parts", effect(p), grad(function(v) expected(p, c(at[1], v)), at[2]), 1e-8)
b1 <- p[2] + exp(p[7]) * w[, 1]; b2 <- -exp(p[3] + exp(p[8]) * w[, 2]); e <- exp(p[1] + at[1] * b1 + at[2] * b2); pi <- plogis(p[4] + p[5] * at[2])
omega <- cbind(1, at[1], at[2] * b2, at[1] * exp(p[7]) * w[, 1], at[2] * b2 * exp(p[8]) * w[, 2]); own <- cbind(0, 0, b2, 0, b2 * exp(p[8]) * w[, 2]); E <- mean(e); B <- mean(e * b2)
check("(183) derivatives of log m", c(colMeans(e * omega) / E, -pi, -pi * at[2])[c(1:3, 6:7, 4:5)], grad(function(p) log(expected(p)), p)[-6], 1e-7)
counts <- (1 - pi) * (colMeans(e * (b2 * omega + own)) - pi * p[5] * colMeans(e * omega)); zero <- -pi * (1 - pi) * (c(1, at[2]) * (B + (1 - 2 * pi) * p[5] * E) + c(0, 1) * E)
check("(185) derivatives of the effect", c(counts, zero)[c(1:3, 6:7, 4:5)], grad(effect, p)[-6], 1e-7)
f <- sapply(0:3000, function(y) mean(dnbinom(y, size = exp(-p[6]), mu = e))); shares <- (1 - pi) * f; shares[1] <- pi + shares[1]
check("(186) the shares of all counts add up to 1, and to the expected count", c(sum(shares), sum((0:3000) * shares)), c(1, expected(p)), 1e-9)

# (182): random coefficients in the extra-zero part of single rows only change the average chance of an extra zero.
a <- 0.4; mu <- 2.5; s <- 1.3; average <- integrate(function(v) dnorm(v) * plogis(a + s * v), -10, 10, rel.tol = 1e-12)$value
row <- function(y) integrate(function(v) dnorm(v) * (plogis(a + s * v) * (y == 0) + plogis(-a - s * v) * dpois(y, mu)), -10, 10, rel.tol = 1e-12)$value
check("(182) single rows see the average chance only", sapply(0:6, row), average * (0:6 == 0) + (1 - average) * dpois(0:6, mu), 1e-10)

# (90) with (150): the slope and curvature where one standard deviation is zero, with exact integrals.
y <- c(0, 0, 3, 1, 0, 6); z <- c(-1, 0.4, 1.2, 0.3, -0.7, 1.5); eta <- 0.3 + 0.5 * z; k <- -0.4
exact <- function(s) log(integrate(Vectorize(function(v) dnorm(v) * prod(plogis(k) * (y == 0) + plogis(-k) * dpois(y, exp(eta + z * s * v)))), -9, 9, rel.tol = 1e-12)$value)
rise <- function(s) (exact(s) - exact(0)) * 2 / s^2
mu <- exp(eta); R <- ifelse(y == 0, plogis(k + mu), 0); Q <- 1 - R; l1 <- Q * (y - mu); l11 <- -Q * mu + R * Q * (y - mu)^2
check("(90) curvature at a standard deviation of zero", (4 * rise(0.01) - rise(0.02)) / 3, sum(l1 * z)^2 + sum(l11 * z^2), 1e-4)
cat(if (failures) paste(failures, "checks failed\n") else "All checks passed.\n"); quit(status = failures > 0)
