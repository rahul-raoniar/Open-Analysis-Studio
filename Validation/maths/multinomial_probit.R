# Checks of the multinomial probit in Docs/Maths.md, section 12, with numDeriv. Written separately from the Python scripts:
# here the probability is the integral over the error of the chosen category, by integrate() or by Gauss-Hermite points from the eigenvalues of a matrix.
library(numDeriv)
checks <- 0; failed <- 0
check <- function(name, a, b, tolerance = 1e-6) {
  error <- max(abs(a - b)); checks <<- checks + 1; failed <<- failed + !(error <= tolerance)
  cat(sprintf("%s %8.1e  %s\n", if (error <= tolerance) "ok  " else "FAIL", error, name))
}
hermite <- function(n) {
  J <- matrix(0, n, n); J[cbind(1:(n - 1), 2:n)] <- J[cbind(2:n, 1:(n - 1))] <- sqrt(1:(n - 1))
  e <- eigen(J, symmetric = TRUE); list(x = e$values, w = e$vectors[1, ]^2)
}
Q <- hermite(60)

# (137) with its gradient and Hessian (139) in all C indices.
row <- function(full, y) {
  C <- length(full); o <- setdiff(1:C, y); a <- sqrt(2) * (full[y] - full[o])
  z <- outer(Q$x, a, "+"); l <- pnorm(z, log.p = TRUE); w <- Q$w * exp(rowSums(l)); P <- sum(w); w <- w / P
  r <- exp(dnorm(z, log = TRUE) - l); m <- colSums(w * r)
  H <- crossprod(r * sqrt(w)) - tcrossprod(m) - diag(colSums(w * r * (z + r)), C - 1)
  D <- matrix(0, C - 1, C); D[cbind(1:(C - 1), o)] <- -sqrt(2); D[, y] <- sqrt(2)
  list(l = log(P), g = drop(t(D) %*% m), H = t(D) %*% H %*% D)
}
set.seed(12)
for (C in 2:4) {
  full <- c(0, rnorm(C - 1)); y <- sample(C, 1); r <- row(full, y)
  f <- function(e) { o <- setdiff(1:C, y); integrate(function(t) sapply(t, function(s) dnorm(s, 0, sqrt(.5)) * prod(pnorm(s + e[y] - e[o], 0, sqrt(.5)))), -Inf, Inf, rel.tol = 1e-12)$value }
  check(sprintf("(136) with errors of variance 1/2 gives (137), %d categories", C), exp(r$l), f(full), 1e-10)
  check(sprintf("(139) gradient, %d categories", C), r$g, grad(function(e) log(f(e)), full), 1e-7)
  check(sprintf("(139) Hessian, %d categories", C), r$H, hessian(function(e) log(f(e)), full), 1e-5)
}
check("two categories give the binary probit", row(c(0, 0.7), 2)$l, pnorm(0.7, log.p = TRUE), 1e-12)

# A model with pairs (variable, category). theta = coefficients, then Gamma by rows with logarithms on its diagonal.
n <- 40; x <- cbind(1, round(rnorm(n), 2)); unit <- rep(1:8, each = 5)
model <- function(C, variable, category, theta, V, W, y, order = 2) {
  K <- length(variable); f <- 2 * (C - 1); b <- matrix(theta[1:f], 2); G <- matrix(0, K, K); at <- matrix(0, K, K); p <- f
  for (k in seq_len(K)) for (l in seq_len(k)) { p <- p + 1; at[k, l] <- p; G[k, l] <- if (k == l) exp(theta[p]) else theta[p] }
  value <- 0; gradient <- numeric(p); H <- matrix(0, p, p)
  for (u in unique(unit)) {
    parts <- lapply(seq_len(nrow(V)), function(q) {
      beta <- drop(G %*% V[q, ]); s <- 0; g <- numeric(p); h <- matrix(0, p, p)
      for (i in which(unit == u)) {
        full <- c(0, drop(x[i, ] %*% b)); O <- matrix(0, C, p)
        for (m in 2:C) O[m, (2 * m - 3):(2 * m - 2)] <- x[i, ]
        for (k in seq_len(K)) { m <- category[k]; full[m] <- full[m] + x[i, variable[k]] * beta[k]
          for (l in seq_len(k)) O[m, at[k, l]] <- x[i, variable[k]] * V[q, l] * (if (k == l) G[k, k] else 1) }
        r <- row(full, y[i]); s <- s + r$l
        if (order) { g <- g + drop(t(O) %*% r$g); h <- h + t(O) %*% r$H %*% O
          for (k in seq_len(K)) h[at[k, k], at[k, k]] <- h[at[k, k], at[k, k]] + r$g[category[k]] * x[i, variable[k]] * V[q, k] * G[k, k] }
      }
      list(s, g, h) })
    s <- sapply(parts, `[[`, 1) + log(W); top <- max(s); w <- exp(s - top); value <- value + top + log(sum(w)); w <- w / sum(w)
    if (order) { m <- Reduce(`+`, Map(function(a, z) a * z[[2]], w, parts)); gradient <- gradient + m
      H <- H + Reduce(`+`, Map(function(a, z) a * (z[[3]] + tcrossprod(z[[2]])), w, parts)) - tcrossprod(m) }
  }
  list(value = value, gradient = gradient, H = H)
}
Q <- hermite(24)
grid <- function(K, many) { q <- hermite(many); list(V = as.matrix(expand.grid(rep(list(q$x), K))), W = apply(expand.grid(rep(list(q$w), K)), 1, prod)) }
cases <- list(list("3 categories, two correlated intercepts, points", 3, c(1, 1), c(2, 3)), list("3 categories, intercept and slope of one category, points", 3, c(1, 2), c(2, 2)), list("4 categories, one intercept, points", 4, 1, 4))
for (case in cases) {
  C <- case[[2]]; K <- length(case[[3]]); y <- sample(C, n, TRUE); g <- grid(K, 5)
  theta <- c(rnorm(2 * (C - 1), 0, .4), if (K == 1) -.4 else c(-.4, .3, -.6)); r <- model(C, case[[3]], case[[4]], theta, g$V, g$W, y)
  f <- function(t) model(C, case[[3]], case[[4]], t, g$V, g$W, y, 0)$value
  check(paste("(140) gradient,", case[[1]]), r$gradient, grad(f, theta, method.args = list(r = 3)), 1e-6)
  check(paste("(140) Hessian,", case[[1]]), r$H, jacobian(function(t) model(C, case[[3]], case[[4]], t, g$V, g$W, y)$gradient, theta, method.args = list(r = 3)), 1e-5)
}
# The same sum with draws in place of points, as in sections 7 and 10.
y <- sample(3, n, TRUE); V <- matrix(rnorm(24), 12); theta <- c(.2, -.3, .1, .4, -.2, .3, -.5)
r <- model(3, c(1, 2), c(2, 3), theta, V, rep(1 / 12, 12), y)
check("(140) gradient, two correlated coefficients, draws", r$gradient, grad(function(t) model(3, c(1, 2), c(2, 3), t, V, rep(1 / 12, 12), y, 0)$value, theta, method.args = list(r = 3)), 1e-6)

# (114): correlated intercepts in all categories, with category 3 in place of 1 as the base.
b <- matrix(c(.3, .5, -.2, .4), 2); S <- matrix(c(.8, .3, .3, .6), 2); D <- rbind(c(0, -1), c(1, -1)); g <- grid(2, 30)
pack <- function(b, S) { L <- t(chol(S)); c(b, log(L[1, 1]), L[2, 1], log(L[2, 2])) }
for (points in c(16, 30, 44)) {
  g <- grid(2, points); Q <- hermite(points + 16)
  first <- model(3, c(1, 1), c(2, 3), pack(b, S), g$V, g$W, y, 0)$value
  other <- model(3, c(1, 1), c(2, 3), pack(b %*% t(D), D %*% S %*% t(D)), g$V, g$W, c(2, 3, 1)[y], 0)$value
  if (points < 44) cat(sprintf("     (114) with %d points in each direction: %.1e\n", points, abs(first - other)))
}
check("(114) another base gives the same likelihood, 44 points in each direction", first, other, 1e-7)
g <- grid(2, 30)

# (144): effect of a small change of x on the average probability over new groups, with random slopes.
Q <- hermite(60); L <- t(chol(S)); average <- function(v, c) sum(apply(g$V, 1, function(z) exp(row(c(0, b[1, ] + v * (b[2, ] + drop(L %*% z))), c)$l)) * g$W)
for (c in 1:3) {
  effect <- sum(apply(g$V, 1, function(z) { slope <- c(0, b[2, ] + drop(L %*% z)); r <- row(c(0, b[1, ] + .6 * slope[-1]), c); exp(r$l) * sum(r$g * slope) }) * g$W)
  check(sprintf("(144) marginal effect, category %d", c), effect, grad(average, .6, c = c), 1e-7)
}
cat(sprintf("\n%d checks, %d failed\n", checks, failed)); quit(status = failed > 0)
