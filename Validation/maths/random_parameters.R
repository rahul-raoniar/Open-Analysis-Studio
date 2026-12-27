# Numerical checks of section 5 of Docs/Maths.md: random parameters. Needs numDeriv.
#
# The simulated log-likelihood is written as a plain sum over the draws, straight from eq. 81 to 86, and
# differentiated by numDeriv. The formulas of the notes are written separately and compared with it.
# The script fails if they differ by more than the tolerance.
library(numDeriv)
library(parallel)
set.seed(51)
failures <- 0
check <- function(name, a, b, tolerance) {
  worst <- max(abs(a - b) / pmax(1, abs(b)))
  if (!(worst <= tolerance)) failures <<- failures + 1
  cat(sprintf("%s %-76s largest difference %.1e\n", if (worst <= tolerance) "ok  " else "FAIL", name, worst))
}
true <- function(name, passed) check(name, as.numeric(passed), 1, 0)
near <- function(f, p) function(d) f(p + d - 1)
ones <- function(p) rep(1, length(p))
workers <- max(1, detectCores() - 2)
source(file.path(dirname(sub("--file=", "", grep("^--file=", commandArgs(), value = TRUE))), "rows.R"))

# Eq. 85 and 86.
halton <- function(t, p) { value <- 0; place <- 1 / p; while (any(t > 0)) { value <- value + (t %% p) * place; t <- t %/% p; place <- place / p }; value }
primes <- c(2, 3, 5, 7, 11)
transform <- list(
  normal = qnorm, lognormal = qnorm, uniform = function(u) sqrt(3) * (2 * u - 1),
  triangular = function(u) sqrt(6) * ifelse(u < 0.5, sqrt(2 * u) - 1, 1 - sqrt(2 * (1 - u))))
drawsOf <- function(units, R, kinds, prime = primes[seq_along(kinds)])
  array(sapply(seq_along(kinds), function(k) transform[[kinds[k]]](halton(100 + seq_len(units * R), prime[k]))), c(R, units, length(kinds)))

# p holds b, then the b_k or m_k, then the extra parameters, then lambda.
coefficient <- function(kind, centre, sd, w, sign = -1) if (kind == "lognormal") sign * exp(centre + sd * w) else centre + sd * w
loglik <- function(p, X, Z, y, groups, model, kinds, W) {
  k <- ncol(X); K <- ncol(Z); q <- model$extra; centre <- p[k + 1:K]; r <- if (q) p[k + K + 1:q]; sd <- exp(p[k + K + q + 1:K])
  total <- 0
  for (u in seq_along(groups)) {
    g <- 0
    for (i in groups[[u]]) {
      eta <- sum(X[i, ] * p[1:k]); for (j in 1:K) eta <- eta + Z[i, j] * coefficient(kinds[j], centre[j], sd[j], W[, u, j])
      g <- g + model$l(if (is.matrix(y)) y[rep(i, length(eta)), , drop = FALSE] else rep(y[i], length(eta)), eta, r)
    }
    total <- total + max(g) + log(mean(exp(g - max(g))))
  }
  total
}

# Eq. 84 and 87 to 89.
derivatives <- function(p, X, Z, y, groups, model, kinds, W) {
  k <- ncol(X); K <- ncol(Z); q <- model$extra; n <- length(p); centre <- p[k + 1:K]; r <- if (q) p[k + K + 1:q]; sd <- exp(p[k + K + q + 1:K])
  G <- numeric(n); H <- matrix(0, n, n); at <- k + 1:K; own <- k + K + q + 1:K
  for (u in seq_along(groups)) {
    i <- groups[[u]]; R <- dim(W)[1]; g <- numeric(R); s <- matrix(0, R, n); h <- array(0, c(R, n, n))
    for (d in seq_len(R)) {
      w <- W[d, u, ]; beta <- mapply(coefficient, kinds, centre, sd, w); log <- kinds == "lognormal"
      A <- ifelse(log, beta, 1); B <- sd * w * A; O <- matrix(0, length(i), n)
      O[, 1:k] <- X[i, ]; O[, at] <- sweep(Z[i, , drop = FALSE], 2, A, `*`); O[, own] <- sweep(Z[i, , drop = FALSE], 2, B, `*`)
      Y <- if (is.matrix(y)) y[i, , drop = FALSE] else y[i]; eta <- drop(X[i, , drop = FALSE] %*% p[1:k] + Z[i, , drop = FALSE] %*% beta)
      g[d] <- sum(model$l(Y, eta, r)); D <- model$d(Y, eta, r)
      a <- drop(crossprod(O, D$e)); M <- crossprod(O, O * D$ee); pull <- drop(crossprod(Z[i, , drop = FALSE], D$e))
      M[cbind(at, at)] <- M[cbind(at, at)] + ifelse(log, beta, 0) * pull
      M[cbind(own, own)] <- M[cbind(own, own)] + ifelse(log, (sd * w + sd^2 * w^2) * beta, sd * w) * pull
      M[cbind(at, own)] <- M[cbind(at, own)] + ifelse(log, B, 0) * pull; M[cbind(own, at)] <- M[cbind(at, own)]
      if (q) { e <- k + K + 1:q; a[e] <- colSums(D$r); cross <- crossprod(O, D$er)
        M[, e] <- M[, e] + cross; M[e, ] <- M[e, ] + t(cross); M[e, e] <- outer(1:q, 1:q, Vectorize(D$rr)) }
      s[d, ] <- a; h[d, , ] <- M
    }
    weight <- exp(g - max(g)); weight <- weight / sum(weight); mean <- colSums(weight * s)
    G <- G + mean; H <- H + apply(weight * h, 2:3, sum) + crossprod(s, weight * s) - tcrossprod(mean)
  }
  list(G = G, H = H)
}

# Every model, with single rows and with a panel; between them the three runs use all four distributions.
g <- rep(1:7, c(1, 2, 3, 4, 5, 3, 6)); n <- length(g)
X <- cbind(1, rnorm(n)); Z <- cbind(rnorm(n), rbinom(n, 1, 0.5)); eta <- drop(X %*% c(0.4, 0.5)) + Z[, 1] * rnorm(n, 0.3, 0.5) - 0.5 * Z[, 2]
timed <- function(W, p) { t <- eta + W / p; end <- eta + runif(n, -0.5, 2.5); cbind(pmin(t, end), as.numeric(t <= end)) }
gumbel <- log(rexp(n)); bins <- function(W) (eta + W > 0) + (eta + W > 1.2)
models <- list(
  "binary logit" = list(binary("logit"), as.numeric(eta + rlogis(n) > 0), NULL),
  "binary probit" = list(binary("probit"), as.numeric(eta + rnorm(n) > 0), NULL),
  "ordered logit" = list(orderedLogit, bins(rlogis(n)), c(-0.3, 1.1)),
  "ordered probit" = list(orderedProbit, bins(rnorm(n)), c(-0.3, 1.1)),
  "Poisson" = list(poisson, rpois(n, exp(eta)), NULL),
  "negative binomial" = list(negativeBinomial, rnbinom(n, mu = exp(eta), size = 2), log(0.6)),
  "Poisson-Lindley" = list(poissonLindley, rpois(n, exp(eta) * rexp(n)), NULL),
  "exponential" = list(exponential, timed(gumbel, 1), NULL),
  "Weibull" = list(weibull, timed(gumbel, 1.6), log(1.4)),
  "log-normal" = list(logNormal, timed(rnorm(n), 1.6), log(1.4)),
  "log-logistic" = list(logLogistic, timed(rlogis(n), 1.6), log(1.4)))
runs <- list("single rows, normal and lognormal" = list(as.list(seq_len(n)), c("normal", "lognormal")),
             "panel, uniform and lognormal" = list(split(seq_len(n), g), c("uniform", "lognormal")),
             "panel, triangular and normal" = list(split(seq_len(n), g), c("triangular", "normal")))
jobs <- expand.grid(run = seq_along(runs), model = seq_along(models))
R <- 40
results <- mclapply(seq_len(nrow(jobs)), function(j) {
  M <- models[[jobs$model[j]]]; run <- runs[[jobs$run[j]]]; W <- drawsOf(length(run[[1]]), R, run[[2]])
  p <- c(0.4, 0.5, 0.3, if (run[[2]][2] == "lognormal") -0.7 else -0.4, M[[3]], log(0.6), log(0.5))
  f <- function(p) loglik(p, X, Z, M[[2]], run[[1]], M[[1]], run[[2]], W)
  list(d = derivatives(p, X, Z, M[[2]], run[[1]], M[[1]], run[[2]], W), G = grad(near(f, p), ones(p)), H = hessian(near(f, p), ones(p)))
}, mc.cores = workers)
for (j in seq_along(results)) {
  name <- paste(names(models)[jobs$model[j]], names(runs)[jobs$run[j]], sep = ", ")
  check(paste0("(89) gradient, ", name), results[[j]]$d$G, results[[j]]$G, 1e-7)
  check(paste0("(89) Hessian, ", name), results[[j]]$d$H, results[[j]]$H, 1e-5)
}

# A standard deviation of 0 gives exactly the simulated likelihood of the reduced model.
W <- drawsOf(7, R, c("normal", "normal")); M <- models$Poisson; units <- split(seq_len(n), g)
full <- loglik(c(0.4, 0.5, 0.3, -0.4, log(0.6), -Inf), X, Z, M[[2]], units, M[[1]], c("normal", "normal"), W)
small <- loglik(c(0.4, 0.5, -0.4, 0.3, log(0.6)), cbind(X, Z[, 2]), Z[, 1, drop = FALSE], M[[2]], units, M[[1]], "normal", W[, , 1, drop = FALSE])
check("sigma = 0 gives the reduced model with the same draws", full, small, 1e-13)

# Eq. 90: small sigma, by a difference quotient.
at <- function(s) { eta0 <- drop(cbind(X, Z) %*% c(0.4, 0.5, 0.3, -0.4)); d <- list(e = 0)
  sum(sapply(seq_along(units), function(u) { i <- units[[u]]
    G <- sapply(seq_len(R), function(r) sum(M[[1]]$l(M[[2]][i], eta0[i] + 0.6 * W[r, u, 1] * Z[i, 1] + s * W[r, u, 2] * Z[i, 2], NULL)))
    max(G) + log(mean(exp(G - max(G)))) })) }
terms <- rowSums(sapply(seq_along(units), function(u) { i <- units[[u]]; e0 <- drop(cbind(X, Z)[i, , drop = FALSE] %*% c(0.4, 0.5, 0.3, -0.4))
  each <- sapply(seq_len(R), function(r) { e <- e0 + 0.6 * W[r, u, 1] * Z[i, 1]; D <- M[[1]]$d(M[[2]][i], e, NULL)
    c(sum(M[[1]]$l(M[[2]][i], e, NULL)), sum(D$e * Z[i, 2]), sum(D$ee * Z[i, 2]^2)) })
  pi <- exp(each[1, ] - max(each[1, ])); pi <- pi / sum(pi); w <- W[, u, 2]; bar <- sum(pi * w * each[2, ])
  c(bar, sum(pi * w^2 * (each[2, ]^2 + each[3, ])) - bar^2) }))
check("(90) first and second order in a small sigma", terms, c(grad(near(at, 0), 1), hessian(near(at, 0), 1)), 1e-8)

# Normal coefficients and single rows leave one integral, which gives exact values.
z <- seq(-9, 9, by = 0.05); weight <- dnorm(z) * 0.05
N <- 400; XX <- cbind(1, rnorm(N)); ZZ <- matrix(rnorm(3 * N), N); sd <- c(0.8, 0.5, 0.6)
linear <- drop(XX %*% c(-0.2, 0.5) + ZZ %*% c(0.4, -0.3, 0.2)); wide <- sqrt(drop(ZZ^2 %*% sd^2))
yy <- as.numeric(linear + wide * rnorm(N) + rlogis(N) > 0); sign <- 2 * yy - 1
exact <- sum(log(drop(plogis(sign * outer(linear, z, function(a, b) a) + sign * outer(wide, z)) %*% weight)))
simulated <- sapply(c(500, 5000), function(R) { W <- drawsOf(N, R, rep("normal", 3))
  sum(log(sapply(seq_len(N), function(i) mean(plogis(sign[i] * (linear[i] + drop(W[, i, ] %*% (sd * ZZ[i, ])))))))) })
check("(83) logit, three coefficients, 500 draws, against the exact integral", simulated[1], exact, 1e-3)
check("(83) the same with 5,000 draws", simulated[2], exact, 1e-4)

# Eq. 91 to 93.
probit <- drop(pnorm(outer(linear, z, function(a, b) a) + outer(wide, z)) %*% weight)
check("(91) probit with normal coefficients", pnorm(linear / sqrt(1 + wide^2)), probit, 1e-9)
c2 <- 1.7; coded <- cbind(1, ifelse(ZZ[, 1] > 0, 1, -1)); s2 <- c(0.3, 0.4)
check("(92) another set of parameters with the same probabilities, variable coded -1 and 1",
      pnorm(sqrt(c2) * linear / sqrt(1 + drop(coded[, 2]^2 * (c2 * s2[2] + c2 - 1)) + c2 * s2[1])),
      pnorm(linear / sqrt(1 + drop(coded^2 %*% s2))), 1e-12)
fine <- seq(-9, 9, by = 1e-4)
check("(93) logit with a very large random constant becomes a probit",
      sapply(c(-1, 0.3, 1.5), function(c) sum(plogis(1000 * (c + fine)) * dnorm(fine)) * 1e-4), pnorm(c(-1, 0.3, 1.5)), 1e-5)

# Eq. 94 to 96, against a long run of draws.
long <- 200000; u <- halton(100 + seq_len(long), 2)
share <- list(normal = function(b, s) pnorm(b / s), uniform = function(b, s) pmin(1, pmax(0, 0.5 + b / (2 * sqrt(3) * s))),
  triangular = function(b, s) { a <- b / (sqrt(6) * s); if (a >= 1) 1 else if (a <= -1) 0 else if (a >= 0) 1 - (1 - a)^2 / 2 else (1 + a)^2 / 2 })
for (kind in names(share)) check(sprintf("(94), (95) share above zero, %s", kind),
  sapply(c(-1.9, -0.6, 0.3, 1.2), function(b) share[[kind]](b, 0.7)), sapply(c(-1.9, -0.6, 0.3, 1.2), function(b) mean(b + 0.7 * transform[[kind]](u) > 0)), 1e-4)
size <- exp(-0.7 + 0.5^2 / 2); lognormal <- exp(-0.7 + 0.5 * qnorm(u))
check("(96) mean and standard deviation of a lognormal", c(size, size * sqrt(exp(0.25) - 1)), c(mean(lognormal), sd(lognormal)), 1e-3)

# Eq. 98, 99 and 102 with a normal and a lognormal coefficient.
kinds <- c("normal", "lognormal"); W <- matrix(drawsOf(1, 2000, kinds), ncol = 2); p <- c(0.4, 0.5, 0.3, -0.7, log(0.6), log(0.5)); xi <- c(1, 0.8); zi <- c(0.7, 1.1)
parts <- function(p, zi) { B <- cbind(p[3] + exp(p[5]) * W[, 1], -exp(p[4] + exp(p[6]) * W[, 2]))
  list(B = B, eta = sum(xi * p[1:2]) + drop(B %*% zi)) }
P <- parts(p, zi); lg <- P$B[, 2]
O <- cbind(1, 0.8, zi[1], lg * zi[2], exp(p[5]) * W[, 1] * zi[1], exp(p[6]) * W[, 2] * lg * zi[2])
f1 <- dlogis(P$eta); f2 <- f1 * (1 - 2 * plogis(P$eta)); average <- function(p, zi) mean(plogis(parts(p, zi)$eta))
check("(98) derivative of an averaged probability", colMeans(f1 * O), grad(near(function(p) average(p, zi), p), ones(p)), 1e-7)
slope <- function(p, j) grad(function(d) average(p, replace(zi, j, zi[j] + d)), 0)
effect <- function(p, j) { P <- parts(p, zi); mean(dlogis(P$eta) * P$B[, j]) }
for (j in 1:2) {
  check(sprintf("(99) marginal effect, %s", kinds[j]), effect(p, j), slope(p, j), 1e-7)
  dB <- matrix(0, 2000, 6); if (j == 1) { dB[, 3] <- 1; dB[, 5] <- exp(p[5]) * W[, 1] } else { dB[, 4] <- lg; dB[, 6] <- exp(p[6]) * W[, 2] * lg }
  check(sprintf("(99) its derivative, %s", kinds[j]), colMeans(f2 * P$B[, j] * O + f1 * dB), grad(near(function(p) effect(p, j), p), ones(p)), 1e-7)
}
median <- function(p) { e <- parts(p[1:6], zi)$eta
  uniroot(function(m) mean(exp(-exp(exp(p[7]) * (m - e)))) - 0.5, range(e) + c(-3, 3), tol = 1e-14)$root }
q <- c(p, log(1.4)); zed <- 1.4 * (median(q) - P$eta); G <- exp(zed - exp(zed))
check("(102) derivatives of the log median, Weibull", c(colSums(G * O) / sum(G), -sum(G * zed) / (1.4 * sum(G))),
      grad(near(median, q), ones(q)), 1e-6)

# Eq. 100: the average keeps growing with the number of draws when z is positive, and settles when it is negative.
w <- qnorm(halton(100 + seq_len(1e6), 2)); size <- 10^(3:6)
grows <- sapply(size, function(R) mean(exp(0.5 * exp(0.2 + 0.9 * w[1:R])))); settles <- sapply(size, function(R) mean(exp(-0.5 * exp(0.2 + 0.9 * w[1:R]))))
true("(100) positive z: every ten times more draws raise the average count", all(diff(log(grows)) > 0.05))
check("(100) negative z: 100,000 and 1,000,000 draws agree", settles[3], settles[4], 1e-4)

cat(if (failures == 0) "All checks passed.\n" else sprintf("%d checks failed.\n", failures))
quit(status = as.integer(failures > 0))
