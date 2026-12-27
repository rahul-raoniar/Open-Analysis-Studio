# Numerical checks of section 6 of Docs/Maths.md: correlated random parameters. Needs numDeriv.
#
# The simulated log-likelihood is written as a plain sum over the draws, straight from eq. 83, 104 and 105, and
# differentiated by numDeriv. The formulas of the notes are written separately and compared with it.
# The script fails if they differ by more than the tolerance.
library(numDeriv)
library(parallel)
set.seed(61)
failures <- 0
check <- function(name, a, b, tolerance) {
  worst <- max(abs(a - b) / pmax(1, abs(b)))
  if (!(worst <= tolerance)) failures <<- failures + 1
  cat(sprintf("%s %-76s largest difference %.1e\n", if (worst <= tolerance) "ok  " else "FAIL", name, worst))
}
near <- function(f, p) function(d) f(p + d - 1)
ones <- function(p) rep(1, length(p))
workers <- max(1, detectCores() - 2)
source(file.path(dirname(sub("--file=", "", grep("^--file=", commandArgs(), value = TRUE))), "rows.R"))

halton <- function(t, p) { value <- 0; place <- 1 / p; while (any(t > 0)) { value <- value + (t %% p) * place; t <- t %/% p; place <- place / p }; value }
primes <- c(2, 3, 5, 7, 11)
drawsOf <- function(units, R, kinds) array(sapply(seq_along(kinds), function(k) {
  v <- halton(100 + seq_len(units * R), primes[k]); if (kinds[k] == "uniform") sqrt(3) * (2 * v - 1) else qnorm(v) }), c(R, units, length(kinds)))

# The entries of Gamma that are estimated, row by row: the diagonal, and those between two correlated coefficients.
entries <- function(kinds) { tied <- kinds != "uniform"
  do.call(rbind, lapply(seq_along(kinds), function(k) cbind(k, Filter(function(l) l == k || tied[k] && tied[l], seq_len(k))))) }
factor_ <- function(v, e, K) { G <- matrix(0, K, K); G[e] <- ifelse(e[, 1] == e[, 2], exp(v), v); G }

# p holds b, then the centres m, then the extra parameters, then the entries of Gamma, with logs on the diagonal.
loglik <- function(p, X, Z, y, units, model, kinds, W, e = entries(kinds)) {
  k <- ncol(X); K <- ncol(Z); q <- model$extra; centre <- p[k + 1:K]; r <- if (q) p[k + K + 1:q]
  G <- factor_(p[k + K + q + seq_len(nrow(e))], e, K); total <- 0
  for (u in seq_along(units)) {
    A <- sweep(W[, u, ] %*% t(G), 2, centre, `+`); B <- A; for (j in 1:K) if (kinds[j] == "lognormal") B[, j] <- (if (j == K) -1 else 1) * exp(A[, j])
    g <- 0
    for (i in units[[u]]) { eta <- drop(sum(X[i, ] * p[1:k]) + B %*% Z[i, ])
      g <- g + model$l(if (is.matrix(y)) y[rep(i, length(eta)), , drop = FALSE] else rep(y[i], length(eta)), eta, r) }
    total <- total + max(g) + log(mean(exp(g - max(g))))
  }
  total
}

# Eq. 88 and 89 with the derivatives of eq. 106.
derivatives <- function(p, X, Z, y, units, model, kinds, W, e = entries(kinds)) {
  k <- ncol(X); K <- ncol(Z); q <- model$extra; n <- length(p); centre <- p[k + 1:K]; r <- if (q) p[k + K + 1:q]
  G <- factor_(p[k + K + q + seq_len(nrow(e))], e, K); gradient <- numeric(n); H <- matrix(0, n, n)
  place <- c(k + 1:K, k + K + q + seq_len(nrow(e))); owner <- c(1:K, e[, 1]); column <- c(rep(0, K), e[, 2]); diagonal <- column == owner
  for (u in seq_along(units)) {
    i <- units[[u]]; R <- dim(W)[1]; g <- numeric(R); s <- matrix(0, R, n); h <- array(0, c(R, n, n))
    for (d in seq_len(R)) {
      w <- W[d, u, ]; a <- centre + drop(G %*% w); log <- kinds == "lognormal"; sign <- ifelse(seq_len(K) == K, -1, 1)
      beta <- ifelse(log, sign * exp(a), a); A <- ifelse(log, beta, 1)
      move <- ifelse(column == 0, 1, ifelse(diagonal, diag(G)[owner], 1) * w[pmax(column, 1)])
      O <- matrix(0, length(i), n); O[, 1:k] <- X[i, ]; O[, place] <- sweep(Z[i, owner, drop = FALSE], 2, A[owner] * move, `*`)
      Y <- if (is.matrix(y)) y[i, , drop = FALSE] else y[i]; eta <- drop(X[i, , drop = FALSE] %*% p[1:k] + Z[i, , drop = FALSE] %*% beta)
      g[d] <- sum(model$l(Y, eta, r)); D <- model$d(Y, eta, r); pull <- drop(crossprod(Z[i, , drop = FALSE], D$e))
      score <- drop(crossprod(O, D$e)); M <- crossprod(O, O * D$ee)
      extra <- outer(owner, owner, `==`) * outer(move, move) * ifelse(log, beta, 0)[owner] + diag(diagonal * A[owner] * move)
      M[place, place] <- M[place, place] + extra * pull[owner]
      if (q) { x <- k + K + 1:q; score[x] <- colSums(D$r); cross <- crossprod(O, D$er)
        M[, x] <- M[, x] + cross; M[x, ] <- M[x, ] + t(cross); M[x, x] <- outer(1:q, 1:q, Vectorize(D$rr)) }
      s[d, ] <- score; h[d, , ] <- M
    }
    weight <- exp(g - max(g)); weight <- weight / sum(weight); mean <- colSums(weight * s)
    gradient <- gradient + mean; H <- H + apply(weight * h, 2:3, sum) + crossprod(s, weight * s) - tcrossprod(mean)
  }
  list(G = gradient, H = H)
}

# The Hessian is compared with derivatives of the gradient, which is itself compared with those of the log-likelihood.
# Second differences of the log-likelihood lose too many digits where exp(exp(.)) turns sharply, as in the Weibull model.
# Every model, with single rows and with a panel. The uniform coefficient stays independent of the others.
g <- rep(1:7, c(1, 2, 3, 4, 5, 3, 6)); n <- length(g)
X <- cbind(1, rnorm(n)); Z <- cbind(rnorm(n), rbinom(n, 1, 0.5), runif(n, 0, 2)); eta <- drop(X %*% c(0.4, 0.5)) + Z[, 1] * rnorm(n, 0.3, 0.5) - 0.5 * Z[, 2]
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
runs <- list("single rows, normal, uniform, lognormal" = list(as.list(seq_len(n)), c("normal", "uniform", "lognormal")),
             "panel, normal, lognormal, lognormal" = list(split(seq_len(n), g), c("normal", "lognormal", "lognormal")))
gammas <- function(e) ifelse(e[, 1] == e[, 2], log(0.5), -0.25 + 0.15 * e[, 1])
jobs <- expand.grid(run = seq_along(runs), model = seq_along(models)); R <- 30
results <- mclapply(seq_len(nrow(jobs)), function(j) {
  M <- models[[jobs$model[j]]]; run <- runs[[jobs$run[j]]]; W <- drawsOf(length(run[[1]]), R, run[[2]])
  p <- c(0.4, 0.5, 0.3, -0.5, -0.9, M[[3]], gammas(entries(run[[2]])))
  f <- function(p) loglik(p, X, Z, M[[2]], run[[1]], M[[1]], run[[2]], W)
  list(d = derivatives(p, X, Z, M[[2]], run[[1]], M[[1]], run[[2]], W), G = grad(near(f, p), ones(p)), H = jacobian(function(p) derivatives(p, X, Z, M[[2]], run[[1]], M[[1]], run[[2]], W)$G, p))
}, mc.cores = workers, mc.preschedule = FALSE)
for (j in seq_along(results)) {
  name <- paste(names(models)[jobs$model[j]], names(runs)[jobs$run[j]], sep = ", ")
  check(paste0("(89) gradient, ", name), results[[j]]$d$G, results[[j]]$G, 1e-7)
  check(paste0("(89) Hessian, ", name), results[[j]]$d$H, results[[j]]$H, 1e-7)
}

# Without the gammas it is the independent model with the same draws.
kinds <- c("normal", "normal", "normal"); units <- split(seq_len(n), g); W <- drawsOf(7, R, kinds); M <- models$Poisson; e <- entries(kinds)
p <- c(0.4, 0.5, 0.3, -0.5, 0.2); own <- cbind(1:3, 1:3); size <- log(c(0.5, 0.6, 0.4))
v <- numeric(nrow(e)); v[e[, 1] == e[, 2]] <- size
check("gamma = 0 gives the independent model with the same draws", loglik(c(p, v), X, Z, M[[2]], units, M[[1]], kinds, W), loglik(c(p, size), X, Z, M[[2]], units, M[[1]], kinds, W, own), 1e-14)

# Normal coefficients and single rows leave one integral, whose width depends on Sigma only through z' Sigma z.
x <- seq(-9, 9, by = 0.05); weight <- dnorm(x) * 0.05; N <- 400
XX <- cbind(1, rnorm(N)); ZZ <- matrix(rnorm(3 * N), N); G <- factor_(c(log(0.8), 0.4, log(0.5), -0.3, 0.2, log(0.4)), e, 3)
linear <- drop(XX %*% c(-0.2, 0.5) + ZZ %*% c(0.4, -0.3, 0.2)); wide <- sqrt(rowSums((ZZ %*% G)^2))
sign <- ifelse(linear + wide * rnorm(N) + rlogis(N) > 0, 1, -1)
exact <- sum(log(drop(plogis(sign * outer(linear, x, function(a, b) a) + sign * outer(wide, x)) %*% weight)))
simulated <- function(R) { W <- drawsOf(N, R, kinds); sum(log(sapply(seq_len(N), function(i) mean(plogis(sign[i] * (linear[i] + drop(W[, i, ] %*% t(G) %*% ZZ[i, ]))))))) }
check("(83) logit, three correlated coefficients, 500 draws, against the exact integral", simulated(500), exact, 1e-3)
check("(83) the same with 5,000 draws", simulated(5000), exact, 1e-4)

# Eq. 107 by numerical integration.
s <- c(0.7, 0.9); rho <- -0.6; f <- expand.grid(u = seq(-9, 9, 0.05), v = seq(-9, 9, 0.05)); weight <- dnorm(f$u) * dnorm(f$v); weight <- weight / sum(weight)
one <- s[1] * f$u; two <- s[2] * (rho * f$u + sqrt(1 - rho^2) * f$v); cor2 <- function(a, b) { a <- a - sum(weight * a); b <- b - sum(weight * b); sum(weight * a * b) / sqrt(sum(weight * a^2) * sum(weight * b^2)) }
check("(107) normal and lognormal, by integration", rho * s[2] / sqrt(expm1(s[2]^2)), cor2(one, exp(two)), 1e-9)
check("(107) two lognormals, by integration", expm1(rho * s[1] * s[2]) / sqrt(prod(expm1(s^2))), cor2(exp(one), exp(two)), 1e-9)

cat(failures, "failed\n")
quit(status = failures > 0)
