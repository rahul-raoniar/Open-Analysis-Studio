# Numerical checks of section 2 of Docs/Maths.md. Needs numDeriv, and MASS for the epilepsy data.
#
# As in random_intercept.R, the log-likelihood is integrated by R's integrate() and differentiated by numDeriv,
# while the formulas in the notes are averaged over a fine grid. The script fails if they differ by more than
# the tolerance.
library(numDeriv)
library(parallel)
set.seed(21)
failures <- 0
check <- function(name, a, b, tolerance) {
  worst <- max(abs(a - b) / pmax(1, abs(b)))
  if (!(worst <= tolerance)) failures <<- failures + 1
  cat(sprintf("%s %-62s largest difference %.1e\n", if (worst <= tolerance) "ok  " else "FAIL", name, worst))
}
true <- function(name, passed) check(name, as.numeric(passed), 1, 0)
near <- function(f, p) function(d) f(p + d - 1)
ones <- function(p) rep(1, length(p))
workers <- max(1, detectCores() - 2)

# Rows. l is the log-likelihood, from R's own distributions where it has them. d holds the formulas of the notes:
# derivatives in the index (e, ee), in the extra parameters (r, one column each), and mixed (er, rr).
extra <- function(e, ee, r, er, rr) list(e = e, ee = ee, r = cbind(r), er = cbind(er), rr = function(j, k) sum(rr))
poisson <- list(extra = 0, l = function(y, eta, r) dpois(y, exp(eta), log = TRUE),
                d = function(y, eta, r) list(e = y - exp(eta), ee = -exp(eta)))
negativeBinomial <- list(
  extra = 1, l = function(y, eta, r) dnbinom(y, mu = exp(eta), size = exp(-r), log = TRUE),
  d = function(y, eta, r) {
    a <- exp(r); m <- exp(eta); d <- 1 + a * m
    up <- function(f) sapply(y, function(y) sum(f(a * (seq_len(y) - 1))))
    cross <- -a * m * (y - m) / d^2
    extra((y - m) / d, -m * (1 + a * y) / d^2, up(function(q) q / (1 + q)) + log(d) / a - (1 + a * y) * m / d, cross,
          up(function(q) q / (1 + q)^2) + m / d - log(d) / a + cross)
  })
thetaOf <- function(m) (1 - m + sqrt((m - 1)^2 + 8 * m)) / (2 * m)
poissonLindley <- list(
  extra = 0, l = function(y, eta, r) { t <- thetaOf(exp(eta)); 2 * log(t) + log(y + t + 2) - (y + 3) * log(1 + t) },
  d = function(y, eta, r) {
    t <- thetaOf(exp(eta))
    m1 <- 1 / (t + 2) - 1 / t - 1 / (t + 1); m2 <- 1 / t^2 + 1 / (t + 1)^2 - 1 / (t + 2)^2
    l1 <- 2 / t + 1 / (y + t + 2) - (y + 3) / (1 + t); l2 <- -2 / t^2 - 1 / (y + t + 2)^2 + (y + 3) / (1 + t)^2
    list(e = l1 / m1, ee = l2 / m1^2 - l1 * m2 / m1^3)
  })
ordered <- function(F, f, slope) list(
  extra = 2,
  l = function(y, eta, r) {
    cuts <- c(-Inf, r, Inf); high <- cuts[y + 2] - eta; low <- cuts[y + 1] - eta
    # The tail in which the probabilities are small, on the log scale.
    turn <- low > 0; hi <- ifelse(turn, -low, high); lo <- ifelse(turn, -high, low)
    a <- F(hi, log.p = TRUE); a + log(-expm1(F(lo, log.p = TRUE) - a))
  },
  d = function(y, eta, r) {
    cuts <- c(-Inf, r, Inf); high <- cuts[y + 2] - eta; low <- cuts[y + 1] - eta
    s <- function(z) ifelse(is.finite(z), slope(z), 0)
    P <- F(high) - F(low); a <- f(high) / P; b <- -f(low) / P; aa <- s(high) / P - a^2; bb <- -s(low) / P - b^2
    U <- outer(y, 0:1, `==`); L <- outer(y, 1:2, `==`)
    list(e = -(a + b), ee = aa + bb - 2 * a * b, r = a * U + b * L, er = (a * b - aa) * U + (a * b - bb) * L,
         rr = function(j, k) sum(aa * U[, j] * U[, k] + bb * L[, j] * L[, k] - a * b * (U[, j] * L[, k] + L[, j] * U[, k])))
  })
orderedLogit <- ordered(plogis, dlogis, function(z) dlogis(z) * (1 - 2 * plogis(z)))
orderedProbit <- ordered(pnorm, dnorm, function(z) -z * dnorm(z))
# Durations: y has the columns log t and ended.
duration <- function(density, survival, D, shape = TRUE) list(
  extra = as.numeric(shape),
  l = function(y, eta, r) {
    r <- if (shape) r else 0; z <- exp(r) * (y[, 1] - eta)
    ifelse(y[, 2] == 1, density(z) + r - y[, 1], survival(z))
  },
  d = function(y, eta, r) {
    p <- if (shape) exp(r) else 1; z <- p * (y[, 1] - eta); g <- D(z, y[, 2] == 1)
    all <- extra(-p * g[[1]], p^2 * g[[2]], z * g[[1]] + y[, 2], -p * (g[[1]] + z * g[[2]]), z * g[[1]] + z^2 * g[[2]])
    if (shape) all else all[c("e", "ee")]
  })
extreme <- list(function(z) z - exp(z), function(z) -exp(z), function(z, e) list(ifelse(e, 1 - exp(z), -exp(z)), -exp(z)))
exponential <- do.call(duration, c(extreme, shape = FALSE))
weibull <- do.call(duration, extreme)
logNormal <- duration(function(z) dnorm(z, log = TRUE), function(z) pnorm(-z, log.p = TRUE), function(z, e) {
  h <- exp(dnorm(z, log = TRUE) - pnorm(-z, log.p = TRUE)); list(ifelse(e, -z, -h), ifelse(e, -1, -h * (h - z)))
})
logLogistic <- duration(function(z) dlogis(z, log = TRUE), function(z) plogis(-z, log.p = TRUE), function(z, e) {
  q <- plogis(z); list(ifelse(e, 1 - 2 * q, -q), ifelse(e, -2, -1) * q * (1 - q))
})

parts <- function(p, k, model) list(b = p[seq_len(k)], r = if (model$extra) p[k + 1:model$extra], s = exp(p[length(p)]))
pick <- function(y, i) if (is.matrix(y)) y[i, , drop = FALSE] else y[i]
logJoint <- function(v, i, X, y, P, model) {
  eta <- drop(X[i, , drop = FALSE] %*% P$b); m <- length(i); k <- length(v)
  dnorm(v, log = TRUE) + colSums(matrix(model$l(pick(y, rep(i, k)), rep(eta, k) + P$s * rep(v, each = m), P$r), m))
}
loglik <- function(p, X, y, groups, model) {
  P <- parts(p, ncol(X), model)
  sum(sapply(groups, function(i) {
    f <- function(v) logJoint(v, i, X, y, P, model)
    top <- optimize(f, c(-9, 9), maximum = TRUE, tol = 1e-10)
    pieces <- sapply(list(c(-10, -3), c(-3, -1), c(-1, 0), c(0, 1), c(1, 3), c(3, 10)), function(r) integrate(
      function(v) exp(f(top$maximum + v) - top$objective), r[1], r[2], rel.tol = 1e-13, abs.tol = 1e-15, subdivisions = 1000)$value)
    top$objective + log(sum(pieces))
  }))
}
# Eq. 9 to 13.
derivatives <- function(p, X, y, groups, model) {
  k <- ncol(X); q <- model$extra; n <- length(p); P <- parts(p, k, model)
  G <- numeric(n); H <- matrix(0, n, n); grid <- seq(-10, 10, by = 0.02)
  for (i in groups) {
    L <- logJoint(grid, i, X, y, P, model); w <- exp(L - max(L)); w <- w / sum(w)
    Es <- numeric(n); Eh <- matrix(0, n, n); Xi <- X[i, , drop = FALSE]
    for (g in which(w > 1e-17)) {
      u <- P$s * grid[g]
      d <- model$d(pick(y, i), drop(Xi %*% P$b) + u, P$r)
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

# One data set per model: 7 groups of 1 to 8 rows.
g <- rep(1:7, c(1, 2, 3, 4, 5, 6, 8)); n <- length(g); groups <- split(seq_len(n), g)
X <- cbind(1, rnorm(n), rbinom(n, 1, 0.4)); eta <- drop(X %*% c(0.4, 0.5, -0.4)) + 0.7 * rnorm(7)[g]
timed <- function(W, p) { t <- eta + W / p; end <- eta + runif(n, -0.5, 2.5); cbind(pmin(t, end), as.numeric(t <= end)) }
gumbel <- log(rexp(n)); bins <- function(W) (eta + W > 0) + (eta + W > 1.2)
models <- list(
  "Poisson" = list(poisson, rpois(n, exp(eta)), NULL),
  "negative binomial" = list(negativeBinomial, rnbinom(n, mu = exp(eta), size = 2), log(0.6)),
  "Poisson-Lindley" = list(poissonLindley, rpois(n, exp(eta) * rexp(n)), NULL),
  "ordered logit" = list(orderedLogit, bins(rlogis(n)), c(-0.3, 1.1)),
  "ordered probit" = list(orderedProbit, bins(rnorm(n)), c(-0.3, 1.1)),
  "exponential" = list(exponential, timed(gumbel, 1), NULL),
  "Weibull" = list(weibull, timed(gumbel, 1.6), log(1.4)),
  "log-normal" = list(logNormal, timed(rnorm(n), 1.6), log(1.4)),
  "log-logistic" = list(logLogistic, timed(rlogis(n), 2), log(1.8)))
cat("Censored durations:", sum(models$Weibull[[2]][, 2] == 0), "of", n, "\n")

# Gradient and Hessian, eq. 9 to 13 with the rows of eq. 22 to 36, and the slope at sigma = 0, eq. 15.
jobs <- expand.grid(sigma = c(0.4, 1.5, 0), name = names(models), stringsAsFactors = FALSE)
results <- mclapply(seq_len(nrow(jobs)), mc.cores = workers, mc.preschedule = FALSE, function(j) {
  m <- models[[jobs$name[j]]]; model <- m[[1]]; y <- m[[2]]; Z <- if (model$extra == 2) X[, -1] else X
  point <- c(if (model$extra != 2) 0.3, 0.4, -0.3, m[[3]]); f <- function(p) loglik(p, Z, y, groups, model)
  if (jobs$sigma[j] > 0) {
    p <- c(point, log(jobs$sigma[j])); D <- derivatives(p, Z, y, groups, model)
    return(list(D$G, grad(near(f, p), ones(p)), D$H, hessian(near(f, p), ones(p))))
  }
  index <- drop(Z %*% point[seq_len(ncol(Z))]); d <- model$d(y, index, m[[3]])
  gain <- function(s2) (f(c(point, log(s2) / 2)) - sum(model$l(y, index, m[[3]]))) / s2
  list(2 * gain(1e-4) - gain(2e-4), sum(tapply(d$e, g, sum)^2 + tapply(d$ee, g, sum)) / 2)
})
for (j in seq_along(results)) {
  r <- results[[j]]; label <- jobs$name[j]
  if (inherits(r, "try-error")) stop(label, ": ", r)
  if (length(r) == 2) { check(paste0(label, ": slope at sigma = 0"), r[[1]], r[[2]], 1e-5); next }
  check(sprintf("%s, sigma = %g: gradient", label, jobs$sigma[j]), r[[1]], r[[2]], 1e-7)
  check(sprintf("%s, sigma = %g: Hessian", label, jobs$sigma[j]), r[[3]], r[[4]], 1e-6)
}

# Averages over the groups.
over <- function(f) sum(sapply(-10:9, function(a) integrate(function(v) f(v) * dnorm(v), a, a + 1, rel.tol = 1e-12, abs.tol = 1e-16)$value))
check("expected count over all groups, eq. 37", over(function(v) exp(0.4 + 0.8 * v)), exp(0.4 + 0.32), 1e-12)
slopes <- list(logit = list(plogis, dlogis, function(z) dlogis(z) * (1 - 2 * plogis(z))),
               probit = list(pnorm, dnorm, function(z) -z * dnorm(z)))
for (link in names(slopes)) {
  F <- slopes[[link]]
  # Order: index, lower cut-point, upper cut-point, log sigma.
  q <- c(0.3, -0.5, 0.9, log(1.3)); M <- function(k, z) over(function(v) F[[k]](z + exp(q[4]) * v))
  share <- function(q) over(function(v) F[[1]](q[3] - q[1] - exp(q[4]) * v) - F[[1]](q[2] - q[1] - exp(q[4]) * v))
  high <- q[3] - q[1]; low <- q[2] - q[1]
  check(sprintf("ordered %s: average probability, eq. 38", link), M(1, high) - M(1, low), share(q), 1e-11)
  check(sprintf("ordered %s: its derivatives, eq. 39", link),
        c(M(2, low) - M(2, high), -M(2, low), M(2, high), exp(2 * q[4]) * (M(3, high) - M(3, low))), grad(near(share, q), ones(q)), 1e-8)
}
shapes <- list(Weibull = list(function(z) exp(-exp(z)), function(z) exp(z - exp(z))), "log-normal" = list(function(z) pnorm(-z), dnorm),
               "log-logistic" = list(function(z) plogis(-z), dlogis))
for (name in names(shapes)) {
  G <- shapes[[name]]
  delta <- function(q) uniroot(function(d) over(function(v) G[[1]](exp(q[2]) * (d - exp(q[1]) * v))) - 0.5, c(-8, 8), tol = 1e-13)$root
  worst <- 0
  for (s in c(0.3, 1, 2)) for (p in c(0.7, 2)) {
    q <- log(c(s, p)); d <- delta(q); z <- function(v) p * (d - s * v)
    A <- function(h) over(function(v) h(v) * G[[2]](z(v))) / over(function(v) G[[2]](z(v)))
    worst <- max(worst, abs(c(s * A(identity), -A(z) / p) - grad(near(delta, q), c(1, 1))))
  }
  check(paste0(name, ": derivatives of the median, eq. 41"), worst, 0, 1e-7)
  if (name == "Weibull") check("Weibull: median as sigma goes to 0", delta(log(c(1e-5, 1.7))), log(log(2)) / 1.7, 1e-8)
  else check(paste0(name, ": median is at the index"), delta(log(c(1.2, 1.7))), 0, 1e-10)
}

# The log-normal model without censoring is a linear mixed model for log t.
y <- cbind(models$`log-normal`[[2]][, 1], 1); p <- c(0.3, 0.4, -0.3, log(1.4), log(0.8))
closed <- sum(sapply(groups, function(i) {
  V <- diag(1 / 1.4^2, length(i)) + 0.8^2; e <- y[i, 1] - drop(X[i, , drop = FALSE] %*% p[1:3])
  -0.5 * (length(i) * log(2 * pi) + c(determinant(V)$modulus) + sum(e * solve(V, e)))
})) - sum(y[, 1])
check("log-normal without censoring: closed form", loglik(p, X, y, groups, logNormal), closed, 1e-10)

# Limits of what the data can tell.
single <- as.list(seq_len(n)); timedY <- models$`log-normal`[[2]]
at <- function(s, total) c(0.3, 0.4, -0.3, -log(total - s^2) / 2, log(s))
check("log-normal, one row per group: only the total spread matters", loglik(at(0.3, 1.5), X, timedY, single, logNormal),
      loglik(at(1.1, 1.5), X, timedY, single, logNormal), 1e-10)
bin <- models$`ordered probit`[[2]]; scaled <- function(s) c(c(0.4, -0.3, -0.3, 1.1) * sqrt(1 + s^2), log(s))
check("ordered probit, one row per group: only the ratio matters", loglik(scaled(0.3), X[, -1], bin, single, orderedProbit),
      loglik(scaled(2), X[, -1], bin, single, orderedProbit), 1e-10)
count <- models$Poisson[[2]]; small <- c(0.3, 0.4, -0.3)
check("negative binomial as alpha goes to 0: Poisson", loglik(c(small, log(1e-7), log(0.8)), X, count, groups, negativeBinomial),
      loglik(c(small, log(0.8)), X, count, groups, poisson), 1e-5)
same <- c(0, 1, 2, 1, 0, 2, 1)[g]
rising <- sapply(c(1, 3, 10, 30), function(k) loglik(c(0, 0, c(-0.5, 0.6) * k, log(k)), X[, -1], same, groups, orderedLogit))
true("ordered, one category in every group: rises with sigma", all(diff(rising) > 0))
flat <- cbind(c(0.2, 0.9, -0.4, 1.3, 0.5, 0, 1)[g], 1); flat[c(5, 9), ] <- cbind(flat[c(5, 9), 1] - 0.5, 0)
for (name in c("Weibull", "log-normal", "log-logistic")) {
  rising <- sapply(c(2, 5, 15, 40), function(k) loglik(c(0.5, 0, 0, log(k), log(0.8)), X, flat, groups, models[[name]][[1]]))
  true(paste0(name, ", equal durations within groups: rises with p"), all(diff(rising) > 0))
}

# Booth et al. (2003), Table 2: negative binomial with a random intercept, epilepsy data.
d <- MASS::epil
Z <- with(d, { b <- log(base / 4); t <- as.numeric(trt == "progabide"); cbind(1, b, t, b * t, log(age), (period - 2.5) / 5) })
v <- seq(-9, 9, by = 0.05); patients <- split(seq_len(nrow(d)), d$subject)
minus <- function(p) -sum(sapply(patients, function(i) {
  L <- logJoint(v, i, Z, d$y, parts(p, 6, negativeBinomial), negativeBinomial); max(L) + log(0.05 * sum(exp(L - max(L))))
}))
# nlminb, then one Newton step to settle the last digits.
fit <- nlminb(c(coef(glm(d$y ~ Z - 1, family = stats::poisson)), log(0.15), log(0.5)), minus, control = list(rel.tol = 1e-13))
p <- fit$par; p <- p - solve(hessian(near(minus, p), ones(p)), grad(near(minus, p), ones(p)))
se <- sqrt(diag(solve(hessian(near(minus, p), ones(p)))))
size <- exp(-p[7]); variance <- exp(2 * p[8])
mine <- c(p[1:6], variance, size, se[1:6], 2 * variance * se[8], size * se[7])
print(rbind(estimate = mine[1:8], se = mine[9:16]), digits = 4)
printed <- c(-1.34, 0.89, -0.93, 0.34, 0.48, -0.27, 0.22, 7.46, 1.18, 0.13, 0.40, 0.20, 0.35, 0.17, 0.06, 1.76)
true("Booth et al., Table 2: every value within 0.01", all(abs(mine - printed) <= 0.01))

cat(sprintf("\n%d failures\n", failures))
quit(status = failures > 0)
