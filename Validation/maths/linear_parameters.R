# Checks of section 21 of Docs/Maths.md: linear regression with random parameters. Needs numDeriv and nlme.
#
# The likelihood is integrated numerically, straight from eq. 201, and compared with every formula of the notes.
# The script fails if they differ by more than the tolerance.
library(numDeriv); library(nlme)
set.seed(61)
passed <- failures <- 0
check <- function(name, a, b, tolerance) {
  worst <- max(abs(a - b) / pmax(1, abs(b))); good <- isTRUE(worst <= tolerance)
  if (good) passed <<- passed + 1 else failures <<- failures + 1
  cat(sprintf("%s %-88s largest difference %.1e\n", if (good) "ok  " else "FAIL", name, worst))
}

# Eq. 202 and 203: one row, its index and the logarithm of the error's standard deviation.
row <- function(y, eta, s) dnorm(y, eta, exp(s), log = TRUE)
by <- function(y, eta, s) { e <- exp(s); z <- (y - eta) / e; list(eta = z / e, s = z^2 - 1, ee = -1 / e^2, es = -2 * z / e, ss = -2 * z^2) }
for (i in 1:6) {
  y <- rnorm(1, 3, 2); p <- c(rnorm(1, 3, 2), rnorm(1, 0, 0.7)); d <- by(y, p[1], p[2]); f <- function(p) row(y, p[1], p[2])
  check(sprintf("(202) first derivatives, place %d", i), c(d$eta, d$s), grad(f, p), 1e-7)
  check(sprintf("(203) second derivatives, place %d", i), c(d$ee, d$es, d$es, d$ss), c(hessian(f, p)), 1e-6)
  check(sprintf("the row is the log-normal duration exp(y), ended, times y, place %d", i), row(y, p[1], p[2]), dlnorm(exp(y), p[1], exp(p[2]), log = TRUE) + y, 1e-12)
}

# The four distributions of section 5: coefficient and density of its random term.
kinds <- list(
  normal = list(beta = function(w, m, s) m + s * w, g = dnorm, from = -Inf, to = Inf),
  uniform = list(beta = function(w, m, s) m + s * w, g = function(w) rep(1 / (2 * sqrt(3)), length(w)), from = -sqrt(3), to = sqrt(3)),
  triangular = list(beta = function(w, m, s) m + s * w, g = function(w) (1 - abs(w) / sqrt(6)) / sqrt(6), from = -sqrt(6), to = sqrt(6)),
  lognormal = list(beta = function(w, m, s) exp(m + s * w), g = dnorm, from = -Inf, to = Inf))
over <- function(f, k) {  # the corner of the triangle, and the middle of the others, is a border
  a <- if (is.finite(k$from)) k$from else -9; cuts <- seq(a, -a, length.out = 41)
  sum(sapply(1:40, function(i) integrate(f, cuts[i], cuts[i + 1], rel.tol = 1e-11, abs.tol = 0, stop.on.error = FALSE)$value))
}

# Eq. 204: units with one normal constant and one coefficient of any distribution. The constant is integrated in closed form.
phi <- function(y, V) { R <- chol(V); u <- backsolve(R, y, transpose = TRUE); exp(-length(y) / 2 * log(2 * pi) - sum(log(diag(R))) - sum(u^2) / 2) }
for (kind in names(kinds)) for (n in c(1, 4)) {
  k <- kinds[[kind]]; z <- rnorm(n, 1, 1); m <- 0.4; s <- 0.5; sc <- 0.8; e <- 0.6; y <- 1 + sc * rnorm(1) + z * 0.7 + e * rnorm(n)
  plain <- over(function(w) sapply(w, function(w) k$g(w) * over(function(v) sapply(v, function(v) prod(dnorm(y, 1 + sc * v + z * k$beta(w, m, s), e)) * dnorm(v)), kinds$normal)), k)
  V <- diag(e^2, n) + sc^2
  check(sprintf("(204) constant in closed form, %s coefficient, %d rows", kind, n), log(over(function(w) sapply(w, function(w) k$g(w) * phi(y - 1 - z * k$beta(w, m, s), V)), k)), log(plain), 1e-9)
}

# Eq. 205: one uniform coefficient has a closed form. Eq. 206: so have any normal ones.
for (n in c(1, 3, 8)) {
  z <- rnorm(n, 1, 1); m <- 0.4; s <- 0.5; e <- 0.6; y <- 1 + z * 0.9 + e * rnorm(n); h <- y - 1
  S <- sum(z^2); at <- sum(z * h) / S; a <- m - sqrt(3) * s; b <- m + sqrt(3) * s; f <- function(k) over(function(w) sapply(w, function(w) k$g(w) * prod(dnorm(h, z * k$beta(w, m, s), e))), k)
  closed <- (2 * pi * e^2)^(-n / 2) * exp(-(sum(h^2) - S * at^2) / (2 * e^2)) * sqrt(2 * pi) * e / sqrt(S) * (pnorm((b - at) * sqrt(S) / e) - pnorm((a - at) * sqrt(S) / e)) / (2 * sqrt(3) * s)
  check(sprintf("(205) a uniform coefficient, %d rows", n), log(closed), log(f(kinds$uniform)), 1e-9)
  check(sprintf("(206) a normal coefficient, %d rows", n), log(phi(h - m * z, diag(e^2, n) + s^2 * z %o% z)), log(f(kinds$normal)), 1e-9)
}

# Eq. 207 and 208: the expected value of a row and its derivatives, and the variance of a row.
for (kind in names(kinds)) {
  k <- kinds[[kind]]; p <- c(0.3, log(0.5)); z <- 1.7; e <- 0.6
  mean <- function(p) if (kind == "lognormal") exp(p[1] + exp(2 * p[2]) / 2) else p[1]
  sd <- if (kind == "lognormal") mean(p) * sqrt(exp(exp(2 * p[2])) - 1) else exp(p[2])
  check(sprintf("(207) average coefficient, %s", kind), mean(p), over(function(w) k$g(w) * k$beta(w, p[1], exp(p[2])), k), 1e-9)
  check(sprintf("(207) its derivatives, %s", kind), if (kind == "lognormal") mean(p) * c(1, exp(2 * p[2])) else c(1, 0), grad(mean, p), 1e-8)
  check(sprintf("(208) variance of a row, %s", kind), e^2 + z^2 * sd^2, e^2 + z^2 * over(function(w) k$g(w) * (k$beta(w, p[1], exp(p[2])) - mean(p))^2, k), 1e-8)
}

# What single rows cannot tell apart: a normal constant, and a variable coded -1 and 1. Eq. 209.
z <- sample(c(-1, 1), 50, TRUE); y <- rnorm(50); l <- function(e, s, z) sum(dnorm(y, 0, sqrt(e^2 + s^2 * z^2), log = TRUE))
check("(209) single rows: a normal constant only adds to the error", l(0.6, 0.8, 1), l(1, 0, 1), 1e-12)
check("(209) single rows: the same for a variable coded -1 and 1", l(0.6, 0.8, z), l(1, 0, z), 1e-12)

# Eq. 206 as a whole, against an established package: the same data, rows of a route sharing their coefficients.
args <- commandArgs(); here <- dirname(sub("--file=", "", grep("^--file=", args, value = TRUE)))
d <- read.csv(file.path(here, "..", "data", "routes.csv")); d <- d[complete.cases(d), ]; d$surface <- relevel(factor(d$surface), "Good"); d$route <- factor(d$route)
d$y <- log(d$clearance_min)
control <- lmeControl(opt = "optim", maxIter = 500, msMaxIter = 500, tolerance = 1e-12, msTol = 1e-14, reltol = 1e-15)
fits <- list("constant" = list(~ 1), "constant and curvature" = list(~ curvature), "curvature alone" = list(~ 0 + curvature))
X <- model.matrix(y ~ traffic_thousands + curvature + surface, d); groups <- split(seq_len(nrow(d)), d$route)
for (name in names(fits)) {
  form <- fits[[name]][[1]]; Z <- model.matrix(form, d)
  m <- lme(y ~ traffic_thousands + curvature + surface, random = list(route = pdDiag(form)), data = d, method = "ML", control = control)
  whole <- function(p) { r <- d$y - X %*% p[1:ncol(X)]; e <- exp(p[ncol(X) + 1]); s <- exp(p[-(1:(ncol(X) + 1))])
    sum(sapply(groups, function(i) { z <- Z[i, , drop = FALSE]; log(phi(r[i], diag(e^2, length(i)) + z %*% (s^2 * t(z)))) })) }
  v <- as.numeric(VarCorr(m)[, "StdDev"]); p <- c(fixef(m), log(v[length(v)]), log(v[-length(v)]))
  check(sprintf("(206) log-likelihood of nlme, random %s", name), whole(p), as.numeric(logLik(m)), 1e-9)
  g <- grad(whole, p); H <- hessian(whole, p); step <- solve(-H, g); check(sprintf("its estimates are the top, random %s (steps in standard errors)", name), step / sqrt(diag(solve(-H))), 0 * p, 1e-3)
  cat(sprintf("     %s: log-likelihood %.8f, coefficients %s, spreads %s\n", name, whole(p + step), paste(format(head(p + step, ncol(X)), digits = 10), collapse = " "), paste(format(exp((p + step)[-(1:ncol(X))]), digits = 9), collapse = " ")))
}
cat(sprintf("%d ok, %d failed\n", passed, failures)); if (failures) quit(status = 1)
