# Numerical checks of section 4 of Docs/Maths.md: linear regression with a random intercept and slopes. Needs numDeriv,
# nlme and lme4, whose data sets Orthodont and sleepstudy are used.
#
# The log-likelihood is written directly from the covariance matrix of each group's rows and differentiated by numDeriv.
# The formulas of the notes are written separately. The script fails if they differ by more than the tolerance.
suppressMessages({ library(numDeriv); library(nlme); library(lme4) })
set.seed(23)
failures <- 0; total <- 0
check <- function(name, a, b, tolerance) {
  a <- unname(a); b <- unname(b); worst <- max(abs(a - b) / pmax(1, abs(b))); total <<- total + 1
  if (!(worst <= tolerance)) failures <<- failures + 1
  cat(sprintf("%s %-78s largest difference %.1e\n", if (worst <= tolerance) "ok  " else "FAIL", name, worst))
}
true <- function(name, passed) check(name, as.numeric(passed), 1, 0)

entries <- function(d, correlated) { e <- which(lower.tri(diag(d), diag = TRUE), arr.ind = TRUE); e <- e[order(e[, 1], e[, 2]), , drop = FALSE]
  if (correlated) e else e[e[, 1] == e[, 2], , drop = FALSE] }
factorOf <- function(q, e, d) { G <- matrix(0, d, d); G[e] <- ifelse(e[, 1] == e[, 2], exp(q), q); G }

# Eq. 67 from the rows. Parameters: b, log(sigma_e), entries of Gamma (absolute) or of Delta (relative).
direct <- function(p, D, e, relative = TRUE) { k <- ncol(D$X); s <- exp(p[k + 1]); G <- factorOf(p[-(1:(k + 1))], e, ncol(D$Z)) * if (relative) s else 1
  r <- D$y - drop(D$X %*% p[1:k])
  sum(sapply(D$groups, function(i) { A <- D$Z[i, , drop = FALSE] %*% G; U <- chol(diag(s^2, length(i)) + tcrossprod(A))
    -length(i) / 2 * log(2 * pi) - sum(log(diag(U))) - sum(backsolve(U, r[i], transpose = TRUE)^2) / 2 })) }

# Eq. 69: sums within groups and the reduced rows of each group.
reduce <- function(D) { T <- cbind(D$X, D$y); W <- 0; parts <- list(); q <- 0
  for (i in D$groups) { f <- qr(D$Z[i, , drop = FALSE], tol = 1e-10); Q <- qr.Q(f)[, seq_len(f$rank), drop = FALSE]; q <- q + f$rank
    E <- T[i, , drop = FALSE] - Q %*% crossprod(Q, T[i, , drop = FALSE]); W <- W + crossprod(E)
    parts[[length(parts) + 1]] <- list(R = crossprod(Q, D$Z[i, , drop = FALSE]), T = crossprod(Q, T[i, , drop = FALSE])) }
  list(W = W, parts = parts, n = length(D$y), rank = q) }
# Eq. 71 to 75.
split <- function(p, S, e) { k <- ncol(S$W) - 1; d <- ncol(S$parts[[1]]$R); s2 <- exp(2 * p[k + 1]); G <- factorOf(p[-(1:(k + 1))], e, d)
  Psi <- tcrossprod(G); size <- nrow(e); cc <- c(-p[1:k], 1); P <- array(0, c(d, d, size)); P2 <- array(0, c(d, d, size, size)); first <- P
  for (a in 1:size) { E <- matrix(0, d, d); E[e[a, 1], e[a, 2]] <- if (e[a, 1] == e[a, 2]) G[e[a, 1], e[a, 1]] else 1; first[, , a] <- E
    P[, , a] <- E %*% t(G) + G %*% t(E) }
  for (a in 1:size) for (b in 1:size) { M <- first[, , a] %*% t(first[, , b]); P2[, , a, b] <- M + t(M) + if (a == b && e[a, 1] == e[a, 2]) P[, , a] else 0 }
  q <- drop(cc %*% S$W %*% cc); logs <- 0; gb <- drop(S$W[1:k, ] %*% cc); hbb <- -S$W[1:k, 1:k]; gw <- numeric(size); quad <- numeric(size)
  hbw <- matrix(0, k, size); hww <- matrix(0, size, size); U <- list()
  for (g in S$parts) { B <- diag(nrow(g$R)) + g$R %*% Psi %*% t(g$R); Bi <- solve(B); x <- g$T[, 1:k, drop = FALSE]; r <- drop(g$T %*% cc)
    u <- drop(t(g$R) %*% Bi %*% r); K <- t(g$R) %*% Bi %*% g$R; q <- q + sum(r * Bi %*% r); logs <- logs + log(det(B))
    gb <- gb + drop(t(x) %*% Bi %*% r); hbb <- hbb - t(x) %*% Bi %*% x; U[[length(U) + 1]] <- list(u = u, K = K)
    for (a in 1:size) { Pa <- matrix(P[, , a], d); quad[a] <- quad[a] + sum(u * Pa %*% u); gw[a] <- gw[a] - sum(diag(K %*% Pa)) / 2
      hbw[, a] <- hbw[, a] - t(x) %*% Bi %*% g$R %*% Pa %*% u / s2
      for (b in 1:size) { Pb <- matrix(P[, , b], d); Pab <- matrix(P2[, , a, b], d)
        hww[a, b] <- hww[a, b] + (sum(diag(K %*% Pa %*% K %*% Pb)) - sum(diag(K %*% Pab))) / 2 +
          (sum(u * Pab %*% u) / 2 - sum(u * Pa %*% K %*% Pb %*% u)) / s2 } } }
  gb <- gb / s2; gw <- gw + quad / s2 / 2
  list(value = -(S$n * log(2 * pi * s2) + logs + q / s2) / 2, G = c(gb, q / s2 - S$n, gw),
       H = rbind(cbind(hbb / s2, -2 * gb, hbw), c(-2 * gb, -2 * q / s2, -quad / s2), cbind(t(hbw), -quad / s2, hww)),
       q = q, U = U, Psi = Psi, s2 = s2) }
# Eq. 76: the best b and sigma_e for given Delta.
closed <- function(w, S, e) { k <- ncol(S$W) - 1; f <- split(c(numeric(k), 0, w), S, e); A <- -f$H[1:k, 1:k]; b <- solve(A, f$G[1:k])
  c(b, log(split(c(b, 0, w), S, e)$q / S$n) / 2, w) }
# Climb by Newton steps from Delta = one half in units of one over the root mean square of each variable.
maximum <- function(D, e) { S <- reduce(D); p <- closed(ifelse(e[, 1] == e[, 2], log(0.5 / sqrt(colMeans(D$Z^2)))[e[, 1]], 0), S, e); now <- split(p, S, e)
  for (step in 1:200) { E <- eigen(-now$H, symmetric = TRUE); move <- drop(E$vectors %*% (crossprod(E$vectors, now$G) / pmax(abs(E$values), 1e-8)))
    size <- 1; repeat { new <- split(p + size * move, S, e); if (is.finite(new$value) && new$value >= now$value - 1e-12 * abs(now$value)) break; size <- size / 2
      if (size < 1e-12) break }
    p <- p + size * move; now <- new; if (max(abs(size * move)) < 1e-10) break }
  list(p = p, f = now, S = S, steps = step) }
# Eq. 78: covariance matrix of (log sigma_e, entries of Gamma).
absolute <- function(m, e, k) { s <- sqrt(m$f$s2); w <- m$p[-(1:(k + 1))]; own <- e[, 1] == e[, 2]; n <- length(w)
  J <- rbind(c(1, numeric(n)), cbind(ifelse(own, 1, s * w), diag(ifelse(own, 1, s), n))); keep <- k + 0:n + 1
  list(par = c(m$p[k + 1], ifelse(own, w + m$p[k + 1], s * w)), V = J %*% solve(-m$f$H)[keep, keep] %*% t(J)) }

# Random data: groups of 1 to 9 rows, among them some with fewer different rows than random effects.
example <- function(d, intercept = TRUE) { sizes <- c(1, 2, 2, 3, 5, 6, 9, 4, 8, 7); g <- rep(seq_along(sizes), sizes); n <- length(g)
  x <- matrix(rnorm(n * 2, 1), n); x[g == 4, ] <- x[rep(which(g == 4)[1], 3), ]; X <- cbind(1, x, rnorm(n)); Z <- X[, if (intercept) 1:d else 1 + 1:d, drop = FALSE]
  y <- drop(X %*% c(2, 1, -1, 0.5)) + rowSums(Z * matrix(rnorm(length(sizes) * d), ncol = d)[g, , drop = FALSE]) + rnorm(n, sd = 0.7)
  list(X = X, Z = Z, y = y, groups = base::split(seq_len(n), g)) }
for (case in list(list(1, TRUE, TRUE, "random intercept"), list(1, TRUE, FALSE, "a slope alone"), list(2, TRUE, TRUE, "intercept and slope, correlated"),
                  list(2, FALSE, TRUE, "intercept and slope, independent"), list(3, TRUE, TRUE, "three, correlated"), list(3, FALSE, TRUE, "three, independent"))) {
  D <- example(case[[1]], case[[3]]); e <- entries(case[[1]], case[[2]]); S <- reduce(D); w <- ifelse(e[, 1] == e[, 2], runif(nrow(e), -1, 0.5), runif(nrow(e), -1, 1))
  p <- c(1.7, 0.8, -0.8, 0.3, -0.2, w); f <- split(p, S, e)
  check(paste0(case[[4]], ": log-likelihood"), f$value, direct(p, D, e), 1e-12)
  check(paste0(case[[4]], ": gradient"), f$G, grad(direct, p, D = D, e = e), 1e-7)
  check(paste0(case[[4]], ": Hessian"), f$H, hessian(direct, p, D = D, e = e), 1e-5)
  q <- closed(w, S, e); check(paste0(case[[4]], ": closed form of b and sigma_e, gradient is 0"), split(q, S, e)$G[1:5], numeric(5), 1e-9)
}

# Estimates against nlme and lme4.
packages <- function(name, data, y, x, z, group, correlated = TRUE, tolerance = 1e-5) {
  X <- model.matrix(reformulate(x), data); Z <- model.matrix(reformulate(if (length(z)) z else "1"), data)
  D <- list(X = X, Z = Z, y = data[[y]], groups = base::split(seq_len(nrow(data)), factor(data[[group]]))); e <- entries(ncol(Z), correlated); k <- ncol(X)
  m <- maximum(D, e); a <- absolute(m, e, k); G <- factorOf(a$par[-1], e, ncol(Z)); C <- tcrossprod(G); data$own <- factor(data[[group]])
  inner <- if (length(z)) z else "1"
  n <- lme(reformulate(x, y), data, random = list(own = if (correlated) pdLogChol(reformulate(inner)) else pdDiag(reformulate(inner))), method = "ML",
           control = lmeControl(tolerance = 1e-12, msTol = 1e-14, opt = "optim", reltol = 1e-15, maxIter = 200, msMaxIter = 500))
  l <- suppressMessages(lmer(as.formula(paste(y, "~", paste(x, collapse = "+"), "+ (", paste(inner, collapse = "+"), if (correlated) "|" else "||", "own)")), data, REML = FALSE,
            control = lmerControl(optimizer = "bobyqa", optCtrl = list(rhoend = 1e-10, maxfun = 1e5))))
  check(paste(name, "log-likelihood, nlme"), m$f$value, as.numeric(logLik(n)), 1e-9)
  check(paste(name, "log-likelihood, lme4"), m$f$value, as.numeric(logLik(l)), 1e-9)
  # The estimates are compared with the package that climbed higher, as the other one stopped before the maximum.
  own <- names(D$groups); d <- ncol(Z)
  best <- if (as.numeric(logLik(n)) >= as.numeric(logLik(l)) - 1e-9) list(name = "nlme", b = fixef(n), V = n$varFix, C = unclass(getVarCov(n))[1:d, ], s = n$sigma, u = as.matrix(ranef(n))[own, ])
    else { v <- VarCorr(l); list(name = "lme4", b = lme4::fixef(l), V = as.matrix(vcov(l)), C = if (correlated) as.matrix(v$own)[1:d, ] else diag(unlist(v), d), s = sigma(l), u = as.matrix(lme4::ranef(l)$own)[own, ]) }
  check(paste0(name, " coefficients, ", best$name), m$p[1:k], best$b, tolerance)
  check(paste0(name, " standard errors (79), ", best$name), sqrt(diag(solve(-m$f$H[1:k, 1:k]))), sqrt(diag(best$V)), tolerance)
  check(paste0(name, " covariance matrix, ", best$name), C, best$C, 10 * tolerance)
  check(paste0(name, " residual deviation, ", best$name), exp(m$p[k + 1]), best$s, tolerance)
  effect <- t(sapply(m$f$U, function(g) m$f$Psi %*% g$u)); if (d == 1) effect <- t(effect)
  check(paste0(name, " group effects (77), ", best$name), effect, best$u, 10 * tolerance)
  true(paste(name, "gradient at the maximum is 0"), max(abs(m$f$G)) < 1e-6)
  check(paste(name, "covariance of (78) against numDeriv"), a$V,
        solve(-hessian(direct, c(m$p[1:k], a$par), D = D, e = e, relative = FALSE))[-(1:k), -(1:k)], 1e-4)
  cat(sprintf("     %d Newton steps, log-likelihood %.9f\n", m$steps, m$f$value)); invisible(c(m, list(D = D, e = e, C = C, k = k, a = a)))
}
Orthodont <- as.data.frame(Orthodont); Orthodont$Subject <- as.character(Orthodont$Subject)
packages("Orthodont,", Orthodont, "distance", c("age", "Sex"), "age", "Subject")
packages("Orthodont, independent,", Orthodont, "distance", c("age", "Sex"), "age", "Subject", FALSE)
sleep <- packages("sleepstudy,", sleepstudy, "Reaction", "Days", "Days", "Subject")
sleep0 <- packages("sleepstudy, independent,", sleepstudy, "Reaction", "Days", "Days", "Subject", FALSE)
sleep1 <- packages("sleepstudy, intercept,", sleepstudy, "Reaction", "Days", NULL, "Subject")
routes <- read.csv(file.path(dirname(sub("--file=", "", grep("^--file=", commandArgs(), value = TRUE))), "../data/routes.csv"))
routes$z <- log(routes$clearance_min); routes <- routes[complete.cases(routes[, c("z", "traffic_thousands", "curvature", "route")]), ]
r3 <- packages("routes, three effects,", routes, "z", c("traffic_thousands", "curvature"), c("traffic_thousands", "curvature"), "route")

# Printed by Bates et al. (2015), sections 5.2.2 and 5.2.4: maximum likelihood, then restricted maximum likelihood.
check("Bates et al.: AIC and BIC, three models", unlist(lapply(list(sleep1, sleep0, sleep), function(m) -2 * m$f$value + length(m$p) * c(2, log(180)))),
      c(1802, 1815, 1762, 1778, 1764, 1783), 0.5 / 1760)
check("Bates et al.: likelihood ratio statistics", 2 * (c(sleep0$f$value, sleep$f$value) - c(sleep1$f$value, sleep0$f$value)), c(42.08, 0.06), 0.005)
restricted <- function(q) { p <- c(numeric(2), q); f <- split(p, sleep$S, sleep$e); A <- -f$H[1:2, 1:2]; p[1:2] <- solve(A, f$G[1:2])
  split(p, sleep$S, sleep$e)$value + log(2 * pi) - log(det(A)) / 2 }
o <- optim(sleep$p[-(1:2)], restricted, method = "BFGS", control = list(fnscale = -1, reltol = 1e-15, maxit = 500)); o <- optim(o$par, restricted, method = "BFGS", control = list(fnscale = -1, reltol = 1e-15))
C <- exp(2 * o$par[1]) * tcrossprod(factorOf(o$par[-1], sleep$e, 2))
check("Bates et al.: standard deviations and correlation, restricted", c(sqrt(diag(C)), C[2] / sqrt(C[1] * C[4]), exp(o$par[1])), c(24.74045, 5.92213, 0.06555, 25.59182), 1e-4)

# Eq. 54 and 55 for the linear model.
D <- example(2); S <- reduce(D); b <- qr.coef(qr(D$X), D$y); r <- D$y - drop(D$X %*% b); s2 <- mean(r^2); e <- entries(2, TRUE)
T <- Reduce(`+`, lapply(D$groups, function(i) tcrossprod(crossprod(D$Z[i, , drop = FALSE], r[i]) / s2) - crossprod(D$Z[i, , drop = FALSE]) / s2))
flat <- sum(dnorm(r, sd = sqrt(s2), log = TRUE)); A <- matrix(c(1, 0.4, 0, 0.7), 2)
gain <- function(t) direct(c(b, log(s2) / 2, log(t * A[1, 1]), t * A[2, 1], log(t * A[2, 2])), D, e, FALSE) - flat
check("(54): small random effects, divided by t^2", (4 * gain(1e-3) / 1e-6 - gain(2e-3) / 4e-6) / 3, sum(diag(tcrossprod(A) %*% T)) / 2, 1e-4)
w <- c(0.1, 0.5); p <- c(b, -0.2, w); at <- function(x) split(c(p, log(x)), S, e); f <- at(1e-9)
check("(55) as (80): one random effect too many", (4 * (at(1e-3)$value - f$value) / 1e-6 - (at(2e-3)$value - f$value) / 4e-6) / 3,
      sum(sapply(f$U, function(g) g$u[2]^2 / f$s2 - g$K[2, 2])) / 2, 1e-4)

# Moving the zero of a variable, eq. 56.
moved <- sleepstudy; moved$Days <- moved$Days - 4; m <- packages("sleepstudy from day 4,", moved, "Reaction", "Days", "Days", "Subject"); R <- matrix(c(1, 0, 4, 1), 2)
check("(56): same fit", m$f$value, sleep$f$value, 1e-10); check("(56): covariance matrix", m$C, R %*% sleep$C %*% t(R), 1e-6)
# The log-normal model without censoring is this model for log t.
check("log-normal model: only the sum of log t is added", sum(dlnorm(exp(D$y), 1, 0.7, log = TRUE)), sum(dnorm(D$y, 1, 0.7, log = TRUE)) - sum(D$y), 1e-12)

# No estimate: with one row for each random effect in every group nothing is left to show the error.
g <- rep(1:12, each = 2); x <- rep(c(0, 1), 12); D <- list(X = cbind(1, x), Z = cbind(1, x), y = rnorm(24) + rep(rnorm(12), each = 2), groups = base::split(1:24, g)); S <- reduce(D)
true("two rows and two random effects per group: no rows left", S$n == S$rank)
s <- 0.3; a <- 0.5; same <- function(s, C) sum(sapply(D$groups, function(i) { M <- D$Z[i, ] %*% C %*% t(D$Z[i, ]) + diag(s^2, 2); -log(det(M)) / 2 - sum(D$y[i] * solve(M, D$y[i])) / 2 }))
C <- matrix(c(1, 0.2, 0.2, 1), 2); Zi <- solve(cbind(1, 0:1)); check("the same likelihood for two values of sigma_e", same(a, C + Zi %*% t(Zi) * (s^2 - a^2)), same(s, C), 1e-12)
cat(sprintf("%d ok, %d failed\n", total - failures, failures)); quit(status = failures > 0)
