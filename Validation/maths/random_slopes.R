# Numerical checks of section 3 of Docs/Maths.md: random intercept and slopes. Needs numDeriv, lme4, and MASS for
# the epilepsy data.
#
# The log-likelihood is a plain sum over a fixed, fine grid of v, wide enough for every group. It is differentiated by
# numDeriv and compared with the formulas of the notes. The rule the app will use for the integral is written
# separately and compared with that grid. The script fails if they differ by more than the tolerance.
library(numDeriv)
library(parallel)
set.seed(22)
failures <- 0
check <- function(name, a, b, tolerance) {
  worst <- max(abs(a - b) / pmax(1, abs(b)))
  if (!(worst <= tolerance)) failures <<- failures + 1
  cat(sprintf("%s %-72s largest difference %.1e\n", if (worst <= tolerance) "ok  " else "FAIL", name, worst))
}
true <- function(name, passed) check(name, as.numeric(passed), 1, 0)
near <- function(f, p) function(d) f(p + d - 1)
ones <- function(p) rep(1, length(p))
workers <- max(1, detectCores() - 2)
source(file.path(dirname(sub("--file=", "", grep("^--file=", commandArgs(), value = TRUE))), "rows.R"))

# Covariance parameters, eq. 44: row by row of Gamma, with the logarithm of each diagonal entry.
entries <- function(d, correlated) { e <- which(lower.tri(diag(d), diag = TRUE), arr.ind = TRUE); e <- e[order(e[, 1], e[, 2]), , drop = FALSE]
  if (correlated) e else e[e[, 1] == e[, 2], , drop = FALSE] }
gammaOf <- function(q, e, d) { G <- matrix(0, d, d); G[e] <- ifelse(e[, 1] == e[, 2], exp(q), q); G }
inner <- function(G, e) ifelse(e[, 1] == e[, 2], G[e], 1)
grid <- function(d, step, end) as.matrix(expand.grid(rep(list(seq(-end, end, by = step)), d)))
pick <- function(y, i) if (is.matrix(y)) y[i, , drop = FALSE] else y[i]
read <- function(p, X, model, e, d) { k <- ncol(X); q <- model$extra
  list(b = p[1:k], r = if (q) p[k + 1:q], G = gammaOf(p[k + q + seq_len(nrow(e))], e, d)) }
logJoint <- function(V, i, X, Z, y, P, model) {
  m <- length(i); k <- nrow(V); eta <- drop(X[i, , drop = FALSE] %*% P$b); u <- Z[i, , drop = FALSE] %*% P$G %*% t(V)
  -rowSums(V^2) / 2 - ncol(V) / 2 * log(2 * pi) + colSums(matrix(model$l(pick(y, rep(i, k)), rep(eta, k) + c(u), P$r), m))
}
loglik <- function(p, X, Z, y, groups, model, e, V, step) { P <- read(p, X, model, e, ncol(Z))
  sum(sapply(groups, function(i) { L <- logJoint(V, i, X, Z, y, P, model); max(L) + log(sum(exp(L - max(L)))) + ncol(Z) * log(step) })) }

# Eq. 46 to 49. Without a grid V, the points of the adaptive rule below are used.
derivatives <- function(p, X, Z, y, groups, model, e, V) {
  k <- ncol(X); q <- model$extra; n <- length(p); P <- read(p, X, model, e, ncol(Z)); diagonal <- e[, 1] == e[, 2]
  own <- k + q + seq_len(nrow(e)); H <- matrix(0, n, n); G <- numeric(n)
  for (i in groups) {
    if (is.null(V)) V. <- adaptive(i, X, Z, y, P, model, points = TRUE) else V. <- V
    L <- logJoint(V., i, X, Z, y, P, model); w <- exp(L - max(L)); w <- w / sum(w); Es <- numeric(n); Eh <- matrix(0, n, n)
    for (g in which(w > 1e-15)) {
      W <- cbind(X[i, , drop = FALSE], matrix(0, length(i), q),
                 sweep(Z[i, e[, 1], drop = FALSE], 2, V.[g, e[, 2]] * inner(P$G, e), `*`))
      d <- model$d(pick(y, i), drop(X[i, , drop = FALSE] %*% P$b + Z[i, , drop = FALSE] %*% P$G %*% V.[g, ]), P$r)
      s <- drop(t(W) %*% d$e); h <- t(W) %*% (W * d$ee)
      if (q) { r <- k + 1:q; s[r] <- colSums(d$r); cross <- t(W) %*% d$er; h[, r] <- h[, r] + cross; h[r, ] <- h[r, ] + t(cross)
        h[r, r] <- outer(1:q, 1:q, Vectorize(d$rr)) }
      j <- own[diagonal]; h[cbind(j, j)] <- h[cbind(j, j)] + s[j]
      Es <- Es + w[g] * s; Eh <- Eh + w[g] * (h + tcrossprod(s))
    }
    G <- G + Es; H <- H + Eh - tcrossprod(Es)
  }
  list(G = G, H = H)
}

# One data set per model: 7 groups of 1 to 8 rows.
g <- rep(1:7, c(1, 2, 3, 4, 5, 6, 8)); n <- length(g); groups <- split(seq_len(n), g)
X <- cbind(1, rnorm(n), rbinom(n, 1, 0.4)); eta <- drop(X %*% c(0.4, 0.5, -0.4)) + 0.6 * rnorm(7)[g] + 0.5 * rnorm(7)[g] * X[, 2]
timed <- function(W, p) { t <- eta + W / p; end <- eta + runif(n, -0.5, 2.5); cbind(pmin(t, end), as.numeric(t <= end)) }
gumbel <- log(rexp(n)); bins <- function(W) (eta + W > 0) + (eta + W > 1.2)
models <- list(
  "binary logit" = list(binary("logit"), as.numeric(eta + rlogis(n) > 0), NULL),
  "binary probit" = list(binary("probit"), as.numeric(eta + rnorm(n) > 0), NULL),
  "Poisson" = list(poisson, rpois(n, exp(eta)), NULL),
  "negative binomial" = list(negativeBinomial, rnbinom(n, mu = exp(eta), size = 2), log(0.6)),
  "Poisson-Lindley" = list(poissonLindley, rpois(n, exp(eta) * rexp(n)), NULL),
  "ordered logit" = list(orderedLogit, bins(rlogis(n)), c(-0.3, 1.1)),
  "ordered probit" = list(orderedProbit, bins(rnorm(n)), c(-0.3, 1.1)),
  "exponential" = list(exponential, timed(gumbel, 1), NULL),
  "Weibull" = list(weibull, timed(gumbel, 1.6), log(1.4)),
  "log-normal" = list(logNormal, timed(rnorm(n), 1.6), log(1.4)),
  "log-logistic" = list(logLogistic, timed(rlogis(n), 2), log(1.8)))
fixed <- function(model) if (model$extra == 2) X[, -1] else X
start <- function(m) c(if (m[[1]]$extra != 2) 0.3, 0.4, -0.3, m[[3]])
two <- c(log(0.7), 0.25, log(0.5)); three <- c(log(0.7), 0.25, log(0.5), -0.2, 0.15, log(0.6))
jobs <- c(lapply(names(models), function(name) list(name, "correlated intercept and slope", X[, 1:2], TRUE, two, 0.3)), list(
  list("binary logit", "independent intercept and slope", X[, 1:2], FALSE, two[c(1, 3)], 0.3),
  list("binary logit", "one slope without an intercept", X[, 2, drop = FALSE], TRUE, log(0.5), 0.1),
  list("binary logit", "three correlated effects", X, TRUE, three, 0.6),
  list("Weibull", "three independent effects", X, FALSE, three[c(1, 3, 6)], 0.6)))
results <- mclapply(jobs, mc.cores = workers, mc.preschedule = FALSE, function(j) {
  m <- models[[j[[1]]]]; Z <- j[[3]]; d <- ncol(Z); e <- entries(d, j[[4]]); V <- grid(d, j[[6]], 6); A <- fixed(m[[1]]); p <- c(start(m), j[[5]])
  f <- function(p) loglik(p, A, Z, m[[2]], groups, m[[1]], e, V, j[[6]]); D <- derivatives(p, A, Z, m[[2]], groups, m[[1]], e, V)
  list(D$G, grad(near(f, p), ones(p)), D$H, hessian(near(f, p), ones(p)))
})
for (j in seq_along(jobs)) {
  r <- results[[j]]; label <- paste0(jobs[[j]][[1]], ", ", jobs[[j]][[2]]); if (inherits(r, "try-error")) stop(label, ": ", r)
  check(paste0(label, ": gradient"), r[[1]], r[[2]], 1e-7); check(paste0(label, ": Hessian"), r[[3]], r[[4]], 1e-6)
}

# The rule for the integral, eq. 50 and 51, against a fine fixed grid.
adaptive <- function(i, X, Z, y, P, model, points = FALSE) {
  d <- ncol(Z); C <- Z[i, , drop = FALSE] %*% P$G; eta <- drop(X[i, , drop = FALSE] %*% P$b); f <- function(V) logJoint(V, i, X, Z, y, P, model)
  v <- numeric(d)
  repeat { q <- model$d(pick(y, i), eta + drop(C %*% v), P$r); N <- diag(d) - t(C) %*% (C * q$ee); s <- solve(N, drop(t(C) %*% q$e) - v); t <- 1
    while (f(rbind(v + t * s)) < f(rbind(v)) - 1e-12) t <- t / 2
    v <- v + t * s; if (sum(abs(s)) < 1e-9) break }
  K <- solve(chol(N)); h <- 0.9 * min(1, 1 / sqrt(max(rowSums((C %*% K)^2)))); used <- 0
  repeat { end <- ceiling(sqrt(60) * 1.6 / h)
    place <- function(o) sweep((grid(d, 1, end) + o) %*% t(K) * h, 2, v, `+`)
    part <- function(o) { L <- f(place(o)); keep <- L > max(L) - 30; used <<- used + sum(keep); c(max(L), sum(exp(L[keep] - max(L)))) }
    a <- part(0); b <- part(0.5); size <- d * log(h) + log(abs(det(K)))
    first <- a[1] + log(a[2]) + size; both <- a[1] + log((a[2] + b[2] * exp(b[1] - a[1])) / 2) + size
    if (abs(both - first) <= 1e-8) return(if (points) rbind(place(0), place(0.5)) else c(both, used)); h <- h / 2 }
}
for (name in c("binary logit", "Poisson", "log-logistic")) for (d in 2:3) {
  m <- models[[name]]; Z <- X[, 1:d]; e <- entries(d, TRUE); step <- c(0.1, 0.2)[d - 1]; V <- grid(d, step, 7)
  P <- read(c(start(m), if (d == 2) two else three), fixed(m[[1]]), m[[1]], e, d)
  own <- sapply(groups, adaptive, fixed(m[[1]]), Z, m[[2]], P, m[[1]])
  L <- sapply(groups, function(i) { L <- logJoint(V, i, fixed(m[[1]]), Z, m[[2]], P, m[[1]]); max(L) + log(sum(exp(L - max(L)))) + d * log(step) })
  check(sprintf("%s, %d effects: rule for the integral (%d to %d points)", name, d, min(own[2, ]), max(own[2, ])), own[1, ], L, 1e-9)
}

# Log-normal durations without censoring: the closed form, with the full covariance of a group.
y <- cbind(models$`log-normal`[[2]][, 1], 1); e <- entries(3, TRUE); P <- read(c(0.3, 0.4, -0.3, log(1.4), three), X, logNormal, e, 3)
closed <- sapply(groups, function(i) { V <- diag(1 / 1.4^2, length(i)) + X[i, , drop = FALSE] %*% tcrossprod(P$G) %*% t(X[i, , drop = FALSE])
  a <- y[i, 1] - drop(X[i, , drop = FALSE] %*% P$b); -0.5 * (length(i) * log(2 * pi) + c(determinant(V)$modulus) + sum(a * solve(V, a))) - sum(y[i, 1]) })
check("log-normal, three effects: rule against the closed form", sapply(groups, function(i) adaptive(i, X, X, y, P, logNormal)[1]), closed, 1e-9)

# Small random effects, eq. 54, and one more effect beside others, eq. 55.
m <- models$`binary logit`; y <- m[[2]]; V <- grid(2, 0.3, 9); Z <- X[, 1:2]; e <- entries(2, TRUE); b <- c(0.3, 0.4, -0.3)
q <- m[[1]]$d(y, drop(X %*% b)); T <- Reduce(`+`, lapply(groups, function(i) { s <- colSums(Z[i, , drop = FALSE] * q$e[i])
  tcrossprod(s) + t(Z[i, , drop = FALSE]) %*% (Z[i, , drop = FALSE] * q$ee[i]) }))
G <- gammaOf(two, e, 2); f <- function(G) sum(sapply(groups, function(i) { L <- logJoint(V, i, X, Z, y, list(b = b, G = G), m[[1]]); max(L) + log(sum(exp(L - max(L)))) + 2 * log(0.3) }))
none <- sum(m[[1]]$l(y, drop(X %*% b))); gain <- function(t) (f(sqrt(t) * G) - none) / t
check("small random effects: gain of the log-likelihood, eq. 54", 2 * gain(1e-4) - gain(2e-4), sum(tcrossprod(G) * T) / 2, 1e-5)
G[2, 2] <- 0; base <- f(G); gain <- function(t) { G[2, 2] <- sqrt(t); (f(G) - base) / t }
slope <- sum(sapply(groups, function(i) { L <- logJoint(V, i, X, Z, y, list(b = b, G = G), m[[1]]); w <- exp(L - max(L)); w <- w / sum(w)
  U <- drop(X[i, , drop = FALSE] %*% b) + Z[i, , drop = FALSE] %*% G %*% t(V)
  sum(w * apply(U, 2, function(u) { q <- m[[1]]$d(y[i], u); sum(Z[i, 2] * q$e)^2 + sum(Z[i, 2]^2 * q$ee) })) }))
check("one more effect beside others: gain, eq. 55", 2 * gain(1e-4) - gain(2e-4), slope / 2, 1e-5)

# Moving the zero of a variable, eq. 56, and what the data cannot tell.
moved <- Z; moved[, 2] <- Z[, 2] - 0.8; G <- gammaOf(two, e, 2); R <- rbind(c(1, 0.8), c(0, 1)); D <- diag(diag(G))
at <- function(Z, G, y. = y, b. = b) sum(sapply(groups, function(i) { L <- logJoint(V, i, X, Z, y., list(b = b., G = G), m[[1]]); max(L) + log(sum(exp(L - max(L)))) + 2 * log(0.3) }))
check("correlated: a new zero changes nothing", at(moved, t(chol(R %*% tcrossprod(G) %*% t(R)))), at(Z, G), 1e-9)
true("independent: a new zero changes the model", abs(at(moved, D) - at(Z, D)) > 1e-3)
site <- cbind(1, c(0, 1, 0, 1, 1, 0, 1)[g]); same <- function(cov) t(chol(rbind(c(0.5, cov), c(cov, 1.1 - 0.5 - 2 * cov))))
check("yes/no variable constant in groups: a correlation cannot be estimated", at(site, same(0.1)), at(site, same(-0.2)), 1e-9)

# Averages over the groups, eq. 57 to 63.
over <- function(f) sum(sapply(-10:9, function(a) integrate(function(v) f(v) * dnorm(v), a, a + 1, rel.tol = 1e-11, abs.tol = 1e-15)$value))
F <- list(logit = list(plogis, dlogis, function(z) dlogis(z) * (1 - 2 * plogis(z)), function(z) dlogis(z) * (1 - 6 * dlogis(z)),
                       function(z) dlogis(z) * (1 - 2 * plogis(z)) * (1 - 12 * dlogis(z))),
          probit = list(pnorm, dnorm, function(z) -z * dnorm(z), function(z) (z^2 - 1) * dnorm(z), function(z) (3 * z - z^3) * dnorm(z)))
e <- entries(2, TRUE); p <- c(0.2, 0.5, two); xs <- c(-1.1, 0.4, 1.7); fine <- grid(2, 0.25, 8)
for (link in names(F)) {
  M <- function(k, eta, s) over(function(v) F[[link]][[k]](eta + s * v))
  parts <- function(p, x) { G <- gammaOf(p[3:5], e, 2); z <- c(1, x); c <- drop(t(G) %*% z); list(eta = p[1] + p[2] * x, G = G, z = z, c = c, s = sqrt(sum(c^2)), g = sum(tcrossprod(G)[2, ] * z)) }
  mean2 <- function(p, x) { q <- parts(p, x); sum(F[[link]][[1]](q$eta + drop(fine %*% q$c)) * exp(-rowSums(fine^2) / 2)) * 0.25^2 / (2 * pi) }
  mean1 <- function(p, x) { q <- parts(p, x); M(1, q$eta, q$s) }
  effect <- function(p, x) { q <- parts(p, x); p[2] * M(2, q$eta, q$s) + q$g * M(3, q$eta, q$s) }
  check(paste0(link, ": one integral does for two effects, eq. 57"), sapply(xs, function(x) mean1(p, x)), sapply(xs, function(x) mean2(p, x)), 1e-9)
  check(paste0(link, ": derivatives of the average probability, eq. 58"),
        sapply(xs, function(x) { q <- parts(p, x); c(M(2, q$eta, q$s) * q$z, M(3, q$eta, q$s) * inner(q$G, e) * q$z[e[, 1]] * q$c[e[, 2]]) }),
        sapply(xs, function(x) grad(near(function(p) mean1(p, x), p), ones(p))), 1e-8)
  check(paste0(link, ": effect of a variable with a random slope, eq. 60"), sapply(xs, function(x) effect(p, x)),
        sapply(xs, function(x) grad(function(x) mean1(p, x), x)), 1e-8)
  check(paste0(link, ": derivatives of that effect, eq. 61"), sapply(xs, function(x) {
    q <- parts(p, x); m <- sapply(2:5, M, q$eta, q$s); a <- inner(q$G, e); half <- a * q$z[e[, 1]] * q$c[e[, 2]]
    turn <- a * ((e[, 1] == 2) * q$c[e[, 2]] + q$G[2, ][e[, 2]] * q$z[e[, 1]])
    c((p[2] * m[2] + q$g * m[3]) * q$z + c(0, m[1]), (p[2] * m[3] + q$g * m[4]) * half + m[2] * turn) }),
    sapply(xs, function(x) grad(near(function(p) effect(p, x), p), ones(p))), 1e-7)
}
shapes <- list(Weibull = list(function(z) exp(-exp(z)), function(z) exp(z - exp(z))), "log-logistic" = list(function(z) plogis(-z), dlogis))
for (name in names(shapes)) {
  G <- shapes[[name]]; shape <- 1.6
  delta <- function(q, x) { c <- drop(t(gammaOf(q, e, 2)) %*% c(1, x)); s <- sqrt(sum(c^2)); uniroot(function(d) over(function(v) G[[1]](shape * (d - s * v))) - 0.5, c(-6, 6), tol = 1e-13)$root }
  mine <- sapply(xs, function(x) { M <- gammaOf(two, e, 2); z <- c(1, x); c <- drop(t(M) %*% z); s <- sqrt(sum(c^2)); d <- delta(two, x)
    w <- function(v) G[[2]](shape * (d - s * v)); over(function(v) v * w(v)) / over(w) / s * inner(M, e) * z[e[, 1]] * c[e[, 2]] })
  check(paste0(name, ": derivatives of the median, eq. 63"), mine, sapply(xs, function(x) grad(near(function(q) delta(q, x), two), ones(two))), 1e-7)
}
d <- log(log(2)) / 1.6; w <- function(s) { G <- shapes$Weibull; f <- function(v) G[[2]](1.6 * (d - s * v)); over(function(v) v * f(v)) / over(f) / s }
check("Weibull: A[v]/s as s goes to 0", w(1e-4), -1.6 * (1 - log(2)), 1e-6)

# Standard deviations and correlations, eq. 52 and 53.
e <- entries(3, TRUE); report <- function(q) { S <- tcrossprod(gammaOf(q, e, 3)); R <- cov2cor(S); c(log(diag(S)) / 2, atanh(R[lower.tri(R)])) }
G <- gammaOf(three, e, 3); S <- tcrossprod(G); R <- cov2cor(S); a <- inner(G, e); s <- sqrt(diag(S)); mine <- NULL
for (k in 1:3) mine <- rbind(mine, (e[, 1] == k) * a * G[k, e[, 2]] / S[k, k])
for (pair in list(c(2, 1), c(3, 1), c(3, 2))) { j <- pair[1]; k <- pair[2]
  D <- (e[, 1] == j) * a * (G[k, e[, 2]] / (s[j] * s[k]) - R[j, k] * G[j, e[, 2]] / S[j, j]) + (e[, 1] == k) * a * (G[j, e[, 2]] / (s[j] * s[k]) - R[j, k] * G[k, e[, 2]] / S[k, k])
  mine <- rbind(mine, D / (1 - R[j, k]^2)) }
check("standard deviations and correlations: derivatives", mine, jacobian(near(report, three), ones(three)), 1e-8)

# Tests on the boundary. The statistic for two correlated effects against none, when the information is a unit matrix, is the
# squared distance from the origin to the projection of a normal matrix on the positive semidefinite ones.
N <- 4e5; a <- rnorm(N); b2 <- rnorm(N) / sqrt(2); c2 <- rnorm(N); r <- sqrt(((a - c2) / 2)^2 + b2^2)
s <- pmax((a + c2) / 2 + r, 0)^2 + pmax((a + c2) / 2 - r, 0)^2; k <- quantile(s, 0.95)
cat(sprintf("     two correlated effects against none, 5%% point: bound (64) gives p = %.3f; an even mixture up to 2 df would give %.3f\n",
            pchisq(k, 3, lower.tail = FALSE), pchisq(k, 1, lower.tail = FALSE) / 2 + pchisq(k, 2, lower.tail = FALSE) / 4))
true("bound (64) is never too small", all(sapply(c(0.8, 0.9, 0.95, 0.99, 0.999), function(q) pchisq(quantile(s, q), 3, lower.tail = FALSE) >= 1 - q)))

# Rabe-Hesketh et al. (2002, p. 16): Poisson with a random intercept and a random slope of visit, epilepsy data.
D <- MASS::epil; visit <- (D$period - 2.5) / 5; b <- log(D$base / 4); t <- as.numeric(D$trt == "progabide"); mid <- function(v) v - mean(v)
X <- cbind(1, mid(b), t, b * t, mid(log(D$age)), visit); X[, 4] <- mid(X[, 4]); X[, 3] <- mid(X[, 3]); Z <- cbind(1, visit)
patients <- split(seq_len(nrow(D)), D$subject); e <- entries(2, TRUE)
# Patients with hundreds of seizures have peaks too narrow for a fixed grid, so the adaptive rule is used.
minus <- function(p) { P <- read(p, X, poisson, e, 2); -sum(sapply(patients, function(i) adaptive(i, X, Z, D$y, P, poisson)[1])) }
start <- c(coef(glm(D$y ~ X - 1, family = stats::poisson)), log(0.5), 0, log(0.7))
slopes <- function(p) -derivatives(p, X, Z, D$y, patients, poisson, e, NULL)$G
spread <- function(f, p, h = 1e-4) do.call(cbind, mclapply(seq_along(p), mc.cores = workers, function(j) { s <- replace(0 * p, j, h); (f(p + s) - f(p - s)) / (2 * h) }))
p <- nlminb(start, minus, function(p) slopes(p), control = list(rel.tol = 1e-13))$par
H <- spread(slopes, p); p <- p - solve(H, slopes(p)); C <- solve((H + t(H)) / 2); G <- gammaOf(p[7:9], e, 2)
second <- function(q) { S <- tcrossprod(gammaOf(q, e, 2)); c(S[1, 1], S[2, 1], S[2, 2]) }; J <- jacobian(second, p[7:9])
mine <- c(p[c(2, 3, 4, 5, 6, 1)], second(p[7:9]), sqrt(diag(C))[c(2, 3, 4, 5, 6, 1)], sqrt(diag(J %*% C[7:9, 7:9] %*% t(J))), -minus(p) )
printed <- c(0.8849558, -0.9295086, 0.3384994, 0.4767799, -0.2664214, 2.100037, 0.25162631, 0.00289385, 0.5314739,
             0.1314142, 0.3928139, 0.1974394, 0.3536353, 0.1646942, 0.2147934, 0.05813468, 0.08872316, 0.22938506, -655.68101)
print(rbind(here = mine, printed = printed)[, 1:9], digits = 5); print(rbind(here = mine, printed = printed)[, 10:19], digits = 5)
off <- abs(mine - printed)
true("Rabe-Hesketh et al.: every estimate but the constant within 0.001", all(off[c(1:5, 7:9)] < 0.001))
true("Rabe-Hesketh et al.: log-likelihood within 0.00002", off[19] < 0.00002)
true("Rabe-Hesketh et al.: standard errors within 0.001, but for the two below", all(off[c(10, 13, 14, 16:18)] < 0.001))
# The printed standard errors of treatment and its interaction are 0.393 and 0.197. lme4 agrees with the equations here.
D$visit <- visit; D$b <- b; D$t <- t
other <- suppressWarnings(lme4::glmer(y ~ b * t + log(age) + visit + (1 + visit | subject), D, family = stats::poisson,
                                      control = lme4::glmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 1e5))))
se <- sqrt(diag(as.matrix(vcov(other))))[c("t", "b:t")]
cat(sprintf("     standard errors of treatment and its interaction: %.4f and %.4f here, %.4f and %.4f in lme4\n", mine[11], mine[12], se[1], se[2]))
true("standard errors of treatment and its interaction: within 0.002 of lme4", all(abs(mine[11:12] - se) < 0.002))

cat(sprintf("\n%d failures\n", failures))
quit(status = failures > 0)
