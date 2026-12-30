# Numerical checks of section 11 of Docs/Maths.md: multinomial logit with random intercepts and slopes by group. Needs numDeriv.
#
# The log-likelihood is written straight from eq. 127 and 128 as a plain sum over a fixed, fine grid of v, and differentiated by
# numDeriv. The formulas of the notes are written separately and compared with it. The last part fits the movie critics data
# printed by Hartzel, Agresti & Caffo (2001) and compares the results with their Table 2.
# The script fails if anything differs by more than the tolerance.
library(numDeriv)
library(parallel)
set.seed(127)
failures <- 0
check <- function(name, a, b, tolerance) {
  worst <- max(abs(a - b) / pmax(1, abs(b)))
  if (!(worst <= tolerance)) failures <<- failures + 1
  cat(sprintf("%s %-92s largest difference %.1e\n", if (worst <= tolerance) "ok  " else "FAIL", name, worst))
}
near <- function(f, p) function(d) f(p + d - 1)
ones <- function(p) rep(1, length(p))
workers <- max(1, min(3, detectCores() - 2))
square <- function(d, step, end) as.matrix(expand.grid(rep(list(seq(-end, end, by = step)), d)))

# A model: X, the outcome y = 0 ... C - 1, the groups, the pairs (category, column) and whether they are correlated.
# p holds the coefficients of category 1, 2, ..., then Gamma row by row, with the logarithm of its diagonal.
entries <- function(M) do.call(rbind, lapply(seq_len(nrow(M$pairs)), function(k) cbind(k, if (M$correlated) seq_len(k) else k)))
unpack <- function(p, M) { q <- ncol(M$X); e <- entries(M); d <- nrow(M$pairs); v <- p[q * (M$C - 1) + seq_len(nrow(e))]; G <- matrix(0, d, d)
  G[e] <- ifelse(e[, 1] == e[, 2], exp(v), v); list(B = matrix(p[seq_len(q * (M$C - 1))], q), G = G, e = e) }
logsum <- function(a) max(a) + log(sum(exp(a - max(a))))

# Eq. 127: the rows of A = Z Gamma for one row of data, with 0 for the base.
loads <- function(x, M, G) { A <- matrix(0, M$C, nrow(G)); for (k in seq_len(nrow(M$pairs))) { c <- M$pairs[k, 1] + 1; A[c, ] <- A[c, ] + x[M$pairs[k, 2]] * G[k, ] }; A }
# Eq. 111 for one row, at every point of V: a matrix with one column for each category.
logshares <- function(p, M, x, V) { P <- unpack(p, M); eta <- sweep(V %*% t(loads(x, M, P$G)), 2, c(0, x %*% P$B), `+`)
  top <- do.call(pmax, as.data.frame(eta)); eta - top - log(rowSums(exp(eta - top))) }
inner <- function(p, M, rows, V) { g <- -rowSums(V^2) / 2 - ncol(V) / 2 * log(2 * pi); for (i in rows) g <- g + logshares(p, M, M$X[i, ], V)[, M$y[i] + 1]; g }
loglik <- function(p, M, V, step) sum(sapply(M$groups, function(rows) logsum(inner(p, M, rows, V)))) + length(M$groups) * ncol(V) * log(step)

# Eq. 129 with 49.
derivatives <- function(p, M, V) {
  P <- unpack(p, M); q <- ncol(M$X); n <- length(p); free <- q * (M$C - 1); e <- P$e; k <- e[, 1]; m <- e[, 2]; diagonal <- c(rep(FALSE, free), k == m)
  category <- c(rep(seq_len(M$C - 1), each = q), M$pairs[k, 1]); column <- c(rep(seq_len(q), M$C - 1), M$pairs[k, 2]); G <- numeric(n); H <- matrix(0, n, n)
  scale <- ifelse(k == m, diag(P$G)[k], 1); moves <- cbind(matrix(1, nrow(V), free), sweep(V[, m, drop = FALSE], 2, scale, `*`))
  for (rows in M$groups) {
    g <- inner(p, M, rows, V); w <- exp(g - logsum(g)); s <- matrix(0, nrow(V), n); h <- matrix(0, n, n)
    for (i in rows) { S <- exp(logshares(p, M, M$X[i, ], V)); O <- sweep(moves, 2, M$X[i, column], `*`)
      pull <- sweep(-S[, category + 1], 2, M$y[i] == category, `+`) * O; mean <- S[, category + 1] * O; bar <- sapply(seq_len(n), function(a) mean[, a])
      s <- s + pull; h <- h + crossprod(bar, w * bar) - outer(category, category, `==`) * crossprod(O, w * mean) }
    average <- colSums(w * s); G <- G + average; H <- H + h + diag(diagonal * average, n) + crossprod(s, w * s) - tcrossprod(average)
  }
  list(G = G, H = H)
}

# Hartzel, Agresti & Caffo (2001), Table 1 (p. 96): ratings of 93 movies by four critics. 1 = pro, 2 = mixed, 3 = con.
# Lines: Lyons, then Siskel. Columns: Medved, then Ebert.
counts <- c(15,2,0, 2,0,0, 8,0,2,  0,3,0, 2,3,0, 3,2,1,  1,0,1, 1,2,1, 1,1,2,  2,0,0, 2,1,0, 0,1,0,  1,1,0, 0,1,0, 0,1,0,  1,0,0, 0,0,0, 0,1,1,
            3,1,1, 0,0,0, 4,1,0,  0,0,1, 0,0,0, 1,3,0,  0,0,1, 2,1,0, 2,2,4)
cells <- expand.grid(ebert = 1:3, medved = 1:3, siskel = 1:3, lyons = 1:3); check("movies in Table 1", sum(counts), 93, 0)
used <- which(counts > 0); ratings <- as.matrix(cells[used, c("siskel", "ebert", "lyons", "medved")]); times <- counts[used]
# "Mixed" is the base, so that the two intercepts are log(pro/mixed) and log(con/mixed), minus their log(mixed/con).
C2 <- list(X = cbind(1, rbind(diag(3), 0))[rep(1:4, length(used)), ], C = 3, y = c(1, 0, 2)[t(ratings)], groups = split(seq_len(4 * length(used)), rep(seq_along(used), each = 4)), pairs = rbind(c(1, 1), c(2, 1)))
fineV <- square(2, 0.4, 7.2)
critics <- function(correlated) { M <- C2; M$correlated <- correlated; from <- c(rep(0, 8), log(1.2), if (correlated) 0.3, log(1.2))
  value <- function(p) -sum(times * sapply(M$groups, function(rows) logsum(inner(p, M, rows, fineV)) + 2 * log(0.4)))
  fit <- optim(from, value, method = "BFGS", control = list(reltol = 1e-13, maxit = 500)); p <- fit$par; se <- sqrt(diag(solve(hessian(value, p)))); G <- tcrossprod(unpack(p, M)$G)
  list(b = c(p[2], -p[6], p[3], -p[7], p[4], -p[8]), se = se[c(2, 6, 3, 7, 4, 8)], sd = sqrt(diag(G)), r = -cov2cor(G)[1, 2], G2 = 2 * (sum(times * log(times / 93)) + fit$value), logL = -fit$value) }
jobs <- lapply(c(TRUE, FALSE), function(t) mcparallel(critics(t)))

g <- rep(1:6, c(1, 2, 4, 5, 3, 6)); n <- length(g); groups <- split(seq_len(n), g)
X <- cbind(1, rnorm(n), rbinom(n, 1, 0.5)); y3 <- rep_len(c(0, 1, 2, 1, 0, 2, 2), n); y4 <- rep_len(c(3, 0, 1, 2, 1), n)
model <- function(C, y, pairs, correlated, x = X, by = groups) list(X = x, C = C, y = y, groups = by, pairs = pairs, correlated = correlated)
runs <- list(
  "3 categories, two intercepts, correlated" = model(3, y3, rbind(c(1, 1), c(2, 1)), TRUE),
  "3 categories, two intercepts, independent" = model(3, y3, rbind(c(1, 1), c(2, 1)), FALSE),
  "3 categories, a slope alone" = model(3, y3, rbind(c(2, 2)), TRUE),
  "3 categories, intercept and slope of one category, correlated" = model(3, y3, rbind(c(2, 1), c(2, 2)), TRUE),
  "3 categories, two intercepts and a slope, correlated" = model(3, y3, rbind(c(1, 1), c(1, 2), c(2, 1)), TRUE),
  "4 categories, three intercepts, correlated" = model(4, y4, rbind(c(1, 1), c(2, 1), c(3, 1)), TRUE),
  "4 categories, three effects, independent" = model(4, y4, rbind(c(1, 1), c(2, 3), c(3, 2)), FALSE))
start <- function(M) { e <- entries(M); c(rep_len(c(0.3, -0.5, 0.2, -0.4, -0.7, 0.6), ncol(M$X) * (M$C - 1)), ifelse(e[, 1] == e[, 2], log(0.6) + 0.1 * e[, 1], -0.3 + 0.15 * e[, 1])) }
steps <- c(0.2, 0.3, 0.5)
results <- mclapply(runs, function(M) { d <- nrow(M$pairs); V <- square(d, steps[d], c(8, 7, 6)[d]); p <- start(M)
  list(d = derivatives(p, M, V), G = grad(near(function(p) loglik(p, M, V, steps[d]), p), ones(p)), H = jacobian(function(p) derivatives(p, M, V)$G, p, method.args = list(r = 4))) },
  mc.cores = workers, mc.preschedule = FALSE)
for (r in names(runs)) {
  check(paste0("(129) with (49), gradient, ", r), results[[r]]$d$G, results[[r]]$G, 1e-7)
  check(paste0("(129) with (49), Hessian, ", r), results[[r]]$d$H, results[[r]]$H, 1e-7)
}

# Eq. 130, 131 and 51: the points of one group.
rule <- function(p, M, rows, halvings = 0) {
  P <- unpack(p, M); d <- ncol(P$G); A <- lapply(rows, function(i) loads(M$X[i, ], M, P$G)); v <- numeric(d)
  shape <- function(v) { N <- diag(d); s <- -v; for (j in seq_along(rows)) { S <- exp(logshares(p, M, M$X[rows[j], ], matrix(v, 1))); a <- A[[j]]
    s <- s + a[M$y[rows[j]] + 1, ] - drop(S %*% a); for (c in 2:M$C) for (m in seq_len(c - 1)) N <- N + S[c] * S[m] * tcrossprod(a[c, ] - a[m, ]) }; list(s = s, N = N) }
  for (t in 1:100) { q <- shape(v); step <- solve(q$N, q$s); size <- 1; while (inner(p, M, rows, matrix(v + size * step, 1)) < inner(p, M, rows, matrix(v, 1)) - 1e-10 && size > 1e-8) size <- size / 2
    v <- v + size * step; if (max(abs(step)) < 1e-11) break }
  N <- shape(v)$N; K <- t(chol(solve(N))); widest <- 0
  for (a in A) for (c in 2:M$C) for (m in seq_len(c - 1)) widest <- max(widest, sqrt(sum((t(K) %*% (a[c, ] - a[m, ]))^2)))
  h <- 0.9 * min(1, 1 / widest) / 2^halvings; end <- ceiling(9 / h); sums <- sapply(c(0, 0.5), function(o) logsum(inner(p, M, rows, sweep((square(d, 1, end) + o) %*% t(K) * h, 2, v, `+`))))
  c(one = sums[1], both = logsum(sums) - log(2)) + d * log(h) + log(abs(det(K)))
}
curve <- function(v, p, M, rows) inner(p, M, rows, matrix(v, 1))
M <- runs[[5]]; p <- start(M); at <- c(0.3, -0.5, 0.8); P <- unpack(p, M); N <- diag(3)
for (i in groups[[4]]) { S <- exp(logshares(p, M, X[i, ], matrix(at, 1))); a <- loads(X[i, ], M, P$G); for (c in 2:3) for (m in seq_len(c - 1)) N <- N + S[c] * S[m] * tcrossprod(a[c, ] - a[m, ]) }
check("(130) minus the second derivatives of G", N, -hessian(curve, at, p = p, M = M, rows = groups[[4]]), 1e-6)
for (r in names(runs)[c(1, 4, 5, 6)]) { M <- runs[[r]]; d <- nrow(M$pairs); p <- start(M); step <- c(0, 0.15, 0.25)[d]
  check(paste0("(131) with (51) against a fixed grid, ", r), sum(sapply(groups, function(rows) rule(p, M, rows)["both"])), loglik(p, M, square(d, step, 8), step), 1e-9) }

# Smaller models inside this one.
expit <- function(t) 1 / (1 + exp(-t))
M <- model(2, as.numeric(y3 > 0), rbind(c(1, 1), c(1, 2)), TRUE); p <- start(M); V <- square(2, 0.3, 7); P <- unpack(p, M)
direct <- sum(sapply(groups, function(rows) { a <- 0; for (i in rows) { t <- sum(X[i, ] * p[1:3]) + drop(V %*% t(P$G) %*% X[i, 1:2]); a <- a + log(if (M$y[i] == 1) expit(t) else expit(-t)) }
  log(sum(exp(a) * dnorm(V[, 1]) * dnorm(V[, 2])) * 0.09) }))
check("two categories are the binary logit of section 3", loglik(p, M, V, 0.3), direct, 1e-12)
ordinary <- function(b, M) sum(log(sapply(seq_len(n), function(i) { u <- exp(c(0, M$X[i, ] %*% matrix(b, ncol(M$X)))); u[M$y[i] + 1] / sum(u) })))
M <- runs[[1]]; p <- start(M); p[c(7, 9)] <- -30; p[8] <- 0
check("sigma = 0 is the ordinary multinomial logit", loglik(p, M, V, 0.3), ordinary(p[1:6], M), 1e-11)

# Eq. 132: a small covariance, and one random effect too many.
M <- runs[[5]]; b <- start(M)[1:6]; T <- matrix(0, 3, 3); z <- function(i) X[i, M$pairs[, 2]]; to <- M$pairs[, 1]
for (rows in groups) { s <- numeric(3); H <- matrix(0, 3, 3)
  for (i in rows) { u <- exp(c(0, X[i, ] %*% matrix(b, 3))); S <- (u / sum(u))[to + 1]; s <- s + ((y3[i] == to) - S) * z(i); H <- H - (outer(to, to, `==`) * S - tcrossprod(S)) * tcrossprod(z(i)) }
  T <- T + tcrossprod(s) + H }
root <- matrix(c(1, 0.5, -0.4, 0, 0.8, 0.3, 0, 0, 0.6), 3); V <- square(3, 0.5, 8.5)
small <- function(e) { G <- sqrt(e) * root; q <- entries(M); v <- G[q]; loglik(c(b, ifelse(q[, 1] == q[, 2], log(abs(v)), v)), M, V, 0.5) }
rise <- function(e) (small(e) - ordinary(b, M)) / e
check("(132) a small covariance", (4 * rise(1e-4) - rise(4e-4)) / 3, sum(diag(tcrossprod(root) %*% T)) / 2, 1e-5)
p <- start(M); last <- length(p); p[last] <- -30; base <- loglik(p, M, V, 0.5); P <- unpack(p, M); extra <- 0
for (rows in groups) { g <- inner(p, M, rows, V); w <- exp(g - logsum(g)); s <- 0; H <- 0
  for (i in rows) { S <- exp(logshares(p, M, X[i, ], V))[, to[3] + 1]; s <- s + ((y3[i] == to[3]) - S) * z(i)[3]; H <- H - S * (1 - S) * z(i)[3]^2 }
  extra <- extra + sum(w * (s^2 + H)) }
gain <- function(e) { p[last] <- log(e); (loglik(p, M, V, 0.5) - base) / e^2 }
check("(132) one random effect too many", (4 * gain(0.02) - gain(0.04)) / 3, extra / 2, 1e-5)

# Eq. 114 with this likelihood: category 2 as the base in place of category 0. The rule (131) gives the same step.
M <- runs[[1]]; p <- start(M); P <- unpack(p, M); D <- rbind(c(0, -1), c(1, -1)); root <- t(chol(D %*% tcrossprod(P$G) %*% t(D)))
other <- M; other$y <- c(1, 2, 0)[y3 + 1]; moved <- c(P$B %*% t(D), log(root[1, 1]), root[2, 1], log(root[2, 2])); V <- square(2, 0.15, 8)
check("(114) correlated intercepts: another base gives the same log-likelihood", loglik(moved, other, V, 0.15), loglik(p, M, V, 0.15), 1e-11)
alone <- runs[[2]]; q <- start(alone); cut <- D %*% diag(exp(2 * q[7:8])) %*% t(D); swapped <- other; swapped$correlated <- FALSE
check("(114) independent intercepts: it changes (1 = yes)", as.numeric(abs(loglik(c(matrix(q[1:6], 3) %*% t(D), log(diag(cut)) / 2), swapped, V, 0.15) - loglik(q, alone, V, 0.15)) > 1e-3), 1, 0)

# Eq. 134: averages over new groups, and (118) to (120) with these points in place of the draws.
M <- runs[[5]]; p <- start(M); x <- c(1, 0.8, 0.3); h <- 0.45; V <- square(3, h, 6.75); weight <- exp(-rowSums(V^2) / 2) * (h / sqrt(2 * pi))^3
probability <- function(p, x) colSums(weight * exp(logshares(p, M, x, V)))
A <- loads(x, M, unpack(p, M)$G); R <- tcrossprod(A)[2:3, 2:3]; L <- t(chol(R)); fine <- square(2, 0.1, 8); centre <- drop(x %*% unpack(p, M)$B)
u <- exp(cbind(0, sweep(fine %*% t(L), 2, centre, `+`))); direct <- colSums(u / rowSums(u) * dnorm(fine[, 1]) * dnorm(fine[, 2])) * 0.01
check("(134) against the normal distribution of the two indices themselves", probability(p, x), direct, 1e-9)
effect <- function(p, x, j) { P <- unpack(p, M); S <- exp(logshares(p, M, x, V)); beta <- cbind(0, matrix(P$B[j, ], nrow(V), 2, byrow = TRUE)); move <- V %*% t(P$G)
  for (k in which(M$pairs[, 2] == j)) beta[, to[k] + 1] <- beta[, to[k] + 1] + move[, k]; list(value = colSums(weight * S * (beta - rowSums(S * beta))), S = S, beta = beta) }
check("(119) averaged, effect of a variable with a random slope", effect(p, x, 2)$value, drop(jacobian(function(v) probability(p, replace(x, 2, v)), x[2])), 1e-8)
slopes <- function(p, x, j) { P <- unpack(p, M); e <- P$e; f <- effect(p, x, j); n <- length(p); category <- c(rep(1:2, each = 3), to[e[, 1]]); column <- c(rep(1:3, 2), M$pairs[e[, 1], 2])
  own <- cbind(matrix(1, nrow(V), 6), sweep(V[, e[, 2]], 2, ifelse(e[, 1] == e[, 2], diag(P$G)[e[, 1]], 1), `*`)); first <- second <- matrix(0, 3, n); mean <- rowSums(f$S * f$beta)
  for (a in seq_len(n)) { O <- outer(own[, a] * x[column[a]], 0:2 == category[a]); dP <- f$S * (O - rowSums(f$S * O)); dB <- outer(own[, a] * (column[a] == j), 0:2 == category[a])
    first[, a] <- colSums(weight * dP); second[, a] <- colSums(weight * (dP * (f$beta - mean) + f$S * (dB - rowSums(f$S * dB) - rowSums(f$beta * dP)))) }
  list(first, second) }
F <- slopes(p, x, 2)
check("(118) averaged, derivatives of the probabilities", F[[1]], jacobian(function(p) probability(p, x), p), 1e-8)
check("(120) averaged, derivatives of the effect", F[[2]], jacobian(function(p) effect(p, x, 2)$value, p), 1e-8)

# Eq. 133: no group has rows both in {2, 3} and in {0, 1}. The best fit for a given common variance keeps rising.
part <- rep(c(0, 1), 6); by <- rep(1:12, each = 5); mixed <- ifelse(rep(part, each = 5) == 1, rep_len(c(2, 3, 3), 60), rep_len(c(0, 1, 0, 0), 60))
S <- list(X = matrix(1, 60, 1), C = 4, y = mixed, groups = split(1:60, by), pairs = rbind(c(2, 1), c(3, 1)), correlated = TRUE); V <- square(2, 0.1, 6)
best <- sapply(c(1, 2, 4), function(s) optim(c(-1, 0, 0.4), function(b) -loglik(c(b, log(s), s, log(0.3)), S, V, 0.1), control = list(reltol = 1e-9))$value)
check("(133) the log-likelihood keeps rising with the shared spread (1 = yes)", as.numeric(all(diff(-best) > 0)), 1, 0)

# The fits of the critics data started above.
fits <- mccollect(jobs)
printed <- list(list(b = c(0.095, 0.965, 0.081, 1.806, 1.002, 0.194), se = c(0.439, 0.460, 0.433, 0.499, 0.477, 0.493), sd = c(1.41, 1.45), r = -0.39, G2 = 72.0),
                list(b = c(0.144, 0.958, 0.163, 1.790, 1.002, 0.246), se = c(0.427, 0.450, 0.418, 0.489, 0.466, 0.481), sd = c(1.24, 1.27), r = 0, G2 = 72.7))
for (k in 1:2) { name <- c("correlated", "independent")[k]; f <- fits[[k]]; t <- printed[[k]]
  cat(sprintf("     Table 2, %s: coefficients %s; se %s; SD %s; correlation %.3f; G2 %.2f; log L %.5f\n", name, paste(sprintf("%.4f", f$b), collapse = " "), paste(sprintf("%.4f", f$se), collapse = " "), paste(sprintf("%.3f", f$sd), collapse = " "), f$r, f$G2, f$logL))
  check(paste("Table 2,", name, "effects, coefficients (printed with 3 decimals)"), f$b, t$b, 0.0011); check(paste("Table 2,", name, "effects, standard errors"), f$se, t$se, 0.0011)
  if (k == 2) check("Table 2, independent effects, standard deviations (2 decimals)", f$sd, t$sd, 0.0051)
  # Correlated effects: up to 0.007 from the printed values, more than rounding explains. multinomial_effects.py finds the same as this script.
  else { cat("note Table 2, correlated effects: standard deviations 1.41 and 1.45 and correlation -0.39 in print\n")
    check("Table 2, correlated effects, standard deviations and correlation against multinomial_effects.py", c(f$sd, f$r), c(1.41673, 1.45339, -0.39600), 2e-5) }
  # G2 is not equal to the printed value. multinomial_effects.py finds the same log-likelihoods in another way.
  cat(sprintf("note Table 2, %s effects: G2 is %.1f here and %.1f in print\n", name, f$G2, t$G2))
  check(paste("Table 2,", name, "effects, log-likelihood against multinomial_effects.py"), f$logL, c(-355.15897, -356.01226)[k], 1e-7) }

cat(failures, "failed\n")
quit(status = failures > 0)
