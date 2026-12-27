# Numerical checks of section 7 of Docs/Maths.md: multinomial logit with random parameters. Needs numDeriv.
#
# The simulated log-likelihood is written as a plain sum over the draws, straight from eq. 83, 110 and 111, and
# differentiated by numDeriv. The formulas of the notes are written separately and compared with it.
# The script fails if they differ by more than the tolerance.
library(numDeriv)
library(parallel)
set.seed(71)
failures <- 0
check <- function(name, a, b, tolerance) {
  worst <- max(abs(a - b) / pmax(1, abs(b)))
  if (!(worst <= tolerance)) failures <<- failures + 1
  cat(sprintf("%s %-84s largest difference %.1e\n", if (worst <= tolerance) "ok  " else "FAIL", name, worst))
}
near <- function(f, p) function(d) f(p + d - 1)
ones <- function(p) rep(1, length(p))
workers <- max(1, min(4, detectCores() - 2))
source(file.path(dirname(sub("--file=", "", grep("^--file=", commandArgs(), value = TRUE))), "rows.R"))

halton <- function(t, p) { value <- 0; place <- 1 / p; while (any(t > 0)) { value <- value + (t %% p) * place; t <- t %/% p; place <- place / p }; value }
primes <- c(2, 3, 5, 7, 11)
transform <- list(
  normal = qnorm, lognormal = qnorm, uniform = function(u) sqrt(3) * (2 * u - 1),
  triangular = function(u) sqrt(6) * ifelse(u < 0.5, sqrt(2 * u) - 1, 1 - sqrt(2 * (1 - u))))
drawsOf <- function(units, R, kinds) array(sapply(seq_along(kinds), function(k) transform[[kinds[k]]](halton(100 + seq_len(units * R), primes[k]))), c(R, units, length(kinds)))

# A model: X, the outcome y = 0 ... C - 1, the units, the random pairs (category, column), their distributions, their signs, and
# whether the normal and lognormal ones are correlated. p holds the coefficients of category 1, 2, ..., then Gamma row by row.
entries <- function(M) { K <- nrow(M$pairs); tied <- M$correlated & M$kinds %in% c("normal", "lognormal")
  do.call(rbind, lapply(seq_len(K), function(k) cbind(k, Filter(function(l) l == k || tied[k] && tied[l], seq_len(k))))) }
unpack <- function(p, M) { q <- ncol(M$X); e <- entries(M); K <- nrow(M$pairs); v <- p[q * (M$C - 1) + seq_len(nrow(e))]; G <- matrix(0, K, K)
  G[e] <- ifelse(e[, 1] == e[, 2], exp(v), v); list(B = matrix(p[seq_len(q * (M$C - 1))], q), G = G, e = e) }
softmax <- function(eta) { u <- exp(eta - apply(eta, 1, max)); u / rowSums(u) }

# The indices of row i for all draws of its unit, one column for each category.
indices <- function(p, M, x, w) {
  P <- unpack(p, M); eta <- matrix(c(0, x %*% P$B), nrow(w), M$C, byrow = TRUE)
  move <- w %*% t(P$G)
  for (k in seq_len(nrow(M$pairs))) { c <- M$pairs[k, 1]; j <- M$pairs[k, 2]; centre <- P$B[j, c]
    beta <- if (M$kinds[k] == "lognormal") M$signs[k] * exp(centre + move[, k]) else centre + move[, k]
    eta[, c + 1] <- eta[, c + 1] + x[j] * (beta - centre) }
  eta
}
loglik <- function(p, M, W) sum(sapply(seq_along(M$units), function(u) { g <- 0; w <- matrix(W[, u, ], dim(W)[1])
  for (i in M$units[[u]]) { eta <- indices(p, M, M$X[i, ], w); top <- apply(eta, 1, max); g <- g + eta[, M$y[i] + 1] - top - log(rowSums(exp(eta - top))) }
  max(g) + log(mean(exp(g - max(g)))) }))

# Eq. 106: the coefficients by category and column for one draw, the first derivatives of the C - 1 indices, and the second ones.
pieces <- function(p, M, w) {
  P <- unpack(p, M); q <- ncol(M$X); n <- length(p); K <- nrow(M$pairs); a <- drop(P$G %*% w); B <- P$B; A <- matrix(1, q, M$C - 1); own <- matrix(0, q, M$C - 1)
  for (k in seq_len(K)) { c <- M$pairs[k, 1]; j <- M$pairs[k, 2]
    if (M$kinds[k] == "lognormal") { B[j, c] <- M$signs[k] * exp(B[j, c] + a[k]); A[j, c] <- own[j, c] <- B[j, c] } else B[j, c] <- B[j, c] + a[k] }
  category <- c(rep(seq_len(M$C - 1), each = q), M$pairs[P$e[, 1], 1]); column <- c(rep(seq_len(q), M$C - 1), M$pairs[P$e[, 1], 2])
  diagonal <- c(rep(FALSE, q * (M$C - 1)), P$e[, 1] == P$e[, 2])
  move <- c(rep(1, q * (M$C - 1)), ifelse(P$e[, 1] == P$e[, 2], diag(P$G)[P$e[, 1]], 1) * w[P$e[, 2]]); at <- cbind(column, category)
  same <- outer(category, category, `==`) & outer(column, column, `==`)
  list(B = cbind(0, B), category = category, column = column, first = A[at] * move,
       second = same * (outer(move, move) * own[at] + diag(diagonal * A[at] * move, n)))
}

# Eq. 84, 89 and 113.
derivatives <- function(p, M, W) {
  n <- length(p); G <- numeric(n); H <- matrix(0, n, n)
  for (u in seq_along(M$units)) {
    R <- dim(W)[1]; g <- numeric(R); s <- matrix(0, R, n); h <- array(0, c(R, n, n))
    for (d in seq_len(R)) { Q <- pieces(p, M, W[d, u, ]); a <- numeric(n); N <- matrix(0, n, n)
      for (i in M$units[[u]]) { x <- M$X[i, ]; P <- drop(softmax(matrix(x %*% Q$B, 1))); g[d] <- g[d] + log(P[M$y[i] + 1])
        w <- x[Q$column] * Q$first; pc <- P[Q$category + 1]; pull <- (M$y[i] == Q$category) - pc
        a <- a + pull * w; N <- N + pull * x[Q$column] * Q$second - outer(Q$category, Q$category, `==`) * pc * outer(w, w) + outer(pc * w, pc * w) }
      s[d, ] <- a; h[d, , ] <- N }
    weight <- exp(g - max(g)); weight <- weight / sum(weight); mean <- colSums(weight * s)
    G <- G + mean; H <- H + apply(weight * h, 2:3, sum) + crossprod(s, weight * s) - tcrossprod(mean)
  }
  list(G = G, H = H)
}

g <- rep(1:7, c(1, 2, 3, 4, 5, 3, 6)); n <- length(g); single <- as.list(seq_len(n)); panel <- split(seq_len(n), g)
X <- cbind(1, rnorm(n), rbinom(n, 1, 0.5)); y3 <- rep_len(c(0, 1, 2, 1, 0, 2, 2), n); y4 <- rep_len(c(3, 0, 1, 2, 1), n)
model <- function(C, y, units, pairs, kinds, correlated) list(X = X, C = C, y = y, units = units, pairs = pairs, kinds = kinds, correlated = correlated,
                                                             signs = ifelse(seq_along(kinds) == length(kinds), -1, 1))
mixed <- c("normal", "lognormal", "uniform", "triangular"); pairs3 <- rbind(c(1, 1), c(1, 2), c(2, 2), c(2, 3)); pairs4 <- rbind(c(1, 1), c(2, 1), c(2, 2), c(3, 2))
runs <- list(
  "3 categories, single rows, independent" = model(3, y3, single, pairs3, mixed, FALSE),
  "3 categories, panel, independent" = model(3, y3, panel, pairs3, mixed, FALSE),
  "3 categories, panel, correlated" = model(3, y3, panel, pairs3, c("normal", "lognormal", "uniform", "lognormal"), TRUE),
  "4 categories, single rows, correlated" = model(4, y4, single, pairs4, c("normal", "normal", "lognormal", "lognormal"), TRUE),
  "4 categories, panel, correlated" = model(4, y4, panel, pairs4, c("normal", "normal", "normal", "lognormal"), TRUE),
  "2 categories, panel, correlated" = model(2, as.numeric(y3 > 0), panel, rbind(c(1, 1), c(1, 2)), c("normal", "lognormal"), TRUE))
start <- function(M) { e <- entries(M); c(rep_len(c(0.3, -0.5, 0.2, -0.4, -0.7, 0.6), ncol(M$X) * (M$C - 1)), ifelse(e[, 1] == e[, 2], log(0.6), -0.2 + 0.15 * e[, 1])) }
results <- mclapply(runs, function(M) { W <- drawsOf(length(M$units), 25, M$kinds); p <- start(M)
  list(d = derivatives(p, M, W), G = grad(near(function(p) loglik(p, M, W), p), ones(p)), H = jacobian(function(p) derivatives(p, M, W)$G, p)) },
  mc.cores = workers, mc.preschedule = FALSE)
for (r in names(runs)) {
  check(paste0("(113) with (89), gradient, ", r), results[[r]]$d$G, results[[r]]$G, 1e-7)
  check(paste0("(113) with (89), Hessian, ", r), results[[r]]$d$H, results[[r]]$H, 1e-7)
}

# Smaller models inside this one.
M <- runs[[6]]; W <- drawsOf(7, 25, M$kinds); p <- start(M); logit <- binary("logit"); P <- unpack(p, M)
direct <- sum(sapply(1:7, function(u) { a <- W[, u, ] %*% t(P$G); t <- 0
  for (i in panel[[u]]) t <- t + logit$l(rep(M$y[i], 25), sum(X[i, ] * p[1:3]) + a[, 1] + X[i, 2] * (-exp(p[2] + a[, 2]) - p[2]), NULL)
  log(mean(exp(t))) }))
check("two categories are the binary logit of section 6, with the same draws", loglik(p, M, W), direct, 1e-13)
M <- runs[[2]]; M$kinds[2] <- "normal"; W <- drawsOf(7, 25, M$kinds); p <- start(M); p[7:10] <- -Inf; log3 <- log(softmax(cbind(0, X %*% matrix(p[1:6], 3))))
check("(113) every sigma = 0 is the ordinary multinomial logit", loglik(p, M, W), sum(log3[cbind(1:n, y3 + 1)]), 1e-13)
M <- runs[[5]]; W <- drawsOf(7, 25, M$kinds); p <- start(M); e <- entries(M); p[9 + which(e[, 1] != e[, 2])] <- 0; own <- M; own$correlated <- FALSE
check("gamma = 0 is the independent model with the same draws", loglik(p, M, W), loglik(p[c(1:9, 9 + which(e[, 1] == e[, 2]))], own, W), 1e-13)

# Single rows and two normal coefficients leave a double integral, here on a fixed grid.
N <- 300; XX <- cbind(1, rnorm(N)); grid <- as.matrix(expand.grid(seq(-8, 8, 0.1), seq(-8, 8, 0.1))); weight <- dnorm(grid[, 1]) * dnorm(grid[, 2]) * 0.01
exactShares <- function(x, B, G) { a <- grid %*% t(G) * x[2]; weight %*% softmax(cbind(0, sum(x * B[, 1]) + a[, 1], sum(x * B[, 2]) + a[, 2])) }
B <- matrix(c(0.3, 0.6, -0.2, -0.4), 2); G <- matrix(c(0.9, 0.4, 0, 0.7), 2); shares <- t(apply(XX, 1, exactShares, B, G))
yy <- apply(shares, 1, function(p) sample(0:2, 1, prob = p)); exact <- sum(log(shares[cbind(1:N, yy + 1)]))
S <- list(X = XX, C = 3, y = yy, units = as.list(1:N), pairs = rbind(c(1, 2), c(2, 2)), kinds = c("normal", "normal"), correlated = TRUE, signs = c(1, 1))
theta <- c(B, log(0.9), 0.4, log(0.7))
check("(83) single rows, 500 draws, against the exact integral", loglik(theta, S, drawsOf(N, 500, S$kinds)), exact, 1e-3)
check("(83) the same with 5,000 draws", loglik(theta, S, drawsOf(N, 5000, S$kinds)), exact, 1e-4)

# Eq. 114: category 2 as the base in place of category 0.
D <- rbind(c(0, -1), c(1, -1)); moved <- t(chol(D %*% G %*% t(G) %*% t(D)))
again <- t(apply(XX[1:50, ], 1, exactShares, B %*% t(D), moved))
check("(114) correlated: another base gives the same probabilities", again[, c(2, 3, 1)], shares[1:50, ], 1e-10)
free <- t(apply(XX[1:50, ], 1, exactShares, B, diag(c(0.9, 0.7)))); cut <- D %*% diag(c(0.9, 0.7)^2) %*% t(D)
other <- t(apply(XX[1:50, ], 1, exactShares, B %*% t(D), diag(sqrt(diag(cut)))))[, c(2, 3, 1)]
check("(114) independent: with the same variances and no covariance they change (1 = yes)", as.numeric(max(abs(other - free)) > 1e-3), 1, 0)

# Eq. 118 to 120, over the draws.
M <- runs[[3]]; w <- matrix(drawsOf(1, 400, M$kinds), 400); p <- start(M); x <- c(1, 0.8, 0.3)
probability <- function(p, x) colMeans(softmax(indices(p, M, x, w)))
slope <- function(p, x, j) rowMeans(apply(w, 1, function(v) { Q <- pieces(p, M, v); P <- drop(softmax(matrix(x %*% Q$B, 1))); P * (Q$B[j, ] - sum(P * Q$B[j, ])) }))
formulas <- function(p, x, j) { total <- list(0, 0)
  for (r in seq_len(nrow(w))) { Q <- pieces(p, M, w[r, ]); P <- drop(softmax(matrix(x %*% Q$B, 1))); C <- M$C
    O <- t(sapply(0:(C - 1), function(c) (Q$category == c) * x[Q$column] * Q$first)); dB <- t(sapply(0:(C - 1), function(c) (Q$category == c & Q$column == j) * Q$first))
    dP <- P * sweep(O, 2, colSums(P * O)); beta <- Q$B[j, ]; mean <- sum(P * beta)
    total[[1]] <- total[[1]] + dP; total[[2]] <- total[[2]] + dP * (beta - mean) + P * sweep(dB, 2, colSums(P * dB) + colSums(beta * dP)) }
  lapply(total, `/`, nrow(w)) }
F <- formulas(p, x, 2)
check("(118) derivatives of averaged probabilities", F[[1]], jacobian(function(p) probability(p, x), p), 1e-8)
check("(119) effect of a variable with random coefficients", slope(p, x, 2), drop(jacobian(function(v) probability(p, replace(x, 2, v)), x[2])), 1e-8)
check("(120) its derivatives", F[[2]], jacobian(function(p) slope(p, x, 2), p), 1e-8)

# Eq. 116: large random constants without a panel turn the model into a probit. The probit is one integral after conditioning.
fine <- as.matrix(expand.grid(seq(-6, 6, 0.01), seq(-6, 6, 0.01))); heavy <- dnorm(fine[, 1]) * dnorm(fine[, 2]) * 1e-4; centre <- c(0.3, -0.2); a <- sweep(fine %*% t(G), 2, centre, `+`)
large <- function(s) { u <- s * a; top <- pmax(0, u[, 1], u[, 2]); sum(heavy * exp(u[, 1] - top) / (exp(-top) + exp(u[, 1] - top) + exp(u[, 2] - top))) }
probit <- integrate(function(v) { one <- centre[1] + G[1, 1] * v; ifelse(one > 0, pnorm((one - centre[2] - G[2, 1] * v) / G[2, 2]), 0) * dnorm(v) }, -centre[1] / G[1, 1], 9, rel.tol = 1e-10)$value
gap <- abs(c(large(10), large(20), large(40)) - probit)
check("(116) 40 times the size: the share of category 1 against a probit", probit + gap[3], probit, 1e-3)
check("(116) the gap shrinks each time the size doubles (1 = yes)", as.numeric(all(diff(gap) < 0)), 1, 0)

cat(failures, "failed\n")
quit(status = failures > 0)
