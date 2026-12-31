# Reference results from R for zero-inflated counts with random intercepts (Docs/Maths.md, section 13). Prints key,value pairs.
#
# The integrals use Gauss-Legendre points on short intervals side by side, where the app searches for the regions that count and
# Python uses one even grid. The probabilities are R's own dpois and dnbinom.
# Usage: validate_zero_inflated_groups.R <data folder> [name of one model]
arguments <- commandArgs(trailingOnly = TRUE)
here <- dirname(sub("--file=", "", grep("^--file=", commandArgs(), value = TRUE)))
source(file.path(here, "helpers.R"))
D <- read.csv(file.path(arguments[1], "schools.csv")); D <- D[order(D$school), ]
D$travel <- relevel(factor(D$travel), "Walk"); D$club <- relevel(factor(D$club), "No")
y <- D$days_absent; offset <- log(D$months); schools <- unique(D$school); group <- match(D$school, schools)
J <- length(schools); n <- length(y); zero <- y == 0
critical <- qnorm(0.975)
at <- data.frame(distance_km = 4, age = 12, travel = factor("Bus", levels(D$travel)), club = factor("Yes", levels(D$club)))

# `parts` intervals between -8.5 and 8.5 with `size` points each.
line <- function(on, parts, size) {
  if (!on) return(list(v = 0, w = 0))
  e <- eigen(local({ m <- matrix(0, size, size); i <- seq_len(size - 1); m[cbind(i, i + 1)] <- m[cbind(i + 1, i)] <- i / sqrt(4 * i^2 - 1); m }), symmetric = TRUE)
  half <- 8.5 / parts; middle <- seq(-8.5 + half, 8.5 - half, length.out = parts)
  v <- as.vector(outer(e$values * half, middle, `+`))
  list(v = v, w = rep(log(2 * e$vectors[1, ]^2 * half), parts) + dnorm(v, log = TRUE))
}
softplus <- function(x) ifelse(x > 0, x + log1p(exp(-x)), log1p(exp(x)))
fine <- line(TRUE, 40, 10)
slopes <- function(f, p) sapply(seq_along(p), function(k) {  # four-point differences; one column for each parameter
  h <- 1e-3 * max(1, abs(p[k])); e <- replace(numeric(length(p)), k, h)
  (8 * (f(p + e) - f(p - e)) - (f(p + 2 * e) - f(p - 2 * e))) / (12 * h) })

likelihood <- function(p, X, Z, nb, on, what = "gradient", rule = c(40, 14)) {
  k <- ncol(X); m <- ncol(Z); q <- as.integer(nb); s <- exp(p[-seq_len(k + m + q)])
  A <- line(on[1], rule[1], 12); B <- line(on[2], if (on[1]) rule[2] else rule[1], 12)
  u <- (if (on[1]) s[1] else 0) * A$v; t <- (if (on[2]) s[length(s)] else 0) * B$v
  eta <- outer(drop(X %*% p[1:k]) + offset, u, `+`); zeta <- outer(drop(Z %*% p[k + 1:m]), t, `+`); mu <- exp(eta)
  if (nb) {
    alpha <- exp(p[k + m + 1]); size <- 1 / alpha
    count <- matrix(dnbinom(y, size = size, mu = mu, log = TRUE), n); d1 <- (y - mu) / (1 + alpha * mu)
    d3 <- -size * (digamma(y + size) - digamma(size) - log1p(alpha * mu) - (y - mu) * alpha / (1 + alpha * mu))
  } else { count <- matrix(dpois(y, mu, log = TRUE), n); d1 <- y - mu; d3 <- 0 * mu }
  rest <- rowsum(-softplus(zeta), group); positive <- rowsum(count * !zero, group)
  value <- 0; first <- second <- third <- numeric(n); byA <- byB <- 0; effects <- matrix(0, J, 2)
  for (j in 1:J) {
    own <- which(group == j & zero)
    heights <- function(a, b) {
      mixed <- lapply(own, function(i) { z <- outer(count[i, a], zeta[i, b], pmax); z + log1p(exp(-abs(outer(count[i, a], zeta[i, b], `-`)))) })
      list(G = Reduce(`+`, mixed, outer(positive[j, a] + A$w[a], rest[j, b] + B$w[b], `+`)), mixed = mixed) }
    # A zero has a probability of at most 1, so points whose other terms are far below a value already seen cannot count.
    low <- max(heights(seq(1, length(u), by = min(9, length(u))), seq(1, length(t), by = min(7, length(t))))$G) - 45
    a <- which(positive[j, ] + A$w + max(B$w) >= low); b <- which(B$w + max(positive[j, ] + A$w) >= low)
    h <- heights(a, b); G <- h$G; mixed <- h$mixed
    top <- max(G); W <- exp(G - top); total <- sum(W); value <- value + top + log(total)
    if (what == "value") next
    W <- W / total; inA <- rowSums(W); inB <- colSums(W); effects[j, ] <- c(sum(inA * u[a]), sum(inB * t[b]))
    if (what == "effects") next
    for (i in which(group == j)) {
      l <- match(i, own)
      if (is.na(l)) { a1 <- inA; b1 <- 0 } else { Q <- exp(count[i, a] - mixed[[l]]) * W; a1 <- rowSums(Q); b1 <- inB - colSums(Q) }
      f <- a1 * d1[i, a]; g <- b1 - inB * plogis(zeta[i, b])
      first[i] <- sum(f); second[i] <- sum(g); third[i] <- sum(a1 * d3[i, a]); byA <- byA + sum(f * u[a]); byB <- byB + sum(g * t[b])
    }
  }
  if (what == "value") return(value)
  if (what == "effects") return(effects)
  list(value = value, gradient = c(crossprod(X, first), crossprod(Z, second), if (nb) sum(third), if (on[1]) byA, if (on[2]) byB))
}

fit <- function(X, Z, nb, on, start) {
  seen <- new.env(); both <- function(p) { if (!identical(seen$p, p)) { seen$p <- p; seen$r <- likelihood(p, X, Z, nb, on) }; seen$r }
  # The climb uses variables with mean 0 and standard deviation 1; p = U q.
  U <- diag(length(start)); first <- 0
  for (M in list(X, Z)) { for (j in seq_len(ncol(M))[-1]) { size <- sd(M[, j]); U[first + j, first + j] <- 1 / size; U[first + 1, first + j] <- -mean(M[, j]) / size }
    first <- first + ncol(M) }
  p <- drop(U %*% optim(solve(U, start), function(q) { v <- both(drop(U %*% q))$value; if (is.finite(v)) -v else 1e10 },
                        function(q) -drop(crossprod(U, both(drop(U %*% q))$gradient)), method = "BFGS", control = list(maxit = 500, reltol = 1e-12, fnscale = n))$par)
  # Newton steps to the top, with one matrix of second derivatives as long as the steps shrink.
  H <- slopes(function(x) likelihood(x, X, Z, nb, on)$gradient, p); H <- (H + t(H)) / 2; last <- Inf
  for (turn in 1:30) {
    step <- solve(H, both(p)$gradient); p <- p - step
    if (max(abs(step)) < 1e-10) break
    if (max(abs(step)) > last / 3) { H <- slopes(function(x) likelihood(x, X, Z, nb, on)$gradient, p); H <- (H + t(H)) / 2 }
    last <- max(abs(step))
  }
  stopifnot(max(eigen(H, symmetric = TRUE)$values) < 0)
  list(p = p, value = likelihood(p, X, Z, nb, on, "value"))
}
averaged <- function(zeta, sigma) if (sigma == 0) plogis(zeta) else drop(matrix(plogis(outer(zeta, sigma * fine$v, `+`)), length(zeta)) %*% exp(fine$w))

report <- function(name, nb, on, zeros) {
  put <- function(key, value) cat(sprintf("%s.%s,%.17g\n", name, key, value), sep = "")
  counts <- ~ distance_km + age + travel; vars <- c("distance_km", "age", "travel")
  X <- model.matrix(counts, D); Z <- if (length(zeros)) model.matrix(reformulate(zeros), D) else matrix(1, n, 1, dimnames = list(NULL, "(Intercept)"))
  own <- c("Constant", vars)[attr(X, "assign") + 1]; zown <- c("Constant", zeros)[(if (length(zeros)) attr(Z, "assign") else 0) + 1]
  label <- function(names) sub("^club", "club=", sub("^travel", "travel=", sub("(Intercept)", "Constant", names, fixed = TRUE)))
  terms <- label(colnames(X)); zterms <- label(colnames(Z)); k <- ncol(X); m <- ncol(Z); q <- as.integer(nb); d <- sum(on)
  start <- c(log(sum(y) / sum(exp(offset))) + 0.5, rep(0, k - 1), -1, rep(0, m - 1), rep(-1, q))
  ordinary <- fit(X, Z, nb, c(FALSE, FALSE), start)
  ends <- lapply(c(0.5, 1.2), function(s) fit(X, Z, nb, on, c(ordinary$p, rep(log(s), d))))
  best <- ends[[which.max(sapply(ends, `[[`, "value"))]]; p <- best$p; value <- best$value
  stopifnot(abs(likelihood(p, X, Z, nb, on, "value", c(60, 20)) - value) < 1e-8)
  V <- solve(-slopes(function(x) likelihood(x, X, Z, nb, on)$gradient, p)); V <- (V + t(V)) / 2; se <- sqrt(diag(V))
  without <- function(columns, zcolumns = integer()) {
    keep <- setdiff(seq_len(k), columns); zkeep <- setdiff(seq_len(m), zcolumns)
    fit(X[, keep, drop = FALSE], Z[, zkeep, drop = FALSE], nb, on, p[c(keep, k + zkeep, if (length(p) > k + m) (k + m + 1):length(p))])$value }
  put("n", n); put("loglik", value); null <- without(2:k); put("loglik.null", null)
  put("aic", -2 * value + 2 * length(p)); put("bic", -2 * value + log(n) * length(p))
  put("overall.stat", 2 * (value - null)); put("overall.p", pchisq(2 * (value - null), k - 1, lower.tail = FALSE))
  i <- 1:k
  put(paste0("coef[", terms, "]"), p[i]); put(paste0("se[", terms, "]"), se[i]); put(paste0("stat[", terms, "]"), p[i] / se[i])
  put(paste0("p[", terms, "]"), 2 * pnorm(-abs(p[i] / se[i])))
  put(paste0("lower[", terms, "]"), p[i] - critical * se[i]); put(paste0("upper[", terms, "]"), p[i] + critical * se[i])
  put(paste0("second.coef[", zterms, "]"), p[k + 1:m]); put(paste0("second.se[", zterms, "]"), se[k + 1:m])
  kinds <- c(if (nb) "overdispersion", if (on[1]) "groupDeviation", if (on[2]) "extraZeroDeviation")
  v <- p[-(1:(k + m))]; s <- se[-(1:(k + m))]
  put(paste0("extra[", kinds, "]"), exp(v)); put(paste0("extra.se[", kinds, "]"), exp(v) * s)
  put(paste0("extra.lower[", kinds, "]"), exp(v - critical * s)); put(paste0("extra.upper[", kinds, "]"), exp(v + critical * s))
  R <- cor(X[, -1])
  for (v in vars) {
    columns <- which(own == v); G <- 2 * (value - without(columns)); i <- columns - 1
    put(paste0("test.stat[", v, "]"), G); put(paste0("test.p[", v, "]"), pchisq(G, length(columns), lower.tail = FALSE))
    put(paste0("vif[", v, "]"), (det(R[i, i, drop = FALSE]) * det(R[-i, -i, drop = FALSE]) / det(R))^(1 / length(i)))
  }
  for (v in zeros) { columns <- which(zown == v); G <- 2 * (value - without(integer(), columns))
    put(paste0("second.test.stat[", v, "]"), G); put(paste0("second.test.p[", v, "]"), pchisq(G, length(columns), lower.tail = FALSE)) }
  G <- 2 * (value - ordinary$value)
  put("extra.stat", G); put("extra.p", if (d == 1) pchisq(G, 1, lower.tail = FALSE) / 2 else pchisq(G, 2, lower.tail = FALSE))
  if (d == 2) for (kind in 1:2) {
    G <- 2 * (value - fit(X, Z, nb, c(kind == 2, kind == 1), p[-(k + m + q + kind)])$value)
    put(paste0("intercept.stat[", c("groupDeviation", "extraZeroDeviation")[kind], "]"), G)
    put(paste0("intercept.p[", c("groupDeviation", "extraZeroDeviation")[kind], "]"), pchisq(G, 1, lower.tail = FALSE) / 2) }
  E <- likelihood(p, X, Z, nb, on, "effects")
  if (on[1]) put(paste0("group[", schools[1:5], "]"), E[1:5, 1]); if (on[2]) put(paste0("group.zeros[", schools[1:5], "]"), E[1:5, 2])
  deviations <- function(p) c(if (on[1]) exp(p[k + m + q + 1]) else 0, if (on[2]) exp(p[length(p)]) else 0)
  average <- function(p, X, Z, offset) { s <- deviations(p)
    exp(drop(X %*% p[1:k]) + offset + s[1]^2 / 2) * (1 - averaged(drop(Z %*% p[k + 1:m]), s[2])) }
  share <- averaged(drop(Z %*% p[k + 1:m]), deviations(p)[2]); put("extra.zeros", mean(share))
  mu <- exp(outer(drop(X %*% p[1:k]) + offset, deviations(p)[1] * fine$v, `+`))
  for (count in 0:3) { f <- matrix(if (nb) dnbinom(count, size = exp(-p[k + m + 1]), mu = mu) else dpois(count, mu), n) %*% exp(fine$w)
    put(paste0("count.share[", count, "]"), mean(share * (count == 0) + (1 - share) * f)) }
  delta <- function(f) { g <- as.numeric(slopes(f, p)); sqrt(sum(g * (V %*% g))) }
  for (v in unique(c(vars, zeros))) for (term in unique(c(terms[own == v], zterms[zown == v]))) {
    f <- if (is.numeric(D[[v]])) function(p) {
      moved <- function(h) { A <- X; B <- Z; A[, own == v] <- A[, own == v] + h; B[, zown == v] <- B[, zown == v] + h; mean(average(p, A, B, offset)) }
      (8 * (moved(1e-3) - moved(-1e-3)) - (moved(2e-3) - moved(-2e-3))) / 12e-3
    } else function(p) {
      A <- X; B <- Z; A[, own == v] <- 0; B[, zown == v] <- 0; C <- A; E <- B; C[, terms == term] <- 1; E[, zterms == term] <- 1
      mean(average(p, C, E, offset) - average(p, A, B, offset)) }
    put(paste0("ame[", term, "]"), f(p)); put(paste0("ame.se[", term, "]"), delta(f))
  }
  x <- model.matrix(counts, at); z <- if (length(zeros)) model.matrix(reformulate(zeros), at) else matrix(1)
  f <- function(p) log(average(p, x, z, log(2))); half <- critical * delta(f)
  put("predict", exp(f(p))); put("predict.lower", exp(f(p) - half)); put("predict.upper", exp(f(p) + half))
}
both <- c("distance_km", "club")
cases <- list(zip.schools.plain = list(FALSE, c(TRUE, FALSE), character()))
for (model in c("zip", "zinb")) for (part in c("count", "zeros", "both"))
  cases[[paste0(model, ".schools.", part)]] <- list(model == "zinb", c(part != "zeros", part != "count"), both)
for (name in if (length(arguments) > 1) arguments[2] else names(cases)) do.call(report, c(list(name), cases[[name]]))
