# Reference results from R for Conway-Maxwell-Poisson counts with random slopes (Docs/Maths.md, section 17). Prints key,value pairs.
#
# The integral over the random effects of a group uses products of Gauss-Hermite points, placed by their mean and covariance given
# the data of the group (Naylor & Smith, 1982). The app divides space into boxes and Python uses even grids. The distribution is summed
# term by term for a fine row of means at the exact dispersion, with cubic splines between them.
# Usage: validate_cmp_slopes.R <data folder> [name of one model]
arguments <- commandArgs(trailingOnly = TRUE)
D <- read.csv(file.path(arguments[1], "kitchens.csv")); D <- D[order(D$kitchen), ]
D$helper <- relevel(factor(D$helper), "No")
offset <- log(D$days); kitchens <- unique(D$kitchen); group <- match(D$kitchen, kitchens); J <- length(kitchens); n <- nrow(D)
critical <- qnorm(0.975); at <- data.frame(demand_score = 1.2, helper = factor("Yes", levels(D$helper)))
# Outcome, variables of the dispersion, columns with random effects (1 is the constant), correlated or not.
cases <- list(cmp.kitchens.meals = list("meals", character(), 1:2, TRUE), cmp.kitchens.spills = list("spills", character(), 1:2, TRUE),
              cmp.kitchens.independent = list("meals", character(), 1:2, FALSE), cmp.kitchens.slope = list("spills", character(), 2L, TRUE),
              hcmp.kitchens.meals = list("meals", "helper", 1:2, TRUE), cmp.kitchens.three = list("spills", character(), 1:3, FALSE))

LF <- lfactorial(0:20000); low <- -10; high <- 6.5
places <- seq(low, high, by = 0.01); pieces <- split(places, (seq_along(places) - 1) %/% 60)
seen <- new.env()
# log lambda, log Z, V, C and L for a row of log means at one dispersion.
summed <- function(eta, nu, name) {
  mu <- exp(eta); top <- ceiling(max(mu) + 14 * sqrt(max(mu) / min(1, nu)) + (nu < 0.4) * 25 * max(mu) + 60); t <- seen[[name]]
  repeat {
    k <- 0:(top - 1); f <- LF[1:top]; base <- -nu * f
    sums <- function(t) { a <- base + outer(k, t); m <- a[cbind(max.col(t(a), "first"), seq_along(t))]; p <- exp(a - rep(m, each = top)); s <- colSums(p); list(Z = m + log(s), p = p / rep(s, each = top)) }
    bisect <- is.null(t)
    for (attempt in 1:2) {
      if (bisect) { a <- rep(-30, length(mu)); b <- pmin(nu * log(mu + 2) + 3, nu * log(top / 3) + (nu >= 1) * 1e3)
        for (i in 1:40) { t <- (a + b) / 2; big <- colSums(sums(t)$p * k) > mu; b[big] <- t[big]; a[!big] <- t[!big] } }
      for (i in 1:60) { r <- sums(t); m <- colSums(r$p * k); v <- colSums(r$p * k^2) - m^2; if (max(abs(m / mu - 1)) < 3e-14) break
        new <- t + pmax(-0.5, pmin(0.5, (mu - m) / v)); if (all(new == t)) break; t <- new }
      if (isTRUE(max(abs(m / mu - 1)) < 1e-11)) break
      bisect <- TRUE }
    stopifnot(max(abs(m / mu - 1)) < 1e-11)
    if (max(r$p[top, ]) < 1e-16) break
    top <- 2 * top }
  assign(name, t, envir = seen); L <- colSums(r$p * f)
  cbind(t, r$Z, colSums(r$p * outer(k, m, `-`)^2), colSums(r$p * outer(k, m, `-`) * f), L) }
last <- new.env()
table <- function(nu, which) {  # the five functions as splines
  key <- paste(which); if (identical(last[[key]]$nu, nu)) return(last[[key]]$f)
  all <- do.call(rbind, lapply(seq_along(pieces), function(i) summed(pieces[[i]], nu, paste(which, i))))
  f <- lapply(1:5, function(j) splinefun(places, all[, j])); assign(key, list(nu = nu, f = f), envir = last); f }

slopes <- function(f, p, size = 1e-3) sapply(seq_along(p), function(k) {  # four-point differences; one column for each parameter
  h <- size * max(1, abs(p[k])); e <- replace(numeric(length(p)), k, h)
  (8 * (f(p + e) - f(p - e)) - (f(p + 2 * e) - f(p - 2 * e))) / (12 * h) })
hermite <- function(size) {  # points and weights for the standard normal density
  m <- matrix(0, size, size); i <- seq_len(size - 1); m[cbind(i, i + 1)] <- m[cbind(i + 1, i)] <- sqrt(i)
  e <- eigen(m, symmetric = TRUE); list(v = e$values, w = 2 * log(abs(e$vectors[1, ]))) }
entries <- function(d, correlated) {  # rows and columns of the triangular matrix, row by row
  if (d == 0) return(matrix(0L, 0, 2))
  e <- do.call(rbind, lapply(seq_len(d), function(i) cbind(i, seq_len(i)))); if (correlated) e else e[e[, 1] == e[, 2], , drop = FALSE] }
sizes <- function(e, s) ifelse(e[, 1] == e[, 2], log(s), 0)

# A model: its matrices, and where its points lie at present. Without Z it is the Poisson model.
build <- function(y, X, Z, inside, correlated) { m <- new.env(); m$y <- y; m$X <- X; m$Z <- Z; m$inside <- inside; m$d <- length(inside)
  m$e <- entries(m$d, correlated); m$z <- if (is.null(Z)) 0 else ncol(Z); m$head <- ncol(X) + m$z; m$V <- NULL; m }
factor_ <- function(m, p) { L <- matrix(0, m$d, m$d); r <- p[-seq_len(m$head)]; L[m$e] <- ifelse(m$e[, 1] == m$e[, 2], exp(r), r); L }
place <- function(m, middle, roots, size) {  # V[[k]]: coordinate k for each group and point; w: logarithms of the weights
  if (m$d == 0) { m$V <- list(); m$w <- matrix(0, J, 1); return(invisible()) }
  h <- hermite(size); points <- as.matrix(expand.grid(rep(list(h$v), m$d))); logs <- rowSums(as.matrix(expand.grid(rep(list(h$w), m$d))))
  keep <- logs > -60; points <- points[keep, , drop = FALSE]; logs <- logs[keep]
  m$V <- lapply(seq_len(m$d), function(k) middle[, k] + matrix(roots[, k, ], J) %*% t(points))
  m$w <- outer(apply(roots, 1, function(r) sum(log(diag(matrix(r, m$d))))), logs + rowSums(points^2) / 2, `+`) - Reduce(`+`, lapply(m$V, `^`, 2)) / 2 }
settle <- function(m, p, rounds, size) {
  if (m$d == 0) return(place(m))
  if (is.null(m$V)) place(m, matrix(0, J, m$d), aperm(array(diag(m$d), c(m$d, m$d, J)), c(3, 1, 2)), size)
  for (round in seq_len(rounds)) {
    P <- likelihood(m, p, "weights"); middle <- matrix(sapply(m$V, function(v) rowSums(P * v)), J); roots <- second <- array(0, c(J, m$d, m$d))
    for (a in seq_len(m$d)) for (b in seq_len(m$d)) second[, a, b] <- rowSums(P * (m$V[[a]] - middle[, a]) * (m$V[[b]] - middle[, b]))
    for (j in 1:J) roots[j, , ] <- t(chol(matrix(second[j, , ], m$d) * 1.1 + diag(1e-6, m$d)))
    place(m, middle, roots, size) } }
likelihood <- function(m, p, what = "gradient") {
  k <- ncol(m$X); L <- factor_(m, p); y <- m$y; l <- lfactorial(y); U <- m$X[, m$inside, drop = FALSE]
  eta <- matrix(drop(m$X %*% p[1:k]) + offset, n, ncol(m$w)); if (m$d) { W <- U %*% L; for (c in seq_len(m$d)) eta <- eta + W[, c] * m$V[[c]][group, , drop = FALSE] }
  if (m$z) {
    zeta <- drop(m$Z %*% p[k + 1:m$z]); if (max(abs(zeta)) > 3 || !all(is.finite(eta))) return(if (what == "value") -Inf else list(value = -Inf, gradient = 0 * p))
    inner <- pmin(pmax(eta, low), high); t <- Z <- V <- C <- E <- eta; kinds <- sort(unique(zeta))
    for (i in seq_along(kinds)) { rows <- zeta == kinds[i]; f <- table(exp(kinds[i]), i); x <- inner[rows, , drop = FALSE]
      t[rows, ] <- f[[1]](x); Z[rows, ] <- f[[2]](x); if (what == "gradient") { V[rows, ] <- f[[3]](x); C[rows, ] <- f[[4]](x); E[rows, ] <- f[[5]](x) } }
    small <- eta < low; t[small] <- eta[small]; Z[small] <- V[small] <- exp(eta[small]); C[small] <- E[small] <- 0  # Poisson with almost no counts
    r <- y * t - Z - exp(zeta) * l; r[eta > high] <- -1e4
  } else r <- matrix(dpois(y, exp(pmin(eta, 600)), log = TRUE), n)
  G <- rowsum(r, group) + m$w; top <- apply(G, 1, max); P <- exp(G - top); total <- rowSums(P)
  if (what == "value") return(sum(top + log(total)))
  P <- P / total
  if (what == "weights") return(P)
  if (what == "effects") return(matrix(sapply(m$V, function(v) rowSums(P * v)), J) %*% t(L))
  P <- P[group, , drop = FALSE]; gap <- y - exp(if (m$z) inner else eta)
  first <- if (m$z) P * gap * exp(inner) / V else P * gap
  own <- if (m$d) apply(m$e, 1, function(x) sum(U[, x[1]] * rowSums(first * m$V[[x[2]]][group, , drop = FALSE])) * (if (x[1] == x[2]) L[x[1], x[1]] else 1))
  list(value = sum(top + log(total)), gradient = unname(c(crossprod(m$X, rowSums(first)), if (m$z) crossprod(m$Z, exp(zeta) * rowSums(P * (gap * C / V - (l - E)))), own))) }

rough <- c(11, 11, 9); fine <- c(50, 34, 22)
fit <- function(m, starts) {
  U <- diag(length(starts[[1]])); first <- 0                  # variables with mean 0 and standard deviation 1; p = U q
  for (M in if (m$z) list(m$X, m$Z) else list(m$X)) { for (j in seq_len(ncol(M))[-1]) { s <- sd(M[, j]); U[first + j, first + j] <- 1 / s; U[first + 1, first + j] <- -mean(M[, j]) / s }
    first <- first + ncol(M) }
  climb <- function(p) {
    for (turn in 1:12) { settle(m, p, 2, rough[max(m$d, 1)]); kept <- new.env()
      both <- function(q) { if (!identical(kept$q, q)) { kept$q <- q; kept$r <- likelihood(m, drop(U %*% q)) }; kept$r }
      new <- drop(U %*% nlminb(solve(U, p), function(q) { v <- both(q)$value; if (is.finite(v)) -v else 1e10 }, function(q) -drop(crossprod(U, both(q)$gradient)),
                               control = list(step.max = 0.5, rel.tol = 1e-11))$par)
      done <- max(abs(new - p)) < 1e-4; p <- new; if (done) break }
    H <- slopes(function(x) likelihood(m, x)$gradient, p); list(p = p, value = likelihood(m, p, "value"), H = (H + t(H)) / 2) }
  ends <- lapply(starts, climb); best <- ends[[which.max(sapply(ends, `[[`, "value"))]]; p <- best$p; settle(m, p, 2, fine[max(m$d, 1)])
  for (turn in 1:30) { step <- solve(best$H, likelihood(m, p)$gradient); p <- p - step; if (max(abs(step)) < 1e-10) break }
  stopifnot(max(abs(step)) < 1e-9, max(eigen(best$H, symmetric = TRUE)$values) < 0)
  list(p = p, value = likelihood(m, p, "value")) }
# The p-value when `effects` standard deviations and `others` other parameters are removed.
mixture <- function(g, others, effects) { tail <- function(df) if (df == 0) 0 else pchisq(g, df, lower.tail = FALSE)
  if (effects == 1) (tail(others) + tail(others + 1)) / 2 else tail(others + effects) }

report <- function(name, outcome, second, inside, correlated) {
  put <- function(key, value) cat(sprintf("%s.%s,%.17g\n", name, key, value), sep = "")
  y <- D[[outcome]]; vars <- c("demand_score", "helper"); formula <- ~ demand_score + helper; X <- model.matrix(formula, D); k <- 3; own <- c("Constant", vars)
  Z <- if (length(second)) model.matrix(reformulate(second), D) else matrix(1, n, 1); r <- ncol(Z); terms <- c("Constant", "demand_score", "helper=Yes"); d <- length(inside)
  ordinary <- fit(build(y, X, Z, integer(), TRUE), list(c(log(sum(y) / sum(exp(offset))), 0, 0, rep(0, r))))
  m <- build(y, X, Z, inside, correlated); best <- fit(m, lapply(c(0.3, 0.7), function(s) c(ordinary$p, sizes(m$e, s)))); p <- best$p; value <- best$value
  second_ <- slopes(function(x) likelihood(m, x)$gradient, p); V <- solve(-(second_ + t(second_)) / 2); se <- sqrt(diag(V))
  settle(m, p, 1, fine[d] + c(14, 8, 4)[d]); stopifnot(abs(likelihood(m, p, "value") - value) < 1e-8); settle(m, p, 1, fine[d]); S <- function(p) { L <- factor_(m, p); L %*% t(L) }
  without <- function(columns = integer(), zcolumns = integer(), gone = integer(), isPoisson = FALSE) {
    keep <- setdiff(1:k, columns); zkeep <- setdiff(1:r, zcolumns); left <- setdiff(inside, c(columns, gone)); e <- entries(length(left), correlated)
    s <- if (length(left)) { i <- match(left, inside); K <- t(chol(S(p)[i, i, drop = FALSE])); ifelse(e[, 1] == e[, 2], log(K[e]), K[e]) }
    fit(build(y, X[, keep, drop = FALSE], if (!isPoisson) Z[, zkeep, drop = FALSE], match(left, keep), correlated), list(c(p[keep], if (!isPoisson) p[k + zkeep], s)))$value }
  removed <- function(columns) c(sum(inside %in% columns), nrow(m$e) - nrow(entries(sum(!inside %in% columns), correlated)))
  compare <- function(key, tag, G, columns, fixed) { x <- removed(columns); put(paste0(key, "stat", tag), G)
    put(paste0(key, "p", tag), if (x[1]) mixture(G, fixed + x[2] - x[1], x[1]) else pchisq(G, fixed, lower.tail = FALSE)) }
  put("n", n); put("loglik", value); null <- without(2:k); put("loglik.null", null)
  put("aic", -2 * value + 2 * length(p)); put("bic", -2 * value + log(n) * length(p)); compare("overall.", "", 2 * (value - null), 2:k, k - 1)
  for (j in 1:k) { z <- p[j] / se[j]; put(paste0(c("coef", "se", "stat", "p", "lower", "upper"), "[", terms[j], "]"), c(p[j], se[j], z, 2 * pnorm(-abs(z)), p[j] - critical * se[j], p[j] + critical * se[j])) }
  if (length(second)) { put(paste0("second.coef[", c("Constant", "helper=Yes"), "]"), p[k + 1:r]); put(paste0("second.se[", c("Constant", "helper=Yes"), "]"), se[k + 1:r]) }
  delta <- function(f) { g <- as.numeric(slopes(f, p, 1e-4)); sqrt(sum(g * (V %*% g))) }
  spread <- function(key, f, change, by) { s <- delta(f); v <- f(p); put(paste0("extra", c("", ".se", ".lower", ".upper"), "[", key, "]"), c(change(v), s * by(v), change(v - critical * s), change(v + critical * s))) }
  if (!length(second)) spread("cmpDispersion", function(p) p[k + 1], exp, exp)
  for (a in seq_len(d)) { spread(if (inside[a] == 1) "groupDeviation" else paste("sd", terms[inside[a]]), function(p) log(S(p)[a, a]) / 2, exp, exp)
    if (correlated) for (b in seq_len(a - 1)) spread(sprintf("cor %s;%s", if (inside[b] == 1) "intercept" else terms[inside[b]], terms[inside[a]]),
      function(p) atanh(S(p)[a, b] / sqrt(S(p)[a, a] * S(p)[b, b])), tanh, function(x) 1 - tanh(x)^2) }
  for (j in 2:k) { compare("test.", paste0("[", own[j], "]"), 2 * (value - without(j)), j, 1)
    if (j %in% inside) compare("slope.", paste0("[", own[j], "]"), 2 * (value - without(gone = j)), j, 0)
    put(paste0("vif[", own[j], "]"), 1 / (1 - cor(X[, 2], X[, 3])^2)) }
  G <- 2 * (value - ordinary$value); put("extra.stat", G); put("extra.p", mixture(G, nrow(m$e) - d, d))
  if (length(second)) { G <- 2 * (value - without(zcolumns = 2)); put("second.test.stat[helper]", G); put("second.test.p[helper]", pchisq(G, 1, lower.tail = FALSE)) } else G <- 2 * (value - without(isPoisson = TRUE))
  put("intercept.stat[cmpDispersion]", G); put("intercept.p[cmpDispersion]", pchisq(G, 1, lower.tail = FALSE))
  E <- likelihood(m, p, "effects")
  for (a in seq_len(d)) { j <- inside[a]; if (j > 1) put(paste0("slope.positive[", terms[j], "]"), pnorm(p[j] / sqrt(S(p)[a, a])))
    put(if (j == 1) paste0("group[", kitchens[1:5], "]") else paste0("slope.group[", terms[j], ";", kitchens[1:5], "]"), E[1:5, a] + (if (j == 1) 0 else p[j])) }
  # The shares of rows with 0 to 3, over a normal index with this row's own spread.
  wide <- sqrt(rowSums((X[, inside, drop = FALSE] %*% factor_(m, p))^2)); eta <- drop(X %*% p[1:k]) + offset; zeta <- drop(Z %*% p[k + 1:r]); h <- hermite(60); kinds <- sort(unique(zeta))
  few <- rowSums(sapply(seq_along(kinds), function(i) { rows <- zeta == kinds[i]; f <- table(exp(kinds[i]), i); x <- pmin(pmax(eta[rows] + outer(wide[rows], h$v), low), high)
    sapply(0:3, function(c) sum(matrix(exp(c * f[[1]](x) - f[[2]](x) - exp(kinds[i]) * lfactorial(c)), nrow(x)) %*% exp(h$w))) })) / n
  put(paste0("count.share[", 0:3, "]"), few)
  average <- function(p, X, offset) exp(drop(X %*% p[1:k]) + offset + rowSums((X[, inside, drop = FALSE] %*% factor_(m, p))^2) / 2)
  effects <- list(function(p) { h <- 1e-3; g <- function(by) { A <- X; A[, 2] <- A[, 2] + by; mean(average(p, A, offset)) }; (8 * (g(h) - g(-h)) - (g(2 * h) - g(-2 * h))) / (12 * h) },
                  function(p) { A <- B <- X; A[, 3] <- 0; B[, 3] <- 1; mean(average(p, B, offset) - average(p, A, offset)) })
  for (j in 2:k) { put(paste0("ame[", terms[j], "]"), effects[[j - 1]](p)); put(paste0("ame.se[", terms[j], "]"), delta(effects[[j - 1]])) }
  f <- function(p) log(average(p, model.matrix(formula, at), log(2))); half <- critical * delta(f)
  put("predict", exp(f(p))); put("predict.lower", exp(f(p) - half)); put("predict.upper", exp(f(p) + half))
}
for (name in if (length(arguments) > 1) arguments[2] else names(cases)) do.call(report, c(list(name), cases[[name]]))
