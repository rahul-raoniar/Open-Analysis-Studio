# The Conway-Maxwell-Poisson distribution for many means and dispersions at once (Docs/Maths.md, sections 14 and 18). Read by validate_random.R.
#
# log lambda, log Z, V, C and L are summed term by term for a fine row of log means at Chebyshev points of log nu. Between the points of
# log nu they are polynomials, and between the means cubic splines.
LF <- lfactorial(0:60000); low <- -10; high <- 6; range <- c(-1.9, 1.8); size <- 48
places <- seq(low, high, by = 0.005); pieces <- split(places, (seq_along(places) - 1) %/% 60)
summed <- function(eta, nu) {
  mu <- exp(eta); top <- ceiling(max(mu) + 14 * sqrt(max(mu) / min(1, nu)) + (nu < 0.4) * 25 * max(mu) + 60)
  repeat {
    k <- 0:(top - 1); f <- LF[1:top]; base <- -nu * f
    sums <- function(t) { a <- base + outer(k, t); m <- a[cbind(max.col(t(a), "first"), seq_along(t))]; p <- exp(a - rep(m, each = top)); s <- colSums(p); list(Z = m + log(s), p = p / rep(s, each = top)) }
    a <- rep(-30, length(mu)); b <- pmin(nu * log(mu + 2) + 3, nu * log(top / 3) + (nu >= 1) * 1e3)
    for (i in 1:25) { t <- (a + b) / 2; big <- colSums(sums(t)$p * k) > mu; b[big] <- t[big]; a[!big] <- t[!big] }
    for (i in 1:60) { r <- sums(t); m <- colSums(r$p * k); v <- colSums(r$p * k^2) - m^2; if (max(abs(m / mu - 1)) < 3e-14) break
      new <- t + pmax(-0.5, pmin(0.5, (mu - m) / v)); if (all(new == t)) break; t <- new }
    stopifnot(max(abs(m / mu - 1)) < 1e-11); if (max(r$p[top, ]) < 1e-16) break
    top <- 2 * top }
  L <- colSums(r$p * f); cbind(t, r$Z, colSums(r$p * outer(k, m, `-`)^2), colSums(r$p * outer(k, m, `-`) * f), L) }
whole <- function(nu) do.call(rbind, lapply(pieces, summed, nu))
nodes <- cos(pi * (seq_len(size) - 0.5) / size); middle <- mean(range); half <- diff(range) / 2
built <- parallel::mclapply(exp(middle + half * nodes), whole, mc.cores = max(2, parallel::detectCores() - 4))
stopifnot(all(sapply(built, is.matrix))); values <- sapply(built, as.vector)
terms <- values %*% sapply(seq_len(size) - 1, function(k) (if (k) 2 else 1) / size * cos(pi * k * (seq_len(size) - 0.5) / size))
at <- function(zeta) matrix(terms %*% cos((seq_len(size) - 1) * acos((zeta - middle) / half)), ncol = 5)
for (zeta in c(-1.7, 0.03, 1.55)) { exact <- whole(exp(zeta)); error <- max(abs(at(zeta) - exact) / pmax(1, abs(exact))); stopifnot(error < 1e-10) }
kept <- list()
splines <- function(zeta) {  # those of the last few dispersions stay
  key <- sprintf("%.17g", zeta); if (is.null(kept[[key]])) { a <- at(zeta); if (length(kept) > 7) kept <<- list(); kept[[key]] <<- lapply(1:5, function(j) splinefun(places, a[, j])) }
  kept[[key]] }
# The functions `which` for every row and draw. Beyond the largest mean no draw matters.
functions <- function(eta, zeta, which) {
  inner <- pmin(pmax(eta, low), high); result <- matrix(NA_real_, length(eta), 5)
  for (one in unique(zeta)) if (is.finite(one) && one >= range[1] && one <= range[2]) { own <- zeta == one; f <- splines(one); for (j in which) result[own, j] <- f[[j]](inner[own]) }
  small <- eta < low; if (any(small)) { result[small, 1] <- eta[small]; result[small, 2:3] <- exp(eta[small]); result[small, 4:5] <- 0 }  # Poisson with almost no counts
  result }
l <- function(y, eta, zeta) { a <- functions(eta, zeta, 1:2); v <- y * a[, 1] - a[, 2] - exp(zeta) * lfactorial(y); v[eta > high] <- -1e4; v[is.na(v)] <- -Inf; v }
d <- function(y, eta, zeta) {
  a <- functions(eta, zeta, 3:5); far <- eta > high; mu <- exp(eta); gap <- ifelse(far, 0, y - mu); nu <- exp(zeta)
  list(e = gap * mu / a[, 3], z = nu * (gap * a[, 4] / a[, 3] - ifelse(far, 0, lfactorial(y) - a[, 5])), bend = pmin(mu^2 / a[, 3], pmax(1, nu) * mu)) }
