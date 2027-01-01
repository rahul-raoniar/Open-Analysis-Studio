# The negative binomial-Lindley distribution for many rows and draws at once (Docs/Maths.md, section 19). Read by validate_slopes.R and validate_random.R.
#
# A negative binomial is a Poisson averaged over a gamma variable g. The average over the Lindley variable is taken first, where it has a closed
# form, and that over g by the trapezoidal rule in log g. The app integrates over the Lindley variable, and Python by Gauss-Legendre points.
# For each count, the logarithm and its two derivatives are kept as cubic splines over the index, for the last few values of log alpha.
low <- -20; high <- 12; places <- seq(low, high, by = 0.025); theta <- sqrt(2); kept <- list()
# What all counts share at these indices: the points in log g, and the Poisson-Lindley part.
common <- function(eta, log.alpha, most) {
  size <- exp(-log.alpha); h <- min(0.07, 0.35 / sqrt(size)); u <- seq(-(40 + high) / min(size, 1), log((60 + 4 * most) / min(size, 1) + 3), by = h)
  odds <- outer(exp(eta) / theta, exp(u)); rest <- 1 / (1 + odds); w <- log(h) + size * log(size) - lgamma(size) + size * (u - exp(u))
  list(share = log(odds) + log(rest), base = log(rest) - log1p(theta) + rep(w, each = length(eta)), rest = rest, odds = odds * rest, byAlpha = -size * (log(size) + 1 - digamma(size) + u - exp(u))) }
# One count: the log-probability and its derivatives in the index and in log alpha.
exact <- function(y, eta, log.alpha, a = common(eta, log.alpha, y)) {
  inner <- theta + (y + 1) * a$rest; l <- y * a$share + a$base + log(inner); top <- l[cbind(seq_along(eta), max.col(l, "first"))]; p <- exp(l - top); total <- rowSums(p)
  cbind(top + log(total), rowSums(p * (y * a$rest - a$odds * (1 + (y + 1) * a$rest / inner))) / total, drop(p %*% a$byAlpha) / total) }
splines <- function(y, log.alpha) {
  key <- sprintf("%.17g", log.alpha); if (is.null(kept[[key]])) { if (length(kept) > 7) kept <<- list(); kept[[key]] <<- list(shared = common(places, log.alpha, 1000)) }
  name <- paste0("y", y); if (is.null(kept[[key]][[name]])) { a <- exact(y, places, log.alpha, kept[[key]]$shared); kept[[key]][[name]] <<- lapply(1:3, function(j) splinefun(places, a[, j])) }
  kept[[key]][[name]] }
# Beyond the table the logarithm is a straight line in the index. Only trial steps get there.
functions <- function(y, eta, log.alpha, columns) {
  y <- rep(y, length.out = length(eta)); inner <- pmin(pmax(eta, low), high); result <- matrix(NA_real_, length(eta), 3)
  if (!is.finite(log.alpha) || abs(log.alpha) > 6) return(result)
  for (count in unique(y)) { own <- which(y == count); f <- splines(count, log.alpha); for (j in columns) result[own, j] <- f[[j]](inner[own])
    if (1 %in% columns && any(inner[own] != eta[own])) result[own, 1] <- result[own, 1] + (eta[own] - inner[own]) * f[[2]](inner[own]) }
  result }
negativeBinomialLindley <- list(extra = 1,
  l = function(y, eta, r) { v <- functions(y, eta, r, 1)[, 1]; v[is.na(v)] <- -Inf; v },
  d = function(y, eta, r) { a <- functions(y, eta, r, 2:3); list(e = a[, 2], r = a[, 3, drop = FALSE]) })
