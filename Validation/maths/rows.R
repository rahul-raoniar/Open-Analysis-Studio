# The rows of sections 1 and 2 of Docs/Maths.md, shared by random_intercept_rows.R and random_slopes.R.
#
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

binary <- function(link) list(
  extra = 0,
  l = function(y, eta, r) { z <- (2 * y - 1) * eta; if (link == "logit") plogis(z, log.p = TRUE) else pnorm(z, log.p = TRUE) },
  d = function(y, eta, r) {
    q <- 2 * y - 1; z <- q * eta
    if (link == "logit") return(list(e = q * plogis(-z), ee = -dlogis(eta)))
    m <- exp(dnorm(z, log = TRUE) - pnorm(z, log.p = TRUE))
    list(e = q * m, ee = -m * (m + z))
  })
