# Reference fits of distributions from R. Every density and distribution function is written here from its definition or with base R.
# Prints key,value pairs. Usage: Rscript validate_distributions.R <data folder> [distribution...]
suppressPackageStartupMessages(library(numDeriv))
data <- read.csv(file.path(commandArgs(TRUE)[1], "distributions.csv"))
out <- function(key, value) cat(key, ",", format(value, digits = 17), "\n", sep = "")
softplus <- function(x) ifelse(x > 0, x + log1p(exp(-x)), log1p(exp(x)))
logit_tails <- function(z) list(plogis(z), plogis(-z))
normal_tails <- function(z) list(pnorm(z), pnorm(-z))
gamma_tails <- function(x, a) list(pgamma(x, a), pgamma(x, a, lower.tail = FALSE))
lower <- function(l) list(exp(l), -expm1(l))
upper <- function(l) list(-expm1(l), exp(l))
gev_y <- function(x, p) log1p(p[3] * (x - p[1]) / p[2]) / p[3]
zeta <- function(s) { n <- 30; sum((1:(n - 1))^-s) + n^(1 - s) / (s - 1) + n^-s / 2 + s * n^(-s - 1) / 12 - s * (s + 1) * (s + 2) * n^(-s - 3) / 720 + s * (s + 1) * (s + 2) * (s + 3) * (s + 4) * n^(-s - 5) / 30240 }

# The true parameters, the logarithm of the density, and both tails.
D <- list(
  normal = list(c(12, 3), function(x, p) dnorm(x, p[1], p[2], log = TRUE), function(x, p) normal_tails((x - p[1]) / p[2])),
  studentT = list(c(5, 2, 3.5), function(x, p) dt((x - p[1]) / p[2], p[3], log = TRUE) - log(p[2]), function(x, p) { z <- (x - p[1]) / p[2]; list(pt(z, p[3]), pt(-z, p[3])) }),
  logistic = list(c(-3, 1.5), function(x, p) dlogis(x, p[1], p[2], log = TRUE), function(x, p) logit_tails((x - p[1]) / p[2])),
  laplace = list(c(1, 2), function(x, p) -log(2 * p[2]) - abs(x - p[1]) / p[2], function(x, p) { z <- (x - p[1]) / p[2]; list(ifelse(z < 0, exp(z) / 2, 1 - exp(-z) / 2), ifelse(z < 0, 1 - exp(z) / 2, exp(-z) / 2)) }),
  cauchy = list(c(0.5, 1.2), function(x, p) dcauchy(x, p[1], p[2], log = TRUE), function(x, p) { z <- (x - p[1]) / p[2]; list(pcauchy(z), pcauchy(-z)) }),
  gumbelMaximum = list(c(20, 4), function(x, p) { z <- (x - p[1]) / p[2]; -log(p[2]) - z - exp(-z) }, function(x, p) lower(-exp(-(x - p[1]) / p[2]))),
  gumbelMinimum = list(c(20, 4), function(x, p) { z <- (x - p[1]) / p[2]; -log(p[2]) + z - exp(z) }, function(x, p) upper(-exp((x - p[1]) / p[2]))),
  generalizedExtremeValue = list(c(10, 2, 0.2), function(x, p) { y <- gev_y(x, p); -log(p[2]) - (1 + p[3]) * y - exp(-y) }, function(x, p) lower(-exp(-gev_y(x, p)))),
  skewNormal = list(c(2, 3, 4), function(x, p) { z <- (x - p[1]) / p[2]; log(2 / p[2]) + dnorm(z, log = TRUE) + pnorm(p[3] * z, log.p = TRUE) }, function(x, p) {
    f <- function(t) 2 * dnorm(t) * pnorm(p[3] * t); z <- (x - p[1]) / p[2]
    low <- sapply(z, function(z) if (z < 0) integrate(f, -Inf, z, rel.tol = 1e-12, abs.tol = 0, subdivisions = 2000)$value else 0.5 - atan(p[3]) / pi + integrate(f, 0, z, rel.tol = 1e-12, abs.tol = 1e-15, subdivisions = 2000)$value)
    high <- sapply(z, function(z) integrate(f, z, max(z, 0) + 12, rel.tol = 1e-12, abs.tol = 0, subdivisions = 2000)$value)
    list(low, high) }),
  uniform = list(c(-2, 7), function(x, p) dunif(x, p[1], p[2], log = TRUE), function(x, p) { f <- punif(x, p[1], p[2]); list(f, 1 - f) }),
  johnsonSU = list(c(1, 2, -0.8, 1.4), function(x, p) { y <- (x - p[1]) / p[2]; log(p[4] / p[2]) - log1p(y^2) / 2 + dnorm(p[3] + p[4] * asinh(y), log = TRUE) }, function(x, p) normal_tails(p[3] + p[4] * asinh((x - p[1]) / p[2]))),
  hyperbolicSecant = list(c(4, 1.5), function(x, p) -log(pi * p[2] * cosh((x - p[1]) / p[2])), function(x, p) { z <- (x - p[1]) / p[2]; list(2 / pi * atan(exp(z)), 2 / pi * atan(exp(-z))) }),
  asymmetricLaplace = list(c(3, 2, 0.6), function(x, p) { z <- (x - p[1]) / p[2]; -log(p[2] * (p[3] + 1 / p[3])) - ifelse(z < 0, -z / p[3], z * p[3]) }, function(x, p) { z <- (x - p[1]) / p[2]; k <- p[3]^2
    list(ifelse(z < 0, k / (1 + k) * exp(z / p[3]), 1 - exp(-z * p[3]) / (1 + k)), ifelse(z < 0, 1 - k / (1 + k) * exp(z / p[3]), exp(-z * p[3]) / (1 + k))) }),
  exponentiallyModifiedNormal = list(c(10, 1, 2.5), function(x, p) { z <- (x - p[1]) / p[2]; r <- p[2] / p[3]; -log(p[3]) + r^2 / 2 - z * r + pnorm(z - r, log.p = TRUE) },
    function(x, p) { z <- (x - p[1]) / p[2]; r <- p[2] / p[3]; e <- exp(r^2 / 2 - z * r + pnorm(z - r, log.p = TRUE)); list(pnorm(z) - e, pnorm(-z) + e) }),
  generalizedLogistic = list(c(1, 2, 0.4), function(x, p) { z <- (x - p[1]) / p[2]; log(p[3] / p[2]) - z - (p[3] + 1) * softplus(-z) }, function(x, p) lower(-p[3] * softplus(-(x - p[1]) / p[2]))),
  exponential = list(4, function(x, p) dexp(x, 1 / p[1], log = TRUE), function(x, p) upper(-x / p[1])),
  gamma = list(c(2.5, 3), function(x, p) dgamma(x, p[1], scale = p[2], log = TRUE), function(x, p) gamma_tails(x / p[2], p[1])),
  weibull = list(c(1.8, 10), function(x, p) dweibull(x, p[1], p[2], log = TRUE), function(x, p) upper(-(x / p[2])^p[1])),
  lognormal = list(c(1.2, 0.6), function(x, p) dlnorm(x, p[1], p[2], log = TRUE), function(x, p) normal_tails((log(x) - p[1]) / p[2])),
  logLogistic = list(c(3, 5), function(x, p) dlogis(log(x), log(p[2]), 1 / p[1], log = TRUE) - log(x), function(x, p) logit_tails(p[1] * log(x / p[2]))),
  inverseGaussian = list(c(4, 9), function(x, p) 0.5 * log(p[2] / (2 * pi * x^3)) - p[2] * (x - p[1])^2 / (2 * p[1]^2 * x), function(x, p) { r <- sqrt(p[2] / x); e <- exp(2 * p[2] / p[1] + pnorm(-r * (x / p[1] + 1), log.p = TRUE))
    list(pnorm(r * (x / p[1] - 1)) + e, pnorm(-r * (x / p[1] - 1)) - e) }),
  rayleigh = list(3, function(x, p) log(x / p[1]^2) - x^2 / (2 * p[1]^2), function(x, p) upper(-x^2 / (2 * p[1]^2))),
  pareto = list(c(1.5, 2.5), function(x, p) log(p[2]) + p[2] * log(p[1]) - (p[2] + 1) * log(x), function(x, p) upper(-p[2] * log(x / p[1]))),
  burr = list(c(3, 0.7, 5), function(x, p) { y <- x / p[3]; log(p[1] * p[2] / p[3]) + (p[1] - 1) * log(y) - (p[2] + 1) * log1p(y^p[1]) }, function(x, p) upper(-p[2] * log1p((x / p[3])^p[1]))),
  halfNormal = list(2, function(x, p) log(2) + dnorm(x, 0, p[1], log = TRUE), function(x, p) list(2 * pnorm(x / p[1]) - 1, 2 * pnorm(-x / p[1]))),
  maxwell = list(2, function(x, p) log(sqrt(2 / pi) * x^2 / p[1]^3) - x^2 / (2 * p[1]^2), function(x, p) gamma_tails(x^2 / (2 * p[1]^2), 1.5)),
  dagum = list(c(4, 0.5, 6), function(x, p) { y <- x / p[3]; log(p[1] * p[2] / p[3]) - (p[1] + 1) * log(y) - (p[2] + 1) * log1p(y^-p[1]) }, function(x, p) lower(-p[2] * log1p((x / p[3])^-p[1]))),
  generalizedGamma = list(c(0.6, 2.5, 8), function(x, p) { y <- x / p[3]; log(p[2] / p[3]) - lgamma(p[1]) + (p[1] * p[2] - 1) * log(y) - y^p[2] }, function(x, p) gamma_tails((x / p[3])^p[2], p[1])),
  inverseGamma = list(c(4, 9), function(x, p) dgamma(1 / x, p[1], p[2], log = TRUE) - 2 * log(x), function(x, p) rev(gamma_tails(p[2] / x, p[1]))),
  frechet = list(c(2.5, 3), function(x, p) { y <- x / p[2]; log(p[1] / p[2]) - (p[1] + 1) * log(y) - y^-p[1] }, function(x, p) lower(-(x / p[2])^-p[1])),
  nakagami = list(c(1.6, 4), function(x, p) dgamma(x^2, p[1], p[1] / p[2]^2, log = TRUE) + log(2 * x), function(x, p) gamma_tails(p[1] * x^2 / p[2]^2, p[1])),
  birnbaumSaunders = list(c(0.7, 5), function(x, p) { y <- x / p[2]; dnorm((sqrt(y) - 1 / sqrt(y)) / p[1], log = TRUE) + log((sqrt(y) + 1 / sqrt(y)) / (2 * p[1] * x)) }, function(x, p) { y <- x / p[2]; normal_tails((sqrt(y) - 1 / sqrt(y)) / p[1]) }),
  gompertz = list(c(0.3, 4), function(x, p) log(p[1] / p[2]) + x / p[2] - p[1] * expm1(x / p[2]), function(x, p) upper(-p[1] * expm1(x / p[2]))),
  exponentiatedWeibull = list(c(0.5, 2.5, 6), function(x, p) log(p[1]) + dweibull(x, p[2], p[3], log = TRUE) + (p[1] - 1) * pweibull(x, p[2], p[3], log.p = TRUE), function(x, p) lower(p[1] * pweibull(x, p[2], p[3], log.p = TRUE))),
  levy = list(2, function(x, p) 0.5 * log(p[1] / (2 * pi)) - 1.5 * log(x) - p[1] / (2 * x), function(x, p) { z <- sqrt(p[1] / x); list(2 * pnorm(-z), 2 * pnorm(z) - 1) }),
  chiSquared = list(5, function(x, p) dchisq(x, p[1], log = TRUE), function(x, p) gamma_tails(x / 2, p[1] / 2)),
  generalizedPareto = list(c(0.25, 3), function(x, p) -log(p[2]) - (1 / p[1] + 1) * log1p(p[1] * x / p[2]), function(x, p) upper(-log1p(p[1] * x / p[2]) / p[1])),
  foldedNormal = list(c(2, 1.5), function(x, p) log(dnorm(x, p[1], p[2]) + dnorm(x, -p[1], p[2])), function(x, p) list(pnorm(x, p[1], p[2]) - pnorm(-x, p[1], p[2]), pnorm(-x, -p[1], p[2]) + pnorm(-x, p[1], p[2]))),
  halfCauchy = list(2, function(x, p) log(2) + dcauchy(x, 0, p[1], log = TRUE), function(x, p) list(2 / pi * atan(x / p[1]), 2 / pi * atan(p[1] / x))),
  halfLogistic = list(3, function(x, p) log(2) + dlogis(x, 0, p[1], log = TRUE), function(x, p) list(tanh(x / p[1] / 2), 2 * plogis(-x / p[1]))),
  pearsonVI = list(c(3, 4, 5), function(x, p) { y <- x / p[3]; -log(p[3]) - lbeta(p[1], p[2]) + (p[1] - 1) * log(y) - (p[1] + p[2]) * log1p(y) }, function(x, p) { y <- x / p[3]; list(pbeta(y / (1 + y), p[1], p[2]), pbeta(1 / (1 + y), p[2], p[1])) }),
  beta = list(c(2, 5), function(x, p) dbeta(x, p[1], p[2], log = TRUE), function(x, p) list(pbeta(x, p[1], p[2]), pbeta(x, p[1], p[2], lower.tail = FALSE))),
  kumaraswamy = list(c(2, 3), function(x, p) log(p[1] * p[2]) + (p[1] - 1) * log(x) + (p[2] - 1) * log1p(-x^p[1]), function(x, p) upper(p[2] * log1p(-x^p[1]))),
  logitNormal = list(c(0.5, 1), function(x, p) dnorm(qlogis(x), p[1], p[2], log = TRUE) - log(x) - log1p(-x), function(x, p) normal_tails((qlogis(x) - p[1]) / p[2])),
  poisson = list(3.5, function(x, p) dpois(x, p[1], log = TRUE)),
  negativeBinomial = list(c(2, 5), function(x, p) dnbinom(x, size = p[1], mu = p[2], log = TRUE)),
  geometric = list(0.3, function(x, p) dgeom(x, p[1], log = TRUE)),
  binomial = list(c(8, 0.4), function(x, p) dbinom(x, p[1], p[2], log = TRUE)),
  zeroInflatedPoisson = list(c(4, 0.3), function(x, p) log(p[2] * (x == 0) + (1 - p[2]) * dpois(x, p[1]))),
  zeroInflatedNegativeBinomial = list(c(4, 6, 0.25), function(x, p) log(p[3] * (x == 0) + (1 - p[3]) * dnbinom(x, size = p[1], mu = p[2]))),
  logarithmic = list(0.8, function(x, p) -log(-log1p(-p[1])) + x * log(p[1]) - log(x)),
  zeta = list(2.5, function(x, p) -p[1] * log(x) - log(zeta(p[1]))),
  yuleSimon = list(2.5, function(x, p) log(p[1]) + lbeta(x, p[1] + 1)),
  zeroTruncatedPoisson = list(2, function(x, p) dpois(x, p[1], log = TRUE) - log(-expm1(-p[1]))),
  discreteUniform = list(c(1, 6), function(x, p) rep(-log(p[2] - p[1] + 1), length(x))))

# A general search, then Newton's steps with numerical derivatives in steps of standard errors.
maximize <- function(f, start) {
  g <- function(p) { v <- suppressWarnings(-f(p)); if (is.finite(v)) v else 1e300 }
  x <- if (length(start) == 1) optimize(g, start * c(0.5, 2), tol = 1e-9)$minimum else { for (again in 1:8) start <- optim(start, g, control = list(reltol = 1e-15, maxit = 20000, parscale = pmax(abs(start), 1e-2)))$par; start }
  size <- pmax(abs(x), 1e-2) * 0.02
  for (step in 1:5) {
    at <- function(t) f(x + t * size); zero <- rep(0, length(x))
    h <- hessian(at, zero, method.args = list(eps = 0.2, r = 5))
    if (step == 5) break
    d <- -solve(h, grad(at, zero, method.args = list(eps = 0.05, r = 5)))
    x <- x + d * size
    size <- size / sqrt(-diag(h))
  }
  list(x, size * sqrt(diag(solve(-h))))
}

chosen <- commandArgs(TRUE)[-1]
for (kind in if (length(chosen)) chosen else names(D)) {
  x <- sort(data[[kind]]); n <- length(x); d <- D[[kind]]; truth <- d[[1]]; key <- paste0("distributions.", kind, "."); se <- rep(NA, length(truth))
  f <- function(p) sum(d[[2]](x, p))
  if (kind %in% c("uniform", "discreteUniform")) p <- range(x)
  else if (kind == "pareto") { p <- c(x[1], 1 / mean(log(x / x[1]))); se <- c(NA, p[2] / sqrt(n)) }
  else if (kind == "laplace") { p <- c(median(x), mean(abs(x - median(x)))); se <- rep(p[2] / sqrt(n), 2) }
  else if (kind == "asymmetricLaplace") {
    # The best scale and asymmetry for every value as the location, from the slopes of the likelihood.
    at <- function(m) { a <- mean(pmax(x - m, 0)); b <- mean(pmax(m - x, 0)); k <- (b / a)^0.25; c(m, k * a + b / k, k) }
    all <- sapply(unique(x)[2:(length(unique(x)) - 1)], at)
    p <- all[, which.max(apply(all, 2, f))]
  } else if (kind == "binomial") {
    trials <- max(x):300
    size <- trials[which.max(sapply(trials, function(t) f(c(t, mean(x) / t))))]
    p <- c(size, mean(x) / size); se <- c(NA, sqrt(p[2] * (1 - p[2]) / (n * size)))
  } else { m <- maximize(f, truth); p <- m[[1]]; se <- m[[2]] }
  for (i in seq_along(p)) { out(paste0(key, "estimate[", i - 1, "]"), p[i]); if (!is.na(se[i])) out(paste0(key, "se[", i - 1, "]"), se[i]) }
  l <- f(p); k <- length(p)
  out(paste0(key, "logLik"), l); out(paste0(key, "aic"), 2 * k - 2 * l)
  out(paste0(key, "aicc"), 2 * k - 2 * l + 2 * k * (k + 1) / (n - k - 1)); out(paste0(key, "bic"), log(n) * k - 2 * l)
  if (length(d) == 2) {
    points <- (if (kind %in% c("logarithmic", "zeta", "yuleSimon", "zeroTruncatedPoisson")) 1 else if (kind == "discreteUniform") x[1] else 0):20000
    e <- n * exp(d[[2]](points, p)); ends <- c(); sum <- 0; total <- 0
    for (i in seq_along(points)) {
      sum <- sum + e[i]; total <- total + e[i]
      if (n - total < 5) break
      if (sum >= 5) { ends <- c(ends, points[i]); sum <- 0 }
    }
    cell <- findInterval(x, ends, left.open = TRUE); cells <- length(ends) + 1
    o <- tabulate(cell + 1, cells); inside <- findInterval(points, ends, left.open = TRUE)
    expected <- sapply(seq_len(cells) - 1, function(c) sum(e[inside == c])); expected[cells] <- n - sum(expected[-cells])
    statistic <- sum((o - expected)^2 / expected); df <- cells - 1 - k
    out(paste0(key, "chi2"), statistic); out(paste0(key, "df"), df)
    if (df > 0) out(paste0(key, "p"), pchisq(statistic, df, lower.tail = FALSE))
  } else {
    t <- d[[3]](x, p); i <- seq_len(n)
    out(paste0(key, "ks"), max(i / n - t[[1]], t[[1]] - (i - 1) / n))
    out(paste0(key, "cvm"), 1 / (12 * n) + sum((t[[1]] - (2 * i - 1) / (2 * n))^2))
    if (!kind %in% c("uniform", "pareto")) out(paste0(key, "ad"), -n - mean((2 * i - 1) * (log(t[[1]]) + log(rev(t[[2]])))))
    for (q in c(0.01, 0.5, 0.95)) {
      # Between two values of the sample, or a wide range around it.
      g <- function(v) d[[3]](v, p)[[1]] - q
      range <- if (kind == "uniform") p else if (kind == "pareto") c(p[1], max(x) * 10) else if (kind %in% c("beta", "kumaraswamy", "logitNormal")) c(1e-9, 1 - 1e-9) else if (min(x) > 0 && !kind %in% names(D)[1:15]) c(min(x) / 1000, max(x) * 10) else c(min(x) - sd(x), max(x) + sd(x))
      out(paste0(key, "quantile[", q, "]"), uniroot(g, range, tol = 1e-13, maxiter = 10000)$root)
    }
  }
}
