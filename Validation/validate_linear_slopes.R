# Reference results from R for linear regression with random slopes (Docs/Maths.md, section 4). Prints key,value pairs.
#
# lme4 finds the maxima. The likelihood is also written here from the covariance matrix of each route's rows; it must
# agree with lme4, and Newton steps on it give the last digits and the standard errors.
# Usage: validate_linear_slopes.R <data folder>
arguments <- commandArgs(trailingOnly = TRUE)
here <- dirname(sub("--file=", "", grep("^--file=", commandArgs(), value = TRUE)))
out <- function(key, value) cat(sprintf("%s,%.17g\n", key, value), sep = "")
source(file.path(here, "helpers.R"))
suppressWarnings(suppressPackageStartupMessages(library(lme4)))
routes <- read.csv(file.path(arguments[1], "routes.csv"), na.strings = c("NA", ""), check.names = FALSE)
mixture <- function(g, others, effects) if (effects == 1) (pchisq(g, others + 1, lower.tail = FALSE) +
  (if (others) pchisq(g, others, lower.tail = FALSE) else 0)) / 2 else pchisq(g, others + effects, lower.tail = FALSE)

report <- function(name, slopes, intercept, correlated) {
  put <- function(key, value) out(paste0(name, ".", key), value)
  m <- prepare(routes, c("route", "clearance_min"), c("traffic_thousands", "curvature", "surface", "median"), list(surface = "Good", median = "No"))
  X <- m$X; y <- m$data$clearance_min; n <- length(y); k <- ncol(X); all <- 1:k; assign <- m$assign
  members <- split(1:n, m$data$route); vars <- m$vars; labels <- m$labels
  random <- c(if (intercept) 1, which(assign %in% match(slopes, vars) & assign > 0)); d <- length(random)
  entries <- function(d) { if (!d) return(matrix(0, 0, 2)); e <- which(lower.tri(diag(d), diag = TRUE), arr.ind = TRUE)
    e <- e[order(e[, 1], e[, 2]), , drop = FALSE]; if (correlated) e else e[e[, 1] == e[, 2], , drop = FALSE] }
  parts <- entries(d); D <- data.frame(y = y, route = m$data$route, X); names(D)[-(1:2)] <- paste0("x", all)
  # Maximum with these columns and random effects. A maximum with a zero variance counts too.
  package <- function(columns, effects) {
    fixed <- paste("y ~ 0 +", paste0("x", columns, collapse = " + "))
    if (!length(effects)) return(lm(as.formula(fixed), D))
    terms <- if (correlated) paste0("(0 + ", paste0("x", effects, collapse = " + "), " | route)") else paste0("(0 + x", effects, " | route)", collapse = " + ")
    fits <- lapply(c(1e-7, 1e-10), function(end) suppressMessages(suppressWarnings(lmer(as.formula(paste(fixed, "+", terms)), D, REML = FALSE,
      control = lmerControl(optimizer = "bobyqa", optCtrl = list(rhobeg = 0.2, rhoend = end, maxfun = 1e6), check.scaleX = "ignore", calc.derivs = FALSE)))))
    values <- sapply(fits, logLik); stopifnot(diff(range(values)) < 1e-7); fits[[which.max(values)]]
  }
  # Parameters: b, log of the residual deviation, entries of Gamma by rows with the logarithm on the diagonal.
  split.p <- function(p) { G <- matrix(0, d, d); G[parts] <- ifelse(parts[, 1] == parts[, 2], exp(p[-(1:(k + 1))]), p[-(1:(k + 1))]); list(b = p[all], s = exp(p[k + 1]), G = G) }
  variance <- function(P, i) P$s^2 * diag(length(i)) + tcrossprod(X[i, random, drop = FALSE] %*% P$G)
  ll <- function(p) { P <- split.p(p); r <- y - drop(X %*% P$b)
    sum(sapply(members, function(i) { U <- chol(variance(P, i)); -length(i) / 2 * log(2 * pi) - sum(log(diag(U))) - sum(backsolve(U, r[i], transpose = TRUE)^2) / 2 })) }
  fit <- package(all, random); value <- as.numeric(logLik(fit)); S <- VarCorr(fit)
  S <- if (correlated) as.matrix(S$route)[1:d, 1:d, drop = FALSE] else diag(sapply(S, function(v) v[1]), d)
  G <- t(chol(S)); est <- polish(ll, c(fixef(fit), log(sigma(fit)), ifelse(parts[, 1] == parts[, 2], log(abs(G[parts])), G[parts])))
  p <- est$par; stopifnot(abs(ll(p) - value) < 1e-7); value <- ll(p); P <- split.p(p)
  # Coefficients and variances are treated as independent, as lme4 does.
  V <- est$V; V[all, -all] <- 0; V[-all, all] <- 0
  V[all, all] <- solve(Reduce(`+`, lapply(members, function(i) crossprod(X[i, ], solve(variance(P, i), X[i, ])))))
  stopifnot(max(abs(sqrt(diag(V)[all]) / sqrt(diag(as.matrix(vcov(fit)))) - 1)) < 1e-4); est$V <- V

  compare <- function(columns, kept) { g <- 2 * (value - as.numeric(logLik(package(columns, kept)))); gone <- d - length(kept)
    c(g, mixture(g, k - length(columns) + nrow(parts) - nrow(entries(length(kept))) - gone, gone)) }
  null <- compare(1, random[random == 1])
  put("n", n); put("loglik", value); put("loglik.null", value - null[1] / 2); put("aic", 2 * length(p) - 2 * value); put("bic", log(n) * length(p) - 2 * value)
  put("overall.stat", null[1]); put("overall.p", null[2])
  coefficients(name, labels, p, sqrt(diag(V))); R <- cor(X[, -1])
  for (i in seq_along(vars)) { own <- which(assign == i); v <- vars[i]; g <- compare(setdiff(all, own), setdiff(random, own)); o <- own - 1
    put(paste0("test.stat[", v, "]"), g[1]); put(paste0("test.p[", v, "]"), g[2])
    put(paste0("vif[", v, "]"), (det(R[o, o, drop = FALSE]) * det(R[-o, -o, drop = FALSE]) / det(R))^(1 / length(o)))
    if (v %in% slopes) { g <- compare(all, setdiff(random, own)); put(paste0("slope.stat[", v, "]"), g[1]); put(paste0("slope.p[", v, "]"), g[2]) } }
  g <- compare(all, integer(0)); put("extra.stat", g[1]); put("extra.p", g[2])

  S <- function(p) tcrossprod(split.p(p)$G); names <- ifelse(random == 1, "intercept", labels[random])
  for (a in 1:d) { f <- function(p) log(S(p)[a, a]) / 2; extra(name, if (random[a] == 1) "groupDeviation" else paste("sd", names[a]), f(p), drop(delta(f, est))) }
  if (correlated && d > 1) for (b in 2:d) for (a in 1:(b - 1)) {
    f <- function(p) atanh(cov2cor(S(p))[a, b]); z <- f(p); s <- drop(delta(f, est)); kind <- paste0("[cor ", names[a], ";", names[b], "]")
    put(paste0("extra", kind), tanh(z)); put(paste0("extra.se", kind), s / cosh(z)^2)
    put(paste0("extra.lower", kind), tanh(z - crit * s)); put(paste0("extra.upper", kind), tanh(z + crit * s)) }
  extra(name, "residualDeviation", p[k + 1], sqrt(V[k + 1, k + 1]))
  r <- y - drop(X %*% P$b)
  effects <- sapply(members, function(i) S(p) %*% crossprod(X[i, random, drop = FALSE], solve(variance(P, i), r[i]))); effects <- matrix(effects, d)
  for (a in 1:d) { mean <- if (random[a] == 1) 0 else p[random[a]]
    if (random[a] > 1) put(paste0("slope.positive[", names[a], "]"), pnorm(mean / sqrt(S(p)[a, a])))
    for (j in 1:5) put(if (random[a] == 1) paste0("group[", base::names(members)[j], "]") else paste0("slope.group[", names[a], ";", base::names(members)[j], "]"), mean + effects[a, j]) }
  x <- row(m, list(traffic_thousands = 12, curvature = 3, surface = "Poor", median = "Yes")); e <- drop(x %*% P$b); s <- sqrt(drop(x %*% V[all, all] %*% t(x)))
  put("predict", e); put("predict.lower", e - crit * s); put("predict.upper", e + crit * s)
}
report("mixed.routes", "curvature", TRUE, TRUE)
report("mixed.routes.independent", "curvature", TRUE, FALSE)
report("mixed.routes.alone", "curvature", FALSE, TRUE)
report("mixed.routes.three", c("curvature", "surface"), FALSE, TRUE)
