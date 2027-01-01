# Reference results from R for models with random slopes (Docs/Maths.md, section 3). Prints key,value pairs.
#
# The integral over the random effects of each route uses Gauss-Legendre points on a square around the peak of its
# integrand, where the app sums over a grid and Python uses Gauss-Hermite points. Rows are R's own distributions.
# Negative binomial-Lindley counts (section 19) are those of lindley_table.R, with the rows of clinic_visits.csv.
# Usage: validate_slopes.R <data folder> [lindley | name of one model]
arguments <- commandArgs(trailingOnly = TRUE)
here <- dirname(sub("--file=", "", grep("^--file=", commandArgs(), value = TRUE)))
load <- function(name) read.csv(file.path(arguments[1], name), na.strings = c("NA", ""), check.names = FALSE)
out <- function(key, value) cat(sprintf("%s,%.17g\n", key, value), sep = "")
source(file.path(here, "helpers.R")); models <- new.env(); source(file.path(here, "maths", "rows.R"), local = models)
suppressPackageStartupMessages(library(survival))
routes <- load("routes.csv"); comfort <- c("Low", "Medium", "High", "Very high")
one <- function(model) list(paste0(model, ".routes"), model, "curvature", TRUE, TRUE)
cases <- c(lapply(c("logit", "probit", "poisson", "negativeBinomial", "poissonLindley", "orderedLogit", "orderedProbit",
                    "exponential", "weibull", "logNormal", "logLogistic"), one), list(
  list("logit.routes.independent", "logit", "curvature", TRUE, FALSE),
  list("poisson.routes.alone", "poisson", "curvature", FALSE, TRUE),
  list("orderedLogit.routes.category", "orderedLogit", "surface", TRUE, TRUE),
  list("weibull.routes.three", "weibull", c("traffic_thousands", "curvature"), TRUE, FALSE)))
routesAre <- list(data = routes, group = "route", count = "crashes", exposure = "length_km", needed = c("speeding", "comfort", "clearance_min", "cleared"),
  vars = c("traffic_thousands", "curvature", "surface", "median"), refs = list(surface = "Good", median = "No"),
  at = list(traffic_thousands = 12, curvature = 3, surface = "Poor", median = "Yes"))
clinicsAre <- list(data = load("clinic_visits.csv"), group = "clinic", count = "visits", exposure = "months", needed = character(),
  vars = c("age_score", "plan"), refs = list(plan = "Basic"), at = list(age_score = 0.5, plan = "Plus"))
lindley <- lapply(list(list("nblindley.clinics", character(), TRUE, TRUE), list("nblindley.clinics.slope", "age_score", TRUE, TRUE),
  list("nblindley.clinics.independent", "age_score", TRUE, FALSE), list("nblindley.clinics.alone", "age_score", FALSE, TRUE)),
  function(c) c(c[1], "negativeBinomialLindley", c[-1], list(clinicsAre)))
# The chance of a value at least as large when `others` parameters and `effects` variances are removed.
mixture <- function(g, others, effects) if (effects == 1) (pchisq(g, others + 1, lower.tail = FALSE) +
  (if (others) pchisq(g, others, lower.tail = FALSE) else 0)) / 2 else pchisq(g, others + effects, lower.tail = FALSE)

report <- function(name, model, slopes, intercept, correlated, about = routesAre) {
  put <- function(key, value) out(paste0(name, ".", key), value)
  m <- prepare(about$data, c(about$group, about$count, about$exposure, about$needed), about$vars, about$refs)
  isBinary <- model %in% c("logit", "probit"); isCount <- model %in% c("poisson", "negativeBinomial", "poissonLindley", "negativeBinomialLindley")
  isOrdered <- model %in% c("orderedLogit", "orderedProbit"); isDuration <- !(isBinary || isCount || isOrdered)
  rowModel <- if (isBinary) models$binary(model) else models[[model]]
  if (model == "negativeBinomial") rowModel$d <- function(y, eta, r) {  # without the sums over counts
    a <- exp(-r); mu <- exp(eta)
    list(e = (y - mu) * a / (a + mu), r = cbind(-a * (digamma(y + a) - digamma(a) + log(a / (a + mu)) + (mu - y) / (a + mu))))
  }
  ended <- m$data$cleared == "Yes"
  y <- if (isBinary) as.numeric(m$data$speeding == "Yes") else if (isCount) m$data[[about$count]] else
    if (isOrdered) match(m$data$comfort, comfort) - 1 else cbind(log(m$data$clearance_min), ended)
  off <- if (isCount) log(m$data[[about$exposure]]) else rep(0, nrow(m$X))
  q <- if (isOrdered) 3 else rowModel$extra
  # Two cut-points in rows.R stand for any number here.
  if (isOrdered) {
    F <- if (model == "orderedLogit") plogis else pnorm; density <- if (model == "orderedLogit") dlogis else dnorm
    rowModel$d <- function(y, eta, r) {
      cuts <- c(-Inf, r, Inf); high <- cuts[y + 2] - eta; low <- cuts[y + 1] - eta; l <- rowModel$l(y, eta, r)
      above <- exp(density(high, log = TRUE) - l); below <- exp(density(low, log = TRUE) - l)
      list(e = below - above, r = sapply(0:2, function(c) above * (y == c) - below * (y == c + 1)))
    }
  }
  group <- as.integer(factor(m$data[[about$group]])); names <- levels(factor(m$data[[about$group]])); J <- length(names)
  assign <- m$assign; all <- seq_len(ncol(m$X))
  random <- c(if (intercept) 1, which(assign %in% match(slopes, m$vars) & assign > 0)); d <- length(random)
  entries <- function(d) { if (!d) return(matrix(0, 0, 2)); e <- which(lower.tri(diag(d), diag = TRUE), arr.ind = TRUE)
    e <- e[order(e[, 1], e[, 2]), , drop = FALSE]; if (correlated) e else e[e[, 1] == e[, 2], , drop = FALSE] }
  split <- function(p, d) { e <- entries(d); k <- length(p) - q - nrow(e); G <- matrix(0, d, d); v <- p[k + q + seq_len(nrow(e))]
    G[e] <- ifelse(e[, 1] == e[, 2], exp(v), v); list(b = p[seq_len(k)], r = p[k + seq_len(q)], G = G, e = e) }
  used <- function(columns) if (isOrdered) setdiff(columns, 1) else columns
  repeated <- function(times) if (is.matrix(y)) y[rep(seq_along(group), times), , drop = FALSE] else rep(y, times)

  # The log-likelihood and its gradient (what = 1), or the mean random effects of each route (what = 2).
  sizes <- list(few = c(24, 16, 11), usual = c(50, 52, 39), many = c(75, 72, 47))
  likelihood <- function(p, columns, random, rule = "usual", what = 1) {
    d <- length(random); P <- split(p, d); X <- m$X[, used(columns), drop = FALSE]
    index <- (if (ncol(X)) drop(X %*% P$b) else 0) + off
    if (!d) {
      D <- rowModel$d(y, index, P$r)
      return(list(value = sum(rowModel$l(y, index, P$r)), gradient = c(crossprod(X, D$e), if (q) colSums(D$r))))
    }
    C <- m$X[, random, drop = FALSE] %*% P$G; v <- matrix(0, J, d); pairs <- expand.grid(a = 1:d, b = 1:d)
    for (turn in 1:200) {  # the peaks, with second derivatives by differences
      eta <- index + rowSums(C * v[group, , drop = FALSE]); h <- 1e-4
      first <- rowModel$d(y, eta, P$r)$e; second <- (rowModel$d(y, eta + h, P$r)$e - rowModel$d(y, eta - h, P$r)$e) / (2 * h)
      N <- -rowsum(C[, pairs$a, drop = FALSE] * C[, pairs$b, drop = FALSE] * second, group); g <- rowsum(C * first, group) - v
      step <- t(sapply(1:J, function(j) solve(diag(d) + matrix(N[j, ], d), g[j, ]))); if (d == 1) step <- t(step)
      step <- step * pmin(1, 2 / pmax(apply(abs(step), 1, max), 1e-300)); v <- v + step
      if (max(abs(step)) < 1e-6) break
    }
    # Points u = 1.5 sinh(t), dense near the peak and with a reach of 12. The check with more points also reaches further.
    reach <- c(few = 9, usual = 12, many = 15)[[rule]]; line <- legendre(1, asinh(reach / 1.5), sizes[[rule]][d])
    U <- as.matrix(expand.grid(rep(list(1.5 * sinh(line$v)), d))); w <- rowSums(log(as.matrix(expand.grid(rep(list(line$w * 1.5 * cosh(line$v)), d)))))
    inside <- rowSums(U^2) < reach^2; U <- U[inside, , drop = FALSE]; w <- w[inside]; M <- length(w)
    V <- array(0, c(J, M, d)); size <- numeric(J)
    for (j in 1:J) { K <- backsolve(chol(diag(d) + matrix(N[j, ], d)), diag(d)); V[j, , ] <- sweep(U %*% t(K), 2, v[j, ], `+`)
      size[j] <- sum(log(abs(diag(K)))) }
    eta <- matrix(index, length(index), M)
    for (k in 1:d) eta <- eta + C[, k] * V[group, , k]
    yy <- repeated(M); long <- as.vector(eta)
    heights <- rowsum(matrix(rowModel$l(yy, long, P$r), length(index)), group) - d / 2 * log(2 * pi) + size
    for (k in 1:d) heights <- heights - V[, , k]^2 / 2
    heights <- sweep(heights, 2, w, `+`); top <- apply(heights, 1, max); share <- exp(heights - top); total <- rowSums(share)
    value <- sum(top + log(total)); share <- share / total
    if (what == 2) return(sapply(1:d, function(k) rowSums(share * V[, , k])) %*% t(P$G))
    if (what == 0) return(list(value = value))
    D <- rowModel$d(yy, long, P$r); own <- share[group, ]; e <- own * D$e
    byGamma <- apply(P$e, 1, function(a) sum(m$X[, random[a[1]]] * rowSums(e * V[group, , a[2]])) * (if (a[1] == a[2]) P$G[a[1], a[1]] else 1))
    list(value = value, gradient = c(crossprod(X, rowSums(e)), if (q) colSums(as.vector(own) * D$r), byGamma))
  }
  spread <- 1 / sqrt(colMeans(m$X^2))
  fit <- function(columns, random, full = FALSE) {
    d <- length(random); e <- entries(d); first <- if (isCount) log(sum(y) / sum(exp(off))) else if (isDuration) mean(y[, 1]) + 0.5 else 0
    share <- if (isOrdered) cumsum(table(factor(y, 0:3)))[1:3] / length(y)
    start <- c(ifelse(used(columns) == 1, first, 0), if (isOrdered) (if (model == "orderedLogit") qlogis else qnorm)(share) else rep(0, q),
               if (d) ifelse(e[, 1] == e[, 2], log(0.5 * spread[random[e[, 1]]]), 0))
    s <- c(0.1 * spread[used(columns)], rep(0.1, q), if (d) ifelse(e[, 1] == e[, 2], 0.2, 0.1 * spread[random[e[, 1]]]))
    kept <- NULL; at <- function(u) { if (is.null(kept) || any(kept$u != u)) kept <<- c(list(u = u), likelihood(start + u * s, columns, random, "few")); kept }
    best <- optim(rep(0, length(start)), function(u) -at(u)$value, function(u) -at(u)$gradient * s, method = "BFGS", control = list(reltol = 1e-14, maxit = 400))
    p <- start + best$par * s
    slopeOf <- function(j, h, rule) (likelihood(p + unit(p, j, h * s[j]), columns, random, rule)$gradient -
                                     likelihood(p - unit(p, j, h * s[j]), columns, random, rule)$gradient) / (2 * h * s[j])
    H <- sapply(seq_along(p), slopeOf, 0.01, "few"); V <- solve(-(H + t(H)) / 2); s <- sqrt(diag(V))
    for (r in 1:6) p <- p + drop(V %*% likelihood(p, columns, random)$gradient)
    end <- likelihood(p, columns, random); stopifnot(max(abs(end$gradient * s)) < 1e-8)
    finer <- likelihood(p, columns, random, "many", 0)$value
    if (abs(finer - end$value) > 2e-8) stop(name, ": the quadrature has not converged, ", finer - end$value)
    if (full) { H <- sapply(seq_along(p), function(j) richardson(function(k) slopeOf(j, 0.1 * k, "usual"))); V <- solve(-(H + t(H)) / 2) }
    list(par = p, V = V, value = end$value)
  }

  est <- fit(all, random, TRUE); p <- est$par; se <- sqrt(diag(est$V)); value <- est$value; n <- nrow(m$X); parts <- entries(d)
  compare <- function(columns, kept) { g <- 2 * (value - fit(columns, kept)$value); gone <- d - length(kept)
    c(g, mixture(g, length(all) - length(columns) + nrow(parts) - nrow(entries(length(kept))) - gone, gone)) }
  null <- compare(1, random[random == 1])
  put("n", n); put("loglik", value); put("loglik.null", value - null[1] / 2); put("aic", 2 * length(p) - 2 * value)
  put("bic", log(n) * length(p) - 2 * value); put("overall.stat", null[1]); put("overall.p", null[2])
  first <- if (isOrdered) 1 else 0; k <- length(all) - first
  coefficients(name, m$labels[all[all > first]], p, se)
  R <- cor(m$X[, -1])
  for (i in seq_along(m$vars)) {
    own <- which(assign == i); v <- m$vars[i]; g <- compare(setdiff(all, own), setdiff(random, own))
    put(paste0("test.stat[", v, "]"), g[1]); put(paste0("test.p[", v, "]"), g[2]); o <- own - 1
    put(paste0("vif[", v, "]"), (det(R[o, o, drop = FALSE]) * det(R[-o, -o, drop = FALSE]) / det(R))^(1 / length(o)))
    if (v %in% slopes) { g <- compare(all, setdiff(random, own)); put(paste0("slope.stat[", v, "]"), g[1]); put(paste0("slope.p[", v, "]"), g[2]) }
  }

  # Other parameters
  if (isOrdered) for (c in 1:3) {
    kind <- paste0("[", comfort[c], "|", comfort[c + 1], "]"); a <- p[k + c]; s <- se[k + c]
    put(paste0("extra", kind), a); put(paste0("extra.se", kind), s); put(paste0("extra.lower", kind), a - crit * s); put(paste0("extra.upper", kind), a + crit * s)
  } else if (q) {
    kind <- switch(model, negativeBinomial = , negativeBinomialLindley = "overdispersion", weibull = "weibullShape", "durationScale")
    extra(name, kind, if (kind == "durationScale") -p[k + 1] else p[k + 1], se[k + 1])
  }
  sigma <- function(p) tcrossprod(split(p, d)$G)
  labels <- ifelse(random == 1, "intercept", m$labels[random])
  for (a in 1:d) { f <- function(p) log(sigma(p)[a, a]) / 2
    extra(name, if (random[a] == 1) "groupDeviation" else paste("sd", labels[a]), f(p), delta(f, est)) }
  if (correlated && d > 1) for (b in 2:d) for (a in 1:(b - 1)) {
    f <- function(p) atanh(cov2cor(sigma(p))[a, b]); z <- f(p); s <- drop(delta(f, est)); kind <- paste0("[cor ", labels[a], ";", labels[b], "]")
    put(paste0("extra", kind), tanh(z)); put(paste0("extra.se", kind), s / cosh(z)^2)
    put(paste0("extra.lower", kind), tanh(z - crit * s)); put(paste0("extra.upper", kind), tanh(z + crit * s))
  }
  g <- compare(all, integer(0)); put("extra.stat", g[1]); put("extra.p", g[2])
  effects <- likelihood(p, all, random, what = 2)
  for (a in 1:d) {
    mean <- if (random[a] == 1) 0 else p[random[a] - first]
    if (random[a] > 1) put(paste0("slope.positive[", labels[a], "]"), pnorm(mean / sqrt(sigma(p)[a, a])))
    for (j in 1:5) put(if (random[a] == 1) paste0("group[", names[j], "]") else paste0("slope.group[", labels[a], ";", names[j], "]"), mean + effects[j, a])
  }

  # Averages over all routes. The index of a row is normal between them, with its own deviation.
  rule <- legendre(20, 9, 12); weights <- rule$w * dnorm(rule$v)
  over <- function(f, p, X, shift = 0) {
    P <- split(p, d); eta <- (if (isOrdered) X[, -1, drop = FALSE] else X) %*% P$b + shift
    s <- sqrt(rowSums((X[, random, drop = FALSE] %*% P$G)^2)); drop(matrix(f(drop(eta) + outer(s, rule$v)), nrow(X)) %*% weights)
  }
  x <- row(m, about$at)
  offsetOf <- function(X) if (isCount && nrow(X) == n) off else 0
  average <- function(p, X) {
    if (!isOrdered) return(cbind(over(if (!isBinary) exp else if (model == "logit") plogis else pnorm, p, X, offsetOf(X))))
    cum <- cbind(0, matrix(sapply(split(p, d)$r, function(z) over(function(e) F(z - e), p, X)), ncol = 3), 1)
    cum[, -1, drop = FALSE] - cum[, -5, drop = FALSE]
  }
  if (!isDuration) ames(name, m, est, average, if (isOrdered) comfort else "")
  if (isOrdered) {
    put("share.correct", mean(max.col(average(p, m$X), "first") == y + 1)); a <- drop(average(p, x)); s <- delta(function(p) drop(average(p, x)), est)
    for (c in 1:4) { put(paste0("predict[", comfort[c], "]"), a[c]); put(paste0("predict.lower[", comfort[c], "]"), a[c] - crit * s[c])
      put(paste0("predict.upper[", comfort[c], "]"), a[c] + crit * s[c]) }
    return(invisible())
  }
  if (isBinary) {
    r <- rank(round(average(p, m$X)[, 1], 11)); events <- sum(y); put("auc", (sum(r[y == 1]) - events * (events + 1) / 2) / (events * sum(1 - y)))
    forward <- if (model == "logit") plogis else pnorm; back <- if (model == "logit") qlogis else qnorm; middle <- function(p) back(average(p, x)[1])
  } else if (isCount) {
    for (count in 0:3) put(paste0("count.share[", count, "]"), mean(over(function(e) exp(rowModel$l(count, e, split(p, d)$r)), p, m$X, off)))
    forward <- exp; middle <- function(p) log(2 * average(p, x)[1])
  } else {
    survivors <- function(u, p, X) { shape <- if (q) exp(split(p, d)$r) else 1
      over(function(e) switch(model, exponential = , weibull = exp(-exp(shape * (u - e))), logNormal = pnorm(shape * (e - u)), logLogistic = plogis(shape * (e - u))), p, X) }
    forward <- exp; middle <- function(p) uniroot(function(u) survivors(u, p, x) - 0.5, sum(x * p[1:k]) + c(-5, 5), tol = 1e-14)$root
    time <- m$data$clearance_min; km <- survfit(Surv(time, ended) ~ 1); drawn <- sort(unique(time[ended]))
    if (length(drawn) > 200) drawn <- drawn[(0:199 * (length(drawn) - 1)) %/% 199 + 1]  # the app draws no more than 200
    for (t in c(10, 30, 60)) { put(paste0("km[", t, "]"), summary(km, times = t)$surv)
      put(paste0("survival[", t, "]"), mean(survivors(log(max(drawn[drawn <= t])), p, m$X))) }
  }
  a <- middle(p); s <- drop(delta(middle, est))
  put("predict", forward(a)); put("predict.lower", forward(a - crit * s)); put("predict.upper", forward(a + crit * s))
}
chosen <- if (length(arguments) == 1) cases else if (arguments[2] == "lindley") lindley else Filter(function(c) c[[1]] %in% arguments[-1], c(cases, lindley))
if (any(sapply(chosen, function(c) c[[2]] == "negativeBinomialLindley"))) source(file.path(here, "lindley_table.R"), local = models)
printed <- parallel::mclapply(chosen, function(c) capture.output(do.call(report, c)), mc.cores = max(2, parallel::detectCores() - 4), mc.preschedule = FALSE)
for (part in printed) if (!is.character(part) || inherits(part, "try-error")) stop(part)
cat(unlist(printed), sep = "\n")
