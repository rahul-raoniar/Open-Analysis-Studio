# Reference results from R for models with interactions and with standard errors for related rows. Prints key,value pairs.
#
# The likelihoods are written here and maximised by Newton's method from the estimates of lm, glm or glm.nb, which must already be
# close. The average effects are differences or derivatives of average predictions, and their standard errors use numerical
# derivatives in the coefficients, where the app and the Python script use the formulas (258) to (263) of Docs/Maths.md.
# The covariance for related rows is (264) with the scores written here. In linear, logit and Poisson models it must be that of sandwich.
suppressWarnings(suppressPackageStartupMessages({ library(numDeriv); library(MASS); library(sandwich) }))
folder <- commandArgs(TRUE)[1]
out <- function(key, value) cat(sprintf("%s,%.17g\n", key, value))
links <- list(linear = list(identity, function(z) 0 * z + 1, function(z) 0 * z), logit = list(plogis, dlogis, function(z) dlogis(z) * (1 - 2 * plogis(z))),
              probit = list(pnorm, dnorm, function(z) -z * dnorm(z)), poisson = list(exp, exp, exp), negativeBinomial = list(exp, exp, exp))
# The log-likelihood of a row, and its first two derivatives in the index. The last argument is log alpha.
rows <- list(
  logit = list(function(y, e, a) plogis((2 * y - 1) * e, log.p = TRUE), function(y, e, a) y - plogis(e), function(y, e, a) -dlogis(e)),
  probit = list(function(y, e, a) pnorm((2 * y - 1) * e, log.p = TRUE),
                function(y, e, a) { q <- 2 * y - 1; q * exp(dnorm(e, log = TRUE) - pnorm(q * e, log.p = TRUE)) },
                function(y, e, a) { q <- 2 * y - 1; m <- q * exp(dnorm(e, log = TRUE) - pnorm(q * e, log.p = TRUE)); -m * (m + e) }),
  poisson = list(function(y, e, a) dpois(y, exp(e), log = TRUE), function(y, e, a) y - exp(e), function(y, e, a) -exp(e)),
  negativeBinomial = list(function(y, e, a) dnbinom(y, mu = exp(e), size = exp(-a), log = TRUE),
                          function(y, e, a) (y - exp(e)) / (1 + exp(a + e)), function(y, e, a) -exp(e) * (1 + y * exp(a)) / (1 + exp(a + e))^2))
# d/da of the log-likelihood and of its derivative in the index, and the second derivative in a.
byAlpha <- function(y, e, a) {
  s <- exp(-a); m <- exp(e)
  first <- -s * (digamma(y + s) - digamma(s) + log(s / (s + m)) + 1 - (y + s) / (s + m))
  second <- s^2 * (trigamma(y + s) - trigamma(s) + 1 / s - 2 / (s + m) + (y + s) / (s + m)^2)
  list(first, second - first, -(y - m) * exp(a + e) / (1 + exp(a + e))^2)
}

report <- function(name, outcome, vars, refs, products, at, exposure = NULL, cluster = NULL) {
  family <- sub("\\..*", "", name); put <- function(key, value) out(paste0(name, ".", key), value)
  data <- read.csv(file.path(folder, paste0(sub(".*\\.", "", name), ".csv")), na.strings = c("NA", ""), stringsAsFactors = FALSE)
  data <- data[complete.cases(data[, c(outcome, vars, exposure)]), ]
  for (v in names(refs)) data[[v]] <- relevel(factor(data[[v]]), ref = refs[[v]])
  y <- data[[outcome]]; if (is.character(y)) y <- as.numeric(y == "Yes"); groups <- if (!is.null(cluster)) data[[cluster]]; G <- length(unique(groups)); n <- nrow(data); off <- if (is.null(exposure)) rep(0, n) else log(data[[exposure]])
  terms <- c(as.list(vars), products)
  # Made term by term, so that the order of the columns is that of the app.
  levelsOf <- function(v) if (v %in% names(refs)) levels(data[[v]])[-1] else NA
  columns <- c(list(list(vars = character(), levels = character())), unlist(lapply(terms, function(t) {
    g <- if (length(t) == 1) data.frame(levelsOf(t)) else expand.grid(levelsOf(t[2]), levelsOf(t[1]), stringsAsFactors = FALSE)[, 2:1]
    lapply(seq_len(nrow(g)), function(i) list(vars = t, levels = as.character(unlist(g[i, ]))))
  }), recursive = FALSE))
  labels <- sapply(columns, function(k) { l <- k$levels[!is.na(k$levels)]
    if (!length(k$vars)) "Constant" else paste0(paste(k$vars, collapse = ":"), if (length(l)) paste0("=", paste(l, collapse = ":"))) })
  matrixOf <- function(d) { m <- sapply(columns, function(k) { x <- rep(1, nrow(d))
    for (i in seq_along(k$vars)) x <- x * (if (is.na(k$levels[i])) d[[k$vars[i]]] else d[[k$vars[i]]] == k$levels[i]); x }); matrix(m, nrow(d)) }
  X <- matrixOf(data); p <- ncol(X); tight <- glm.control(1e-15, 200)
  related <- function(B, S, factor) G / (G - 1) * factor * B %*% crossprod(rowsum(S, groups)) %*% B
  same <- function(a, b) if (max(abs(a - b)) > 1e-7 * max(abs(b))) stop("sandwich differs for ", name)
  estimate <- function(X) {
    size <- sqrt(colMeans(X^2)); Z <- sweep(X, 2, size, "/"); k <- ncol(X)
    if (family == "linear") {
      f <- lm(y ~ Z - 1); s <- summary(f); V <- vcov(f)
      if (!is.null(groups)) { V <- related(chol2inv(chol(crossprod(Z))), Z * resid(f), (n - 1) / (n - k)); same(V, vcovCL(f, groups, type = "HC1")) }
      return(list(b = coef(f) / size, V = V / outer(size, size), ll = as.numeric(logLik(f)), rss = deviance(f)))
    }
    f <- switch(family, logit = glm(y ~ Z - 1, binomial, control = tight), probit = glm(y ~ Z - 1, binomial("probit"), control = tight),
                poisson = glm(y ~ Z - 1 + offset(off), poisson, control = tight), negativeBinomial = glm.nb(y ~ Z - 1 + offset(off), control = tight))
    b <- unname(coef(f)); a <- if (family == "negativeBinomial") -log(f$theta) else NULL; start <- b; L <- rows[[family]]
    for (step in 1:6) {
      e <- drop(Z %*% b) + off; g <- crossprod(Z, L[[2]](y, e, a)); H <- crossprod(Z, L[[3]](y, e, a) * Z)
      if (!is.null(a)) { A <- byAlpha(y, e, a); g <- c(g, sum(A[[1]])); H <- rbind(cbind(H, crossprod(Z, A[[3]])), c(crossprod(Z, A[[3]]), sum(A[[2]]))) }
      q <- c(b, a) - drop(solve(H, g)); b <- q[1:k]; if (!is.null(a)) a <- q[k + 1]
    }
    # The package's own estimates must be the same.
    if (max(abs(b - start)) > 1e-5) stop("not the maximum of ", family)
    V <- solve(-H)
    if (!is.null(groups)) {
      e <- drop(Z %*% b) + off; V <- related(V, cbind(Z * L[[2]](y, e, a), if (!is.null(a)) byAlpha(y, e, a)[[1]]), 1)
      if (family %in% c("logit", "poisson")) same(V, vcovCL(f, groups, type = "HC0"))
    }
    list(b = b / size, V = V[1:k, 1:k, drop = FALSE] / outer(size, size), ll = sum(L[[1]](y, drop(Z %*% b) + off, a)), a = a, seA = if (!is.null(a)) sqrt(V[k + 1, k + 1]))
  }
  full <- estimate(X); null <- estimate(X[, 1, drop = FALSE]); b <- full$b; V <- full$V; se <- sqrt(diag(V)); isLinear <- family == "linear"; df <- n - p
  # With clusters, a test of several coefficients.
  wald <- function(own) { s <- drop(b[own] %*% solve(V[own, own], b[own], tol = 1e-30)) / length(own); c(s, pf(s, length(own), G - 1, lower.tail = FALSE)) }
  q <- p + (family %in% c("linear", "negativeBinomial"))
  put("n", n); put("loglik", full$ll); put("loglik.null", null$ll); put("aic", 2 * q - 2 * full$ll); put("bic", log(n) * q - 2 * full$ll)
  F <- links[[family]]; mu <- F[[1]](drop(X %*% b) + off)
  if (isLinear) {
    f <- (null$rss - full$rss) / (p - 1) / (full$rss / df)
    if (is.null(groups)) { put("overall.stat", f); put("overall.p", pf(f, p - 1, df, lower.tail = FALSE)) }
    put("r2", 1 - full$rss / null$rss)
    put("adj.r2", 1 - full$rss / df / (null$rss / (n - 1))); put("sigma", sqrt(full$rss / df))
  } else {
    if (is.null(groups)) { put("overall.stat", 2 * (full$ll - null$ll)); put("overall.p", pchisq(2 * (full$ll - null$ll), p - 1, lower.tail = FALSE)) }
    put("pseudo.r2", 1 - full$ll / null$ll)
  }
  if (!is.null(groups)) { w <- wald(2:p); put("overall.stat", w[1]); put("overall.p", w[2]) }
  limit <- if (!is.null(groups)) qt(0.975, G - 1) else if (isLinear) qt(0.975, df) else qnorm(0.975)
  if (family %in% c("logit", "probit")) { r <- rank(signif(mu, 11)); put("auc", (sum(r[y == 1]) - sum(y) * (sum(y) + 1) / 2) / (sum(y) * sum(1 - y))) }
  if (family == "poisson") put("pearson", sum((y - mu)^2 / mu) / df)
  if (family %in% c("poisson", "negativeBinomial")) for (c in 0:3) put(sprintf("count.share[%d]", c), mean(if (is.null(full$a)) dpois(c, mu) else dnbinom(c, mu = mu, size = exp(-full$a))))
  if (!is.null(full$a)) {
    put("extra[overdispersion]", exp(full$a)); put("extra.se[overdispersion]", exp(full$a) * full$seA)
    put("extra.lower[overdispersion]", exp(full$a - limit * full$seA)); put("extra.upper[overdispersion]", exp(full$a + limit * full$seA))
    ratio <- 2 * (full$ll - as.numeric(logLik(glm(y ~ sweep(X, 2, sqrt(colMeans(X^2)), "/") - 1 + offset(off), poisson, control = tight))))
    if (is.null(cluster)) { put("extra.stat", ratio); put("extra.p", pchisq(ratio, 1, lower.tail = FALSE) / 2) }
  }
  for (j in 1:p) {
    s <- b[j] / se[j]; l <- paste0("[", labels[j], "]")
    put(paste0("coef", l), b[j]); put(paste0("se", l), se[j]); put(paste0("stat", l), s)
    put(paste0("p", l), 2 * (if (!is.null(groups)) pt(-abs(s), G - 1) else if (isLinear) pt(-abs(s), df) else pnorm(-abs(s)))); put(paste0("lower", l), b[j] - limit * se[j]); put(paste0("upper", l), b[j] + limit * se[j])
  }
  for (t in terms) {
    own <- which(sapply(columns, function(k) if (length(t) == 1) t %in% k$vars else identical(k$vars, t)))
    if (!is.null(groups)) { w <- wald(own); l <- paste0("[", paste(t, collapse = ":"), "]"); put(paste0("test.stat", l), w[1]); put(paste0("test.p", l), w[2]); next }
    less <- estimate(X[, -own, drop = FALSE]); h <- length(own)
    s <- if (isLinear) (less$rss - full$rss) / h / (full$rss / df) else 2 * (full$ll - less$ll); l <- paste0("[", paste(t, collapse = ":"), "]")
    put(paste0("test.stat", l), s); put(paste0("test.p", l), if (isLinear) pf(s, h, df, lower.tail = FALSE) else pchisq(s, h, lower.tail = FALSE))
  }
  R <- cor(X[, -1]); logDet <- function(i) as.numeric(determinant(R[i, i, drop = FALSE])$modulus)
  for (v in setdiff(vars, unlist(products))) {
    own <- which(sapply(columns, function(k) v %in% k$vars)) - 1
    put(paste0("vif[", v, "]"), exp((logDet(own) + logDet(setdiff(seq_len(p - 1), own)) - logDet(seq_len(p - 1))) / length(own)))
  }
  # Every column is a straight line in a number, so the change for one unit more is its derivative.
  up <- function(d, v) { d[[v]] <- d[[v]] + 1; d }
  change <- function(d, v) matrixOf(up(d, v)) - matrixOf(d)
  for (k in columns[-1]) {
    isNumber <- is.na(k$levels); numbers <- k$vars[isNumber]; categories <- k$vars[!isNumber]; to <- k$levels[!isNumber]
    states <- if (length(to)) as.matrix(expand.grid(rep(list(0:1), length(to)))) else matrix(0, 1, 0)
    parts <- lapply(seq_len(nrow(states)), function(s) {
      d <- data
      for (i in seq_along(to)) d[[categories[i]]] <- factor(if (states[s, i]) to[i] else refs[[categories[i]]], levels(data[[categories[i]]]))
      list(sign = (-1)^sum(states[s, ] == 0), X = matrixOf(d), D = lapply(numbers, function(v) change(d, v)), B = if (length(numbers) == 2) change(up(d, numbers[1]), numbers[2]) - change(d, numbers[2]))
    })
    average <- function(b) sum(sapply(parts, function(s) {
      e <- drop(s$X %*% b) + off; D <- lapply(s$D, function(m) drop(m %*% b))
      s$sign * mean(switch(length(D) + 1, F[[1]](e), F[[2]](e) * D[[1]], F[[2]](e) * drop(s$B %*% b) + F[[3]](e) * D[[1]] * D[[2]]))
    }))
    # In units of the standard errors, so that the steps suit every coefficient.
    J <- grad(function(u) average(b + u * se), rep(0, p), method.args = list(eps = 1e-2, zero.tol = 1e-3)) / se
    l <- paste0("[", labels[sapply(columns, identical, k)], "]"); put(paste0("ame", l), average(b)); put(paste0("ame.se", l), sqrt(drop(J %*% V %*% J)))
  }
  d <- as.data.frame(at, stringsAsFactors = FALSE); x <- drop(matrixOf(d)); e <- sum(x * b) + (if (is.null(exposure)) 0 else log(2)); s <- sqrt(drop(x %*% V %*% x))
  put("predict", F[[1]](e)); put("predict.lower", F[[1]](e - limit * s)); put("predict.upper", F[[1]](e + limit * s))
  if (isLinear && is.null(groups)) { w <- limit * sqrt(s^2 + full$rss / df); put("predict.new.lower", e - w); put("predict.new.upper", e + w) }
}

report("linear.speeds", "speed85", c("speed_limit", "lane_width", "heavy_share", "road_type", "median"), list(road_type = "Rural", median = "No"),
       list(c("speed_limit", "heavy_share"), c("lane_width", "median"), c("road_type", "median")),
       list(speed_limit = 80, lane_width = 3.5, heavy_share = 10, road_type = "Urban", median = "Yes"))
for (family in c("logit", "probit"))
  report(paste0(family, ".crashes"), "injury", c("speed_limit", "aadt", "lighting", "helmet", "vehicles"), list(lighting = "Daylight", helmet = "No"),
         list(c("speed_limit", "aadt"), c("helmet", "speed_limit"), c("lighting", "helmet")),
         list(speed_limit = 70, aadt = 9000, lighting = "Dark - unlit", helmet = "Yes", vehicles = 2))
for (family in c("poisson", "negativeBinomial"))
  report(paste0(family, ".segments"), "crashes", c("aadt_thousands", "curvature", "surface", "shoulder"), list(surface = "Dry", shoulder = "No"),
         list(c("aadt_thousands", "curvature"), c("curvature", "surface"), c("surface", "shoulder")),
         list(aadt_thousands = 8, curvature = 2, surface = "Wet", shoulder = "Yes"), exposure = "length_km")
for (family in c("linear", "logit", "probit", "poisson", "negativeBinomial")) {
  isCount <- family %in% c("poisson", "negativeBinomial")
  report(paste0(family, ".routes"), if (family == "linear") "traffic_thousands" else if (isCount) "crashes" else "speeding", c("curvature", "surface", "median"),
         list(surface = "Good", median = "No"), list(c("curvature", "median")), list(curvature = 2, surface = "Poor", median = "Yes"),
         exposure = if (isCount) "length_km", cluster = "route")
}
