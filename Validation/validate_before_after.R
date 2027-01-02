# Reference results from R for difference-in-differences. Prints key,value pairs.
#   Rscript --vanilla validate_before_after.R <folder with zones.csv>
#
# lm, glm and MASS::glm.nb fit the models, with a column for the group after the start and factors for periods and zones. The covariance for related
# rows is written here as in (264). Average effects are differences of mean predictions, with numerical derivatives for their errors.
suppressWarnings(suppressPackageStartupMessages({ library(MASS); library(numDeriv) }))
all <- read.csv(file.path(commandArgs(TRUE)[1], "zones.csv"), stringsAsFactors = FALSE)
report <- function(name, family, outcome, more = character(), periods = FALSE, zones = FALSE, cluster = "zone", exposure = NULL) {
  put <- function(key, v) if (is.finite(v)) cat(sprintf("%s.%s,%.17g\n", name, key, v))
  d <- all[all[[outcome]] != "" & !is.na(all[[outcome]]), ]
  d$y <- if (outcome == "injury") as.numeric(d$injury == "yes") else as.numeric(d[[outcome]])
  d$T <- as.numeric(d$cameras == "yes"); d$A <- as.numeric(d$period == "after"); d$D <- d$T * d$A; d$q <- match(d$quarter, sort(unique(d$quarter)))
  if (zones && family == "poisson") { d <- d[ave(d$y, d$zone, FUN = sum) > 0, ] }
  d$w <- if (is.null(exposure)) 1 else d[[exposure]]
  n <- nrow(d); inverse <- switch(family, linear = identity, logit = plogis, probit = pnorm, exp)
  estimate <- function(leads, periods) {
    terms <- c("D", leads, if (!zones) "T", if (periods) "factor(quarter)" else "A", more, if (zones) "factor(zone)")
    f <- reformulate(terms, "y"); X <- model.matrix(f, d); k <- ncol(X); tight <- glm.control(1e-15, 200)
    if (family == "linear") {
      m <- lm(f, d); b <- coef(m); H <- solve(crossprod(X)); s <- X * resid(m); value <- as.numeric(logLik(m)); df <- n - k; plain <- H * sum(resid(m)^2) / df
    } else if (family == "negativeBinomial") {
      m <- glm.nb(update(f, . ~ . + offset(log(w))), d, control = tight)
      rows <- function(p) dnbinom(d$y, size = exp(-p[k + 1]), mu = d$w * exp(drop(X %*% p[1:k])), log = TRUE)
      # A few steps of Newton more, because glm.nb stops early.
      p <- c(coef(m), -log(m$theta)); for (i in 1:3) { J <- jacobian(rows, p); p <- p - solve(hessian(function(p) sum(rows(p)), p), colSums(J)) }
      b <- p; s <- jacobian(rows, p); H <- solve(-hessian(function(p) sum(rows(p)), p)); value <- sum(rows(p)); df <- Inf; plain <- H
    } else {
      m <- glm(f, switch(family, poisson = poisson(), logit = binomial(), probit = binomial("probit")), d, offset = log(w), control = tight)
      b <- coef(m); eta <- drop(X %*% b) + log(d$w); value <- as.numeric(logLik(m)); df <- Inf
      s <- X * switch(family, probit = { g <- 2 * d$y - 1; g * dnorm(eta) / pnorm(g * eta) }, d$y - inverse(eta))
      weight <- switch(family, poisson = exp(eta), logit = dlogis(eta), probit = { g <- 2 * d$y - 1; r <- dnorm(eta) / pnorm(g * eta); r * (r + g * eta) })
      H <- solve(crossprod(X, X * weight)); plain <- H
    }
    G <- length(unique(d[[cluster]]))
    V <- if (cluster == "none") plain else {
      scale <- G / (G - 1)
      if (family == "linear") scale <- scale * (n - 1) / (n - (k - if (zones) length(unique(d$zone)) - 1 else 0))
      scale * H %*% crossprod(rowsum(s, d[[cluster]])) %*% H
    }
    list(X = X, b = b, V = V, value = value, df = if (cluster == "none") df else G - 1)
  }
  if (cluster == "none") d$none <- 1
  m <- estimate(NULL, periods); k <- ncol(m$X)
  show <- function(key, v, s, df, turn = identity) {
    put(key, turn(v)); put(paste0(key, ".se"), s * if (identical(turn, exp)) exp(v) else 1); put(paste0(key, ".p"), 2 * pt(-abs(v / s), df))
    put(paste0(key, ".lower"), turn(v - qt(0.975, df) * s)); put(paste0(key, ".upper"), turn(v + qt(0.975, df) * s))
  }
  i <- match("D", colnames(m$X)); show("coefficient", m$b[i], sqrt(m$V[i, i]), m$df)
  for (v in more) put(paste0("se[", v, "]"), sqrt(m$V[match(v, colnames(m$X)), match(v, colnames(m$X))]))
  on <- d$D == 1; zero <- m$X; zero[, i] <- 0
  offset <- if (family %in% c("poisson", "negativeBinomial")) log(d$w) else 0 * d$w
  mu <- function(X, b) inverse(drop(X %*% b[1:k]) + offset)
  effect <- function(b) mean((mu(m$X, b) - mu(zero, b))[on]); g <- grad(effect, m$b)
  show("effect", effect(m$b), sqrt(drop(g %*% m$V %*% g)), m$df)
  if (family %in% c("poisson", "negativeBinomial")) show("ratio", m$b[i], sqrt(m$V[i, i]), m$df, exp)
  base <- mu(zero, m$b); put("expected", mean(base[on])); rate <- function(v, own) sum(v[own]) / sum(d$w[own])
  for (t in 0:1) for (a in 0:1) { own <- d$T == t & d$A == a; put(sprintf("rows[%d%d]", t, a), sum(own)); put(sprintf("mean[%d%d]", t, a), rate(d$y, own)) }
  for (q in c(1, 7, 10)) { put(sprintf("treated[%d]", q), rate(d$y, d$q == q & d$T == 1)); put(sprintf("others[%d]", q), rate(d$y, d$q == q & d$T == 0)); if (q > 6) put(sprintf("expected[%d]", q), rate(base, d$q == q & on)) }
  # The gap between the groups before the start, (279) and (280).
  d$slope <- d$T * pmin(d$q - 6, 0); s <- estimate("slope", TRUE); j <- match("slope", colnames(s$X)); show("trend", s$b[j], sqrt(s$V[j, j]), s$df)
  for (q in 1:5) d[[paste0("lead", q)]] <- d$T * (d$q == q)
  l <- estimate(paste0("lead", 1:5), TRUE); j <- match(paste0("lead", 1:5), colnames(l$X))
  if (is.finite(l$df)) { F <- drop(l$b[j] %*% solve(l$V[j, j], l$b[j])) / 5; put("gap", F); put("gap.p", pf(F, 5, l$df, lower.tail = FALSE)) }
  else { chi <- 2 * (l$value - estimate(NULL, TRUE)$value); put("gap", chi); put("gap.p", pchisq(chi, 5, lower.tail = FALSE)) }
}
report("linear", "linear", "speed", "traffic")
report("linear.simple", "linear", "speed")
report("linear.both", "linear", "speed", "traffic", periods = TRUE, zones = TRUE)
report("linear.district", "linear", "speed", "traffic", zones = TRUE, cluster = "district")
report("linear.independent", "linear", "speed", "traffic", periods = TRUE, cluster = "none")
report("logit", "logit", "injury", "traffic", periods = TRUE)
report("probit", "probit", "injury", "traffic")
report("poisson", "poisson", "crashes", "traffic", exposure = "length")
report("poisson.both", "poisson", "crashes", "traffic", periods = TRUE, zones = TRUE)
report("poisson.independent", "poisson", "crashes", cluster = "none", exposure = "length")
report("negativeBinomial", "negativeBinomial", "crashes", "traffic", periods = TRUE, exposure = "length")
