# Reference results from R (base packages only). Prints key,value pairs.
folder <- commandArgs(trailingOnly = TRUE)[1]
load <- function(name) read.csv(file.path(folder, name), na.strings = c("NA", ""), check.names = FALSE)
d <- load("crashes.csv")
out <- function(key, value) cat(sprintf("%s,%.17g\n", key, value), sep = "")

# Data summary
out("data.rows", nrow(d))
for (v in names(d)) {
  x <- d[[v]]
  out(paste0("data.", v, ".missing"), sum(is.na(x)))
  if (is.numeric(x)) {
    out(paste0("data.", v, ".mean"), mean(x, na.rm = TRUE))
    out(paste0("data.", v, ".sd"), sd(x, na.rm = TRUE))
  } else if (v == "crash_date") {
    out("data.crash_date.sum", sum(as.numeric(as.Date(x)) + 25569))
  } else {
    counts <- table(x)
    for (l in names(counts)) out(paste0("data.", v, ".n[", l, "]"), counts[[l]])
  }
}

# Descriptive statistics
for (name in c("crashes", "segments", "incidents", "intersections", "longley")) {
  data <- load(paste0(name, ".csv"))
  for (v in setdiff(names(data), "crash_date")) {
    put <- function(key, value) out(paste0("describe.", name, ".", v, ".", key), value)
    x <- data[[v]][!is.na(data[[v]])]
    if (!is.numeric(x)) {
      counts <- table(x)
      for (l in names(counts)) put(paste0("n[", l, "]"), counts[[l]])
      next
    }
    put("n", length(x)); put("mean", mean(x)); put("sd", sd(x))
    q <- quantile(x, names = FALSE)
    for (i in 1:5) put(c("min", "q1", "median", "q3", "max")[i], q[i])
    put("skewness", mean((x - mean(x))^3) / mean((x - mean(x))^2)^1.5)
  }
}

# Matrix layer
hilbert <- outer(1:6, 1:6, function(i, j) 1 / (i + j - 1))
inv <- solve(hilbert)
ev <- sort(eigen(hilbert, symmetric = TRUE)$values)
ch <- t(chol(hilbert))
for (i in 1:6) {
  out(sprintf("matrix.eigenvalue[%d]", i), ev[i])
  out(sprintf("matrix.cholesky[%d;%d]", i, i), ch[i, i])
  out(sprintf("matrix.inverse[%d;%d]", i, i), inv[i, i])
}
i <- 1:20
X <- outer(i / 10, 0:5, "^")
y <- sin(i) + i / 10
q <- qr(X)
b <- qr.coef(q, y)
xtxi <- chol2inv(qr.R(q))
for (j in 1:6) {
  out(sprintf("matrix.leastsquares.coef[%d]", j - 1), b[j])
  out(sprintf("matrix.leastsquares.xtxinv[%d]", j - 1), xtxi[j, j])
}

# Models
# refs gives the reference category of each categorical variable; event marks a binary outcome.
report <- function(name, data, outcome, vars, refs = list(), at, link = NULL) {
  put <- function(key, value) out(paste0(name, ".", key), value)
  data <- data[complete.cases(data[, c(outcome, vars)]), c(outcome, vars)]
  for (v in names(refs)) data[[v]] <- relevel(factor(data[[v]]), ref = refs[[v]])
  form <- reformulate(vars, outcome)
  binary <- !is.null(link)
  tight <- glm.control(epsilon = 1e-15, maxit = 200)
  fit <- if (binary) glm(form, binomial(link), data, control = tight) else lm(form, data)
  X <- model.matrix(fit)
  b <- coef(fit)
  y <- data[[outcome]]
  n <- nrow(X)
  assign <- attr(X, "assign")
  labels <- c("Constant", unlist(lapply(vars, function(v)
    if (v %in% names(refs)) paste0(v, "=", levels(data[[v]])[-1]) else v)))

  if (binary) {
    # Observed information. For probit, vcov(glm) uses the expected information instead.
    eta <- drop(X %*% b)
    w <- if (link == "logit") plogis(eta) * plogis(-eta) else {
      q <- 2 * y - 1
      mills <- q * exp(dnorm(eta, log = TRUE) - pnorm(q * eta, log.p = TRUE))
      mills * (mills + eta)
    }
    V <- solve(crossprod(X * sqrt(w)))
  } else V <- vcov(fit)
  se <- sqrt(diag(V))
  stat <- b / se
  df <- fit$df.residual
  p <- if (binary) 2 * pnorm(-abs(stat)) else 2 * pt(-abs(stat), df)
  crit <- if (binary) qnorm(0.975) else qt(0.975, df)

  put("n", n)
  null <- update(fit, . ~ 1)
  put("loglik", logLik(fit))
  put("loglik.null", logLik(null))
  put("aic", AIC(fit))
  put("bic", BIC(fit))
  if (binary) {
    g <- 2 * (as.numeric(logLik(fit)) - as.numeric(logLik(null)))
    put("overall.stat", g)
    put("overall.p", pchisq(g, ncol(X) - 1, lower.tail = FALSE))
    put("pseudo.r2", 1 - as.numeric(logLik(fit)) / as.numeric(logLik(null)))
    r <- rank(fitted(fit))
    n1 <- sum(y)
    put("auc", (sum(r[y == 1]) - n1 * (n1 + 1) / 2) / (n1 * (n - n1)))
  } else {
    s <- summary(fit)
    f <- s$fstatistic
    put("overall.stat", f[1])
    put("overall.p", pf(f[1], f[2], f[3], lower.tail = FALSE))
    put("r2", s$r.squared)
    put("adj.r2", s$adj.r.squared)
    put("sigma", s$sigma)
  }
  for (j in seq_along(b)) {
    key <- paste0("[", labels[j], "]")
    put(paste0("coef", key), b[j])
    put(paste0("se", key), se[j])
    put(paste0("stat", key), stat[j])
    put(paste0("p", key), p[j])
    put(paste0("lower", key), b[j] - crit * se[j])
    put(paste0("upper", key), b[j] + crit * se[j])
  }

  tests <- drop1(fit, test = if (binary) "LRT" else "F")
  R <- cor(X[, -1])
  for (k in seq_along(vars)) {
    key <- paste0("[", vars[k], "]")
    put(paste0("test.stat", key), tests[vars[k], if (binary) "LRT" else "F value"])
    put(paste0("test.p", key), tests[vars[k], if (binary) "Pr(>Chi)" else "Pr(>F)"])
    own <- which(assign[-1] == k)
    put(paste0("vif", key), if (length(own) == 1) {
      1 / (1 - summary(lm(X[, own + 1] ~ X[, -c(1, own + 1)]))$r.squared)
    } else (det(R[own, own]) * det(R[-own, -own]) / det(R))^(1 / length(own)))
  }

  # Average marginal effects by changing the data and predicting; delta method numerically.
  if (binary) {
    inv <- fit$family$linkinv
    effects <- function(b) unlist(lapply(seq_along(vars), function(k) {
      own <- which(assign == k)
      sapply(own, function(j) {
        if (!(vars[k] %in% names(refs))) return(mean(fit$family$mu.eta(drop(X %*% b))) * b[j])
        X0 <- X; X0[, own] <- 0
        X1 <- X0; X1[, j] <- 1
        mean(inv(drop(X1 %*% b)) - inv(drop(X0 %*% b)))
      })
    }))
    J <- sapply(seq_along(b), function(j) {
      h <- replace(numeric(length(b)), j, se[j] * 1e-3)
      (8 * (effects(b + h) - effects(b - h)) - (effects(b + 2 * h) - effects(b - 2 * h))) / (12 * h[j])
    })
    ame <- effects(b)
    ame.se <- sqrt(diag(J %*% V %*% t(J)))
    for (j in seq_along(ame)) {
      put(paste0("ame[", labels[j + 1], "]"), ame[j])
      put(paste0("ame.se[", labels[j + 1], "]"), ame.se[j])
    }
  }

  new <- as.data.frame(at)
  if (binary) {
    x <- model.matrix(delete.response(terms(fit)), new, xlev = fit$xlevels)
    e <- drop(x %*% b)
    s <- sqrt(drop(x %*% V %*% t(x)))
    put("predict", predict(fit, new, type = "response"))
    put("predict.lower", inv(e - crit * s))
    put("predict.upper", inv(e + crit * s))
  } else {
    ci <- predict(fit, new, interval = "confidence")
    pi <- predict(fit, new, interval = "prediction")
    put("predict", ci[1]); put("predict.lower", ci[2]); put("predict.upper", ci[3])
    put("predict.new.lower", pi[2]); put("predict.new.upper", pi[3])
  }
}

report("linear.speeds", load("speeds.csv"), "speed85",
       c("speed_limit", "lane_width", "heavy_share", "road_type", "median"),
       list(road_type = "Rural", median = "No"),
       list(speed_limit = 80, lane_width = 3.5, heavy_share = 10, road_type = "Urban", median = "Yes"))
longley <- load("longley.csv")
report("linear.longley", longley, "Employed", setdiff(names(longley), "Employed"),
       at = as.list(longley[16, names(longley) != "Employed"]))
for (link in c("logit", "probit")) {
  report(paste0(link, ".injury"), d, "injury", c("speed_limit", "aadt", "lane_width", "lighting", "helmet"),
         list(lighting = "Daylight", helmet = "No"),
         list(speed_limit = 80, aadt = 20000, lane_width = 3.5, lighting = "Dark - unlit", helmet = "Yes"), link)
  # Few distinct values, so that many rows share a probability.
  report(paste0(link, ".ties"), d, "injury", c("speed_limit", "helmet", "severity"),
         list(helmet = "No", severity = "Fatal"),
         list(speed_limit = 80, helmet = "Yes", severity = "Serious"), link)
}

# ---- Maximum likelihood models beyond glm() ----
# Each uses the established R function for the estimates and log-likelihood. Those functions
# stop at looser tolerances or use other kinds of standard error, so the estimates are
# polished, and the observed information found, by differentiating an independently written
# log-likelihood numerically.
richardson <- function(f) {
  a <- lapply(c(1, 1 / 2, 1 / 4), f)
  b <- list((4 * a[[2]] - a[[1]]) / 3, (4 * a[[3]] - a[[2]]) / 3)
  (16 * b[[2]] - b[[1]]) / 15
}
unit <- function(p, j, h) replace(numeric(length(p)), j, h)
gradient <- function(f, p, s) sapply(seq_along(p), function(j)
  richardson(function(k) (f(p + unit(p, j, 0.1 * k * s[j])) - f(p - unit(p, j, 0.1 * k * s[j]))) / (0.2 * k * s[j])))
hessian <- function(f, p, s) {
  H <- matrix(0, length(p), length(p))
  f0 <- f(p)
  for (i in seq_along(p)) for (j in seq_len(i)) {
    H[i, j] <- H[j, i] <- richardson(function(k) {
      a <- unit(p, i, 0.2 * k * s[i]); b <- unit(p, j, 0.2 * k * s[j])
      if (i == j) (f(p + a) - 2 * f0 + f(p - a)) / (0.2 * k * s[i])^2
      else (f(p + a + b) - f(p + a - b) - f(p - a + b) + f(p - a - b)) / (0.16 * k^2 * s[i] * s[j])
    })
  }
  H
}
scales <- function(f, p) sapply(seq_along(p), function(j) {
  s <- 0.1
  for (r in 1:20) {
    curvature <- -(f(p + unit(p, j, s)) - 2 * f(p) + f(p - unit(p, j, s))) / s^2
    s <- if (is.finite(curvature) && curvature > 0) 0.2 / sqrt(curvature) else s / 10
  }
  s * 5
})
polish <- function(f, p) {
  s <- scales(f, p)
  for (r in 1:3) p <- p - drop(solve(hessian(f, p, s), gradient(f, p, s)))
  list(par = p, V = solve(-hessian(f, p, s)))
}
prepare <- function(data, needed, vars, refs) {
  data <- data[complete.cases(data[, c(needed, vars)]), c(needed, vars)]
  for (v in names(refs)) data[[v]] <- relevel(factor(data[[v]]), ref = refs[[v]])
  X <- model.matrix(reformulate(vars), data)
  labels <- c("Constant", unlist(lapply(vars, function(v)
    if (v %in% names(refs)) paste0(v, "=", levels(data[[v]])[-1]) else v)))
  list(data = data, X = X, labels = labels, assign = attr(X, "assign"), vars = vars, refs = refs)
}
crit <- qnorm(0.975)

# fit(vars) gives the package's estimates and log-likelihood; ll(p, X) is written here.
# labels names the coefficients, which come first in p.
mlreport <- function(name, m, fit, ll, labels = m$labels, null = NULL, pseudo = TRUE, V = NULL) {
  put <- function(key, value) out(paste0(name, ".", key), value)
  full <- fit(m$vars)
  est <- polish(function(p) ll(p, m$X), full$par)
  stopifnot(max(abs(est$par - full$par) / sqrt(diag(est$V))) < 1e-2,
            abs(ll(full$par, m$X) - full$value) < 1e-6)
  # Where the package has the exact observed information, use it; the numerical one must agree.
  if (!is.null(full$V)) {
    stopifnot(max(abs(sqrt(diag(full$V)) / sqrt(diag(est$V)) - 1)) < 1e-6)
    est$V <- full$V
  }
  if (!is.null(V)) est$V <- V(est)
  p <- est$par; V <- est$V; n <- nrow(m$X)
  null <- if (is.null(null)) fit(character())$value else null
  value <- ll(p, m$X)
  q <- length(labels) / length(m$labels)
  slopes <- sum(!grepl("Constant$", labels))
  put("n", n); put("loglik", value); put("loglik.null", null)
  put("aic", 2 * length(p) - 2 * value); put("bic", log(n) * length(p) - 2 * value)
  put("overall.stat", 2 * (value - null))
  put("overall.p", pchisq(2 * (value - null), slopes, lower.tail = FALSE))
  if (pseudo) put("pseudo.r2", 1 - value / null)
  coefficients(name, labels, p, sqrt(diag(V)))
  R <- cor(m$X[, -1])
  for (k in seq_along(m$vars)) {
    own <- which(m$assign[-1] == k)
    g <- 2 * (value - fit(m$vars[-k])$value)
    put(paste0("test.stat[", m$vars[k], "]"), g)
    put(paste0("test.p[", m$vars[k], "]"),
        pchisq(g, slopes * length(own) / (length(m$labels) - 1), lower.tail = FALSE))
    put(paste0("vif[", m$vars[k], "]"), (det(R[own, own, drop = FALSE]) *
      det(R[-own, -own, drop = FALSE]) / det(R))^(1 / length(own)))
  }
  est
}
coefficients <- function(name, labels, b, se) for (j in seq_along(labels)) {
  key <- paste0("[", labels[j], "]")
  put <- function(k, value) out(paste0(name, ".", k, key), value)
  put("coef", b[j]); put("se", se[j]); put("stat", b[j] / se[j]); put("p", 2 * pnorm(-abs(b[j] / se[j])))
  put("lower", b[j] - crit * se[j]); put("upper", b[j] + crit * se[j])
}
# Values of a function of the parameters, with delta-method standard errors.
delta <- function(f, est) {
  J <- gradientRows(f, est$par, sqrt(diag(est$V)))
  sqrt(diag(J %*% est$V %*% t(J)))
}
gradientRows <- function(f, p, s) matrix(sapply(seq_along(p), function(j)
  richardson(function(k) (f(p + unit(p, j, 0.1 * k * s[j])) - f(p - unit(p, j, 0.1 * k * s[j]))) / (0.2 * k * s[j]))),
  ncol = length(p))
# Average marginal effects of mean(p, X), which returns one column per outcome category.
ames <- function(name, m, est, mean, categories = "") {
  effects <- function(p) unlist(lapply(seq_along(m$vars), function(k) {
    own <- which(m$assign == k)
    lapply(own, function(j) {
      if (!(m$vars[k] %in% names(m$refs))) {
        h <- 1e-2 * sd(m$X[, j])
        return(colMeans(richardson(function(r) {
          up <- m$X; down <- m$X
          up[, j] <- up[, j] + r * h; down[, j] <- down[, j] - r * h
          (mean(p, up) - mean(p, down)) / (2 * r * h)
        })))
      }
      off <- m$X; off[, own] <- 0
      on <- off; on[, j] <- 1
      colMeans(mean(p, on) - mean(p, off))
    })
  }))
  value <- effects(est$par); se <- delta(effects, est)
  keys <- outer(ifelse(categories == "", "", paste0(categories, ":")), m$labels[-1], paste0)
  for (j in seq_along(value)) {
    out(paste0(name, ".ame[", keys[j], "]"), value[j])
    out(paste0(name, ".ame.se[", keys[j], "]"), se[j])
  }
}
extra <- function(name, kind, log.value, se) {
  put <- function(k, value) out(paste0(name, ".", k, "[", kind, "]"), value)
  put("extra", exp(log.value)); put("extra.se", exp(log.value) * se)
  put("extra.lower", exp(log.value - crit * se)); put("extra.upper", exp(log.value + crit * se))
}
row <- function(m, at) {
  new <- as.data.frame(at)
  for (v in names(m$refs)) new[[v]] <- factor(new[[v]], levels(m$data[[v]]))
  model.matrix(reformulate(m$vars), new)
}
tight <- glm.control(epsilon = 1e-15, maxit = 200)

# Counts
segments <- load("segments.csv")
# Poisson-Lindley has no package here. By definition it is a mixture of a geometric and a negative
# binomial of size 2, in shares theta/(1 + theta) and 1/(1 + theta), with means 1/theta and 2/theta.
plindley <- function(y, mu) {
  theta <- (1 - mu + sqrt((mu - 1)^2 + 8 * mu)) / (2 * mu)
  theta / (1 + theta) * dnbinom(y, size = 1, mu = 1 / theta) + dnbinom(y, size = 2, mu = 2 / theta) / (1 + theta)
}
for (family in c("poisson", "nb", "lindley")) for (exposure in c(TRUE, FALSE)) {
  name <- paste0(family, ".", if (exposure) "exposure" else "plain")
  m <- prepare(segments, c("crashes", "length_km"), c("aadt_thousands", "curvature", "surface", "shoulder"),
               list(surface = "Dry", shoulder = "No"))
  off <- if (exposure) log(m$data$length_km) else rep(0, nrow(m$data))
  y <- m$data$crashes
  k <- ncol(m$X)
  run <- function(vars, nb = family == "nb") {
    d <- cbind(m$data, off = off)
    form <- reformulate(c("offset(off)", if (length(vars)) vars else "1"), "crashes")
    if (family == "lindley") {
      X <- model.matrix(reformulate(if (length(vars)) vars else "1"), m$data)
      start <- glm(form, poisson, d, control = tight)
      s <- sqrt(diag(vcov(start)))
      f <- function(p) sum(log(plindley(y, exp(drop(X %*% p) + off))))
      best <- optim(rep(0, ncol(X)), function(u) -f(coef(start) + u * s), method = "BFGS", control = list(reltol = 1e-15))
      best <- polish(f, coef(start) + best$par * s)
      return(list(par = best$par, value = f(best$par)))
    }
    f <- if (nb) MASS::glm.nb(form, d, control = tight) else glm(form, poisson, d, control = tight)
    list(par = c(coef(f), if (nb) -log(f$theta)), value = as.numeric(logLik(f)),
         V = if (!nb) vcov(f))
  }
  ll <- function(p, X) {
    mu <- exp(drop(X %*% p[1:k]) + off)
    if (family == "lindley") return(sum(log(plindley(y, mu))))
    sum(if (family == "nb") dnbinom(y, size = exp(-p[k + 1]), mu = mu, log = TRUE) else dpois(y, mu, log = TRUE))
  }
  est <- mlreport(name, m, run, ll)
  if (family == "nb") {
    extra(name, "overdispersion", est$par[k + 1], sqrt(est$V[k + 1, k + 1]))
    g <- 2 * (ll(est$par, m$X) - run(m$vars, FALSE)$value)
    out(paste0(name, ".extra.stat"), g)
    out(paste0(name, ".extra.p"), pchisq(g, 1, lower.tail = FALSE) / 2)
  } else if (family == "poisson") {
    mu <- exp(drop(m$X %*% est$par) + off)
    out(paste0(name, ".pearson"), sum((y - mu)^2 / mu) / (length(y) - k))
  }
  means <- exp(drop(m$X %*% est$par[1:k]) + off)
  for (count in 0:3) out(paste0(name, ".count.share[", count, "]"), mean(
    if (family == "lindley") plindley(count, means) else
    if (family == "nb") dnbinom(count, size = exp(-est$par[k + 1]), mu = means) else dpois(count, means)))
  ames(name, m, est, function(p, X) cbind(exp(drop(X %*% p[1:k]) + off)))
  x <- row(m, list(aadt_thousands = 8, curvature = 3, surface = "Poor", shoulder = "Yes"))
  e <- drop(x %*% est$par[1:k]) + if (exposure) log(2) else 0
  s <- sqrt(drop(x %*% est$V[1:k, 1:k] %*% t(x)))
  out(paste0(name, ".predict"), exp(e))
  out(paste0(name, ".predict.lower"), exp(e - crit * s))
  out(paste0(name, ".predict.upper"), exp(e + crit * s))
}

# Ordered and multinomial outcomes
severity <- c("No injury", "Minor", "Serious", "Fatal")
for (model in c("ologit", "oprobit", "mlogit")) {
  name <- paste0(model, ".severity")
  m <- prepare(d, "severity", c("speed_limit", "aadt", "lighting", "helmet"), list(lighting = "Daylight", helmet = "No"))
  m$data$severity <- factor(m$data$severity, severity)
  # The packages' optimisers need variables of similar size, so aadt enters them in 10,000s.
  pkg <- transform(m$data, aadt = aadt / 1e4, speed_limit = speed_limit / 100)
  unscale <- function(b) { b <- as.matrix(b); u <- c(aadt = 1e4, speed_limit = 100)
    for (v in names(u)) if (v %in% rownames(b)) b[v, ] <- b[v, ] / u[[v]]
    b }
  y <- as.integer(m$data$severity)
  k <- ncol(m$X)
  form <- function(vars) reformulate(if (length(vars)) vars else "1", "severity")
  if (model == "mlogit") {
    run <- function(vars) {
      f <- nnet::multinom(form(vars), pkg, trace = FALSE, reltol = 1e-16, abstol = 1e-16, maxit = 2000)
      list(par = c(unscale(t(coef(f)))), value = as.numeric(logLik(f)))
    }
    prob <- function(p, X) {
      e <- cbind(0, X %*% matrix(p, ncol = 3))
      exp(e - apply(e, 1, max)) / rowSums(exp(e - apply(e, 1, max)))
    }
    labels <- c(outer(m$labels, severity[-1], function(a, b) paste0(b, ":", a)))
    null <- sum(log(table(y)[y] / length(y)))
  } else {
    F <- if (model == "ologit") plogis else pnorm
    run <- function(vars) {
      if (!length(vars)) return(list(value = sum(log(table(y)[y] / length(y)))))
      f <- MASS::polr(form(vars), pkg, method = if (model == "ologit") "logistic" else "probit",
                      control = list(reltol = 1e-16, maxit = 1000))
      list(par = c(unscale(coef(f)), f$zeta), value = as.numeric(logLik(f)))
    }
    prob <- function(p, X) {
      e <- drop(X[, -1, drop = FALSE] %*% p[1:(k - 1)])
      cum <- cbind(0, matrix(sapply(p[k:(k + 2)], function(z) F(z - e)), ncol = 3), 1)
      cum[, -1, drop = FALSE] - cum[, -5, drop = FALSE]
    }
    labels <- m$labels[-1]
    null <- NULL
  }
  ll <- function(p, X) sum(log(prob(p, X)[cbind(seq_along(y), y)]))
  est <- mlreport(name, m, run, ll, labels, null)
  fitted <- prob(est$par, m$X)
  out(paste0(name, ".share.correct"), mean(max.col(fitted, "first") == y))
  if (model != "mlogit") for (c in 1:3) {
    s <- sqrt(est$V[k - 1 + c, k - 1 + c]); z <- est$par[k - 1 + c]
    put <- function(key, v) out(paste0(name, ".", key, "[", severity[c], "|", severity[c + 1], "]"), v)
    put("extra", z); put("extra.se", s); put("extra.lower", z - crit * s); put("extra.upper", z + crit * s)
  }
  ames(name, m, est, prob, severity)
  x <- row(m, list(speed_limit = 80, aadt = 20000, lighting = "Dark - unlit", helmet = "Yes"))
  value <- drop(prob(est$par, x)); s <- delta(function(p) drop(prob(p, x)), est)
  for (c in 1:4) {
    out(paste0(name, ".predict[", severity[c], "]"), value[c])
    out(paste0(name, ".predict.lower[", severity[c], "]"), value[c] - crit * s[c])
    out(paste0(name, ".predict.upper[", severity[c], "]"), value[c] + crit * s[c])
  }
}

# Durations
library(survival)
incidents <- load("incidents.csv")
for (model in c("exponential", "weibull", "logNormal", "logLogistic", "cox")) {
  name <- paste0(model, ".incidents")
  m <- prepare(incidents, c("duration_min", "cleared"), c("lanes_blocked", "response_min", "incident_type", "truck_involved"),
               list(incident_type = "Breakdown", truck_involved = "No"))
  time <- m$data$duration_min
  event <- m$data$cleared == "Yes"
  k <- ncol(m$X)
  form <- function(vars) reformulate(if (length(vars)) vars else "1", "Surv(duration_min, cleared == \"Yes\")")
  if (model != "cox") {
    shaped <- model != "exponential"
    beyond <- function(t, eta, s) switch(model,
      exponential = pexp(t, exp(-eta), lower.tail = FALSE),
      weibull = pweibull(t, s, exp(eta), lower.tail = FALSE),
      logNormal = plnorm(t, eta, 1 / s, lower.tail = FALSE),
      logLogistic = plogis(log(t), eta, 1 / s, lower.tail = FALSE))
    run <- function(vars) {
      f <- survreg(form(vars), m$data, dist = tolower(model), control = survreg.control(rel.tolerance = 1e-14, maxiter = 200))
      flip <- diag(c(rep(1, length(coef(f))), if (shaped) -1), nrow(f$var))  # from log(scale) to log(shape)
      list(par = c(coef(f), if (shaped) -log(f$scale)), value = f$loglik[2], V = flip %*% f$var %*% flip)
    }
    ll <- function(p, X) {
      eta <- drop(X %*% p[1:k]); s <- if (shaped) exp(p[k + 1]) else 1
      sum(ifelse(event, switch(model,
        exponential = dexp(time, exp(-eta), log = TRUE),
        weibull = dweibull(time, s, exp(eta), log = TRUE),
        logNormal = dlnorm(time, eta, 1 / s, log = TRUE),
        logLogistic = dlogis(log(time), eta, 1 / s, log = TRUE) - log(time)), log(beyond(time, eta, s))))
    }
    est <- mlreport(name, m, run, ll)
    if (model == "weibull") extra(name, "weibullShape", est$par[k + 1], sqrt(est$V[k + 1, k + 1]))
    if (model %in% c("logNormal", "logLogistic")) extra(name, "durationScale", -est$par[k + 1], sqrt(est$V[k + 1, k + 1]))
    shape <- function(p) if (shaped) exp(p[k + 1]) else 1
    x <- row(m, list(lanes_blocked = 2, response_min = 15, incident_type = "Crash", truck_involved = "Yes"))
    middle <- function(p) {
      eta <- drop(x %*% p[1:k])
      switch(model, exponential = log(qexp(0.5, exp(-eta))), weibull = log(qweibull(0.5, shape(p), exp(eta))),
             logNormal = log(qlnorm(0.5, eta, 1 / shape(p))), logLogistic = qlogis(0.5, eta, 1 / shape(p)))
    }
    average <- function(t) mean(beyond(t, drop(m$X %*% est$par[1:k]), shape(est$par)))
  } else {
    run <- function(vars) {
      f <- coxph(form(vars), m$data, ties = "efron", control = coxph.control(eps = 1e-14, toler.chol = 1e-16, iter.max = 100))
      list(par = coef(f), value = tail(f$loglik, 1), V = f$var)
    }
    ll <- function(p, X) {
      eta <- drop(X[, -1, drop = FALSE] %*% p)
      sum(sapply(unique(time[event]), function(t) {
        dead <- eta[event & time == t]
        sum(dead) - sum(log(sum(exp(eta[time >= t])) - (seq_along(dead) - 1) / length(dead) * sum(exp(dead))))
      }))
    }
    est <- mlreport(name, m, run, ll, m$labels[-1])
    x <- row(m, list(lanes_blocked = 2, response_min = 15, incident_type = "Crash", truck_involved = "Yes"))[-1]
    base <- c(mean(m$data$lanes_blocked), mean(m$data$response_min), 0, 0, 0)
    middle <- function(p) sum((x - base) * p)
    f <- coxph(form(m$vars), m$data, ties = "efron", control = coxph.control(eps = 1e-14, toler.chol = 1e-16, iter.max = 100))
    H <- basehaz(f, centered = FALSE)
    average <- function(t) mean(exp(-tail(H$hazard[H$time <= t], 1) * exp(drop(m$X[, -1] %*% est$par))))
  }
  s <- delta(middle, est)
  out(paste0(name, ".predict"), exp(middle(est$par)))
  out(paste0(name, ".predict.lower"), exp(middle(est$par) - crit * s))
  out(paste0(name, ".predict.upper"), exp(middle(est$par) + crit * s))
  km <- survfit(Surv(time, event) ~ 1)
  for (t in c(10, 30, 60)) {
    out(paste0(name, ".km[", t, "]"), summary(km, times = t)$surv)
    last <- max(time[event & time <= t])  # the curves are kept only at times when a duration ended
    out(paste0(name, ".survival[", t, "]"), average(last))
  }
}

# Random intercepts
sites <- load("sites.csv")
name <- "mixed.sites"
m <- prepare(sites, c("speed", "site"), c("headway_s", "vehicle_type", "speed_limit", "camera"), list(vehicle_type = "Car", camera = "No"))
k <- ncol(m$X)
y <- m$data$speed
members <- split(seq_along(y), m$data$site)
run <- function(vars) {
  f <- nlme::lme(reformulate(if (length(vars)) vars else "1", "speed"), m$data, random = ~ 1 | site, method = "ML",
                 control = nlme::lmeControl(tolerance = 1e-12, msTol = 1e-14, opt = "optim", reltol = 1e-15))
  list(par = c(nlme::fixef(f), log(sqrt(nlme::getVarCov(f)[1, 1])), log(f$sigma)), value = as.numeric(logLik(f)), fit = f)
}
variance <- function(p, n) exp(2 * p[k + 1]) + diag(exp(2 * p[k + 2]), n)
ll <- function(p, X) {
  r <- y - drop(X %*% p[1:k])
  sum(sapply(members, function(i) {
    U <- chol(variance(p, length(i)))
    -length(i) / 2 * log(2 * pi) - sum(log(diag(U))) - sum(backsolve(U, r[i], transpose = TRUE)^2) / 2
  }))
}
# Coefficients get the usual (X'V^-1 X)^-1; lme() gives the same.
fixed <- function(est) {
  A <- Reduce(`+`, lapply(members, function(i) t(m$X[i, ]) %*% solve(variance(est$par, length(i)), m$X[i, ])))
  V <- matrix(0, k + 2, k + 2)
  V[1:k, 1:k] <- solve(A)
  V[k + 1:2, k + 1:2] <- est$V[k + 1:2, k + 1:2]
  stopifnot(max(abs(sqrt(diag(V)[1:k]) / sqrt(diag(run(m$vars)$fit$varFix)) - 1)) < 1e-4)
  V
}
est <- mlreport(name, m, run, ll, pseudo = FALSE, V = fixed)
extra(name, "groupDeviation", est$par[k + 1], sqrt(est$V[k + 1, k + 1]))
extra(name, "residualDeviation", est$par[k + 2], sqrt(est$V[k + 2, k + 2]))
g <- 2 * (ll(est$par, m$X) - as.numeric(logLik(lm(reformulate(m$vars, "speed"), m$data))))
out(paste0(name, ".extra.stat"), g)
out(paste0(name, ".extra.p"), pchisq(g, 1, lower.tail = FALSE) / 2)
out(paste0(name, ".icc"), exp(2 * est$par[k + 1]) / sum(exp(2 * est$par[k + 1:2])))
r <- y - drop(m$X %*% est$par[1:k])
effect <- sapply(members, function(i) exp(2 * est$par[k + 1]) * sum(solve(variance(est$par, length(i)), r[i])))
stopifnot(max(abs(effect - nlme::ranef(run(m$vars)$fit)[names(members), 1])) < 1e-3)
for (s in names(members)[1:5]) out(paste0(name, ".group[", s, "]"), effect[[s]])
x <- row(m, list(headway_s = 4, vehicle_type = "Truck", speed_limit = 80, camera = "Yes"))
e <- drop(x %*% est$par[1:k]); s <- sqrt(drop(x %*% est$V[1:k, 1:k] %*% t(x)))
out(paste0(name, ".predict"), e)
out(paste0(name, ".predict.lower"), e - crit * s)
out(paste0(name, ".predict.upper"), e + crit * s)

# Zero-inflated and Conway-Maxwell-Poisson counts, with glmmTMB
suppressPackageStartupMessages(library(glmmTMB))
intersections <- load("intersections.csv")
support <- 0:250
log.factorial <- lgamma(support + 1)
# log P(y) at mean mu, for each row (or a matrix with one column per count in `at`).
cmp <- function(mu, nu, y = NULL, at = NULL) {
  theta <- nu * log(pmax(mu + (nu - 1) / (2 * nu), mu / 10))
  for (r in 1:60) {
    w <- outer(theta, support) - outer(nu, log.factorial)
    top <- w[cbind(seq_along(mu), max.col(w, "first"))]
    w <- exp(w - top)
    total <- rowSums(w)
    m <- drop(w %*% support) / total
    step <- (log(m) - log(mu)) * m / (drop(w %*% support^2) / total - m^2)
    if (max(abs(step)) < 1e-13) break
    theta <- theta - pmax(-1, pmin(1, step))
  }
  z <- top + log(total)
  if (is.null(at)) y * theta - nu * lgamma(y + 1) - z else outer(theta, at) - outer(nu, lgamma(at + 1)) - z
}
cases <- list(
  list("zip.plain", "zip", TRUE, character()), list("zip.second", "zip", TRUE, c("vehicles_thousands", "signal")),
  list("zinb.plain", "zinb", TRUE, character()), list("zinb.second", "zinb", TRUE, c("vehicles_thousands", "signal")),
  list("cmp.plain", "cmp", FALSE, character()), list("cmp.exposure", "cmp", TRUE, character()),
  list("hcmp.second", "cmp", FALSE, c("vehicles_thousands", "signal")))
for (case in cases) {
  name <- case[[1]]; kind <- case[[2]]; others <- case[[4]]
  inflated <- kind != "cmp"
  outcome <- if (inflated) "angle_crashes" else "near_misses"
  vars <- c("vehicles_thousands", "approach_speed", "lighting", if (!inflated) "signal")
  refs <- list(lighting = "Good", signal = "No")
  m <- prepare(intersections, c(outcome, "years"), vars, refs[names(refs) %in% vars])
  # Both parts use the same rows, those complete in every variable.
  all <- intersections[rownames(m$data), ]
  for (v in names(refs)) all[[v]] <- relevel(factor(all[[v]]), ref = refs[[v]])
  all$off <- if (case[[3]]) log(all$years) else 0
  off <- all$off
  design <- function(v, data) model.matrix(reformulate(if (length(v)) v else "1"), data)
  Z <- design(others, all)
  y <- all[[outcome]]
  k <- ncol(m$X); q <- ncol(Z)
  package <- function(vars, others, kind) {
    form <- reformulate(c("offset(off)", if (length(vars)) vars else "1"), outcome)
    second <- reformulate(if (length(others)) others else "1")
    f <- glmmTMB(form, all, if (kind == "zip") poisson else if (kind == "zinb") nbinom2 else compois,
                 ziformula = if (kind == "cmp") ~0 else second, dispformula = if (kind == "cmp") second else ~1,
                 control = glmmTMBControl(optCtrl = list(iter.max = 2000, eval.max = 4000, rel.tol = 1e-15, x.tol = 0)))
    e <- fixef(f)
    # glmmTMB's dispersion is 1/nu for compois and 1/alpha for nbinom2, on the log scale.
    list(par = c(e$cond, if (kind == "cmp") -e$disp else e$zi, if (kind == "zinb") -e$disp),
         value = as.numeric(logLik(f)))
  }
  run <- function(vars) package(vars, others, kind)
  mass <- function(p, X, Z, off, count = y) {
    mu <- exp(drop(X %*% p[1:k]) + off); s <- drop(Z %*% p[k + 1:q])
    if (kind == "cmp") return(cmp(mu, exp(s), count))
    base <- if (kind == "zip") dpois(count, mu) else dnbinom(count, size = exp(-p[k + q + 1]), mu = mu)
    log(plogis(s) * (count == 0) + plogis(s, lower.tail = FALSE) * base)
  }
  ll <- function(p, X) sum(mass(p, X, Z, off))
  est <- mlreport(name, m, run, ll, pseudo = kind == "cmp" && !length(others))
  second <- c("Constant", unlist(lapply(others, function(v) if (v %in% names(refs)) paste0(v, "=", levels(all[[v]])[-1]) else v)))
  own <- k + 1:q
  se <- sqrt(diag(est$V))
  value <- ll(est$par, m$X)
  if (inflated || length(others)) {
    for (j in 1:q) {
      out(paste0(name, ".second.coef[", second[j], "]"), est$par[own[j]])
      out(paste0(name, ".second.se[", second[j], "]"), se[own[j]])
    }
    for (v in others) {
      g <- 2 * (value - package(vars, setdiff(others, v), kind)$value)
      out(paste0(name, ".second.test.stat[", v, "]"), g)
      out(paste0(name, ".second.test.p[", v, "]"), pchisq(g, 1, lower.tail = FALSE))
    }
  } else extra(name, "cmpDispersion", est$par[own], se[own])
  if (inflated) out(paste0(name, ".extra.zeros"), mean(plogis(Z %*% est$par[own])))
  if (kind == "zinb") extra(name, "overdispersion", est$par[k + q + 1], se[k + q + 1])
  simpler <- if (kind == "zinb") package(vars, others, "zip")$value
    else if (length(others) && !inflated) package(vars, character(), "cmp")$value
    else if (!length(others)) as.numeric(logLik(glm(reformulate(c("offset(off)", vars), outcome), poisson, all, control = tight)))
  if (!is.null(simpler)) {
    g <- 2 * (value - simpler)
    out(paste0(name, ".extra.stat"), g)
    out(paste0(name, ".extra.p"), pchisq(g, max(1, length(others) * !inflated), lower.tail = FALSE) / (if (inflated) 2 else 1))
  }
  for (count in 0:3) out(paste0(name, ".count.share[", count, "]"), mean(exp(mass(est$par, m$X, Z, off, rep(count, length(y))))))
  mean.count <- function(p, X, Z, off) exp(drop(X %*% p[1:k]) + off) *
    (if (inflated) plogis(drop(Z %*% p[own]), lower.tail = FALSE) else 1)
  # Marginal effects change the variable in both parts.
  changed <- function(v, value) { d <- all; d[[v]] <- value; list(design(vars, d), design(others, d)) }
  union <- unique(c(vars, if (inflated) others))
  pairs <- list(); keys <- c()
  for (v in union) {
    if (v %in% names(refs)) for (level in levels(all[[v]])[-1]) {
      f <- function(l) changed(v, factor(l, levels(all[[v]])))
      pairs[[length(pairs) + 1]] <- list(list(f(level), f(refs[[v]]), 1))
      keys <- c(keys, paste0(v, "=", level))
    } else {
      h <- 1e-2 * sd(all[[v]])
      # Sixth-order central differences.
      pairs[[length(pairs) + 1]] <- lapply(1:3, function(r)
        list(changed(v, all[[v]] + r * h), changed(v, all[[v]] - r * h), c(45, -9, 1)[r] / (60 * h)))
      keys <- c(keys, v)
    }
  }
  effects <- function(p) sapply(pairs, function(terms) sum(sapply(terms, function(t)
    t[[3]] * mean(mean.count(p, t[[1]][[1]], t[[1]][[2]], off) - mean.count(p, t[[2]][[1]], t[[2]][[2]], off)))))
  ame <- effects(est$par); ame.se <- delta(effects, est)
  for (j in seq_along(keys)) {
    out(paste0(name, ".ame[", keys[j], "]"), ame[j])
    out(paste0(name, ".ame.se[", keys[j], "]"), ame.se[j])
  }
  new <- data.frame(vehicles_thousands = 20, approach_speed = 60, lighting = factor("Poor", levels(all$lighting)),
                    signal = factor("Yes", levels(all$signal)))
  middle <- function(p) log(mean.count(p, design(vars, new), design(others, new), if (case[[3]]) log(2) else 0))
  s <- delta(middle, est)
  out(paste0(name, ".predict"), exp(middle(est$par)))
  out(paste0(name, ".predict.lower"), exp(middle(est$par) - crit * s))
  out(paste0(name, ".predict.upper"), exp(middle(est$par) + crit * s))
}

# Negative binomial-Lindley with the Lindley mean at 1, which makes theta = sqrt(2). A negative
# binomial is itself a Poisson averaged over a gamma variable g, so this takes the averages in the
# other order from the engine: over the Lindley distribution exactly, as in plindley, then over g.
nblindley <- function(y, mu, log.alpha) {
  size <- exp(-log.alpha); theta <- sqrt(2); h <- 0.1
  u <- seq(-38 / min(size, 1), log(60 / min(size, 1) + 3), by = h)  # log g, by the trapezoidal rule
  w <- h * exp(size * log(size) - lgamma(size) + size * (u - exp(u)))
  odds <- outer(mu / theta, exp(u))
  share <- odds / (1 + odds)
  inside <- share^y / (1 + odds) * (theta + (y + 1) / (1 + odds)) / (1 + theta)
  drop(inside %*% w)
}
for (exposure in c(TRUE, FALSE)) {
  name <- paste0("nblindley.", if (exposure) "exposure" else "plain")
  m <- prepare(intersections, c("angle_crashes", "years"), c("vehicles_thousands", "approach_speed", "lighting"),
               list(lighting = "Good"))
  y <- m$data$angle_crashes
  off <- if (exposure) log(m$data$years) else rep(0, length(y))
  k <- ncol(m$X)
  ll <- function(p, X) sum(log(nblindley(y, exp(drop(X %*% p[-length(p)]) + off), p[length(p)])))
  run <- function(vars) {
    X <- model.matrix(reformulate(if (length(vars)) vars else "1"), m$data)
    start <- glm.fit(X, y, offset = off, family = poisson())
    b <- c(start$coefficients, -0.5)
    s <- c(sqrt(diag(chol2inv(start$qr$qr[seq_len(ncol(X)), seq_len(ncol(X)), drop = FALSE]))), 0.2)
    best <- optim(rep(0, length(b)), function(u) -ll(b + u * s, X), method = "BFGS", control = list(reltol = 1e-15))
    best <- polish(function(p) ll(p, X), b + best$par * s)
    list(par = best$par, value = ll(best$par, X))
  }
  # Differentiating with centred variables, which are far less correlated with the constant,
  # keeps more digits in the standard errors.
  centred <- function(est) {
    back <- diag(k + 1)
    back[1, 2:k] <- -colMeans(m$X)[-1]
    V <- polish(function(q) ll(drop(back %*% q), m$X), solve(back, est$par))$V
    back %*% V %*% t(back)
  }
  est <- mlreport(name, m, run, ll, V = centred)
  extra(name, "overdispersion", est$par[k + 1], sqrt(est$V[k + 1, k + 1]))
  means <- exp(drop(m$X %*% est$par[1:k]) + off)
  for (count in 0:3) out(paste0(name, ".count.share[", count, "]"), mean(nblindley(count, means, est$par[k + 1])))
  ames(name, m, est, function(p, X) cbind(exp(drop(X %*% p[1:k]) + off)))
  x <- row(m, list(vehicles_thousands = 20, approach_speed = 60, lighting = "Poor"))
  e <- drop(x %*% est$par[1:k]) + if (exposure) log(2) else 0
  s <- sqrt(drop(x %*% est$V[1:k, 1:k] %*% t(x)))
  out(paste0(name, ".predict"), exp(e))
  out(paste0(name, ".predict.lower"), exp(e - crit * s))
  out(paste0(name, ".predict.upper"), exp(e + crit * s))
}

# Binary outcomes with a random intercept for each crossing. The integral over it uses
# Gauss-Legendre quadrature on short pieces, where the app uses the trapezoidal rule.
crossings <- load("crossings.csv")
legendre <- function(pieces, reach = 9, n = 10) {
  i <- seq_len(n - 1); b <- i / sqrt(4 * i^2 - 1); J <- matrix(0, n, n)
  J[cbind(i, i + 1)] <- J[cbind(i + 1, i)] <- b
  e <- eigen(J, symmetric = TRUE); half <- reach / pieces
  centres <- seq(-reach + half, reach - half, by = 2 * half)
  list(v = as.vector(outer(e$values * half, centres, `+`)), w = rep(2 * e$vectors[1, ]^2 * half, pieces))
}
randomIntercept <- function(link) {
  name <- paste0(link, ".crossings")
  m <- prepare(crossings, c("yielded", "crossing"), c("approach_speed", "gap_s", "vehicle_type", "raised"),
               list(vehicle_type = "Car", raised = "No"))
  sign <- ifelse(m$data$yielded == "Yes", 1, -1)
  group <- factor(m$data$crossing); k <- ncol(m$X)
  F <- if (link == "logit") plogis else pnorm
  quantile <- if (link == "logit") qlogis else qnorm
  # log of each point's share of the crossing's likelihood
  terms <- function(p, X, rule) {
    q <- length(p)
    height <- F(sign * outer(drop(X %*% p[-q]), exp(p[q]) * rule$v, `+`), log.p = TRUE)
    sweep(rowsum(height, group), 2, dnorm(rule$v, log = TRUE) + log(rule$w), `+`)
  }
  rule <- legendre(14)
  ll <- function(p, X, r = rule) {
    t <- terms(p, X, r); top <- t[cbind(seq_len(nrow(t)), max.col(t))]
    sum(top + log(rowSums(exp(t - top))))
  }
  run <- function(vars) {
    X <- model.matrix(reformulate(if (length(vars)) vars else "1"), m$data)
    start <- glm.fit(X, (sign + 1) / 2, family = binomial(link), control = tight)
    b <- c(start$coefficients, -0.3)
    s <- c(sqrt(diag(chol2inv(start$qr$qr[seq_len(ncol(X)), seq_len(ncol(X)), drop = FALSE]))), 0.2)
    best <- optim(rep(0, length(b)), function(u) -ll(b + u * s, X), method = "BFGS", control = list(reltol = 1e-15))
    p <- b + best$par * s
    # One Newton step finishes the climb.
    p <- p - drop(solve(hessian(function(p) ll(p, X), p, s), gradient(function(p) ll(p, X), p, s)))
    list(par = p, value = ll(p, X))
  }
  est <- mlreport(name, m, run, ll, pseudo = FALSE)
  stopifnot(abs(ll(est$par, m$X) - ll(est$par, m$X, legendre(28))) < 1e-9)
  lambda <- est$par[k + 1]; se <- sqrt(est$V[k + 1, k + 1])
  extra(name, "groupDeviation", lambda, se)
  g <- 2 * (ll(est$par, m$X) - as.numeric(logLik(glm(sign > 0 ~ m$X - 1, family = binomial(link), control = tight))))
  out(paste0(name, ".extra.stat"), g)
  out(paste0(name, ".extra.p"), pchisq(g, 1, lower.tail = FALSE) / 2)
  within <- if (link == "logit") pi^2 / 3 else 1
  icc <- function(l) exp(2 * l) / (exp(2 * l) + within)
  out(paste0(name, ".icc"), icc(lambda))
  out(paste0(name, ".icc.lower"), icc(lambda - crit * se))
  out(paste0(name, ".icc.upper"), icc(lambda + crit * se))
  t <- terms(est$par, m$X, rule); w <- exp(t - apply(t, 1, max))
  effect <- exp(lambda) * drop(w %*% rule$v) / rowSums(w)
  for (j in 1:5) out(paste0(name, ".group[", levels(group)[j], "]"), effect[j])
  index <- drop(m$X %*% est$par[1:k])
  r <- rank(round(F(index), 12)); events <- sum(sign > 0)
  out(paste0(name, ".auc"), (sum(r[sign > 0]) - events * (events + 1) / 2) / (events * sum(sign < 0)))
  weights <- rule$w * dnorm(rule$v)
  average <- function(p, X) F(outer(drop(X %*% p[1:k]), exp(p[k + 1]) * rule$v, `+`)) %*% weights
  ames(name, m, est, average)
  x <- row(m, list(approach_speed = 50, gap_s = 6, vehicle_type = "Truck", raised = "Yes"))
  middle <- quantile(drop(average(est$par, x)))
  margin <- crit * drop(delta(function(p) quantile(drop(average(p, x))), est))
  out(paste0(name, ".predict"), F(middle))
  out(paste0(name, ".predict.lower"), F(middle - margin))
  out(paste0(name, ".predict.upper"), F(middle + margin))
}

# The other row-based models with a random intercept for each corridor, by the same quadrature.
corridors <- load("corridors.csv")
comfort <- c("Low", "Medium", "High", "Very high")
grouped <- function(model) {
  name <- paste0(model, ".corridors")
  isCount <- model %in% c("poisson", "negativeBinomial", "poissonLindley")
  isOrdered <- model %in% c("orderedLogit", "orderedProbit")
  isDuration <- !isCount && !isOrdered
  m <- prepare(corridors, c("corridor", "crashes", "length_km", "comfort", "clearance_min", "cleared"),
               c("traffic_thousands", "curvature", "surface", "median"), list(surface = "Good", median = "No"))
  if (isOrdered) m$data$comfort <- factor(m$data$comfort, comfort)
  y <- if (isCount) m$data$crashes else if (isOrdered) as.integer(m$data$comfort) else m$data$clearance_min
  off <- if (isCount) log(m$data$length_km) else 0
  ended <- m$data$cleared == "Yes"
  group <- factor(m$data$corridor)
  q <- switch(model, negativeBinomial = 1, orderedLogit = 3, orderedProbit = 3, weibull = 1, logNormal = 1, logLogistic = 1, 0)
  F <- if (model == "orderedLogit") plogis else pnorm
  use <- function(X) if (isOrdered) X[, -1, drop = FALSE] else X
  # Survival function of a duration at log time u, and the log density of the duration.
  beyond <- function(u, eta, p, log = FALSE) switch(model,
    exponential = pexp(exp(u), exp(-eta), lower.tail = FALSE, log.p = log),
    weibull = pweibull(exp(u), p, exp(eta), lower.tail = FALSE, log.p = log),
    logNormal = pnorm(u, eta, 1 / p, lower.tail = FALSE, log.p = log),
    logLogistic = plogis(u, eta, 1 / p, lower.tail = FALSE, log.p = log))
  row1 <- function(eta, r) {
    if (isCount) return(switch(model, poisson = dpois(y, exp(eta), log = TRUE),
      negativeBinomial = dnbinom(y, size = exp(-r), mu = exp(eta), log = TRUE), poissonLindley = log(plindley(y, exp(eta)))))
    if (isOrdered) {
      cuts <- c(-Inf, r, Inf); low <- cuts[y] - eta; high <- cuts[y + 1] - eta
      # The same interval, or its mirror image, in the lower tail.
      swap <- low > 0; hi <- ifelse(swap, -low, high); lo <- ifelse(swap, -high, low)
      top <- F(hi, log.p = TRUE)
      return(top + log(-expm1(F(lo, log.p = TRUE) - top)))
    }
    p <- if (q) exp(r) else 1; t <- log(y)
    density <- switch(model, exponential = dexp(y, exp(-eta), log = TRUE), weibull = dweibull(y, p, exp(eta), log = TRUE),
                      logNormal = dlnorm(y, eta, 1 / p, log = TRUE), logLogistic = dlogis(t, eta, 1 / p, log = TRUE) - t)
    ifelse(rep_len(ended, length(eta)), density, beyond(t, eta, p, log = TRUE))
  }
  split <- function(p) { k <- length(p) - q - 1; list(b = p[seq_len(k)], r = p[k + seq_len(q)], s = exp(p[length(p)])) }
  rule <- legendre(14)
  narrow <- legendre(8, 11)
  # The peak of each corridor's integrand and its width, by numerical derivatives. They only place the points,
  # so they need not be exact, and each search starts from the last one.
  peak <- list(v = rep(0, nlevels(group)), s = rep(1, nlevels(group)))
  place <- function(eta, P) for (turn in 1:50) {
    h <- 1e-3
    f <- sapply(c(-h, 0, h), function(s) {
      v <- peak$v + s
      rowsum(row1(eta + P$s * v[group], P$r), group)[, 1] - v^2 / 2
    })
    curvature <- pmax((2 * f[, 2] - f[, 1] - f[, 3]) / h^2, 0.5)
    step <- pmax(pmin((f[, 3] - f[, 1]) / (2 * h) / curvature, 1), -1)
    peak <<- list(v = peak$v + step, s = 1 / sqrt(curvature))
    if (max(abs(step) / peak$s) < 0.05) break
  }
  terms <- function(p, X, rule) {
    P <- split(p); X <- use(X)
    eta <- (if (ncol(X)) drop(X %*% P$b) else rep(0, nrow(X))) + off
    place(eta, P)
    v <- peak$v + outer(peak$s, rule$v)
    height <- matrix(row1(as.vector(eta + P$s * v[as.integer(group), ]), P$r), length(eta))
    t <- rowsum(height, group) + dnorm(v, log = TRUE) + outer(log(peak$s), log(rule$w), `+`)
    attr(t, "v") <- v
    t
  }
  ll <- function(p, X, r = narrow) {
    t <- terms(p, X, r); top <- t[cbind(seq_len(nrow(t)), max.col(t))]
    sum(top + log(rowSums(exp(t - top))))
  }
  # The model without a random intercept, from the packages where they have it.
  ordinary <- function(X) {
    if (model == "poissonLindley") {
      start <- glm.fit(X, y, offset = off, family = poisson(), control = tight)$coefficients
      f <- function(p) sum(row1(drop(X %*% p) + off, NULL))
      s <- scales(f, start); u <- optim(rep(0, length(start)), function(u) -f(start + u * s), method = "BFGS", control = list(reltol = 1e-15))
      best <- polish(f, start + u$par * s)
      return(list(par = best$par, value = f(best$par)))
    }
    if (model == "poisson") { f <- glm(y ~ X - 1 + offset(off), poisson, control = tight); return(list(par = coef(f), value = as.numeric(logLik(f)))) }
    if (model == "negativeBinomial") {
      f <- MASS::glm.nb(y ~ X - 1 + offset(off), control = tight)
      return(list(par = c(coef(f), -log(f$theta)), value = as.numeric(logLik(f))))
    }
    if (isOrdered) {
      if (ncol(X) == 1) {
        share <- table(y) / length(y)
        return(list(par = (if (model == "orderedLogit") qlogis else qnorm)(cumsum(share)[1:3]), value = sum(log(share[y]))))
      }
      f <- MASS::polr(factor(y) ~ X[, -1], method = if (model == "orderedLogit") "logistic" else "probit", control = list(reltol = 1e-16, maxit = 1000))
      return(list(par = c(coef(f), f$zeta), value = as.numeric(logLik(f))))
    }
    f <- survreg(Surv(y, ended) ~ X - 1, dist = tolower(model), control = survreg.control(rel.tolerance = 1e-14, maxiter = 200))
    list(par = c(coef(f), if (q) -log(f$scale)), value = f$loglik[2])
  }
  run <- function(vars) {
    X <- model.matrix(reformulate(if (length(vars)) vars else "1"), m$data)
    start <- c(ordinary(X)$par, -0.7)
    s <- scales(function(p) ll(p, X), start)
    best <- optim(rep(0, length(start)), function(u) -ll(start + u * s, X), method = "BFGS", control = list(reltol = 1e-15, maxit = 500))
    p <- start + best$par * s
    p <- p - drop(solve(hessian(function(p) ll(p, X), p, s), gradient(function(p) ll(p, X), p, s)))
    list(par = p, value = ll(p, X))
  }
  est <- mlreport(name, m, run, ll, if (isOrdered) m$labels[-1] else m$labels, pseudo = FALSE)
  stopifnot(abs(ll(est$par, m$X) - ll(est$par, m$X, legendre(16, 14))) < 1e-9)
  P <- split(est$par); last <- length(est$par); se <- sqrt(diag(est$V))
  if (model == "negativeBinomial") extra(name, "overdispersion", P$r, se[last - 1])
  if (model == "weibull") extra(name, "weibullShape", P$r, se[last - 1])
  if (model %in% c("logNormal", "logLogistic")) extra(name, "durationScale", -P$r, se[last - 1])
  if (isOrdered) for (c in 1:3) {
    s <- se[last - 4 + c]
    put <- function(key, v) out(paste0(name, ".", key, "[", comfort[c], "|", comfort[c + 1], "]"), v)
    put("extra", P$r[c]); put("extra.se", s); put("extra.lower", P$r[c] - crit * s); put("extra.upper", P$r[c] + crit * s)
  }
  extra(name, "groupDeviation", est$par[last], se[last])
  g <- 2 * (ll(est$par, m$X) - ordinary(m$X)$value)
  out(paste0(name, ".extra.stat"), g)
  out(paste0(name, ".extra.p"), pchisq(g, 1, lower.tail = FALSE) / 2)
  if (!isCount) {
    within <- switch(model, orderedProbit = 1, logNormal = 1, exponential = pi^2 / 6, weibull = pi^2 / 6, pi^2 / 3)
    logit <- function(p) 2 * p[last] + (if (isDuration && q) 2 * p[last - 1] else 0) - log(within)
    middle <- logit(est$par); s <- delta(logit, est)
    out(paste0(name, ".icc"), plogis(middle))
    out(paste0(name, ".icc.lower"), plogis(middle - crit * s))
    out(paste0(name, ".icc.upper"), plogis(middle + crit * s))
  }
  t <- terms(est$par, m$X, narrow); w <- exp(t - apply(t, 1, max))
  effect <- P$s * rowSums(w * attr(t, "v")) / rowSums(w)
  for (j in 1:5) out(paste0(name, ".group[", levels(group)[j], "]"), effect[j])
  weights <- rule$w * dnorm(rule$v)
  # Averages over the corridors of f(index), one row for each value of eta.
  over <- function(f, eta, s) drop(matrix(f(outer(eta, s * rule$v, `+`)), length(eta)) %*% weights)
  x <- row(m, list(traffic_thousands = 12, curvature = 3, surface = "Poor", median = "Yes"))
  index <- function(p, X) { X <- use(X); drop(X %*% split(p)$b) }
  if (isCount) {
    for (count in 0:3) out(paste0(name, ".count.share[", count, "]"), mean(over(function(e) switch(model, poisson = dpois(count, exp(e)),
      negativeBinomial = dnbinom(count, size = exp(-P$r), mu = exp(e)), poissonLindley = plindley(count, exp(e))), index(est$par, m$X) + off, P$s)))
    average <- function(p, X, off) cbind(over(exp, index(p, X) + off, split(p)$s))
    ames(name, m, est, function(p, X) average(p, X, off))
    middle <- function(p) log(average(p, x, log(2)))[1]
  } else if (isOrdered) {
    prob <- function(p, X) {
      P <- split(p); e <- index(p, X)
      cum <- cbind(0, matrix(sapply(P$r, function(z) over(F, z - e, P$s)), ncol = 3), 1)
      cum[, -1, drop = FALSE] - cum[, -5, drop = FALSE]
    }
    out(paste0(name, ".share.correct"), mean(max.col(prob(est$par, m$X), "first") == y))
    ames(name, m, est, prob, comfort)
    value <- drop(prob(est$par, x)); s <- delta(function(p) drop(prob(p, x)), est)
    for (c in 1:4) {
      out(paste0(name, ".predict[", comfort[c], "]"), value[c])
      out(paste0(name, ".predict.lower[", comfort[c], "]"), value[c] - crit * s[c])
      out(paste0(name, ".predict.upper[", comfort[c], "]"), value[c] + crit * s[c])
    }
    return(invisible())
  } else {
    shape <- function(p) if (q) exp(split(p)$r) else 1
    share <- function(u, p, X) over(function(e) beyond(u, e, shape(p)), index(p, X), split(p)$s)
    middle <- function(p) uniroot(function(u) share(u, p, x) - 0.5, index(p, x) + c(-5, 5), tol = 1e-14)$root
    km <- survfit(Surv(y, ended) ~ 1)
    drawn <- sort(unique(y[ended]))  # the app draws its curve at no more than 200 of these
    if (length(drawn) > 200) drawn <- drawn[(0:199 * (length(drawn) - 1)) %/% 199 + 1]
    for (t in c(10, 30, 60)) {
      out(paste0(name, ".km[", t, "]"), summary(km, times = t)$surv)
      out(paste0(name, ".survival[", t, "]"), mean(share(log(max(drawn[drawn <= t])), est$par, m$X)))
    }
  }
  e <- middle(est$par); s <- delta(middle, est)
  out(paste0(name, ".predict"), exp(e))
  out(paste0(name, ".predict.lower"), exp(e - crit * s))
  out(paste0(name, ".predict.upper"), exp(e + crit * s))
}
# Side by side, printed in the usual order.
groupedModels <- c("negativeBinomial", "poissonLindley", "poisson", "orderedLogit", "orderedProbit", "exponential", "weibull", "logNormal", "logLogistic")
printed <- parallel::mclapply(c("logit", "probit", groupedModels), function(model) capture.output(
  if (model %in% c("logit", "probit")) randomIntercept(model) else grouped(model)),
  mc.cores = max(2, parallel::detectCores() - 4), mc.preschedule = FALSE)
for (part in printed) if (!is.character(part) || inherits(part, "try-error")) stop(part)
cat(unlist(printed), sep = "\n")
