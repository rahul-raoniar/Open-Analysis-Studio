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
}
